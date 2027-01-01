//! Native Rust Milestone 8 HullWave 6-DOF Seakeeping, Roll/Heel, Transom, VLM Foiling,
//! Irregular JONSWAP Seas & Catamaran Validation Suite (`hullwave_seakeeping`, replacing
//! `scripts/validate_hullwave_seakeeping.py`).
//!
//! Uses the compiled Apple Metal / C99 `HullwaveCoupledSolver` (`hullwave.lay`, `hullwave_rk4.lay`,
//! `hullwave_coupled.lay`, `hullwave_surface.lay`, `hullwave_vlm.lay`):
//!   - Test 8.1: Calm-water large-angle GZ righting-arm curve (0..30 deg heel) & analytical `GM_T`.
//!   - Test 8.2: Free-roll decay in calm water (`T_phi` vs theory & wave-radiation damping).
//!   - Test 8.3: Oblique bow-quartering (`beta = 135 deg`) vs head-sea (`180 deg`) 3-DOF seakeeping.
//!   - Test 8.4: Journée (1992) Report 0909 Table 8-IV Wigley Model IV deep-water head-wave RAO
//!               sweep (`lambda/L = 1.00, 1.25, 1.50`, `Fn = 0.20`) & resonant `sigma_aw`.
//!   - Test 8.5: Southampton NPL 4b dynamic head-wave seakeeping (wetted vs separated/dry transom
//!               BC + live Doctors `auto` smoothstep smoke).
//!   - Test 8.6: Live GPU 6-DOF VLM foiling craft (submerged foil wake, hybrid Wigley + foil
//!               lift-off, and foil in regular head waves).
//!   - Test 8.7: Irregular JONSWAP sea-state propagation, Wigley IV Welch spectral RAOs vs
//!               Journée Table 8-IV EFD, and short-crested `cos^2s` directional 3-DOF rollout.
//!   - Test 8.8: 6-wavelength Journée Table 8-IV added-resistance `sigma_aw(lambda/L)` & RAO sweep
//!               plus spectral JONSWAP `R_aw` integral cross-check.
//!   - Test 8.9: Paired bare vs tandem-foiling 6-DOF craft in irregular head & short-crested seas.
//!   - Test 8.10: Symmetric catamaran (NPL 4b, `s/L = 0.30`) roll hydrostatics, regular head seas,
//!               and oblique bow-quartering 3-DOF waves exercising body-frame tunnel WLS guard.
//!
//! Optional environment knob:
//! - `LAM_HW_SEAKEEPING_TESTS`: comma-separated subset of `1..=10` (or `all`, default = all 10).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;
use std::time::Instant;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact};
use lam_hullwave::grid::{sigma_nodes_stretched, stretched_nodes};
use lam_hullwave::{
    CoupledSeakeepingConfig, CoupledVlmFoilSpec, HullwaveCoupledSolver, JonswapDiscretization,
    JonswapSeaSpec, TankGridSpec, TdRigidSpec, TdWaveSpec, TransomMode, bake_offset_hull_brick,
    dispersion_wavenumber, offset_table_to_mesh, synthesize_jonswap_td_waves,
};
use lam_rt::{Backend, Runtime};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan};

const RHO: f64 = 1000.0;
const GRAV: f64 = 9.81;

// ============================================================================
// Env Parsing, Geometry, Math & Spectral Helpers
// ============================================================================

fn parse_tests_str(raw: &str) -> Result<Vec<usize>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok((1..=10).collect());
    }
    let mut out = Vec::new();
    for tok in trimmed.split(',') {
        let s = tok.trim();
        if s.is_empty() {
            return Err(format!(
                "empty token in LAM_HW_SEAKEEPING_TESTS=`{raw}` (expected 1..=10 or all)"
            ));
        }
        let id: usize = s
            .parse()
            .map_err(|_| format!("invalid test id `{s}` in LAM_HW_SEAKEEPING_TESTS=`{raw}`"))?;
        if !(1..=10).contains(&id) {
            return Err(format!(
                "out-of-range test id `{id}` in LAM_HW_SEAKEEPING_TESTS=`{raw}` (expected 1..=10)"
            ));
        }
        if !out.contains(&id) {
            out.push(id);
        }
    }
    out.sort_unstable();
    Ok(out)
}

fn parse_selected_tests_from_env() -> Result<Vec<usize>, String> {
    match std::env::var("LAM_HW_SEAKEEPING_TESTS") {
        Ok(v) => parse_tests_str(&v),
        Err(std::env::VarError::NotPresent) => Ok((1..=10).collect()),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err("LAM_HW_SEAKEEPING_TESTS is not valid UTF-8".to_string())
        }
    }
}

fn quat_from_roll(phi_rad: f64) -> [f64; 4] {
    [(0.5 * phi_rad).cos(), (0.5 * phi_rad).sin(), 0.0, 0.0]
}

fn quat_to_rpy(q: [f64; 4]) -> [f64; 3] {
    let [w, x, y, z] = q;
    let roll = (2.0 * (w * x + y * z)).atan2(1.0 - 2.0 * (x * x + y * y));
    let pitch = (2.0 * (w * y - z * x)).clamp(-1.0, 1.0).asin();
    let yaw = (2.0 * (w * z + x * y)).atan2(1.0 - 2.0 * (y * y + z * z));
    [roll, pitch, yaw]
}

fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![a];
    }
    (0..n)
        .map(|i| a + (b - a) * (i as f64) / ((n - 1) as f64))
        .collect()
}

fn make_wigley_offsets(
    l: f64,
    b: f64,
    t: f64,
    f: f64,
    a2: f64,
    nx: usize,
    nz_sub: usize,
    nz_above: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let xs = linspace(-0.5 * l, 0.5 * l, nx);
    let mut zs = linspace(-t, 0.0, nz_sub);
    let z_ab = linspace(0.0, f, nz_above);
    zs.extend_from_slice(&z_ab[1..]);
    let nz = zs.len();
    let mut hb = vec![0.0_f64; nx * nz];
    for (i, &x) in xs.iter().enumerate() {
        let xi = 2.0 * x / l;
        let fx = (1.0 - xi * xi).max(0.0) * (1.0 + a2 * xi * xi);
        for (k, &z) in zs.iter().enumerate() {
            let zc = z.min(0.0);
            let fz = (1.0 - (zc / t).powi(2)).max(0.0);
            hb[i * nz + k] = 0.5 * b * fx * fz;
        }
    }
    (xs, zs, hb)
}

fn build_wigley_hull_and_brick(
    name: &str,
    l: f64,
    b: f64,
    t: f64,
    f: f64,
    a2: f64,
    nx: usize,
    nz_sub: usize,
    nz_above: usize,
    fine_h: f64,
) -> Result<(MeshArtifact, SdfBrickArtifact), String> {
    let (xs, zs, hb) = make_wigley_offsets(l, b, t, f, a2, nx, nz_sub, nz_above);
    let mesh = offset_table_to_mesh(name, &xs, &zs, &hb, None)?;
    let brick = bake_offset_hull_brick(&xs, &zs, &hb, fine_h, 2)?;
    Ok((mesh, brick))
}

/// Mirrors a port-starboard symmetric demihull mesh into a catamaran at `y = +-y_demi`,
/// reflecting the starboard copy (`y -> -(y + y_demi)`) and swapping `(v1, v2)` to preserve
/// outward-CCW winding and exact diagonal symmetry matching `make_catamaran_surf_tris`.
fn duplicate_mesh_catamaran(demi: &MeshArtifact, y_demi: f64) -> MeshArtifact {
    let mut tris = Vec::with_capacity(demi.tris.len() * 2);
    let dy = y_demi as f32;
    for &t in &demi.tris {
        // Port demihull (+y_demi)
        tris.push([
            t[0], t[1] + dy, t[2],
            t[3], t[4] + dy, t[5],
            t[6], t[7] + dy, t[8],
        ]);
        // Starboard demihull: mirror port copy across y = 0 and swap (v1, v2) for outward CCW
        tris.push([
            t[0], -(t[1] + dy), t[2],
            t[6], -(t[7] + dy), t[8],
            t[3], -(t[4] + dy), t[5],
        ]);
    }
    MeshArtifact {
        name: format!("{}_cat", demi.name),
        tris,
    }
}

#[inline]
fn min_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

fn load_npl4b_hull(
    repo_root: &Path,
    stride_x: usize,
    stride_z: usize,
) -> Result<(f64, f64, MeshArtifact, SdfBrickArtifact), String> {
    let r71 = load_json(repo_root, "validation/literature/southampton_npl_r71.json")?;
    let l_n = r71["L_m"].as_f64().ok_or("missing NPL L_m")?;
    let m4b = &r71["models"]["4b"];
    let lb = m4b["LB"].as_f64().ok_or("missing NPL 4b LB")?;
    let bt = m4b["BT"].as_f64().ok_or("missing NPL 4b BT")?;
    let b_n = l_n / lb;
    let t_n = b_n / bt;

    let x_ol: Vec<f64> = r71["x_over_L"]
        .as_array()
        .ok_or("missing x_over_L")?
        .iter()
        .map(|v| v.as_f64().ok_or("non-numeric x_over_L"))
        .collect::<Result<_, _>>()?;
    let z_ot: Vec<f64> = r71["z_over_T"]
        .as_array()
        .ok_or("missing z_over_T")?
        .iter()
        .map(|v| v.as_f64().ok_or("non-numeric z_over_T"))
        .collect::<Result<_, _>>()?;
    let rows = r71["half_breadth_over_half_beam"]
        .as_array()
        .ok_or("missing half_breadth_over_half_beam")?;
    if rows.len() != x_ol.len() {
        return Err("NPL 4b half_breadth row count mismatch".to_string());
    }
    let nx_full = x_ol.len();
    let nz_full = z_ot.len();
    if nx_full < 2 || nz_full < 2 {
        return Err("NPL 4b offset table too small".to_string());
    }
    let xs_raw: Vec<f64> = x_ol.iter().map(|&s| -0.5 * l_n + s * l_n).collect();
    let zs_raw: Vec<f64> = z_ot.iter().map(|&s| -t_n + s * t_n).collect();
    let mut hb_raw = vec![0.0_f64; nx_full * nz_full];
    for (i, rv) in rows.iter().enumerate() {
        let cols = rv.as_array().ok_or("expected row array in NPL 4b")?;
        if cols.len() != nz_full {
            return Err("NPL 4b half_breadth col count mismatch".to_string());
        }
        for (k, v) in cols.iter().enumerate() {
            hb_raw[i * nz_full + k] = 0.5 * b_n * v.as_f64().ok_or("non-numeric NPL 4b hb")?;
        }
    }

    // Flip to HullWave +x = bow frame (matching `validate_hullwave_seakeeping.py`: xs_hw = (x_mid - xs)[::-1])
    let x_mid = 0.5 * (xs_raw[0] + xs_raw[nx_full - 1]);
    let xs_hw: Vec<f64> = xs_raw.iter().rev().map(|&x| x_mid - x).collect();
    let mut hb_hw = vec![0.0_f64; nx_full * nz_full];
    for i in 0..nx_full {
        let src = nx_full - 1 - i;
        hb_hw[i * nz_full..(i + 1) * nz_full]
            .copy_from_slice(&hb_raw[src * nz_full..(src + 1) * nz_full]);
    }

    let brick = bake_offset_hull_brick(&xs_hw, &zs_raw, &hb_hw, 0.005, 2)?;

    // Optional stride decimation for mesh triangles (always retaining endpoints)
    let mut x_idx: Vec<usize> = (0..nx_full).step_by(stride_x.max(1)).collect();
    if *x_idx.last().unwrap() != nx_full - 1 {
        x_idx.push(nx_full - 1);
    }
    let mut z_idx: Vec<usize> = (0..nz_full).step_by(stride_z.max(1)).collect();
    if *z_idx.last().unwrap() != nz_full - 1 {
        z_idx.push(nz_full - 1);
    }
    let xs_m: Vec<f64> = x_idx.iter().map(|&i| xs_hw[i]).collect();
    let zs_m: Vec<f64> = z_idx.iter().map(|&k| zs_raw[k]).collect();
    let mut hb_m = Vec::with_capacity(x_idx.len() * z_idx.len());
    for &i in &x_idx {
        for &k in &z_idx {
            hb_m.push(hb_hw[i * nz_full + k]);
        }
    }
    let mesh = offset_table_to_mesh("npl4b_hw", &xs_m, &zs_m, &hb_m, None)?;
    Ok((l_n, b_n, mesh, brick))
}

fn load_journee_model4_fn020(repo_root: &Path) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let j = load_json(repo_root, "validation/literature/journee_1992_wigley.json")?;
    let rows = j["models"]["IV"]["table8_motions_added_resistance"]["Fn_0.20"]
        .as_array()
        .ok_or("missing journee Model IV Fn_0.20 rows")?;
    let mut by_lam: BTreeMap<i64, Vec<(f64, f64, f64, f64)>> = BTreeMap::new();
    for r in rows {
        let lm = r["lambda_over_L"].as_f64().ok_or("missing lambda_over_L")?;
        let hz = r["heave_rao"].as_f64().ok_or("missing heave_rao")?;
        let ht = r["pitch_rao_slope"].as_f64().ok_or("missing pitch_rao_slope")?;
        let sw = r["added_res_sigma_aw"].as_f64().ok_or("missing added_res_sigma_aw")?;
        let key = (lm * 1000.0).round() as i64;
        by_lam.entry(key).or_default().push((lm, hz, ht, sw));
    }
    let mut lams = Vec::with_capacity(by_lam.len());
    let mut hzs = Vec::with_capacity(by_lam.len());
    let mut hts = Vec::with_capacity(by_lam.len());
    let mut saws = Vec::with_capacity(by_lam.len());
    for grp in by_lam.values() {
        let n = grp.len() as f64;
        lams.push(grp.iter().map(|v| v.0).sum::<f64>() / n);
        hzs.push(grp.iter().map(|v| v.1).sum::<f64>() / n);
        hts.push(grp.iter().map(|v| v.2).sum::<f64>() / n);
        saws.push(grp.iter().map(|v| v.3).sum::<f64>() / n);
    }
    Ok((lams, hzs, hts, saws))
}

fn lin_interp_clamped(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() || xs.len() != ys.len() || !x.is_finite() {
        return f64::NAN;
    }
    if xs.len() == 1 || x <= xs[0] {
        return ys[0];
    }
    let n = xs.len();
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    let i1 = xs.partition_point(|&v| v < x).clamp(1, n - 1);
    let i0 = i1 - 1;
    let dx = xs[i1] - xs[i0];
    if dx.abs() <= 1.0e-15 {
        return ys[i0];
    }
    let s = (x - xs[i0]) / dx;
    ys[i0] + s * (ys[i1] - ys[i0])
}

/// Solves a 3×3 linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Result<[f64; 3], String> {
    for k in 0..3 {
        let mut piv = k;
        let mut best = a[k][k].abs();
        for (i, row) in a.iter().enumerate().skip(k + 1) {
            if row[k].abs() > best {
                best = row[k].abs();
                piv = i;
            }
        }
        if !best.is_finite() || best < 1.0e-18 {
            return Err(format!("singular 3x3 system (pivot={best})"));
        }
        a.swap(k, piv);
        b.swap(k, piv);
        let diag = a[k][k];
        for i in (k + 1)..3 {
            let f = a[i][k] / diag;
            for j in k..3 {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = [0.0_f64; 3];
    for i in (0..3).rev() {
        let mut s = b[i];
        for j in (i + 1)..3 {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err("non-finite 3x3 solution".to_string())
    }
}

/// Least-squares harmonic fit `y(t) ≈ c0 + c1 cos(omega t) + c2 sin(omega t)`.
/// Returns `(amplitude = hypot(c1, c2), mean = c0)`.
fn harmonic_fit(ts: &[f64], ys: &[f64], omega: f64) -> Result<(f64, f64), String> {
    if ts.len() != ys.len() || ts.len() < 4 || !omega.is_finite() || omega <= 0.0 {
        return Err("invalid inputs to harmonic_fit".to_string());
    }
    let mut ata = [[0.0_f64; 3]; 3];
    let mut atb = [0.0_f64; 3];
    for (&t, &y) in ts.iter().zip(ys.iter()) {
        if !t.is_finite() || !y.is_finite() {
            return Err("non-finite sample in harmonic_fit".to_string());
        }
        let (s, c) = (omega * t).sin_cos();
        let row = [1.0, c, s];
        for r in 0..3 {
            atb[r] += row[r] * y;
            for col in 0..3 {
                ata[r][col] += row[r] * row[col];
            }
        }
    }
    let coef = solve_3x3(ata, atb)?;
    Ok((coef[1].hypot(coef[2]), coef[0]))
}

fn mean_std(vals: &[f64]) -> (f64, f64) {
    if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let n = vals.len() as f64;
    let m = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|&v| (v - m) * (v - m)).sum::<f64>() / n;
    (m, var.sqrt())
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.len() < 2 {
        return f64::NAN;
    }
    let (ma, sa) = mean_std(a);
    let (mb, sb) = mean_std(b);
    if !sa.is_finite() || !sb.is_finite() || sa <= 1.0e-15 || sb <= 1.0e-15 {
        return f64::NAN;
    }
    let cov: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - ma) * (y - mb))
        .sum::<f64>()
        / (a.len() as f64);
    cov / (sa * sb)
}

/// Evaluates exact linear Airy irregular-sea elevation `eta_I(x0, y0, t)` in HullWave's moving frame.
fn eval_irreg_probe(waves: &[TdWaveSpec], h: f64, x0: f64, y0: f64, ts: &[f64], u_frame: f64) -> Vec<f64> {
    let comps: Vec<(f64, f64, f64, f64, f64)> = waves
        .iter()
        .filter(|w| w.amp_m > 0.0)
        .map(|w| {
            let k = 2.0 * PI / w.wavelength_m.max(1.0e-6);
            let om = (GRAV * k * (k * h).tanh()).sqrt();
            let b = w.heading_deg.to_radians();
            (w.amp_m, k * b.cos(), k * b.sin(), om, w.phase_rad)
        })
        .collect();
    ts.iter()
        .map(|&t| {
            comps
                .iter()
                .map(|&(amp, kx, ky, om, ph)| {
                    amp * (kx * (x0 + u_frame * t) + ky * y0 - om * t + ph).cos()
                })
                .sum()
        })
        .collect()
}

/// In-place radix-2 Cooley-Tukey FFT on `(re, im)` of power-of-2 length.
fn fft_radix2(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = -2.0 * PI / (len as f64);
        let (w_im, w_re) = ang.sin_cos();
        for start in (0..n).step_by(len) {
            let (mut ur, mut ui) = (1.0_f64, 0.0_f64);
            for k in 0..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let tr = ur * re[i1] - ui * im[i1];
                let ti = ur * im[i1] + ui * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
                let next_ur = ur * w_re - ui * w_im;
                ui = ur * w_im + ui * w_re;
                ur = next_ur;
            }
        }
        len <<= 1;
    }
}

/// One-sided Welch cross-spectral density `P_xy(f)` (Hann window, 50% overlap, power-of-2 segment).
fn welch_csd(x: &[f64], y: &[f64], fs: f64, nperseg: usize) -> Result<(Vec<f64>, Vec<(f64, f64)>), String> {
    let n = x.len().min(y.len());
    if n < 4 || !fs.is_finite() || fs <= 0.0 {
        return Err("invalid inputs to welch_csd".to_string());
    }
    let (mx, _) = mean_std(&x[..n]);
    let (my, _) = mean_std(&y[..n]);
    if !mx.is_finite() || !my.is_finite() {
        return Err("non-finite data in welch_csd".to_string());
    }
    let mut nseg = nperseg.min(n);
    if !nseg.is_power_of_two() {
        nseg = nseg.next_power_of_two() >> 1;
    }
    nseg = nseg.max(4);
    let step = (nseg / 2).max(1);
    let win: Vec<f64> = (0..nseg)
        .map(|k| 0.5 * (1.0 - (2.0 * PI * (k as f64) / ((nseg - 1) as f64)).cos()))
        .collect();
    let win_norm = fs * win.iter().map(|&w| w * w).sum::<f64>();
    let n_freq = nseg / 2 + 1;
    let mut acc = vec![(0.0_f64, 0.0_f64); n_freq];
    let mut count = 0usize;
    let mut start = 0usize;
    while start + nseg <= n {
        let mut xr = vec![0.0_f64; nseg];
        let mut xi = vec![0.0_f64; nseg];
        let mut yr = vec![0.0_f64; nseg];
        let mut yi = vec![0.0_f64; nseg];
        for k in 0..nseg {
            xr[k] = (x[start + k] - mx) * win[k];
            yr[k] = (y[start + k] - my) * win[k];
        }
        fft_radix2(&mut xr, &mut xi);
        fft_radix2(&mut yr, &mut yi);
        for f in 0..n_freq {
            // conj(Fx) * Fy
            acc[f].0 += xr[f] * yr[f] + xi[f] * yi[f];
            acc[f].1 += xr[f] * yi[f] - xi[f] * yr[f];
        }
        count += 1;
        start += step;
    }
    if count == 0 {
        return Err("zero Welch segments".to_string());
    }
    let scale = 1.0 / ((count as f64) * win_norm);
    for (f, slot) in acc.iter_mut().enumerate() {
        let mult = if f > 0 && f + 1 < n_freq { 2.0 * scale } else { scale };
        slot.0 *= mult;
        slot.1 *= mult;
    }
    let freqs: Vec<f64> = (0..n_freq)
        .map(|f| (f as f64) * fs / (nseg as f64))
        .collect();
    Ok((freqs, acc))
}

/// Inverts head-sea encounter dispersion `sqrt(g k tanh(k h)) + k U = omega_e` for `k > 0`.
fn solve_head_sea_k(om_e: f64, u_frame: f64, h: f64) -> f64 {
    let mut k = (om_e * om_e / GRAV).max(1.0e-6);
    if u_frame > 1.0e-9 {
        let disc = (GRAV + 4.0 * u_frame * om_e).max(0.0);
        let sqk = (-GRAV.sqrt() + disc.sqrt()) / (2.0 * u_frame);
        k = (sqk * sqk).max(1.0e-6);
    }
    for _ in 0..40 {
        let th = (k * h).tanh();
        let om0 = (GRAV * k * th).max(1.0e-24).sqrt();
        let dom0_dk = 0.5 * GRAV * (th + k * h * (1.0 - th * th)) / om0;
        let f = om0 + k * u_frame - om_e;
        let df = (dom0_dk + u_frame).max(1.0e-12);
        let dk = f / df;
        k = (k - dk).max(1.0e-6);
        if dk.abs() < 1.0e-12 * k {
            break;
        }
    }
    k
}

fn make_foil_spec(
    chord: f64,
    span: f64,
    nc: usize,
    ns: usize,
    z0: f64,
    alpha_deg: f64,
    x_center: f64,
    n_wake_rows: usize,
) -> (CoupledVlmFoilSpec, f64) {
    let mut spec = CoupledVlmFoilSpec::rectangular_wing(
        span,
        chord,
        x_center,
        z0,
        alpha_deg,
        nc,
        ns,
        n_wake_rows,
    );
    for p in &mut spec.panels {
        p.coreEps = 1.0e-3;
    }
    spec.wake_eps = 1.0e-3;
    spec.vlm_iters = 2;
    (spec, chord * span)
}

fn make_tank(
    x: Vec<f64>,
    y: Vec<f64>,
    sig: Vec<f64>,
    h_depth: f64,
    nu_max: f64,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> TankGridSpec {
    TankGridSpec {
        x,
        y,
        sig,
        h_depth,
        eps_scale: 0.25,
        nu_max,
        sponge_xmin: xmin,
        sponge_xmax: xmax,
        sponge_ymin: ymin,
        sponge_ymax: ymax,
    }
}

// ============================================================================
// Test 8.1 — Calm-Water Large-Angle GZ Righting-Arm Curve & Analytical GM_T
// ============================================================================

fn test_8_1_gz_righting_arm(solver: &HullwaveCoupledSolver) -> Result<(CheckLine, Value), String> {
    let (l, b, t, f) = (3.0_f64, 0.6_f64, 0.1875_f64, 0.25_f64);
    let v_ex = (4.0 / 9.0) * l * b * t;
    let zb_ex = -0.375 * t;
    let bm_t_ex = (3.0 / 35.0) * b * b / t;
    let gm_t_ex = zb_ex + bm_t_ex;

    let (xs, zs, hb) = make_wigley_offsets(l, b, t, f, 0.0, 65, 17, 9);
    let mesh = offset_table_to_mesh("wigley_8_1", &xs, &zs, &hb, None)?;

    let h0 = solver.calm_water_mesh_hydrostatics(
        &mesh,
        false,
        [0.0; 3],
        [0.0; 3],
        quat_from_roll(0.0),
        RHO,
        GRAV,
    )?;
    let vol_err = (h0.volume_m3 - v_ex).abs() / v_ex;
    let w_upright = h0.force[2];
    let k_heave = RHO * GRAV * (2.0 / 3.0) * l * b;

    let heels = [-10.0_f64, 0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0];
    let mut gz_vals = BTreeMap::new();
    for &deg in &heels {
        let phi = deg.to_radians();
        let q = quat_from_roll(phi);
        let mut z_eq = 0.0_f64;
        for _ in 0..10 {
            let hc = solver.calm_water_mesh_hydrostatics(
                &mesh,
                false,
                [0.0, 0.0, z_eq],
                [0.0; 3],
                q,
                RHO,
                GRAV,
            )?;
            let err_f = hc.force[2] - w_upright;
            if err_f.abs() < 1.0e-3 * w_upright {
                break;
            }
            z_eq += err_f / k_heave;
        }
        let hf = solver.calm_water_mesh_hydrostatics(
            &mesh,
            false,
            [0.0, 0.0, z_eq],
            [0.0; 3],
            q,
            RHO,
            GRAV,
        )?;
        let gz = -hf.moment[0] / w_upright;
        gz_vals.insert(deg as i32, gz);
    }

    let gm_num = gz_vals[&2] / 2.0_f64.to_radians().sin();
    let err_gm = (gm_num - gm_t_ex).abs() / gm_t_ex;
    let asym_err = (gz_vals[&10] + gz_vals[&-10]).abs() / gz_vals[&10].abs().max(1.0e-9);
    let mono = [2, 5, 10, 15, 20, 25, 30]
        .windows(2)
        .all(|w| gz_vals[&w[0]] < gz_vals[&w[1]]);
    let ok = vol_err < 0.005
        && err_gm.is_finite()
        && err_gm < 0.015
        && asym_err < 1.0e-4
        && gz_vals[&0].abs() < 1.0e-5
        && mono;

    let chk = CheckLine::check(
        ok,
        format!(
            "Test 8.1 GZ curve: GM_T={:.2} mm vs exact {:.2} mm (err={:.2}%), odd-sym={asym_err:.2e}, mono={mono}",
            gm_num * 1.0e3,
            gm_t_ex * 1.0e3,
            err_gm * 100.0,
        ),
    );
    let val = json!({
        "gm_t_num_m": gm_num,
        "gm_t_exact_m": gm_t_ex,
        "gm_t_rel_err": err_gm,
        "vol_rel_err": vol_err,
        "odd_sym_err": asym_err,
        "monotonic_to_30deg": mono,
        "gz_30deg_m": gz_vals[&30],
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.2 — Calm-Water Free-Roll Decay, Natural Period T_phi & Radiation Damping
// ============================================================================

fn test_8_2_roll_decay(solver: &HullwaveCoupledSolver) -> Result<(CheckLine, Value), String> {
    let (l, b, t, f, h) = (3.0_f64, 0.6_f64, 0.1875_f64, 0.25_f64, 0.70_f64);
    let v_ex = (4.0 / 9.0) * l * b * t;
    let mass = RHO * v_ex;
    let gm_t_ex = -0.375 * t + (3.0 / 35.0) * b * b / t;
    let k_roll = RHO * GRAV * v_ex * gm_t_ex;
    let i_xx = mass * (0.32 * b).powi(2);
    let i_yy = mass * (0.25 * l).powi(2);

    let (mesh, brick) = build_wigley_hull_and_brick("wigley_8_2", l, b, t, f, 0.0, 49, 13, 5, 0.008)?;
    let tank = make_tank(
        stretched_nodes(-4.0, 4.0, 0.08, (-1.8, 1.8), 1.12),
        stretched_nodes(-3.5, 3.5, 0.055, (-0.6, 0.6), 1.10),
        sigma_nodes_stretched(16, 1.06),
        h,
        8.0,
        1.8,
        1.8,
        1.8,
        1.8,
    );

    let phi0_deg = 8.0_f64;
    let phi0 = phi0_deg.to_radians();
    let dt = 0.020_f64;
    let n_steps = 160usize;
    let rigid = TdRigidSpec {
        cg0: [0.0; 3],
        pivot: [0.0; 3],
        rpy0_rad: [phi0, 0.0, 0.0],
        mass_kg: mass,
        inertia_b: [i_xx, i_yy, i_yy],
        dof_mask: 4 | 8, // free heave + roll
        ..TdRigidSpec::default()
    };
    let cfg = CoupledSeakeepingConfig {
        speed: 0.0,
        upwind: 1.0,
        dt,
        steps: n_steps,
        use_surface_wls: true,
        transom_mode: TransomMode::Wet,
        ..CoupledSeakeepingConfig::default()
    };

    let mut ts = Vec::with_capacity(n_steps + 1);
    let mut phis = Vec::with_capacity(n_steps + 1);
    ts.push(0.0);
    phis.push(phi0);
    let mut a44_first = f64::NAN;
    let t0 = Instant::now();
    let (rep, _) = solver.rollout_with_frame_observer(
        &tank,
        &brick,
        Some(&mesh),
        None,
        &rigid,
        &[],
        &cfg,
        |snap| {
            if snap.step == 0 {
                a44_first = snap.added_mass[3 * 6 + 3];
            }
        },
        |fr| {
            let [roll, _, _] = quat_to_rpy(fr.quat);
            ts.push(fr.t_end);
            phis.push(roll);
        },
    )?;
    let elapsed = t0.elapsed().as_secs_f64();

    let mut crossings = Vec::new();
    for k in 0..phis.len().saturating_sub(1) {
        if phis[k] * phis[k + 1] < 0.0 {
            let frac = phis[k].abs() / (phis[k].abs() + phis[k + 1].abs());
            crossings.push(ts[k] + frac * dt);
        } else if phis[k] == 0.0 && k > 0 && phis[k - 1] * phis[k + 1] < 0.0 {
            crossings.push(ts[k]);
        }
    }
    let t_phi_meas = if crossings.len() >= 4 {
        2.0 * (crossings[3] - crossings[0]) / 3.0
    } else {
        f64::NAN
    };
    let t_phi_theory = 2.0 * PI * ((i_xx + a44_first) / k_roll).sqrt();
    let err_t = (t_phi_meas - t_phi_theory).abs() / t_phi_theory;

    let mut peaks = Vec::new();
    for k in 1..phis.len().saturating_sub(1) {
        let cur = phis[k].abs();
        if cur >= phis[k - 1].abs() && cur > phis[k + 1].abs() && cur > 0.01 {
            peaks.push(cur.to_degrees());
        }
    }
    let mono_decay = peaks.len() >= 3 && peaks[0] > peaks[1] && peaks[1] > peaks[2];
    let damped = peaks.last().copied().unwrap_or(f64::INFINITY) < phi0_deg;
    let ok = phis.iter().all(|v| v.is_finite())
        && err_t.is_finite()
        && err_t < 0.08
        && mono_decay
        && damped;

    let chk = CheckLine::check(
        ok,
        format!(
            "Test 8.2 Roll decay ({elapsed:.1}s, WLS {}/{}): T_phi={t_phi_meas:.3}s vs theory {t_phi_theory:.3}s (err={:.2}%), A44={a44_first:.3}, peaks={:.2}->{:.2} deg",
            rep.diagnostics.last_n_ok,
            rep.diagnostics.last_n_wet,
            err_t * 100.0,
            peaks.first().copied().unwrap_or(f64::NAN),
            peaks.last().copied().unwrap_or(f64::NAN),
        ),
    );
    let val = json!({
        "a44_kg_m2": a44_first,
        "t_phi_meas_s": t_phi_meas,
        "t_phi_theory_s": t_phi_theory,
        "t_phi_rel_err": err_t,
        "peaks_deg": peaks,
        "wall_s": elapsed,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.3 — Oblique Bow-Quartering Seas (beta = 135 deg) Coupled 3-DOF Seakeeping
// ============================================================================

fn test_8_3_oblique_seakeeping(solver: &HullwaveCoupledSolver) -> Result<(CheckLine, Value), String> {
    let (l, b, t, f, h) = (3.0_f64, 0.6_f64, 0.1875_f64, 0.25_f64, 0.55_f64);
    let mass = RHO * (4.0 / 9.0) * l * b * t;
    let i_xx = mass * (0.32 * b).powi(2);
    let i_yy = mass * (0.25 * l).powi(2);
    let u = 0.20 * (GRAV * l).sqrt();
    let lam = 1.25 * l;
    let k_w = 2.0 * PI / lam;
    let om0 = (GRAV * k_w * (k_w * h).tanh()).sqrt();
    let amp = 0.02_f64;

    let (mesh, brick) = build_wigley_hull_and_brick("wigley_8_3", l, b, t, f, 0.0, 49, 13, 5, 0.008)?;
    let tank = make_tank(
        stretched_nodes(-6.5, 6.0, 0.075, (-2.0, 2.0), 1.10),
        stretched_nodes(-3.5, 3.5, 0.065, (-0.65, 0.65), 1.10),
        sigma_nodes_stretched(16, 1.06),
        h,
        10.0,
        3.5,
        3.5,
        2.0,
        2.0,
    );

    let mut res = BTreeMap::new();
    let mut tot_wall = 0.0_f64;
    for (label, beta_deg) in [("head_180", 180.0_f64), ("oblique_135", 135.0_f64)] {
        let beta = beta_deg.to_radians();
        let om_e = om0 - k_w * u * beta.cos();
        let t_e = 2.0 * PI / om_e;
        let dt = (t_e / 44.0).min(0.018);
        let n_steps = (5.0 * t_e / dt).round() as usize;

        let rigid = TdRigidSpec {
            mass_kg: mass,
            inertia_b: [i_xx, i_yy, i_yy],
            dof_mask: 4 | 8 | 16,
            ..TdRigidSpec::default()
        };
        let cfg = CoupledSeakeepingConfig {
            speed: u,
            upwind: 1.0,
            dt,
            steps: n_steps,
            t_fade: 1.0 * t_e,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            ..CoupledSeakeepingConfig::default()
        };
        let wave = [TdWaveSpec {
            amp_m: amp,
            wavelength_m: lam,
            heading_deg: beta_deg,
            phase_rad: 0.0,
        }];

        let mut ts = Vec::with_capacity(n_steps);
        let mut zs = Vec::with_capacity(n_steps);
        let mut rolls = Vec::with_capacity(n_steps);
        let mut pitches = Vec::with_capacity(n_steps);
        let t0 = Instant::now();
        solver.rollout_with_frame_observer(
            &tank,
            &brick,
            Some(&mesh),
            None,
            &rigid,
            &wave,
            &cfg,
            |_| {},
            |fr| {
                let [r, p, _] = quat_to_rpy(fr.quat);
                ts.push(fr.t_end);
                zs.push(fr.x_g[2]);
                rolls.push(r);
                pitches.push(p);
            },
        )?;
        tot_wall += t0.elapsed().as_secs_f64();

        let t_cut = ts.last().copied().unwrap_or(0.0) - 2.0 * t_e;
        let m_idx: Vec<usize> = ts
            .iter()
            .enumerate()
            .filter_map(|(i, &ti)| (ti >= t_cut).then_some(i))
            .collect();
        let tm: Vec<f64> = m_idx.iter().map(|&i| ts[i]).collect();
        let zm: Vec<f64> = m_idx.iter().map(|&i| zs[i]).collect();
        let rm: Vec<f64> = m_idx.iter().map(|&i| rolls[i]).collect();
        let pm: Vec<f64> = m_idx.iter().map(|&i| pitches[i]).collect();
        let rao_h = harmonic_fit(&tm, &zm, om_e)?.0 / amp;
        let rao_r = harmonic_fit(&tm, &rm, om_e)?.0 / (k_w * amp);
        let rao_p = harmonic_fit(&tm, &pm, om_e)?.0 / (k_w * amp);
        res.insert(label, (rao_h, rao_r, rao_p));
    }

    let head = res["head_180"];
    let ob = res["oblique_135"];
    let ok = head.1 < 0.01
        && ob.1 > 0.10
        && (0.35..1.6).contains(&ob.0)
        && (0.35..1.6).contains(&ob.2);

    let chk = CheckLine::check(
        ok,
        format!(
            "Test 8.3 Oblique 3-DOF ({tot_wall:.1}s): head roll={:.4}, oblique heave={:.3} roll={:.3} pitch={:.3}",
            head.1, ob.0, ob.1, ob.2
        ),
    );
    let val = json!({
        "head_180": {"heave_rao": head.0, "roll_rao": head.1, "pitch_rao": head.2},
        "oblique_135": {"heave_rao": ob.0, "roll_rao": ob.1, "pitch_rao": ob.2},
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.4 — Journée (1992) Table 8-IV Wigley Model IV Deep-Water EFD (Fn = 0.20)
// ============================================================================

fn build_wigley_model4(
    solver: &HullwaveCoupledSolver,
    k_xx_over_b: f64,
) -> Result<(MeshArtifact, SdfBrickArtifact, f64, [f64; 3], f64), String> {
    let (l, b, t, f, a2) = (3.0_f64, 0.6_f64, 0.1875_f64, 0.25_f64, 0.2_f64);
    let z_g = 0.170 - t;
    let (mesh, brick) = build_wigley_hull_and_brick("wigley_m4", l, b, t, f, a2, 49, 17, 9, 0.008)?;
    let hyd = solver.calm_water_mesh_hydrostatics(
        &mesh,
        false,
        [0.0, 0.0, z_g],
        [0.0, 0.0, z_g],
        [1.0, 0.0, 0.0, 0.0],
        RHO,
        GRAV,
    )?;
    let v_ex = (104.0 / 225.0) * l * b * t;
    if (hyd.volume_m3 - v_ex).abs() / v_ex >= 0.005 {
        return Err(format!(
            "Wigley Model IV mesh volume mismatch: {:.6} vs exact {:.6}",
            hyd.volume_m3, v_ex
        ));
    }
    let mass = hyd.force[2] / GRAV;
    let k_yy = 0.25 * l;
    let ib = [mass * (k_xx_over_b * b).powi(2), mass * k_yy * k_yy, mass * k_yy * k_yy];
    Ok((mesh, brick, mass, ib, z_g))
}

fn test_8_4_journee_wigley_raos(solver: &HullwaveCoupledSolver) -> Result<(CheckLine, Value), String> {
    let (l, b, h) = (3.0_f64, 0.6_f64, 2.5_f64);
    let (mesh, brick, mass, ib, z_g) = build_wigley_model4(solver, 0.30)?;
    let u = 0.20 * (GRAV * l).sqrt();
    let tank = make_tank(
        stretched_nodes(-7.5, 7.0, 0.065, (-2.0, 2.0), 1.10),
        stretched_nodes(-3.5, 3.5, 0.065, (-0.65, 0.65), 1.10),
        sigma_nodes_stretched(20, 1.14),
        h,
        10.0,
        4.0,
        4.0,
        2.0,
        2.0,
    );

    let efd_pts = [(1.00_f64, 0.615, 0.700), (1.25, 0.905, 1.425), (1.50, 0.925, 1.448)];
    let amp = 0.02_f64;
    let mut sweep = BTreeMap::new();
    let mut tot_wall = 0.0_f64;

    for (lam_l, efd_h, efd_p) in efd_pts {
        let lam = lam_l * l;
        let k_w = 2.0 * PI / lam;
        let om0 = (GRAV * k_w * (k_w * h).tanh()).sqrt();
        let om_e = om0 + k_w * u;
        let t_e = 2.0 * PI / om_e;
        let dt = (t_e / 48.0).min(0.018);
        let n_steps = (6.0 * t_e / dt).round() as usize;

        let rigid = TdRigidSpec {
            cg0: [0.0, 0.0, z_g],
            pivot: [0.0, 0.0, z_g],
            mass_kg: mass,
            inertia_b: ib,
            dof_mask: 4 | 16,
            ..TdRigidSpec::default()
        };
        let cfg = CoupledSeakeepingConfig {
            speed: u,
            upwind: 1.0,
            dt,
            steps: n_steps,
            t_fade: 1.0 * t_e,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            ..CoupledSeakeepingConfig::default()
        };
        let wave = [TdWaveSpec {
            amp_m: amp,
            wavelength_m: lam,
            heading_deg: 180.0,
            phase_rad: 0.0,
        }];
        let mut ts = Vec::with_capacity(n_steps);
        let mut zs = Vec::with_capacity(n_steps);
        let mut ths = Vec::with_capacity(n_steps);
        let mut rs = Vec::with_capacity(n_steps);
        let t0 = Instant::now();
        solver.rollout_with_frame_observer(
            &tank,
            &brick,
            Some(&mesh),
            None,
            &rigid,
            &wave,
            &cfg,
            |_| {},
            |fr| {
                let [_, pitch, _] = quat_to_rpy(fr.quat);
                ts.push(fr.t_end);
                zs.push(fr.x_g[2] - z_g);
                ths.push(pitch);
                rs.push(-fr.f_hydro[0]);
            },
        )?;
        tot_wall += t0.elapsed().as_secs_f64();

        let t_cut = ts.last().copied().unwrap_or(0.0) - 2.0 * t_e;
        let idx: Vec<usize> = ts.iter().enumerate().filter_map(|(i, &ti)| (ti >= t_cut).then_some(i)).collect();
        let tm: Vec<f64> = idx.iter().map(|&i| ts[i]).collect();
        let zm: Vec<f64> = idx.iter().map(|&i| zs[i]).collect();
        let pm: Vec<f64> = idx.iter().map(|&i| ths[i]).collect();
        let rm: Vec<f64> = idx.iter().map(|&i| rs[i]).collect();
        let rao_h = harmonic_fit(&tm, &zm, om_e)?.0 / amp;
        let rao_p = harmonic_fit(&tm, &pm, om_e)?.0 / (k_w * amp);
        let r_mean = harmonic_fit(&tm, &rm, om_e)?.1;
        let eh = (rao_h - efd_h) / efd_h * 100.0;
        let ep = (rao_p - efd_p) / efd_p * 100.0;
        sweep.insert((lam_l * 100.0).round() as i32, (rao_h, rao_p, eh, ep, r_mean));
    }

    // Calm baseline at Fn = 0.20 for resonant added resistance sigma_aw(1.25)
    let k_res = 2.0 * PI / (1.25 * l);
    let om0_res = (GRAV * k_res * (k_res * h).tanh()).sqrt();
    let t_e_res = 2.0 * PI / (om0_res + k_res * u);
    let dt_res = (t_e_res / 48.0).min(0.018);
    let n_calm = (6.0 * t_e_res / dt_res).round() as usize;
    let tail_calm = (2.0 * t_e_res / dt_res).round() as usize;
    let mut rc_vals = Vec::with_capacity(n_calm);
    let t0_c = Instant::now();
    solver.rollout_with_frame_observer(
        &tank,
        &brick,
        Some(&mesh),
        None,
        &TdRigidSpec {
            cg0: [0.0, 0.0, z_g],
            pivot: [0.0, 0.0, z_g],
            mass_kg: mass,
            inertia_b: ib,
            dof_mask: 4 | 16,
            ..TdRigidSpec::default()
        },
        &[],
        &CoupledSeakeepingConfig {
            speed: u,
            upwind: 1.0,
            dt: dt_res,
            steps: n_calm,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            ..CoupledSeakeepingConfig::default()
        },
        |_| {},
        |fr| rc_vals.push(-fr.f_hydro[0]),
    )?;
    tot_wall += t0_c.elapsed().as_secs_f64();
    let r_calm = mean_std(&rc_vals[rc_vals.len().saturating_sub(tail_calm)..]).0;
    let r_aw_125 = sweep[&125].4 - r_calm;
    let sig_aw_125 = r_aw_125 / (RHO * GRAV * amp * amp * b * b / l);

    let ok_125 = sweep[&125].2.abs() < 10.0 && sweep[&125].3.abs() < 10.0;
    let ok_150 = sweep[&150].2.abs() < 10.0 && sweep[&150].3.abs() < 10.0;
    let ok_100 = sweep[&100].0 < sweep[&125].0
        && sweep[&100].1 < sweep[&125].1
        && sweep[&100].2.abs() < 45.0
        && sweep[&100].3.abs() < 35.0;
    let ok_aw = sig_aw_125.is_finite() && (3.0..9.0).contains(&sig_aw_125);
    let ok = ok_125 && ok_150 && ok_100 && ok_aw;

    let chk = CheckLine::check(
        ok,
        format!(
            "Test 8.4 Journee Wigley IV ({tot_wall:.1}s): lam/L=1.25 err=({:+.1}%,{:+.1}%), 1.50 err=({:+.1}%,{:+.1}%), sigma_aw(1.25)={sig_aw_125:.2}",
            sweep[&125].2, sweep[&125].3, sweep[&150].2, sweep[&150].3,
        ),
    );
    let val = json!({
        "sigma_aw_125": sig_aw_125,
        "r_calm_N": r_calm,
        "r_aw_125_N": r_aw_125,
        "lam_100": {"heave_rao": sweep[&100].0, "pitch_rao": sweep[&100].1, "err_h_pct": sweep[&100].2, "err_p_pct": sweep[&100].3},
        "lam_125": {"heave_rao": sweep[&125].0, "pitch_rao": sweep[&125].1, "err_h_pct": sweep[&125].2, "err_p_pct": sweep[&125].3},
        "lam_150": {"heave_rao": sweep[&150].0, "pitch_rao": sweep[&150].1, "err_h_pct": sweep[&150].2, "err_p_pct": sweep[&150].3},
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.5 — Southampton NPL 4b Dynamic Head-Wave Seakeeping (Transom BC)
// ============================================================================

fn test_8_5_npl4b_transom_seakeeping(
    solver: &HullwaveCoupledSolver,
    repo_root: &Path,
) -> Result<(CheckLine, Value), String> {
    let (l_n, b_n, mesh_n, brick_n) = load_npl4b_hull(repo_root, 1, 1)?;
    let hyd0 = solver.calm_water_mesh_hydrostatics(
        &mesh_n,
        false,
        [0.0; 3],
        [0.0; 3],
        [1.0, 0.0, 0.0, 0.0],
        RHO,
        GRAV,
    )?;
    let fz0 = hyd0.force[2];
    let xb0 = -hyd0.moment[1] / fz0;
    let mass_n = fz0 / GRAV;
    let hyd_eq = solver.calm_water_mesh_hydrostatics(
        &mesh_n,
        false,
        [xb0, 0.0, 0.0],
        [xb0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        RHO,
        GRAV,
    )?;
    if hyd_eq.moment[1].abs() >= 1.0e-4 {
        return Err(format!("NPL 4b LCB balance failed: My={:.3e}", hyd_eq.moment[1]));
    }

    let k_yy = 0.25 * l_n;
    let ib_n = [mass_n * (0.35 * b_n).powi(2), mass_n * k_yy * k_yy, mass_n * k_yy * k_yy];
    let u_n = 0.25 * (GRAV * l_n).sqrt();
    let h_n = 0.64_f64;
    let lam_n = 1.25 * l_n;
    let k_n = 2.0 * PI / lam_n;
    let om0_n = (GRAV * k_n * (k_n * h_n).tanh()).sqrt();
    let om_e_n = om0_n + k_n * u_n;
    let t_e_n = 2.0 * PI / om_e_n;
    let amp_n = 0.008_f64;
    let dt_n = (t_e_n / 48.0).min(0.012);
    let n_steps_n = (4.0 * t_e_n / dt_n).round() as usize;

    let tank = make_tank(
        stretched_nodes(-3.8, 3.6, 0.032, (-1.05, 1.05), 1.10),
        stretched_nodes(-1.8, 1.8, 0.032, (-0.32, 0.32), 1.10),
        sigma_nodes_stretched(16, 1.06),
        h_n,
        10.0,
        1.8,
        1.8,
        0.9,
        0.9,
    );
    let rigid = TdRigidSpec {
        cg0: [xb0, 0.0, 0.0],
        pivot: [xb0, 0.0, 0.0],
        mass_kg: mass_n,
        inertia_b: ib_n,
        dof_mask: 4 | 16,
        ..TdRigidSpec::default()
    };
    let wave = [TdWaveSpec {
        amp_m: amp_n,
        wavelength_m: lam_n,
        heading_deg: 180.0,
        phase_rad: 0.0,
    }];

    let mut res = BTreeMap::new();
    let mut tot_wall = 0.0_f64;
    for (label, bc_ov) in [("wetted", [0.0, 0.0]), ("sep-dry", [0.5, 1.0])] {
        let cfg = CoupledSeakeepingConfig {
            speed: u_n,
            upwind: 1.0,
            dt: dt_n,
            steps: n_steps_n,
            t_fade: 1.0 * t_e_n,
            use_surface_wls: true,
            transom_bc_override: Some(bc_ov),
            ..CoupledSeakeepingConfig::default()
        };
        let mut ts = Vec::with_capacity(n_steps_n);
        let mut zs = Vec::with_capacity(n_steps_n);
        let mut ths = Vec::with_capacity(n_steps_n);
        let mut rs = Vec::with_capacity(n_steps_n);
        let t0 = Instant::now();
        let (rep, _) = solver.rollout_with_frame_observer(
            &tank,
            &brick_n,
            Some(&mesh_n),
            None,
            &rigid,
            &wave,
            &cfg,
            |_| {},
            |fr| {
                let [_, pitch, _] = quat_to_rpy(fr.quat);
                ts.push(fr.t_end);
                zs.push(fr.x_g[2]);
                ths.push(pitch);
                rs.push(-fr.f_hydro[0]);
            },
        )?;
        tot_wall += t0.elapsed().as_secs_f64();
        let t_cut = ts.last().copied().unwrap_or(0.0) - 2.0 * t_e_n;
        let idx: Vec<usize> = ts.iter().enumerate().filter_map(|(i, &ti)| (ti >= t_cut).then_some(i)).collect();
        let tm: Vec<f64> = idx.iter().map(|&i| ts[i]).collect();
        let zm: Vec<f64> = idx.iter().map(|&i| zs[i]).collect();
        let pm: Vec<f64> = idx.iter().map(|&i| ths[i]).collect();
        let rm: Vec<f64> = idx.iter().map(|&i| rs[i]).collect();
        let rao_h = harmonic_fit(&tm, &zm, om_e_n)?.0 / amp_n;
        let rao_p = harmonic_fit(&tm, &pm, om_e_n)?.0 / (k_n * amp_n);
        let r_mean = harmonic_fit(&tm, &rm, om_e_n)?.1;
        let wls_ok = rep.diagnostics.last_n_wet > 0 && rep.diagnostics.last_n_ok == rep.diagnostics.last_n_wet;
        res.insert(label, (rao_h, rao_p, r_mean, wls_ok));
    }

    // 20-step Doctors auto transom smoke
    let t0_a = Instant::now();
    let (rep_auto, _) = solver.rollout(
        &tank,
        &brick_n,
        Some(&mesh_n),
        None,
        &rigid,
        &wave,
        &CoupledSeakeepingConfig {
            speed: u_n,
            upwind: 1.0,
            dt: dt_n,
            steps: 20,
            t_fade: 1.0 * t_e_n,
            use_surface_wls: true,
            transom_mode: TransomMode::Auto,
            ..CoupledSeakeepingConfig::default()
        },
    )?;
    tot_wall += t0_a.elapsed().as_secs_f64();
    let df_auto = rep_auto.diagnostics.last_dry_frac;
    let auto_ok = (0.0..=1.0).contains(&df_auto)
        && rep_auto.result.mean_force_n[0].is_finite()
        && rep_auto.diagnostics.last_n_wet > 0
        && rep_auto.diagnostics.last_n_ok == rep_auto.diagnostics.last_n_wet;

    let wet = res["wetted"];
    let sep = res["sep-dry"];
    let ok = wet.3
        && sep.3
        && (0.30..1.8).contains(&wet.0)
        && (0.30..1.8).contains(&wet.1)
        && (0.30..1.8).contains(&sep.0)
        && (0.30..1.8).contains(&sep.1)
        && sep.2 > 0.3
        && sep.2 > wet.2 + 1.0
        && auto_ok;

    let chk = CheckLine::check(
        ok,
        format!(
            "Test 8.5 NPL 4b transom ({tot_wall:.1}s): R_wet={:+.2} N, R_sep={:+.2} N, z/A={:.3}, th/kA={:.3}, auto_dry={df_auto:.3}",
            wet.2, sep.2, sep.0, sep.1
        ),
    );
    let val = json!({
        "wetted": {"heave_rao": wet.0, "pitch_rao": wet.1, "r_mean_N": wet.2},
        "sep_dry": {"heave_rao": sep.0, "pitch_rao": sep.1, "r_mean_N": sep.2},
        "auto_dry_frac": df_auto,
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.6 — Live GPU 6-DOF VLM Foiling Craft
// ============================================================================

fn test_8_6_gpu_vlm_foiling_craft(solver: &HullwaveCoupledSolver) -> Result<(CheckLine, Value), String> {
    let (wig_mesh, wig_brick) = build_wigley_hull_and_brick("wigley_8_6", 2.0, 0.20, 0.125, 0.125, 0.0, 49, 13, 5, 0.010)?;
    let mut tot_wall = 0.0_f64;

    // Part A: Foil-only submerged lifting foil under live nonlinear 3D free surface
    let x_a = stretched_nodes(-4.0, 2.5, 0.08, (-2.5, 1.0), 1.12);
    let y_a = stretched_nodes(-2.0, 2.0, 0.08, (-0.8, 0.8), 1.12);
    let tank_a = make_tank(
        x_a.clone(),
        y_a.clone(),
        sigma_nodes_stretched(13, 1.12),
        1.5,
        8.0,
        1.2,
        1.2,
        0.8,
        0.8,
    );
    let (foil_a, s_ref_a) = make_foil_spec(0.25, 1.20, 3, 10, -0.35, 5.0, 0.0, 40);
    let u_a = 2.0_f64;
    let dt_a = 0.025_f64;
    let mut fa_a33 = f64::NAN;
    let mut ff_a = [0.0_f64; 6];
    let mut eta_last_a = Vec::new();
    let t0_a = Instant::now();
    solver.rollout_with_frame_observer(
        &tank_a,
        &wig_brick,
        None,
        Some(&foil_a),
        &TdRigidSpec {
            mass_kg: 50.0,
            inertia_b: [10.0, 10.0, 10.0],
            dof_mask: 0,
            ..TdRigidSpec::default()
        },
        &[],
        &CoupledSeakeepingConfig {
            speed: u_a,
            upwind: 1.0,
            dt: dt_a,
            steps: 50,
            speed_ramp_t: 8.0 * dt_a,
            use_surface_wls: false,
            has_hull: false,
            ..CoupledSeakeepingConfig::default()
        },
        |snap| {
            fa_a33 = snap.foil_added_mass[2 * 6 + 2];
            ff_a = snap.foil_force_total;
        },
        |fr| {
            if fr.step == 49 {
                eta_last_a = fr.eta.to_vec();
            }
        },
    )?;
    tot_wall += t0_a.elapsed().as_secs_f64();
    let ny_a = y_a.len();
    let iy_mid = ny_a / 2;
    let mut e_min = f64::INFINITY;
    let mut e_max = f64::NEG_INFINITY;
    for (ix, &xv) in x_a.iter().enumerate() {
        if (-2.5..=-0.3).contains(&xv) {
            let e = eta_last_a[ix * ny_a + iy_mid] as f64;
            e_min = min_or_nan(e_min, e);
            e_max = max_or_nan(e_max, e);
        }
    }
    let eta_amp = 0.5 * (e_max - e_min);
    let q_dyn = 0.5 * RHO * u_a * u_a;
    let cl_a = ff_a[2] / (q_dyn * s_ref_a);
    let cd_a = -ff_a[0] / (q_dyn * s_ref_a);
    let ok_a = fa_a33.is_finite()
        && cl_a.is_finite()
        && cd_a.is_finite()
        && eta_amp.is_finite()
        && fa_a33 > 50.0
        && cl_a > 0.25
        && cd_a > 0.0
        && eta_amp > 0.005;

    // Part B: Hybrid 6-DOF Foiling Craft (Wigley Hull + Submerged VLM Foil at Fn = 0.45)
    let tank_b = make_tank(
        stretched_nodes(-3.5, 2.5, 0.0625, (-1.4, 1.2), 1.12),
        stretched_nodes(-1.8, 1.8, 0.055, (-0.55, 0.55), 1.12),
        sigma_nodes_stretched(13, 1.12),
        1.2,
        8.0,
        1.2,
        1.2,
        0.6,
        0.6,
    );
    let mass_w = RHO * (2.0 * 0.2 * 0.125 * 4.0 / 9.0);
    let ib_w = [mass_w * 0.08 * 0.08, mass_w * 0.25, mass_w * 0.25];
    let (foil_b, _) = make_foil_spec(0.14, 0.70, 3, 8, -0.28, 3.5, 0.0, 40);
    let dt_b = 0.018_f64;
    let run_craft = |with_foil: bool| -> Result<(f64, f64, f64, bool, f64), String> {
        let mut z_last = 0.0_f64;
        let mut fa33 = 0.0_f64;
        let mut fz_f = 0.0_f64;
        let t0 = Instant::now();
        let (rep, _) = solver.rollout_with_frame_observer(
            &tank_b,
            &wig_brick,
            Some(&wig_mesh),
            with_foil.then_some(&foil_b),
            &TdRigidSpec {
                mass_kg: mass_w,
                inertia_b: ib_w,
                dof_mask: 4 | 16,
                ..TdRigidSpec::default()
            },
            &[],
            &CoupledSeakeepingConfig {
                speed: 2.0,
                upwind: 1.0,
                dt: dt_b,
                steps: 45,
                speed_ramp_t: 10.0 * dt_b,
                use_surface_wls: true,
                has_hull: true,
                transom_mode: TransomMode::Wet,
                ..CoupledSeakeepingConfig::default()
            },
            |snap| {
                fa33 = snap.foil_added_mass[2 * 6 + 2];
                fz_f = snap.foil_force_total[2];
            },
            |fr| {
                z_last = fr.x_g[2];
            },
        )?;
        let wls_ok = rep.diagnostics.last_n_wet > 0 && rep.diagnostics.last_n_ok == rep.diagnostics.last_n_wet;
        Ok((z_last, fa33, fz_f, wls_ok, t0.elapsed().as_secs_f64()))
    };
    let (z_bare, _, _, wls_b, wb) = run_craft(false)?;
    let (z_foil, fa33_b, fz_b, wls_f, wf) = run_craft(true)?;
    tot_wall += wb + wf;
    let dz_lift_mm = (z_foil - z_bare) * 1.0e3;
    let ok_b = dz_lift_mm > 15.0 && fa33_b > 10.0 && fz_b > 40.0 && wls_b && wls_f;

    // Part C: Foil-only in regular head wave (verifies orbital velocity is not double-counted)
    let mut fz_w = Vec::with_capacity(12);
    let t0_c = Instant::now();
    solver.rollout_with_frame_observer(
        &tank_a,
        &wig_brick,
        None,
        Some(&foil_a),
        &TdRigidSpec {
            mass_kg: 50.0,
            inertia_b: [10.0, 10.0, 10.0],
            dof_mask: 0,
            ..TdRigidSpec::default()
        },
        &[TdWaveSpec {
            amp_m: 0.015,
            wavelength_m: 2.5,
            heading_deg: 180.0,
            phase_rad: 0.0,
        }],
        &CoupledSeakeepingConfig {
            speed: u_a,
            upwind: 1.0,
            dt: dt_a,
            steps: 12,
            t_fade: 0.2,
            use_surface_wls: false,
            has_hull: false,
            ..CoupledSeakeepingConfig::default()
        },
        |snap| fz_w.push(snap.foil_force_total[2]),
        |_| {},
    )?;
    tot_wall += t0_c.elapsed().as_secs_f64();
    let fz_w_min = fz_w.iter().copied().fold(f64::INFINITY, min_or_nan);
    let fz_w_max = fz_w.iter().copied().fold(f64::NEG_INFINITY, max_or_nan);
    let ok_c = fz_w.iter().all(|v| v.is_finite()) && fz_w_max > 100.0 && (fz_w_max - fz_w_min) > 5.0;

    let chk = CheckLine::check(
        ok_a && ok_b && ok_c,
        format!(
            "Test 8.6 VLM foiling ({tot_wall:.1}s): PartA CL={cl_a:.3} wake={:.1}mm, PartB lift-off={dz_lift_mm:+.1}mm Fz={fz_b:+.1}N, PartC Fz=[{fz_w_min:.0},{fz_w_max:.0}]N",
            eta_amp * 1.0e3,
        ),
    );
    let val = json!({
        "part_a": {"a33_kg": fa_a33, "cl": cl_a, "cd": cd_a, "wake_amp_mm": eta_amp * 1.0e3},
        "part_b": {"lift_off_mm": dz_lift_mm, "a33_foil_kg": fa33_b, "fz_foil_N": fz_b},
        "part_c": {"fz_min_N": fz_w_min, "fz_max_N": fz_w_max},
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.7 — Irregular JONSWAP Sea-State Propagation & Spectral 6-DOF Seakeeping
// ============================================================================

fn test_8_7_irregular_jonswap_seakeeping(
    solver: &HullwaveCoupledSolver,
    repo_root: &Path,
) -> Result<(CheckLine, Value), String> {
    let mut tot_wall = 0.0_f64;

    // Part A: Empty-tank 32-component JONSWAP wave propagation & Hs check
    let h_tank = 2.50_f64;
    let (hs_a, tp_a) = (0.035_f64, 1.50_f64);
    let sea_a = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: hs_a,
        tp: tp_a,
        gamma: 3.3,
        beta_deg: 180.0,
        h_depth: h_tank,
        k_comp: 32,
        w_lo_over_wp: 0.70,
        w_hi_over_wp: 1.80,
        seed: 7,
        spread_s: None,
        discretization: JonswapDiscretization::Jittered,
    })?;
    let x_a = stretched_nodes(-8.0, 8.0, 0.065, (-4.0, 4.0), 1.10);
    let y_a = linspace(-0.8, 0.8, 5);
    let ix0_a = x_a.iter().enumerate().min_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map(|(i, _)| i).unwrap_or(0);
    let iy0_a = y_a.iter().enumerate().min_by(|a, b| a.1.abs().total_cmp(&b.1.abs())).map(|(i, _)| i).unwrap_or(0);
    let ny_a = y_a.len();
    let tank_a = make_tank(
        x_a.clone(),
        y_a.clone(),
        sigma_nodes_stretched(16, 1.12),
        h_tank,
        10.0,
        4.0,
        4.0,
        0.0,
        0.0,
    );
    let (_, brick_dummy) = build_wigley_hull_and_brick("dummy_8_7", 2.0, 0.2, 0.125, 0.125, 0.0, 17, 7, 3, 0.04)?;
    let dt_a = 0.025_f64;
    let n_a = (20.0 / dt_a).round() as usize;
    let mut ts_a = Vec::with_capacity(n_a);
    let mut eta_sim_a = Vec::with_capacity(n_a);
    let t0_a = Instant::now();
    solver.rollout_with_frame_observer(
        &tank_a,
        &brick_dummy,
        None,
        None,
        &TdRigidSpec {
            mass_kg: 100.0,
            inertia_b: [10.0, 10.0, 10.0],
            dof_mask: 0,
            ..TdRigidSpec::default()
        },
        &sea_a.waves,
        &CoupledSeakeepingConfig {
            speed: 0.0,
            upwind: 1.0,
            dt: dt_a,
            steps: n_a,
            t_fade: 0.0,
            use_surface_wls: false,
            has_hull: false,
            ..CoupledSeakeepingConfig::default()
        },
        |_| {},
        |fr| {
            ts_a.push(fr.t_end);
            eta_sim_a.push(fr.eta[ix0_a * ny_a + iy0_a] as f64);
        },
    )?;
    tot_wall += t0_a.elapsed().as_secs_f64();
    let eta_ref_a = eval_irreg_probe(&sea_a.waves, h_tank, x_a[ix0_a], y_a[iy0_a], &ts_a, 0.0);
    let m_a: Vec<usize> = ts_a.iter().enumerate().filter_map(|(i, &ti)| (ti >= 2.0 * tp_a).then_some(i)).collect();
    let sim_ma: Vec<f64> = m_a.iter().map(|&i| eta_sim_a[i]).collect();
    let ref_ma: Vec<f64> = m_a.iter().map(|&i| eta_ref_a[i]).collect();
    let (mean_a, std_sim_a) = mean_std(&sim_ma);
    let (_, std_ref_a) = mean_std(&ref_ma);
    let hs_sim_a = 4.0 * std_sim_a;
    let hs_ref_a = 4.0 * std_ref_a;
    let hs_ratio_a = hs_sim_a / hs_ref_a.max(1.0e-12);
    let corr_a = pearson_corr(&sim_ma, &ref_ma);
    let ok_a = eta_sim_a.iter().all(|v| v.is_finite())
        && (0.92..=1.08).contains(&hs_ratio_a)
        && corr_a > 0.95
        && mean_a.abs() < 0.05 * hs_ref_a;

    // Part B: Wigley Model IV in 24-comp Head-Sea JONSWAP (Fn = 0.20, k_xx = 0.32 * B)
    let (l, h) = (3.0_f64, 2.5_f64);
    let (wig_mesh, wig_brick, mass, ib, z_g) = build_wigley_model4(solver, 0.32)?;
    let u = 0.20 * (GRAV * l).sqrt();
    let (hs_b, tp_b) = (0.040_f64, 1.60_f64);
    let sea_b = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: hs_b,
        tp: tp_b,
        gamma: 3.3,
        beta_deg: 180.0,
        h_depth: h,
        k_comp: 24,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 11,
        spread_s: None,
        discretization: JonswapDiscretization::Jittered,
    })?;
    let kp_b = dispersion_wavenumber(2.0 * PI / tp_b, h);
    let te_p = 2.0 * PI / (2.0 * PI / tp_b + kp_b * u);
    let tank_b = make_tank(
        stretched_nodes(-7.5, 7.0, 0.065, (-2.0, 2.0), 1.10),
        stretched_nodes(-3.5, 3.5, 0.065, (-0.65, 0.65), 1.10),
        sigma_nodes_stretched(20, 1.14),
        h,
        10.0,
        4.0,
        4.0,
        2.0,
        2.0,
    );
    let dt_b = 0.024_f64;
    let n_b = (18.0 / dt_b).round() as usize;
    let mut ts_b = Vec::with_capacity(n_b);
    let mut zs_b = Vec::with_capacity(n_b);
    let mut ths_b = Vec::with_capacity(n_b);
    let mut rs_b = Vec::with_capacity(n_b);
    let t0_b = Instant::now();
    let (rep_b, _) = solver.rollout_with_frame_observer(
        &tank_b,
        &wig_brick,
        Some(&wig_mesh),
        None,
        &TdRigidSpec {
            cg0: [0.0, 0.0, z_g],
            pivot: [0.0, 0.0, z_g],
            mass_kg: mass,
            inertia_b: ib,
            dof_mask: 4 | 16,
            ..TdRigidSpec::default()
        },
        &sea_b.waves,
        &CoupledSeakeepingConfig {
            speed: u,
            upwind: 1.0,
            dt: dt_b,
            steps: n_b,
            t_fade: 1.0 * te_p,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            ..CoupledSeakeepingConfig::default()
        },
        |snap| rs_b.push(-snap.f0_hydro[0]),
        |fr| {
            let [_, pitch, _] = quat_to_rpy(fr.quat);
            ts_b.push(fr.t_end);
            zs_b.push(fr.x_g[2] - z_g);
            ths_b.push(pitch);
        },
    )?;
    tot_wall += t0_b.elapsed().as_secs_f64();

    let eta_inc_b = eval_irreg_probe(&sea_b.waves, h, 0.0, 0.0, &ts_b, u);
    let m_b: Vec<usize> = ts_b.iter().enumerate().filter_map(|(i, &ti)| (ti >= 2.5 * te_p).then_some(i)).collect();
    let eb: Vec<f64> = m_b.iter().map(|&i| eta_inc_b[i]).collect();
    let zb: Vec<f64> = m_b.iter().map(|&i| zs_b[i]).collect();
    let tb: Vec<f64> = m_b.iter().map(|&i| ths_b[i]).collect();
    let rb: Vec<f64> = m_b.iter().map(|&i| rs_b[i]).collect();
    let fs_b = 1.0 / dt_b;
    let (freqs, s_ee) = welch_csd(&eb, &eb, fs_b, 256)?;
    let (_, s_zz) = welch_csd(&zb, &zb, fs_b, 256)?;
    let (_, s_tt) = welch_csd(&tb, &tb, fs_b, 256)?;
    let (_, s_ez) = welch_csd(&eb, &zb, fs_b, 256)?;
    let (_, s_et) = welch_csd(&eb, &tb, fs_b, 256)?;

    let (mut j_lams, mut j_hz, mut j_ht, _) = load_journee_model4_fn020(repo_root)?;
    j_lams.push(2.50);
    j_hz.push(1.00);
    j_ht.push(1.00);

    let peak_see = s_ee
        .iter()
        .map(|c| max_or_nan(c.0, 1.0e-30))
        .fold(0.0_f64, max_or_nan);
    if !peak_see.is_finite() {
        return Err("non-finite wave PSD in Test 8.7 Part B".to_string());
    }
    let (mut w_sum, mut rz_acc, mut rt_acc, mut ez_acc, mut et_acc, mut cz_acc, mut ct_acc) =
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (i_f, &f_hz) in freqs.iter().enumerate() {
        let see = max_or_nan(s_ee[i_f].0, 1.0e-30);
        if f_hz <= 0.1 || see < 0.15 * peak_see {
            continue;
        }
        let k_f = solve_head_sea_k(2.0 * PI * f_hz, u, h);
        let lam_l = (2.0 * PI / k_f) / l;
        if (1.15..=1.65).contains(&lam_l) {
            let szz = max_or_nan(s_zz[i_f].0, 1.0e-30);
            let stt = max_or_nan(s_tt[i_f].0, 1.0e-30);
            let hz_f = (szz / see).sqrt();
            let ht_f = (stt / see).sqrt() / k_f;
            let cz_f = (s_ez[i_f].0.powi(2) + s_ez[i_f].1.powi(2)) / (see * szz);
            let ct_f = (s_et[i_f].0.powi(2) + s_et[i_f].1.powi(2)) / (see * stt);
            w_sum += see;
            rz_acc += see * hz_f;
            rt_acc += see * ht_f;
            ez_acc += see * lin_interp_clamped(lam_l, &j_lams, &j_hz);
            et_acc += see * lin_interp_clamped(lam_l, &j_lams, &j_ht);
            cz_acc += see * cz_f;
            ct_acc += see * ct_f;
        }
    }
    if w_sum <= 0.0 {
        return Err("Test 8.7 Part B found zero spectral energy in [1.15, 1.65]".to_string());
    }
    let rao_z_spec = rz_acc / w_sum;
    let rao_th_spec = rt_acc / w_sum;
    let efd_z_band = ez_acc / w_sum;
    let efd_th_band = et_acc / w_sum;
    let coh_z = cz_acc / w_sum;
    let coh_th = ct_acc / w_sum;

    let m0_e: f64 = sea_b.waves.iter().map(|w| 0.5 * w.amp_m * w.amp_m).sum();
    let m0_z: f64 = sea_b
        .waves
        .iter()
        .map(|w| {
            let lm = w.wavelength_m / l;
            let h_i = lin_interp_clamped(lm, &j_lams, &j_hz);
            0.5 * (w.amp_m * h_i).powi(2)
        })
        .sum();
    let m0_t: f64 = sea_b
        .waves
        .iter()
        .map(|w| {
            let k = 2.0 * PI / w.wavelength_m;
            let lm = w.wavelength_m / l;
            let h_i = lin_interp_clamped(lm, &j_lams, &j_ht);
            0.5 * (k * w.amp_m * h_i).powi(2)
        })
        .sum();
    let win_scale = (4.0 * mean_std(&eb).1) / (4.0 * m0_e.sqrt()).max(1.0e-12);
    let hs_z_efd = 4.0 * m0_z.sqrt() * win_scale;
    let hs_th_efd = (4.0 * m0_t.sqrt() * win_scale).to_degrees();
    let hs_z_b = 4.0 * mean_std(&zb).1;
    let hs_th_b = (4.0 * mean_std(&tb).1).to_degrees();
    let r_mean_b = mean_std(&rb).0;
    let err_z = (rao_z_spec - efd_z_band) / efd_z_band * 100.0;
    let err_th = (rao_th_spec - efd_th_band) / efd_th_band * 100.0;
    let err_hsz = (hs_z_b - hs_z_efd) / hs_z_efd * 100.0;
    let err_hst = (hs_th_b - hs_th_efd) / hs_th_efd * 100.0;
    let ok_b = rep_b.diagnostics.last_n_wet > 0
        && rep_b.diagnostics.last_n_ok == rep_b.diagnostics.last_n_wet
        && coh_z > 0.80
        && coh_th > 0.80
        && err_z.abs() < 15.0
        && err_th.abs() < 15.0
        && err_hsz.abs() < 15.0
        && err_hst.abs() < 15.0
        && r_mean_b > 1.2;

    // Part C: Short-crested directional (beta=150 deg, spread_s=4) 3-DOF
    let tank_c = make_tank(
        stretched_nodes(-7.5, 7.0, 0.075, (-2.0, 2.0), 1.10),
        stretched_nodes(-3.5, 3.5, 0.070, (-0.65, 0.65), 1.10),
        sigma_nodes_stretched(16, 1.14),
        h,
        10.0,
        4.0,
        4.0,
        2.0,
        2.0,
    );
    let (tp_c, beta_c_deg) = (1.55_f64, 150.0_f64);
    let sea_c = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.035,
        tp: tp_c,
        gamma: 3.3,
        beta_deg: beta_c_deg,
        h_depth: h,
        k_comp: 24,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 23,
        spread_s: Some(4.0),
        discretization: JonswapDiscretization::Jittered,
    })?;
    let kp_c = dispersion_wavenumber(2.0 * PI / tp_c, h);
    let te_p_c = 2.0 * PI / (2.0 * PI / tp_c - kp_c * u * beta_c_deg.to_radians().cos());
    let dt_c = 0.024_f64;
    let n_c = (7.2 / dt_c).round() as usize;
    let mut zs_c = Vec::with_capacity(n_c);
    let mut rs_c = Vec::with_capacity(n_c);
    let mut ps_c = Vec::with_capacity(n_c);
    let t0_c = Instant::now();
    let (rep_c, _) = solver.rollout_with_frame_observer(
        &tank_c,
        &wig_brick,
        Some(&wig_mesh),
        None,
        &TdRigidSpec {
            cg0: [0.0, 0.0, z_g],
            pivot: [0.0, 0.0, z_g],
            mass_kg: mass,
            inertia_b: ib,
            dof_mask: 4 | 8 | 16,
            ..TdRigidSpec::default()
        },
        &sea_c.waves,
        &CoupledSeakeepingConfig {
            speed: u,
            upwind: 1.0,
            dt: dt_c,
            steps: n_c,
            t_fade: 1.0 * te_p_c,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            ..CoupledSeakeepingConfig::default()
        },
        |_| {},
        |fr| {
            let [r, p, _] = quat_to_rpy(fr.quat);
            zs_c.push(fr.x_g[2] - z_g);
            rs_c.push(r);
            ps_c.push(p);
        },
    )?;
    tot_wall += t0_c.elapsed().as_secs_f64();
    let sl = n_c / 4;
    let hs_z_c = 4.0 * mean_std(&zs_c[sl..]).1;
    let hs_r_c = (4.0 * mean_std(&rs_c[sl..]).1).to_degrees();
    let hs_p_c = (4.0 * mean_std(&ps_c[sl..]).1).to_degrees();
    let ok_c = rep_c.diagnostics.last_n_wet > 0
        && rep_c.diagnostics.last_n_ok == rep_c.diagnostics.last_n_wet
        && hs_z_c > 0.010
        && hs_r_c > 1.0
        && hs_p_c > 0.8;

    let chk = CheckLine::check(
        ok_a && ok_b && ok_c,
        format!(
            "Test 8.7 JONSWAP ({tot_wall:.1}s): PartA Hs={hs_ratio_a:.3} corr={corr_a:.3}, PartB err=({err_z:+.1}%,{err_th:+.1}%) coh=({coh_z:.2},{coh_th:.2}) R={r_mean_b:+.2}N, PartC roll={hs_r_c:.2}deg"
        ),
    );
    let val = json!({
        "part_a": {"hs_ratio": hs_ratio_a, "corr": corr_a, "mean_m": mean_a},
        "part_b": {
            "rao_z_spec": rao_z_spec, "rao_th_spec": rao_th_spec,
            "err_z_pct": err_z, "err_th_pct": err_th,
            "coh_z": coh_z, "coh_th": coh_th,
            "err_hsz_pct": err_hsz, "err_hst_pct": err_hst, "r_mean_N": r_mean_b
        },
        "part_c": {"hs_z_m": hs_z_c, "hs_roll_deg": hs_r_c, "hs_pitch_deg": hs_p_c},
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.8 — 6-Wavelength Journée Table 8-IV Added Resistance & RAO Sweep
// ============================================================================

fn test_8_8_journee_added_resistance_sweep(
    solver: &HullwaveCoupledSolver,
    repo_root: &Path,
) -> Result<(CheckLine, Value), String> {
    let (l, b, h) = (3.0_f64, 0.6_f64, 2.5_f64);
    let (mesh, brick, mass, ib, z_g) = build_wigley_model4(solver, 0.30)?;
    let u = 0.20 * (GRAV * l).sqrt();
    let (j_lams, j_hz, j_ht, j_saw) = load_journee_model4_fn020(repo_root)?;
    let mut efd_map = BTreeMap::new();
    for i in 0..j_lams.len() {
        efd_map.insert((j_lams[i] * 100.0).round() as i32, (j_hz[i], j_ht[i], j_saw[i]));
    }
    let sweep_lams = [0.75_f64, 1.00, 1.25, 1.35, 1.50, 1.75];
    let tank = make_tank(
        stretched_nodes(-7.5, 7.0, 0.065, (-2.0, 2.0), 1.10),
        stretched_nodes(-3.5, 3.5, 0.065, (-0.65, 0.65), 1.10),
        sigma_nodes_stretched(20, 1.14),
        h,
        10.0,
        4.0,
        4.0,
        2.0,
        2.0,
    );

    // 1. Calm baseline 0..8.0 s
    let dt_c = 0.022_f64;
    let n_c = (8.0 / dt_c).round() as usize;
    let mut ts_c = Vec::with_capacity(n_c);
    let mut rc_vals = Vec::with_capacity(n_c);
    let mut tot_wall = 0.0_f64;
    let t0_c = Instant::now();
    let (rep_c, _) = solver.rollout_with_frame_observer(
        &tank,
        &brick,
        Some(&mesh),
        None,
        &TdRigidSpec {
            cg0: [0.0, 0.0, z_g],
            pivot: [0.0, 0.0, z_g],
            mass_kg: mass,
            inertia_b: ib,
            dof_mask: 4 | 16,
            ..TdRigidSpec::default()
        },
        &[],
        &CoupledSeakeepingConfig {
            speed: u,
            upwind: 1.0,
            dt: dt_c,
            steps: n_c,
            use_surface_wls: true,
            transom_mode: TransomMode::Wet,
            ..CoupledSeakeepingConfig::default()
        },
        |_| {},
        |fr| {
            ts_c.push(fr.t_end);
            rc_vals.push(-fr.f_hydro[0]);
        },
    )?;
    tot_wall += t0_c.elapsed().as_secs_f64();
    let mut all_wls_ok = rep_c.diagnostics.last_n_wet > 0 && rep_c.diagnostics.last_n_ok == rep_c.diagnostics.last_n_wet;

    // 2. 6-wavelength sweep
    let amp = 0.020_f64;
    let aw_scale = RHO * GRAV * amp * amp * b * b / l;
    let mut res = BTreeMap::new();
    for lam_l in sweep_lams {
        let key = (lam_l * 100.0).round() as i32;
        let &(efd_h, efd_p, efd_saw) = efd_map.get(&key).ok_or_else(|| format!("missing Journee EFD for lam/L={lam_l}"))?;
        let lam = lam_l * l;
        let k_w = 2.0 * PI / lam;
        let om0 = (GRAV * k_w * (k_w * h).tanh()).sqrt();
        let om_e = om0 + k_w * u;
        let t_e = 2.0 * PI / om_e;
        let dt = (t_e / 40.0).min(0.022);
        let n_steps = (5.5 * t_e / dt).round() as usize;

        let mut ts = Vec::with_capacity(n_steps);
        let mut zs = Vec::with_capacity(n_steps);
        let mut ths = Vec::with_capacity(n_steps);
        let mut rs = Vec::with_capacity(n_steps);
        let t0 = Instant::now();
        let (rep, _) = solver.rollout_with_frame_observer(
            &tank,
            &brick,
            Some(&mesh),
            None,
            &TdRigidSpec {
                cg0: [0.0, 0.0, z_g],
                pivot: [0.0, 0.0, z_g],
                mass_kg: mass,
                inertia_b: ib,
                dof_mask: 4 | 16,
                ..TdRigidSpec::default()
            },
            &[TdWaveSpec {
                amp_m: amp,
                wavelength_m: lam,
                heading_deg: 180.0,
                phase_rad: 0.0,
            }],
            &CoupledSeakeepingConfig {
                speed: u,
                upwind: 1.0,
                dt,
                steps: n_steps,
                t_fade: 1.0 * t_e,
                use_surface_wls: true,
                transom_mode: TransomMode::Wet,
                ..CoupledSeakeepingConfig::default()
            },
            |_| {},
            |fr| {
                let [_, pitch, _] = quat_to_rpy(fr.quat);
                ts.push(fr.t_end);
                zs.push(fr.x_g[2] - z_g);
                ths.push(pitch);
                rs.push(-fr.f_hydro[0]);
            },
        )?;
        tot_wall += t0.elapsed().as_secs_f64();
        all_wls_ok &= rep.diagnostics.last_n_wet > 0 && rep.diagnostics.last_n_ok == rep.diagnostics.last_n_wet;

        let t_w1 = ts.last().copied().unwrap_or(0.0);
        let t_w0 = t_w1 - 2.0 * t_e;
        let idx: Vec<usize> = ts.iter().enumerate().filter_map(|(i, &ti)| (ti >= t_w0).then_some(i)).collect();
        let tm: Vec<f64> = idx.iter().map(|&i| ts[i]).collect();
        let zm: Vec<f64> = idx.iter().map(|&i| zs[i]).collect();
        let pm: Vec<f64> = idx.iter().map(|&i| ths[i]).collect();
        let rm: Vec<f64> = idx.iter().map(|&i| rs[i]).collect();
        let rao_h = harmonic_fit(&tm, &zm, om_e)?.0 / amp;
        let rao_p = harmonic_fit(&tm, &pm, om_e)?.0 / (k_w * amp);
        let r_mean = harmonic_fit(&tm, &rm, om_e)?.1;
        let c_win: Vec<f64> = ts_c
            .iter()
            .zip(rc_vals.iter())
            .filter_map(|(&tc, &rc)| (tc >= t_w0 && tc <= t_w1).then_some(rc))
            .collect();
        let r_calm_win = mean_std(&c_win).0;
        let r_aw = r_mean - r_calm_win;
        let sig_aw = r_aw / aw_scale;
        let eh = (rao_h - efd_h) / efd_h * 100.0;
        let ep = (rao_p - efd_p) / efd_p * 100.0;
        res.insert(key, (rao_h, rao_p, eh, ep, sig_aw, efd_saw));
    }

    // 3. Spectral JONSWAP R_aw integral cross-check
    let sea_b = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.040,
        tp: 1.60,
        gamma: 3.3,
        beta_deg: 180.0,
        h_depth: h,
        k_comp: 24,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 11,
        spread_s: None,
        discretization: JonswapDiscretization::Jittered,
    })?;
    let mut sim_lams: Vec<f64> = sweep_lams.to_vec();
    sim_lams.push(2.50);
    let mut sim_saws: Vec<f64> = sweep_lams
        .iter()
        .map(|&lm| res[&((lm * 100.0).round() as i32)].4)
        .collect();
    sim_saws.push(0.0);
    let mut efd_lams_ext = j_lams.clone();
    efd_lams_ext.push(2.50);
    let mut efd_saws_ext = j_saw.clone();
    efd_saws_ext.push(0.0);
    let scale_spec = RHO * GRAV * b * b / l;
    let (mut r_aw_sim, mut r_aw_efd) = (0.0_f64, 0.0_f64);
    for w in &sea_b.waves {
        let lm = w.wavelength_m / l;
        r_aw_sim += w.amp_m * w.amp_m * scale_spec * lin_interp_clamped(lm, &sim_lams, &sim_saws);
        r_aw_efd += w.amp_m * w.amp_m * scale_spec * lin_interp_clamped(lm, &efd_lams_ext, &efd_saws_ext);
    }
    let spec_err = (r_aw_sim - r_aw_efd) / r_aw_efd.abs().max(1.0e-9) * 100.0;

    let ok_raos = [125, 135, 150, 175]
        .iter()
        .all(|k| res[k].2.abs() < 12.0 && res[k].3.abs() < 12.0);
    let ok_short = res[&75].0 < 0.40 && res[&75].1 < 0.40;
    let sig_peak = max_or_nan(res[&100].4, res[&125].4);
    let ok_shape = sig_peak > 5.0
        && res[&125].4 > 3.5
        && res[&75].4 < sig_peak
        && res[&100].4 > res[&125].4
        && res[&125].4 > res[&135].4
        && res[&135].4 > res[&150].4
        && res[&150].4 > res[&175].4
        && (-1.0..1.8).contains(&res[&175].4);
    let ok = all_wls_ok && ok_raos && ok_short && ok_shape && spec_err.is_finite() && spec_err.abs() < 30.0;

    let chk = CheckLine::check(
        ok,
        format!(
            "Test 8.8 Added-res sweep ({tot_wall:.1}s): peak sigma_aw={sig_peak:.2}, tail 1.75={:.2}, spectral R_aw={r_aw_sim:.2}N vs EFD {r_aw_efd:.2}N ({spec_err:+.1}%)",
            res[&175].4
        ),
    );
    let val = json!({
        "sigma_aw_peak": sig_peak,
        "sigma_aw_175": res[&175].4,
        "r_aw_spec_sim_N": r_aw_sim,
        "r_aw_spec_efd_N": r_aw_efd,
        "spec_err_pct": spec_err,
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.9 — Live GPU 6-DOF Tandem-Foiling Craft in Irregular JONSWAP Seas
// ============================================================================

fn test_8_9_foiling_irregular_seas(solver: &HullwaveCoupledSolver) -> Result<(CheckLine, Value), String> {
    let (l_w, b_w, t_w, h2, u2) = (2.0_f64, 0.20_f64, 0.125_f64, 1.20_f64, 2.0_f64);
    let (wig_mesh, wig_brick) = build_wigley_hull_and_brick("wigley_8_9", l_w, b_w, t_w, 0.125, 0.0, 49, 13, 5, 0.010)?;
    let mass_w = RHO * (l_w * b_w * t_w * 4.0 / 9.0);
    let ib_w = [
        mass_w * (0.35 * b_w).powi(2),
        mass_w * (0.25 * l_w).powi(2),
        mass_w * (0.25 * l_w).powi(2),
    ];
    let tank = make_tank(
        stretched_nodes(-4.0, 3.5, 0.065, (-1.4, 1.4), 1.12),
        stretched_nodes(-2.0, 2.0, 0.060, (-0.60, 0.60), 1.12),
        sigma_nodes_stretched(13, 1.12),
        h2,
        8.0,
        1.6,
        1.6,
        0.7,
        0.7,
    );
    let (f_main, _) = make_foil_spec(0.14, 0.70, 3, 8, -0.28, 3.0, 0.10, 48);
    let (f_aft, _) = make_foil_spec(0.10, 0.50, 2, 6, -0.28, 1.0, -0.75, 48);
    let tandem = CoupledVlmFoilSpec::concat(&[f_main, f_aft])?;

    let mut tot_wall = 0.0_f64;
    let run_irreg = |waves: &[TdWaveSpec], dof_mask: i32, z_g: f64, with_foil: bool, n_steps: usize, dt: f64, fade: f64| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, [f64; 36], bool, f64), String> {
        let mut zs = Vec::with_capacity(n_steps);
        let mut rs = Vec::with_capacity(n_steps);
        let mut ps = Vec::with_capacity(n_steps);
        let mut fzs = Vec::with_capacity(n_steps);
        let mut fa = [0.0_f64; 36];
        let t0 = Instant::now();
        let (rep, _) = solver.rollout_with_frame_observer(
            &tank,
            &wig_brick,
            Some(&wig_mesh),
            with_foil.then_some(&tandem),
            &TdRigidSpec {
                cg0: [0.0, 0.0, z_g],
                pivot: [0.0, 0.0, z_g],
                mass_kg: mass_w,
                inertia_b: ib_w,
                dof_mask,
                ..TdRigidSpec::default()
            },
            waves,
            &CoupledSeakeepingConfig {
                speed: u2,
                upwind: 1.0,
                dt,
                steps: n_steps,
                t_fade: fade,
                use_surface_wls: true,
                has_hull: true,
                transom_mode: TransomMode::Wet,
                ..CoupledSeakeepingConfig::default()
            },
            |snap| {
                fa = snap.foil_added_mass;
                if with_foil {
                    fzs.push(snap.foil_force_total[2]);
                }
            },
            |fr| {
                let [r, p, _] = quat_to_rpy(fr.quat);
                zs.push(fr.x_g[2] - z_g);
                rs.push(r);
                ps.push(p);
            },
        )?;
        let wls_ok = rep.diagnostics.last_n_wet > 0 && rep.diagnostics.last_n_ok == rep.diagnostics.last_n_wet;
        Ok((zs, rs, ps, fzs, fa, wls_ok, t0.elapsed().as_secs_f64()))
    };

    // Part A: Head-sea 24-comp JONSWAP
    let sea_a = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.035,
        tp: 1.35,
        gamma: 3.3,
        beta_deg: 180.0,
        h_depth: h2,
        k_comp: 24,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 31,
        spread_s: None,
        discretization: JonswapDiscretization::Jittered,
    })?;
    let kp_a = dispersion_wavenumber(2.0 * PI / 1.35, h2);
    let te_p_a = 2.0 * PI / (2.0 * PI / 1.35 + kp_a * u2);
    let n_a = 220usize;
    let (zb, _, pb, _, _, wb, elb) = run_irreg(&sea_a.waves, 4 | 16, 0.0, false, n_a, 0.020, te_p_a)?;
    let (zf, _, pf, fzf, faf, wf, elf) = run_irreg(&sea_a.waves, 4 | 16, 0.0, true, n_a, 0.020, te_p_a)?;
    tot_wall += elb + elf;
    let sl_a = n_a / 3;
    let (mean_zb, std_zb) = mean_std(&zb[sl_a..]);
    let (mean_zf, std_zf) = mean_std(&zf[sl_a..]);
    let hs_zb = 4.0 * std_zb;
    let hs_zf = 4.0 * std_zf;
    let hs_pb = (4.0 * mean_std(&pb[sl_a..]).1).to_degrees();
    let hs_pf = (4.0 * mean_std(&pf[sl_a..]).1).to_degrees();
    let fz_mean = mean_std(&fzf[sl_a..]).0;
    let dz_lift = (mean_zf - mean_zb) * 1.0e3;
    let ok_a = wb
        && wf
        && dz_lift > 15.0
        && fz_mean > 35.0
        && faf[2 * 6 + 2] > 15.0
        && faf[4 * 6 + 4] > 1.5
        && hs_pf < 0.75 * hs_pb
        && hs_zf < 0.90 * hs_zb;

    // Part B: Short-crested directional (beta=150 deg, s=4) 3-DOF
    let sea_b = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.030,
        tp: 1.35,
        gamma: 3.3,
        beta_deg: 150.0,
        h_depth: h2,
        k_comp: 24,
        w_lo_over_wp: 0.72,
        w_hi_over_wp: 1.65,
        seed: 37,
        spread_s: Some(4.0),
        discretization: JonswapDiscretization::Jittered,
    })?;
    let te_p_b = 2.0 * PI / (2.0 * PI / 1.35 - kp_a * u2 * 150.0_f64.to_radians().cos());
    let n_b = 180usize;
    let (_, rb2, pb2, _, _, wb2, elb2) = run_irreg(&sea_b.waves, 4 | 8 | 16, -0.060, false, n_b, 0.020, te_p_b)?;
    let (_, rf2, pf2, _, faf2, wf2, elf2) = run_irreg(&sea_b.waves, 4 | 8 | 16, -0.060, true, n_b, 0.020, te_p_b)?;
    tot_wall += elb2 + elf2;
    let sl_b = n_b / 3;
    let hs_rb2 = (4.0 * mean_std(&rb2[sl_b..]).1).to_degrees();
    let hs_rf2 = (4.0 * mean_std(&rf2[sl_b..]).1).to_degrees();
    let hs_pb2 = (4.0 * mean_std(&pb2[sl_b..]).1).to_degrees();
    let hs_pf2 = (4.0 * mean_std(&pf2[sl_b..]).1).to_degrees();
    let ok_b = wb2
        && wf2
        && faf2[3 * 6 + 3] > 0.5
        && hs_rf2 < 0.85 * hs_rb2
        && hs_pf2 < 0.75 * hs_pb2;

    let chk = CheckLine::check(
        ok_a && ok_b,
        format!(
            "Test 8.9 Tandem VLM irregular ({tot_wall:.1}s): PartA lift={dz_lift:+.1}mm pitch={hs_pf:.2}/{hs_pb:.2}deg, PartB roll={hs_rf2:.2}/{hs_rb2:.2}deg"
        ),
    );
    let val = json!({
        "part_a": {"lift_off_mm": dz_lift, "fz_mean_N": fz_mean, "hs_z_bare_m": hs_zb, "hs_z_foil_m": hs_zf, "hs_pitch_bare_deg": hs_pb, "hs_pitch_foil_deg": hs_pf},
        "part_b": {"a44_kg_m2": faf2[3 * 6 + 3], "hs_roll_bare_deg": hs_rb2, "hs_roll_foil_deg": hs_rf2, "hs_pitch_bare_deg": hs_pb2, "hs_pitch_foil_deg": hs_pf2},
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Test 8.10 — Catamaran 6-DOF Head & Oblique Waves + Body-Frame Tunnel WLS Guard
// ============================================================================

fn build_catamaran_y_nodes(y_demi: f64) -> Vec<f64> {
    let dy_c = y_demi / 8.0;
    let n_yc = 18isize;
    let core: Vec<f64> = (-n_yc..n_yc).map(|i| ((i as f64) + 0.5) * dy_c).collect();
    let y_wall = y_demi + 1.80;
    let mut yl = Vec::new();
    let mut cur = core[0];
    let mut st = dy_c * 1.10;
    while cur - st > -y_wall + 0.5 * st {
        cur -= st;
        yl.push(cur);
        st *= 1.10;
    }
    yl.push(-y_wall);
    yl.reverse();
    let mut yr = Vec::new();
    cur = *core.last().unwrap();
    st = dy_c * 1.10;
    while cur + st < y_wall - 0.5 * st {
        cur += st;
        yr.push(cur);
        st *= 1.10;
    }
    yr.push(y_wall);
    yl.extend(core);
    yl.extend(yr);
    yl
}

fn test_8_10_catamaran_6dof_waves(
    solver: &HullwaveCoupledSolver,
    repo_root: &Path,
) -> Result<(CheckLine, Value), String> {
    let (l_n, _, mesh_demi, brick_demi) = load_npl4b_hull(repo_root, 2, 2)?;
    let y_demi = 0.5 * 0.30 * l_n; // 0.24 m
    let mesh_cat = duplicate_mesh_catamaran(&mesh_demi, y_demi);

    let q_id = [1.0, 0.0, 0.0, 0.0];
    let hyd_d = solver.calm_water_mesh_hydrostatics(&mesh_demi, false, [0.0; 3], [0.0; 3], q_id, RHO, GRAV)?;
    let hyd_c = solver.calm_water_mesh_hydrostatics(&mesh_cat, false, [0.0; 3], [0.0; 3], q_id, RHO, GRAV)?;
    let v_cat = hyd_c.volume_m3;
    let fz_cat = hyd_c.force[2];
    let xb_cat = -hyd_c.moment[1] / fz_cat;
    let mass_cat = fz_cat / GRAV;

    let phi_test = 5.0_f64.to_radians();
    let q_roll = quat_from_roll(phi_test);
    let hyd_d_r = solver.calm_water_mesh_hydrostatics(&mesh_demi, false, [xb_cat, 0.0, 0.0], [xb_cat, 0.0, 0.0], q_roll, RHO, GRAV)?;
    let hyd_c_r = solver.calm_water_mesh_hydrostatics(&mesh_cat, false, [xb_cat, 0.0, 0.0], [xb_cat, 0.0, 0.0], q_roll, RHO, GRAV)?;
    let gm_demi = -hyd_d_r.moment[0] / (hyd_d.force[2] * phi_test.sin());
    let gm_cat = -hyd_c_r.moment[0] / (fz_cat * phi_test.sin());
    let ok_a = (v_cat - 2.0 * hyd_d.volume_m3).abs() / v_cat < 1.0e-4
        && hyd_c.moment[0].abs() < 1.0e-4
        && gm_cat.is_finite()
        && gm_demi.is_finite()
        && gm_cat > 0.80
        && gm_cat > 10.0 * max_or_nan(gm_demi, 0.01);

    let h_c = 0.64_f64;
    let tank_c = make_tank(
        stretched_nodes(-3.8, 3.6, 0.032, (-1.05, 1.05), 1.10),
        build_catamaran_y_nodes(y_demi),
        sigma_nodes_stretched(16, 1.06),
        h_c,
        10.0,
        1.8,
        1.8,
        0.95,
        0.95,
    );
    let ib_cat = [
        mass_cat * (1.10 * y_demi).powi(2),
        mass_cat * (0.25 * l_n).powi(2),
        mass_cat * (0.26 * l_n).powi(2),
    ];
    let rigid_cat = TdRigidSpec {
        cg0: [xb_cat, 0.0, 0.0],
        pivot: [xb_cat, 0.0, 0.0],
        mass_kg: mass_cat,
        inertia_b: ib_cat,
        dof_mask: 4 | 8 | 16,
        demihull_offset: y_demi,
        ..TdRigidSpec::default()
    };

    let lam_w = 1.25 * l_n;
    let k_w = 2.0 * PI / lam_w;
    let om0_w = (GRAV * k_w * (k_w * h_c).tanh()).sqrt();
    let mut tot_wall = 0.0_f64;

    // 8.10b: Regular head waves (beta=180 deg, Fn=0.30, 3-DOF)
    let u_head = 0.30 * (GRAV * l_n).sqrt();
    let om_e_h = om0_w + k_w * u_head;
    let t_e_h = 2.0 * PI / om_e_h;
    let amp_w = 0.008_f64;
    let dt_h = (t_e_h / 40.0).min(0.012);
    let n_h = (3.0 * t_e_h / dt_h).round() as usize;
    let mut ts_h = Vec::with_capacity(n_h);
    let mut zs_h = Vec::with_capacity(n_h);
    let mut rs_h = Vec::with_capacity(n_h);
    let mut ps_h = Vec::with_capacity(n_h);
    let mut fx_h = Vec::with_capacity(n_h);
    let t0_h = Instant::now();
    let (rep_h, _) = solver.rollout_with_frame_observer(
        &tank_c,
        &brick_demi,
        Some(&mesh_cat),
        None,
        &rigid_cat,
        &[TdWaveSpec {
            amp_m: amp_w,
            wavelength_m: lam_w,
            heading_deg: 180.0,
            phase_rad: 0.0,
        }],
        &CoupledSeakeepingConfig {
            speed: u_head,
            upwind: 1.0,
            dt: dt_h,
            steps: n_h,
            t_fade: 0.8 * t_e_h,
            use_surface_wls: true,
            transom_bc_override: Some([0.5, 1.0]),
            ..CoupledSeakeepingConfig::default()
        },
        |_| {},
        |fr| {
            let [r, p, _] = quat_to_rpy(fr.quat);
            ts_h.push(fr.t_end);
            zs_h.push(fr.x_g[2]);
            rs_h.push(r);
            ps_h.push(p);
            fx_h.push(-fr.f_hydro[0]);
        },
    )?;
    tot_wall += t0_h.elapsed().as_secs_f64();
    let t_cut_h = ts_h.last().copied().unwrap_or(0.0) - 1.5 * t_e_h;
    let ih: Vec<usize> = ts_h.iter().enumerate().filter_map(|(i, &ti)| (ti >= t_cut_h).then_some(i)).collect();
    let tmh: Vec<f64> = ih.iter().map(|&i| ts_h[i]).collect();
    let z_rao_h = harmonic_fit(&tmh, &ih.iter().map(|&i| zs_h[i]).collect::<Vec<_>>(), om_e_h)?.0 / amp_w;
    let r_rao_h = harmonic_fit(&tmh, &ih.iter().map(|&i| rs_h[i]).collect::<Vec<_>>(), om_e_h)?.0 / (k_w * amp_w);
    let p_rao_h = harmonic_fit(&tmh, &ih.iter().map(|&i| ps_h[i]).collect::<Vec<_>>(), om_e_h)?.0 / (k_w * amp_w);
    let r_mean_h = mean_std(&ih.iter().map(|&i| fx_h[i]).collect::<Vec<_>>()).0;
    let ok_b = rep_h.diagnostics.last_n_wet > 0
        && rep_h.diagnostics.last_n_ok == rep_h.diagnostics.last_n_wet
        && (0.30..=2.20).contains(&z_rao_h)
        && r_rao_h < 0.01
        && (0.25..=2.20).contains(&p_rao_h)
        && r_mean_h > 0.0;

    // 8.10c: Oblique bow-quartering 3-DOF (beta=135 deg, Fn=0.25)
    let u_ob = 0.25 * (GRAV * l_n).sqrt();
    let om_e_ob = om0_w - k_w * u_ob * 135.0_f64.to_radians().cos();
    let t_e_ob = 2.0 * PI / om_e_ob;
    let dt_ob = (t_e_ob / 80.0).min(0.009);
    let n_ob = (3.0 * t_e_ob / dt_ob).round() as usize;
    let amp_ob = 0.006_f64;
    let mut ts_ob = Vec::with_capacity(n_ob);
    let mut zs_ob = Vec::with_capacity(n_ob);
    let mut rs_ob = Vec::with_capacity(n_ob);
    let mut ps_ob = Vec::with_capacity(n_ob);
    let t0_ob = Instant::now();
    let (rep_ob, _) = solver.rollout_with_frame_observer(
        &tank_c,
        &brick_demi,
        Some(&mesh_cat),
        None,
        &rigid_cat,
        &[TdWaveSpec {
            amp_m: amp_ob,
            wavelength_m: lam_w,
            heading_deg: 135.0,
            phase_rad: 0.0,
        }],
        &CoupledSeakeepingConfig {
            speed: u_ob,
            upwind: 1.0,
            dt: dt_ob,
            steps: n_ob,
            t_fade: 0.8 * t_e_ob,
            use_surface_wls: true,
            transom_bc_override: Some([0.5, 1.0]),
            ..CoupledSeakeepingConfig::default()
        },
        |_| {},
        |fr| {
            let [r, p, _] = quat_to_rpy(fr.quat);
            ts_ob.push(fr.t_end);
            zs_ob.push(fr.x_g[2]);
            rs_ob.push(r);
            ps_ob.push(p);
        },
    )?;
    tot_wall += t0_ob.elapsed().as_secs_f64();
    let t_cut_ob = ts_ob.last().copied().unwrap_or(0.0) - 1.5 * t_e_ob;
    let iob: Vec<usize> = ts_ob.iter().enumerate().filter_map(|(i, &ti)| (ti >= t_cut_ob).then_some(i)).collect();
    let tmob: Vec<f64> = iob.iter().map(|&i| ts_ob[i]).collect();
    let z_rao_ob = harmonic_fit(&tmob, &iob.iter().map(|&i| zs_ob[i]).collect::<Vec<_>>(), om_e_ob)?.0 / amp_ob;
    let roll_amp_deg = harmonic_fit(&tmob, &iob.iter().map(|&i| rs_ob[i]).collect::<Vec<_>>(), om_e_ob)?.0.to_degrees();
    let p_rao_ob = harmonic_fit(&tmob, &iob.iter().map(|&i| ps_ob[i]).collect::<Vec<_>>(), om_e_ob)?.0 / (k_w * amp_ob);
    let ok_c = rep_ob.diagnostics.last_n_wet > 0
        && rep_ob.diagnostics.last_n_ok == rep_ob.diagnostics.last_n_wet
        && (0.25..=2.20).contains(&z_rao_ob)
        && (0.30..=15.0).contains(&roll_amp_deg)
        && (0.25..=2.20).contains(&p_rao_ob);

    let chk = CheckLine::check(
        ok_a && ok_b && ok_c,
        format!(
            "Test 8.10 Catamaran 6-DOF ({tot_wall:.1}s): GM_T={gm_cat:.2}m, head(z={z_rao_h:.2},r={r_rao_h:.4},p={p_rao_h:.2}), oblique(z={z_rao_ob:.2},roll={roll_amp_deg:.2}deg,p={p_rao_ob:.2})"
        ),
    );
    let val = json!({
        "gm_t_cat_m": gm_cat,
        "gm_t_demi_m": gm_demi,
        "head": {"heave_rao": z_rao_h, "roll_rao": r_rao_h, "pitch_rao": p_rao_h, "r_mean_N": r_mean_h},
        "oblique": {"heave_rao": z_rao_ob, "roll_amp_deg": roll_amp_deg, "pitch_rao": p_rao_ob},
        "wall_s": tot_wall,
    });
    Ok((chk, val))
}

// ============================================================================
// Suite Entrypoints (`run_smoke` & `run`)
// ============================================================================

fn select_runtime(opts: &ValidateOptions) -> Result<Runtime, String> {
    if opts.bench_gpu {
        Runtime::new(Backend::Metal).map_err(|e| format!("Metal runtime required for --bench-gpu: {e}"))
    } else {
        Runtime::new(Backend::Cpu).map_err(|e| format!("CPU runtime init failed: {e}"))
    }
}

/// Fast CPU/Metal smoke verifying Test 8.1 GZ curve + compact 2-step 6-DOF coupled VLM rollout.
pub fn run_smoke(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = select_runtime(opts)?;
    let backend = rt.backend().to_string();
    let solver = HullwaveCoupledSolver::new(&rt)?;

    let (chk_gz, val_gz) = test_8_1_gz_righting_arm(&solver)?;

    // Compact 2-step coupled 6-DOF + tandem VLM + irregular wave smoke on CPU/Metal
    let (mesh, brick) = build_wigley_hull_and_brick("smoke_wig", 2.0, 0.20, 0.125, 0.125, 0.0, 17, 7, 3, 0.04)?;
    let tank = TankGridSpec::uniform(-2.4, 2.4, 15, -1.2, 1.2, 9, 7, 0.8, 0.5);
    let (f1, _) = make_foil_spec(0.14, 0.60, 2, 4, -0.26, 3.0, 0.10, 8);
    let (f2, _) = make_foil_spec(0.10, 0.40, 2, 3, -0.26, 1.0, -0.60, 8);
    let tandem = CoupledVlmFoilSpec::concat(&[f1, f2])?;
    let sea = synthesize_jonswap_td_waves(&JonswapSeaSpec {
        hs: 0.02,
        tp: 1.4,
        gamma: 3.3,
        beta_deg: 150.0,
        h_depth: 0.8,
        k_comp: 4,
        w_lo_over_wp: 0.8,
        w_hi_over_wp: 1.5,
        seed: 1,
        spread_s: Some(4.0),
        discretization: JonswapDiscretization::Jittered,
    })?;
    let (rep, _) = solver.rollout(
        &tank,
        &brick,
        Some(&mesh),
        Some(&tandem),
        &TdRigidSpec {
            mass_kg: 22.0,
            inertia_b: [0.3, 5.5, 5.5],
            dof_mask: 4 | 8 | 16,
            ..TdRigidSpec::default()
        },
        &sea.waves,
        &CoupledSeakeepingConfig {
            speed: 1.5,
            upwind: 1.0,
            dt: 0.02,
            steps: 2,
            max_pcg_it: 40,
            use_surface_wls: true,
            transom_bc_override: Some([0.5, 1.0]),
            ..CoupledSeakeepingConfig::default()
        },
    )?;
    let ok_roll = rep.result.mean_force_n.iter().all(|v| v.is_finite())
        && rep.diagnostics.last_n_wet > 0
        && rep.diagnostics.last_foil_force_n.is_some_and(|f| f.iter().all(|v| v.is_finite()));
    let chk_roll = CheckLine::check(
        ok_roll,
        format!(
            "Smoke 6-DOF tandem VLM + irregular sea: Fx={:.2} N, Fz={:.2} N, WLS={}/{}",
            rep.result.mean_force_n[0],
            rep.result.mean_force_n[2],
            rep.diagnostics.last_n_ok,
            rep.diagnostics.last_n_wet,
        ),
    );
    Ok((
        backend,
        vec![chk_gz, chk_roll],
        json!({ "suite": "hullwave_seakeeping_smoke", "test_8_1": val_gz }),
    ))
}

/// Full Milestone 8 HullWave 6-DOF seakeeping validation suite (`hullwave_seakeeping`).
pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let selected = parse_selected_tests_from_env()?;
    let rt = select_runtime(opts)?;
    let backend = rt.backend().to_string();
    let solver = HullwaveCoupledSolver::new(&rt)?;

    let mut checks = Vec::new();
    let mut results = Map::new();

    for tid in selected {
        let (chk, val) = match tid {
            1 => test_8_1_gz_righting_arm(&solver)?,
            2 => test_8_2_roll_decay(&solver)?,
            3 => test_8_3_oblique_seakeeping(&solver)?,
            4 => test_8_4_journee_wigley_raos(&solver)?,
            5 => test_8_5_npl4b_transom_seakeeping(&solver, &opts.repo_root)?,
            6 => test_8_6_gpu_vlm_foiling_craft(&solver)?,
            7 => test_8_7_irregular_jonswap_seakeeping(&solver, &opts.repo_root)?,
            8 => test_8_8_journee_added_resistance_sweep(&solver, &opts.repo_root)?,
            9 => test_8_9_foiling_irregular_seas(&solver)?,
            10 => test_8_10_catamaran_6dof_waves(&solver, &opts.repo_root)?,
            _ => unreachable!(),
        };
        checks.push(chk);
        results.insert(format!("test_8_{tid}"), val);
    }

    Ok((
        backend.clone(),
        checks,
        json!({
            "backend": backend,
            "tests": results,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_tests_str_accepts_valid_and_rejects_invalid() {
        assert_eq!(parse_tests_str("").unwrap(), (1..=10).collect::<Vec<_>>());
        assert_eq!(parse_tests_str("ALL").unwrap(), (1..=10).collect::<Vec<_>>());
        assert_eq!(parse_tests_str("5, 1, 5, 10").unwrap(), vec![1, 5, 10]);
        assert!(parse_tests_str("0").is_err());
        assert!(parse_tests_str("11").is_err());
        assert!(parse_tests_str("1,").is_err());
        assert!(parse_tests_str("abc").is_err());
    }

    #[test]
    fn harmonic_fit_and_welch_csd_recover_exact_signal() {
        let omega = 2.0 * PI * 1.0; // 1 Hz
        let dt = 0.01_f64;
        let ts: Vec<f64> = (0..512).map(|k| (k as f64) * dt).collect();
        let x: Vec<f64> = ts.iter().map(|&t| 0.3 + 2.5 * (omega * t + 0.4).cos()).collect();
        let y: Vec<f64> = ts.iter().map(|&t| -0.1 + 5.0 * (omega * t + 0.9).cos()).collect();

        let (amp, mean) = harmonic_fit(&ts, &x, omega).unwrap();
        assert!((amp - 2.5).abs() < 1.0e-3, "amp={amp}");
        assert!((mean - 0.3).abs() < 1.0e-3, "mean={mean}");

        let fs = 1.0 / dt;
        let (freqs, sxx) = welch_csd(&x, &x, fs, 256).unwrap();
        let (_, syy) = welch_csd(&y, &y, fs, 256).unwrap();
        let (_, sxy) = welch_csd(&x, &y, fs, 256).unwrap();
        let i_pk = sxx
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
            .map(|(i, _)| i)
            .unwrap();
        assert!((freqs[i_pk] - 1.0).abs() < 0.5, "peak freq={}", freqs[i_pk]);
        let gain = (syy[i_pk].0 / sxx[i_pk].0).sqrt();
        assert!((gain - 2.0).abs() < 0.05, "gain={gain}");
        let coh = (sxy[i_pk].0.powi(2) + sxy[i_pk].1.powi(2)) / (sxx[i_pk].0 * syy[i_pk].0);
        assert!(coh > 0.99, "coh={coh}");
    }

    #[test]
    fn solve_head_sea_k_inverts_encounter_dispersion() {
        let h = 2.5;
        let u = 1.085;
        let k_true = 2.0 * PI / 3.75;
        let om_e = (GRAV * k_true * (k_true * h).tanh()).sqrt() + k_true * u;
        let k_inv = solve_head_sea_k(om_e, u, h);
        assert!((k_inv - k_true).abs() < 1.0e-10, "k_inv={k_inv} vs {k_true}");
    }

    #[test]
    fn catamaran_y_nodes_are_strictly_ascending_and_symmetric() {
        let ys = build_catamaran_y_nodes(0.24);
        assert!(ys.windows(2).all(|w| w[1] > w[0]));
        let n = ys.len();
        for i in 0..n {
            assert!((ys[i] + ys[n - 1 - i]).abs() < 1.0e-10);
        }
    }

    #[test]
    fn helper_math_mirror_catamaran_and_error_paths() {
        // quat_from_roll / quat_to_rpy roundtrip
        let [r, p, y] = quat_to_rpy(quat_from_roll(0.25));
        assert!((r - 0.25).abs() < 1.0e-12 && p.abs() < 1.0e-12 && y.abs() < 1.0e-12);

        // lin_interp_clamped: endpoints, interior, duplicate xs, NaN
        assert!((lin_interp_clamped(0.5, &[1.0, 2.0], &[10.0, 20.0]) - 10.0).abs() < 1.0e-12);
        assert!((lin_interp_clamped(2.5, &[1.0, 2.0], &[10.0, 20.0]) - 20.0).abs() < 1.0e-12);
        assert!((lin_interp_clamped(1.5, &[1.0, 2.0], &[10.0, 20.0]) - 15.0).abs() < 1.0e-12);
        assert!((lin_interp_clamped(1.0, &[1.0, 1.0, 2.0], &[10.0, 12.0, 20.0]) - 10.0).abs() < 1.0e-12);
        assert!(lin_interp_clamped(f64::NAN, &[1.0, 2.0], &[10.0, 20.0]).is_nan());

        // mean_std, pearson_corr, min_or_nan
        let (m, s) = mean_std(&[1.0, 2.0, 3.0]);
        assert!((m - 2.0).abs() < 1.0e-12 && (s - (2.0_f64 / 3.0).sqrt()).abs() < 1.0e-12);
        assert!(mean_std(&[1.0, f64::NAN]).0.is_nan());
        assert!((pearson_corr(&[1.0, 2.0, 3.0], &[2.0, 4.0, 6.0]) - 1.0).abs() < 1.0e-12);
        assert!(pearson_corr(&[1.0, 1.0], &[1.0, 2.0]).is_nan());
        assert!(min_or_nan(1.0, f64::NAN).is_nan() && min_or_nan(f64::NAN, 1.0).is_nan());

        // eval_irreg_probe matches analytic single-wave cosine
        let wave = [TdWaveSpec {
            amp_m: 0.05,
            wavelength_m: 2.0 * PI,
            heading_deg: 180.0,
            phase_rad: 0.0,
        }];
        let pr = eval_irreg_probe(&wave, 10.0, 0.0, 0.0, &[0.0], 0.0);
        assert!((pr[0] - 0.05).abs() < 1.0e-12);

        // duplicate_mesh_catamaran mirrors starboard across y = 0 with outward normal
        let demi = MeshArtifact {
            name: "tri".to_string(),
            tris: vec![[0.0, 0.1, 0.0, 1.0, 0.1, 0.0, 0.0, 0.1, 1.0]], // normal = (0, -1, 0)
        };
        let cat = duplicate_mesh_catamaran(&demi, 0.5);
        assert_eq!(cat.tris.len(), 2);
        let tp = cat.tris[0];
        let ts_tri = cat.tris[1];
        assert!((tp[1] - 0.6).abs() < 1e-6 && (ts_tri[1] + 0.6).abs() < 1e-6);
        let cross = |t: [f32; 9]| -> [f32; 3] {
            let (ax, ay, az) = (t[3] - t[0], t[4] - t[1], t[5] - t[2]);
            let (bx, by, bz) = (t[6] - t[0], t[7] - t[1], t[8] - t[2]);
            [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx]
        };
        let np = cross(tp);
        let ns = cross(ts_tri);
        // Mirrored across y = 0 flips n_y sign while keeping n_x, n_z identical!
        assert!((np[0] - ns[0]).abs() < 1e-6 && (np[1] + ns[1]).abs() < 1e-6 && (np[2] - ns[2]).abs() < 1e-6);

        // Error paths of harmonic_fit and welch_csd
        assert!(harmonic_fit(&[0.0, 1.0], &[0.0, 1.0], 1.0).is_err());
        assert!(harmonic_fit(&[0.0, 1.0, 2.0, 3.0], &[0.0, f64::NAN, 0.0, 0.0], 1.0).is_err());
        assert!(welch_csd(&[1.0, 2.0], &[1.0, 2.0], 10.0, 4).is_err());
        assert!(welch_csd(&[1.0, f64::NAN, 2.0, 3.0], &[1.0, 2.0, 3.0, 4.0], 10.0, 4).is_err());
    }
}

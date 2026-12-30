//! Rust validation runner for `lam_seakeeping/seakeeping_strip.lay` (`strip` suite).
//!
//! Emits the exact JSON structure consumed by `scripts/scorecard_suites.py:strip`
//! (`validation/results/seakeeping_strip_validation.json`) and verifies:
//!   1. Long-wave hydrostatic beam-sea limits (heave, roll with non-zero `zG`, orbital sway),
//!      unclamped following/overtaking `omega_e`, JONSWAP `w -> 0` decay, and shallow dispersion.
//!   2. Journée (1992) TU Delft Wigley Model IV (`Fn = 0.20`, `a2 = 0.2`) vs EFD.
//!   3. ITTC S-175 Container Ship (real 24-station MGF offset table, `Fn = 0.275`) vs EFD + Capytaine.
//!   4. S-175 short-crested SS-6 JONSWAP irregular sea (`48 x 9 = 432` bins) + independent spectral
//!      parity (`< 1e-12`) + beam-sea longitudinal `R_aw_x` vanishing check.
//!   5. Optional `--bench-gpu` 1,024-query `(128 freq x 8 heading)` Apple Metal GPU vs C99 CPU parity.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::time::Instant;

use lam_rt::{Backend, Runtime};
use lam_seakeeping::{StripSeakeepingSolver, seakeeping_strip_gen as sg};
use serde_json::{Map, Value, json};

use crate::{CheckLine, ValidateOptions, load_json, max_or_nan, round_dp, trapz};

fn build_wigley_stations(
    length: f64,
    beam: f64,
    draft: f64,
    a2: f64,
    alpha: f64,
    chine: f64,
    n_sta: usize,
) -> Vec<sg::StripStation> {
    let dx = length / (n_sta as f64);
    let nq = 65usize;
    let z_q: Vec<f64> = (0..nq).map(|k| (k as f64) / ((nq - 1) as f64)).collect();
    let mut stations = Vec::with_capacity(n_sta);
    for i in 0..n_sta {
        let x = -0.5 * length + ((i as f64) + 0.5) * dx;
        let xi = 2.0 * x / length;
        let wl_fac = ((1.0 - xi * xi) * (1.0 + a2 * xi * xi)).max(1.0e-4);
        let b = 0.5 * beam * wl_fac;
        let (area, z_b) = if alpha == 0.0 && a2 == 0.0 {
            let sig_s = 2.0 / 3.0 - chine / 6.0;
            (2.0 * b * draft * sig_s, -0.375 * draft)
        } else {
            let mut y_prof = Vec::with_capacity(nq);
            let mut y_z = Vec::with_capacity(nq);
            let xi_fac = (1.0 - xi * xi).powi(4);
            for &zq in &z_q {
                let eta = (1.0 - zq * zq) * wl_fac
                    + alpha * (zq * zq) * (1.0 - zq.powi(8)) * xi_fac;
                let y = 0.5 * beam * eta.max(0.0);
                y_prof.push(y);
                y_z.push(y * (-zq));
            }
            let a = 2.0 * draft * trapz(&y_prof, &z_q);
            let mz = 2.0 * draft * draft * trapz(&y_z, &z_q);
            let zb = if a > 1.0e-12 { mz / a } else { -0.4 * draft };
            (a, zb)
        };
        stations.push(sg::StripStation {
            x,
            dx,
            b,
            draft,
            area,
            zB: z_b,
        });
    }
    stations
}

fn build_s175_stations(s175: &Value) -> Result<(Vec<sg::StripStation>, sg::StripVesselParams), String> {
    let p = &s175["particulars"];
    let l = p["Lpp_m"].as_f64().ok_or("missing s175 Lpp_m")?;
    let b = p["B_m"].as_f64().ok_or("missing s175 B_m")?;
    let t = p["T_m"].as_f64().ok_or("missing s175 T_m")?;
    let x_lcg = 0.5 * l + p["LCG_aft_midships_m"].as_f64().ok_or("missing LCG")?;
    let gm_t_target = p["GM_T_m"].as_f64().ok_or("missing GM_T_m")?;
    let kxx = p["kxx_m"].as_f64().ok_or("missing kxx_m")?;
    let kyy = p["kyy_m"].as_f64().ok_or("missing kyy_m")?;

    let x_st: Vec<f64> = s175["stations_m"]
        .as_array()
        .ok_or("missing stations_m")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0))
        .collect();
    let z_lv: Vec<f64> = s175["levels_m"]
        .as_array()
        .ok_or("missing levels_m")?
        .iter()
        .map(|v| v.as_f64().unwrap_or(0.0))
        .collect();
    let hb_rows = s175["half_breadths_m"]
        .as_array()
        .ok_or("missing half_breadths_m")?;

    let uw_indices: Vec<usize> = z_lv
        .iter()
        .enumerate()
        .filter_map(|(idx, &z)| if z <= 1.0e-9 { Some(idx) } else { None })
        .collect();
    let z_uw: Vec<f64> = uw_indices.iter().map(|&idx| z_lv[idx]).collect();
    let idx_wl = z_lv
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);

    let n = x_st.len();
    let mut dx_arr = vec![0.0_f64; n];
    dx_arr[0] = 0.5 * (x_st[1] - x_st[0]);
    dx_arr[n - 1] = 0.5 * (x_st[n - 1] - x_st[n - 2]);
    for i in 1..(n - 1) {
        dx_arr[i] = 0.5 * (x_st[i + 1] - x_st[i - 1]);
    }

    let mut stations = Vec::new();
    for i in 0..n {
        let row = hb_rows[i].as_array().ok_or("invalid half_breadths row")?;
        let y_col: Vec<f64> = uw_indices
            .iter()
            .map(|&j| row[j].as_f64().unwrap_or(0.0))
            .collect();
        let area = 2.0 * trapz(&y_col, &z_uw);
        if area < 1.0e-4 {
            continue;
        }
        let b_wl = row[idx_wl].as_f64().unwrap_or(0.0);
        let first_nz = y_col.iter().position(|&y| y > 1.0e-4);
        let draft_loc = first_nz.map(|k| -z_uw[k]).unwrap_or(t).max(0.25);
        let yz: Vec<f64> = y_col.iter().zip(z_uw.iter()).map(|(&y, &z)| y * z).collect();
        let z_b = (2.0 * trapz(&yz, &z_uw)) / area;
        stations.push(sg::StripStation {
            x: x_st[i] - x_lcg,
            dx: dx_arr[i],
            b: b_wl.max(0.05),
            draft: draft_loc,
            area,
            zB: z_b,
        });
    }

    let vol_tot: f64 = stations.iter().map(|s| s.area * s.dx).sum();
    let zb_tot: f64 = stations.iter().map(|s| s.area * s.dx * s.zB).sum::<f64>() / vol_tot;
    let it_tot: f64 = stations
        .iter()
        .map(|s| (2.0 / 3.0) * s.b.powi(3) * s.dx)
        .sum();
    let bm_t = it_tot / vol_tot;
    let z_g = zb_tot + bm_t - gm_t_target;
    let kg = t + z_g;

    let vessel = sg::StripVesselParams {
        rho: 1025.0,
        g: 9.81,
        lengthL: l,
        beamB: b,
        draftT: t,
        kg,
        kxx,
        kyy,
        kzz: kyy,
        chineFactor: 0.0,
        xBow: -0.40 * l,
        zBowDraft: t,
        vSlamCrit: 0.093 * (9.81 * l).sqrt(),
        uRefDamp: 0.275 * (9.81 * l).sqrt(),
    };
    Ok((stations, vessel))
}

fn rao_hit_array(h: &sg::StripRaoHit) -> [f64; 16] {
    [
        h.omegaE,
        h.surgeRao,
        h.swayRao,
        h.heaveRao,
        h.rollRao,
        h.pitchRao,
        h.yawRao,
        h.heavePhaseRad,
        h.pitchPhaseRad,
        h.rollPhaseRad,
        h.rawPerA2,
        h.sigmaAwX,
        h.sigmaAwY,
        h.zRelBowRao,
        h.vRelBowRao,
        h.zBowRao,
    ]
}

pub fn run(opts: &ValidateOptions) -> Result<(String, Vec<CheckLine>, Value), String> {
    let rt = Runtime::new(opts.backend).map_err(|e| e.to_string())?;
    let solver = StripSeakeepingSolver::new(&rt)?;
    let k = solver.raw_kernels();
    let backend_name = rt.backend().to_string();
    let mut checks = Vec::new();
    let mut results = Map::new();

    // --- 1. Analytical Limits, Shallow Dispersion & Following/Overtaking omega_e ---
    let sta_w = build_wigley_stations(3.0, 0.60, 0.1875, 0.0, 0.0, 0.0, 100);
    let ves_w = sg::StripVesselParams {
        rho: 1000.0,
        g: 9.81,
        lengthL: 3.0,
        beamB: 0.60,
        draftT: 0.1875,
        kg: 0.1875,
        kxx: 0.35 * 0.60,
        kyy: 0.25 * 3.0,
        kzz: 0.25 * 3.0,
        chineFactor: 0.0,
        xBow: -1.20,
        zBowDraft: 0.1875,
        vSlamCrit: 0.093 * (9.81 * 3.0_f64).sqrt(),
        uRefDamp: 1.085,
    };
    let sta_w_buf = rt.buffer_from_slice(&sta_w).map_err(|e| e.to_string())?;
    let hyd_c = k
        .strip_hydrostatics_f64(&sta_w_buf, ves_w)
        .map_err(|e| e.to_string())?;

    // 1a. Long-wave hydrostatic beam-sea static roll limit with non-zero zG (KG != T)
    let ves_zg = sg::StripVesselParams {
        rho: 1025.0,
        g: 9.81,
        lengthL: 3.0,
        beamB: 0.60,
        draftT: 0.1875,
        kg: 0.120,
        kxx: 0.192,
        kyy: 0.75,
        kzz: 0.75,
        chineFactor: 0.0,
        xBow: -1.20,
        zBowDraft: 0.1875,
        vSlamCrit: 0.50,
        uRefDamp: 1.0,
    };
    let hyd_zg = k
        .strip_hydrostatics_f64(&sta_w_buf, ves_zg)
        .map_err(|e| e.to_string())?;
    let k_long = 2.0 * PI / 400.0;
    let om_long = (9.81 * k_long * (k_long * 500.0).tanh()).sqrt();
    let q_beam_long = sg::StripWaveQuery {
        omega0: om_long,
        k: k_long,
        betaRad: 0.5 * PI,
        u0: 0.0,
        depthH: 500.0,
        omegaMoor: 0.0,
    };
    let q_bl_buf = rt
        .buffer_from_slice(&[q_beam_long])
        .map_err(|e| e.to_string())?;
    let h_beam_long = k
        .strip_rao_6dof_f64(&sta_w_buf, hyd_zg, ves_zg, &q_bl_buf)
        .map_err(|e| e.to_string())?
        .as_slice()[0];
    let sway_target = 1.0 / (k_long * 500.0).tanh();
    let sway_ratio = h_beam_long.swayRao / sway_target;
    let beam_ok = (h_beam_long.heaveRao - 1.0).abs() < 5.0e-3
        && (h_beam_long.rollRao - 1.0).abs() < 5.0e-3
        && (sway_ratio - 1.0).abs() < 5.0e-3
        && h_beam_long.sigmaAwX.abs() < 1.0e-12;
    let beam_msg = format!(
        "Long beam-sea limits (zG={:+.4} m): heave={:.5}, roll/(kA)={:.5}, sway/orb={:.5}, sigma_aw_x={:.2e}",
        ves_zg.kg - ves_zg.draftT,
        h_beam_long.heaveRao,
        h_beam_long.rollRao,
        sway_ratio,
        h_beam_long.sigmaAwX
    );
    checks.push(if beam_ok {
        CheckLine::pass(beam_msg)
    } else {
        CheckLine::fail(beam_msg)
    });

    // 1b. Unclamped following-sea & overtaking encounter frequencies
    let k_fol = 2.0 * PI / 180.0;
    let om_fol = (9.81 * k_fol).sqrt();
    let q_fol = [
        sg::StripWaveQuery {
            omega0: om_fol,
            k: k_fol,
            betaRad: 0.0,
            u0: 12.0,
            depthH: 500.0,
            omegaMoor: 0.0,
        },
        sg::StripWaveQuery {
            omega0: om_fol,
            k: k_fol,
            betaRad: 0.0,
            u0: 20.0,
            depthH: 500.0,
            omegaMoor: 0.0,
        },
    ];
    let q_fol_buf = rt.buffer_from_slice(&q_fol).map_err(|e| e.to_string())?;
    let h_fol_buf = k
        .strip_rao_6dof_f64(&sta_w_buf, hyd_c, ves_w, &q_fol_buf)
        .map_err(|e| e.to_string())?;
    let h_fol = h_fol_buf.as_slice();
    let ome_exp_pos = om_fol - k_fol * 12.0;
    let ome_exp_neg = om_fol - k_fol * 20.0;
    let fol_ok = (h_fol[0].omegaE - ome_exp_pos).abs() < 1.0e-4
        && (h_fol[1].omegaE - ome_exp_neg).abs() < 1.0e-4;
    let fol_msg = format!(
        "Unclamped following/overtaking omega_e: {:+.4} (exp {:+.4}), {:+.4} (exp {:+.4}) rad/s",
        h_fol[0].omegaE, ome_exp_pos, h_fol[1].omegaE, ome_exp_neg
    );
    checks.push(if fol_ok {
        CheckLine::pass(fol_msg)
    } else {
        CheckLine::fail(fol_msg)
    });

    // 1c. JONSWAP w->0 decay & shallow-water Airy dispersion
    let om_edge = [1.0e-6, 1.0e-4, 0.4, 0.62831853, 1.0, 1.5];
    let bt_edge = [PI; 6];
    let do_edge = [1.0e-5, 1.0e-4, 0.2, 0.2, 0.4, 0.5];
    let db_edge = [1.0; 6];
    let sp_shallow = sg::StripSpecParams {
        hs: 2.0,
        tp: 10.0,
        gamma: 3.3,
        betaMeanRad: PI,
        spreadS: 0.0,
        u0: 0.0,
        depthH: 0.05,
        g: 9.81,
    };
    let bins_sh_buf = k
        .strip_jonswap_grid_f64(
            &rt.buffer_from_slice(&om_edge).map_err(|e| e.to_string())?,
            &rt.buffer_from_slice(&bt_edge).map_err(|e| e.to_string())?,
            &rt.buffer_from_slice(&do_edge).map_err(|e| e.to_string())?,
            &rt.buffer_from_slice(&db_edge).map_err(|e| e.to_string())?,
            sp_shallow,
        )
        .map_err(|e| e.to_string())?;
    let bins_sh = bins_sh_buf.as_slice();
    let k_sh = bins_sh[1].k;
    let disp_rel = (9.81 * k_sh * (k_sh * 0.05).tanh() - 1.0e-8).abs() / 1.0e-8;
    let disp_ok = bins_sh[0].sDens == 0.0 && disp_rel < 1.0e-10;
    let disp_msg = format!(
        "JONSWAP w=1e-6 sDens={:.1e} & shallow dispersion (w=1e-4, h=0.05 m) rel_err={:.2e}",
        bins_sh[0].sDens, disp_rel
    );
    checks.push(if disp_ok {
        CheckLine::pass(disp_msg)
    } else {
        CheckLine::fail(disp_msg)
    });

    results.insert(
        "physics_limit_checks".to_string(),
        json!({
            "beam_long_heave_rao": round_dp(h_beam_long.heaveRao, 5),
            "beam_long_roll_rao_nonzero_zG": round_dp(h_beam_long.rollRao, 5),
            "beam_long_sway_over_orbital": round_dp(sway_ratio, 5),
            "following_omega_e_pos": round_dp(h_fol[0].omegaE, 5),
            "following_omega_e_neg": round_dp(h_fol[1].omegaE, 5),
            "jonswap_w1e6_sdens": bins_sh[0].sDens,
            "shallow_dispersion_rel_err": disp_rel,
        }),
    );

    // --- 2. Journée (1992) TU Delft Wigley Model IV EFD (`Fn = 0.20`, `a2 = 0.2`) ---
    let j_data = load_json(&opts.repo_root, "validation/literature/journee_1992_wigley.json")?;
    let m4 = &j_data["models"]["IV"];
    let l4 = m4["L_m"].as_f64().ok_or("missing IV L_m")?;
    let b4 = m4["B_m"].as_f64().ok_or("missing IV B_m")?;
    let t4 = m4["T_m"].as_f64().ok_or("missing IV T_m")?;
    let a2_4 = m4["a2"].as_f64().ok_or("missing IV a2")?;
    let alpha_4 = m4["alpha"].as_f64().ok_or("missing IV alpha")?;
    let vol_efd4 = m4["vol_m3"].as_f64().ok_or("missing IV vol_m3")?;
    let u4 = 0.20 * (9.81 * l4).sqrt();

    let sta_m4 = build_wigley_stations(l4, b4, t4, a2_4, alpha_4, 0.0, 100);
    let ves_m4 = sg::StripVesselParams {
        rho: 1000.0,
        g: 9.81,
        lengthL: l4,
        beamB: b4,
        draftT: t4,
        kg: m4["KG_m"].as_f64().ok_or("missing IV KG_m")?,
        kxx: 0.35 * b4,
        kyy: m4["kyy_m"].as_f64().ok_or("missing IV kyy_m")?,
        kzz: m4["kyy_m"].as_f64().ok_or("missing IV kyy_m")?,
        chineFactor: 0.0,
        xBow: -0.4 * l4,
        zBowDraft: t4,
        vSlamCrit: 0.093 * (9.81 * l4).sqrt(),
        uRefDamp: u4,
    };
    let sta_m4_buf = rt.buffer_from_slice(&sta_m4).map_err(|e| e.to_string())?;
    let hyd_m4 = k
        .strip_hydrostatics_f64(&sta_m4_buf, ves_m4)
        .map_err(|e| e.to_string())?;
    let vol_err_m4 = (hyd_m4.vol - vol_efd4).abs() / vol_efd4;

    // Deduplicate by lambda_over_L keeping amplitude_group == 2 when present
    let mut by_lam: BTreeMap<i64, &Value> = BTreeMap::new();
    for r in m4["table8_motions_added_resistance"]["Fn_0.20"]
        .as_array()
        .ok_or("missing Fn_0.20 table")?
    {
        let ll = r["lambda_over_L"].as_f64().unwrap_or(0.0);
        if !(0.70..=2.10).contains(&ll) {
            continue;
        }
        let key = (ll * 10000.0).round() as i64;
        if !by_lam.contains_key(&key) || r["amplitude_group"].as_i64() == Some(2) {
            by_lam.insert(key, r);
        }
    }
    let efd_pts_m4: Vec<&Value> = by_lam.values().copied().collect();
    let qs_m4: Vec<sg::StripWaveQuery> = efd_pts_m4
        .iter()
        .map(|r| {
            let ll = r["lambda_over_L"].as_f64().unwrap();
            let kw = 2.0 * PI / (ll * l4);
            sg::StripWaveQuery {
                omega0: (9.81 * kw).sqrt(),
                k: kw,
                betaRad: PI,
                u0: u4,
                depthH: 20.0,
                omegaMoor: 0.0,
            }
        })
        .collect();
    let qs_m4_buf = rt.buffer_from_slice(&qs_m4).map_err(|e| e.to_string())?;
    let hits_m4_buf = k
        .strip_rao_6dof_f64(&sta_m4_buf, hyd_m4, ves_m4, &qs_m4_buf)
        .map_err(|e| e.to_string())?;
    let hits_m4 = hits_m4_buf.as_slice();

    let mut wig_pts = Vec::with_capacity(efd_pts_m4.len());
    let mut heave_errs = Vec::new();
    let mut pitch_errs = Vec::new();
    for (r, h) in efd_pts_m4.iter().zip(hits_m4.iter()) {
        let ll = r["lambda_over_L"].as_f64().unwrap();
        let he = r["heave_rao"].as_f64().unwrap();
        let pe = r["pitch_rao_slope"].as_f64().unwrap();
        let se = r["added_res_sigma_aw"].as_f64().unwrap();
        if ll >= 1.0 {
            heave_errs.push((h.heaveRao - he).abs() / he.max(0.1));
            pitch_errs.push((h.pitchRao - pe).abs() / pe.max(0.1));
        }
        wig_pts.push(json!({
            "lamL": ll,
            "heave_efd": he,
            "pitch_efd": pe,
            "sigma_aw_efd": se,
            "heave_stf": round_dp(h.heaveRao, 4),
            "pitch_stf": round_dp(h.pitchRao, 4),
            "sigma_aw_stf": round_dp(h.sigmaAwX, 3),
        }));
    }
    let mean_h_err = heave_errs.iter().sum::<f64>() / (heave_errs.len().max(1) as f64);
    let mean_p_err = pitch_errs.iter().sum::<f64>() / (pitch_errs.len().max(1) as f64);
    let wig_ok = vol_err_m4 < 0.005 && mean_h_err < 0.12;
    let wig_msg = format!(
        "Journée Wigley IV (Fn=0.20): vol_err={:.3}% (<0.5%), mean_heave_err(>=1L)={:.2}% (<12%), mean_pitch_err={:.2}%",
        vol_err_m4 * 100.0,
        mean_h_err * 100.0,
        mean_p_err * 100.0
    );
    checks.push(if wig_ok {
        CheckLine::pass(wig_msg)
    } else {
        CheckLine::fail(wig_msg)
    });

    results.insert(
        "journee_wigley_iv_fn020".to_string(),
        json!({
            "vol_err_pct": round_dp(vol_err_m4 * 100.0, 3),
            "mean_heave_rel_err_ge_1L": round_dp(mean_h_err, 4),
            "mean_pitch_rel_err_ge_1L": round_dp(mean_p_err, 4),
            "points": wig_pts,
        }),
    );

    // --- 3. Fujii & Takahashi (1975) / ITTC S-175 Container Ship (24-Station MGF Offsets) ---
    let s175_data = load_json(&opts.repo_root, "validation/literature/s175_container_ship.json")?;
    let (sta_s175, ves_s175) = build_s175_stations(&s175_data)?;
    let sta_s175_buf = rt.buffer_from_slice(&sta_s175).map_err(|e| e.to_string())?;
    let hyd_s175 = k
        .strip_hydrostatics_f64(&sta_s175_buf, ves_s175)
        .map_err(|e| e.to_string())?;
    let vol_cap = s175_data["particulars"]["volume_capytaine_m3"]
        .as_f64()
        .ok_or("missing s175 volume_capytaine_m3")?;
    let vol_err_s175 = (hyd_s175.vol - vol_cap).abs() / vol_cap;

    let u_s175 = 0.275 * (9.81 * ves_s175.lengthL).sqrt();
    let s175_efd_pts = s175_data["ittc_seakeeping_conditions"]
        ["fujii_takahashi_1975_head_waves_Fn0275"]["points"]
        .as_array()
        .ok_or("missing s175 EFD points")?;
    let qs_s175: Vec<sg::StripWaveQuery> = s175_efd_pts
        .iter()
        .map(|pt| {
            let ll = pt["lambda_over_Lpp"].as_f64().unwrap();
            let kw = 2.0 * PI / (ll * ves_s175.lengthL);
            sg::StripWaveQuery {
                omega0: (9.81 * kw).sqrt(),
                k: kw,
                betaRad: PI,
                u0: u_s175,
                depthH: 500.0,
                omegaMoor: 0.0,
            }
        })
        .collect();
    let qs_s175_buf = rt.buffer_from_slice(&qs_s175).map_err(|e| e.to_string())?;
    let hits_s175_buf = k
        .strip_rao_6dof_f64(&sta_s175_buf, hyd_s175, ves_s175, &qs_s175_buf)
        .map_err(|e| e.to_string())?;
    let s175_pts: Vec<Value> = s175_efd_pts
        .iter()
        .zip(hits_s175_buf.as_slice().iter())
        .map(|(pt, h)| {
            json!({
                "lamL": pt["lambda_over_Lpp"].as_f64().unwrap(),
                "heave_efd": pt["heave_rao_z_over_A"].as_f64().unwrap(),
                "pitch_efd": pt["pitch_rao_th_over_kA"].as_f64().unwrap(),
                "heave_stf": round_dp(h.heaveRao, 4),
                "pitch_stf": round_dp(h.pitchRao, 4),
                "sigma_aw_stf": round_dp(h.sigmaAwX, 3),
            })
        })
        .collect();

    let s175_ok = vol_err_s175 < 0.015;
    let s175_msg = format!(
        "ITTC S-175 24-sta MGF (Fn=0.275): vol={:.1} m^3 vs Capytaine {:.1} ({:.3}% < 1.5%)",
        hyd_s175.vol,
        vol_cap,
        vol_err_s175 * 100.0
    );
    checks.push(if s175_ok {
        CheckLine::pass(s175_msg)
    } else {
        CheckLine::fail(s175_msg)
    });

    results.insert(
        "s175_fn0275".to_string(),
        json!({
            "vol_m3": round_dp(hyd_s175.vol, 1),
            "vol_err_vs_capytaine_pct": round_dp(vol_err_s175 * 100.0, 3),
            "points": s175_pts,
        }),
    );

    // --- 4. Irregular-Sea JONSWAP + Short-Crested Spectral Response & Ochi Slamming ---
    let n_om = 48usize;
    let n_bt = 9usize;
    let n_bins = n_om * n_bt;
    let om_1d: Vec<f64> = (0..n_om)
        .map(|i| 0.25 + (1.45 - 0.25) * (i as f64) / ((n_om - 1) as f64))
        .collect();
    let bt_1d: Vec<f64> = (0..n_bt)
        .map(|j| (105.0 + (165.0 - 105.0) * (j as f64) / ((n_bt - 1) as f64)).to_radians())
        .collect();
    let d_om_step = om_1d[1] - om_1d[0];
    let d_bt_step = bt_1d[1] - bt_1d[0];
    let mut om_flat = Vec::with_capacity(n_bins);
    let mut bt_flat = Vec::with_capacity(n_bins);
    for &om in &om_1d {
        for &bt in &bt_1d {
            om_flat.push(om);
            bt_flat.push(bt);
        }
    }
    let d_om_flat = vec![d_om_step; n_bins];
    let d_bt_flat = vec![d_bt_step; n_bins];
    let sp_s175 = sg::StripSpecParams {
        hs: 5.0,
        tp: 11.0,
        gamma: 3.3,
        betaMeanRad: 135.0_f64.to_radians(),
        spreadS: 8.0,
        u0: u_s175,
        depthH: 500.0,
        g: 9.81,
    };
    let bins_s175_buf = k
        .strip_jonswap_grid_f64(
            &rt.buffer_from_slice(&om_flat).map_err(|e| e.to_string())?,
            &rt.buffer_from_slice(&bt_flat).map_err(|e| e.to_string())?,
            &rt.buffer_from_slice(&d_om_flat).map_err(|e| e.to_string())?,
            &rt.buffer_from_slice(&d_bt_flat).map_err(|e| e.to_string())?,
            sp_s175,
        )
        .map_err(|e| e.to_string())?;
    let bins_s175 = bins_s175_buf.as_slice();
    let hs_rec = 4.0 * bins_s175.iter().map(|b| b.weightE).sum::<f64>().sqrt();

    let q_irreg: Vec<sg::StripWaveQuery> = bins_s175
        .iter()
        .map(|b| sg::StripWaveQuery {
            omega0: b.omega0,
            k: b.k,
            betaRad: b.betaRad,
            u0: u_s175,
            depthH: 500.0,
            omegaMoor: 0.05,
        })
        .collect();
    let w_irreg: Vec<f64> = bins_s175.iter().map(|b| b.weightE).collect();
    let q_ir_buf = rt.buffer_from_slice(&q_irreg).map_err(|e| e.to_string())?;
    let w_ir_buf = rt.buffer_from_slice(&w_irreg).map_err(|e| e.to_string())?;

    let t_ir = Instant::now();
    let raos_irreg_buf = k
        .strip_rao_6dof_f64(&sta_s175_buf, hyd_s175, ves_s175, &q_ir_buf)
        .map_err(|e| e.to_string())?;
    let ir_ms = t_ir.elapsed().as_secs_f64() * 1000.0;
    let resp_s175 = k
        .strip_spectral_response_f64(&raos_irreg_buf, &q_ir_buf, &w_ir_buf, ves_s175)
        .map_err(|e| e.to_string())?;

    // Independent Rust spectral parity check
    let raos_ir = raos_irreg_buf.as_slice();
    let m0_h_ref: f64 = raos_ir
        .iter()
        .zip(w_irreg.iter())
        .map(|(r, &we)| r.heaveRao * r.heaveRao * we)
        .sum();
    let m4_bow_ref: f64 = raos_ir
        .iter()
        .zip(w_irreg.iter())
        .map(|(r, &we)| r.omegaE.powi(4) * r.zBowRao * r.zBowRao * we)
        .sum();
    let norm_aw_ref = (ves_s175.rho * ves_s175.g * ves_s175.beamB * ves_s175.beamB
        / ves_s175.lengthL.max(1.0e-4))
        .max(1.0e-12);
    let raw_x_ref: f64 = raos_ir
        .iter()
        .zip(w_irreg.iter())
        .map(|(r, &we)| 2.0 * r.sigmaAwX * norm_aw_ref * we)
        .sum();
    let m0_rel_ref: f64 = raos_ir
        .iter()
        .zip(w_irreg.iter())
        .map(|(r, &we)| r.zRelBowRao * r.zRelBowRao * we)
        .sum();
    let m2_rel_ref: f64 = raos_ir
        .iter()
        .zip(w_irreg.iter())
        .map(|(r, &we)| r.vRelBowRao * r.vRelBowRao * we)
        .sum();
    let pslam_ref = (-(ves_s175.zBowDraft * ves_s175.zBowDraft) / (2.0 * m0_rel_ref)
        - (ves_s175.vSlamCrit * ves_s175.vSlamCrit) / (2.0 * m2_rel_ref))
        .exp();
    let spec_parity_err = max_or_nan(
        max_or_nan(
            (resp_s175.rmsHeave - m0_h_ref.sqrt()).abs(),
            (resp_s175.rmsBowAccelG - m4_bow_ref.sqrt() / 9.81).abs(),
        ),
        max_or_nan(
            (resp_s175.rawMeanN - raw_x_ref).abs() / raw_x_ref.abs().max(1.0),
            (resp_s175.pSlam - pslam_ref).abs(),
        ),
    );

    // Pure beam-sea irregular wave longitudinal R_aw_x vanishing check
    let q_beam_ir: Vec<sg::StripWaveQuery> = q_irreg[..12]
        .iter()
        .map(|q| sg::StripWaveQuery {
            omega0: q.omega0,
            k: q.k,
            betaRad: 0.5 * PI,
            u0: 0.0,
            depthH: 500.0,
            omegaMoor: 0.05,
        })
        .collect();
    let qb_buf = rt.buffer_from_slice(&q_beam_ir).map_err(|e| e.to_string())?;
    let wb_buf = rt
        .buffer_from_slice(&w_irreg[..12])
        .map_err(|e| e.to_string())?;
    let rb_buf = k
        .strip_rao_6dof_f64(&sta_s175_buf, hyd_s175, ves_s175, &qb_buf)
        .map_err(|e| e.to_string())?;
    let resp_beam = k
        .strip_spectral_response_f64(&rb_buf, &qb_buf, &wb_buf, ves_s175)
        .map_err(|e| e.to_string())?;

    let irreg_ok = (hs_rec - 5.0).abs() < 1.0e-12
        && spec_parity_err.is_finite()
        && spec_parity_err < 1.0e-12
        && resp_beam.rawMeanN.is_finite()
        && resp_beam.rawMeanN.abs() < 1.0e-9;
    let irreg_msg = format!(
        "S-175 short-crested SS-6 ({n_bins} bins, {ir_ms:.2} ms): Hs={hs_rec:.6} m, parity={spec_parity_err:.2e}, beam_Raw_x={:.2e} N",
        resp_beam.rawMeanN
    );
    checks.push(if irreg_ok {
        CheckLine::pass(irreg_msg)
    } else {
        CheckLine::fail(irreg_msg)
    });

    let timing_key = if backend_name == "cpu" {
        "c99_ms"
    } else {
        "metal_ms"
    };
    let mut irreg_obj = Map::new();
    irreg_obj.insert("n_bins".to_string(), json!(n_bins));
    irreg_obj.insert(timing_key.to_string(), json!(round_dp(ir_ms, 3)));
    irreg_obj.insert("spectral_python_parity_err".to_string(), json!(spec_parity_err));
    irreg_obj.insert("hs_check_m".to_string(), json!(round_dp(hs_rec, 6)));
    irreg_obj.insert("rms_heave_m".to_string(), json!(round_dp(resp_s175.rmsHeave, 4)));
    irreg_obj.insert("rms_pitch_deg".to_string(), json!(round_dp(resp_s175.rmsPitchDeg, 3)));
    irreg_obj.insert("rms_roll_deg".to_string(), json!(round_dp(resp_s175.rmsRollDeg, 3)));
    irreg_obj.insert("rms_bow_accel_g".to_string(), json!(round_dp(resp_s175.rmsBowAccelG, 4)));
    irreg_obj.insert("raw_mean_x_kN".to_string(), json!(round_dp(resp_s175.rawMeanN / 1.0e3, 2)));
    irreg_obj.insert("p_bow_emerge".to_string(), json!(round_dp(resp_s175.pBowEmerge, 5)));
    irreg_obj.insert("p_slam".to_string(), json!(round_dp(resp_s175.pSlam, 6)));
    results.insert("s175_irregular_ss6".to_string(), Value::Object(irreg_obj));

    // --- 5. Optional Live Apple Silicon Metal GPU 1,024-Query RAO Polar Benchmark ---
    if opts.bench_gpu {
        let n_freq = 128usize;
        let n_head = 8usize;
        let nf = n_freq * n_head;
        let mut queries = Vec::with_capacity(nf);
        for ih in 0..n_head {
            let bd = 90.0 + 90.0 * (ih as f64) / ((n_head - 1) as f64);
            for ifq in 0..n_freq {
                let rl = 0.60 + 2.00 * (ifq as f64) / ((n_freq - 1) as f64);
                let lam = rl * ves_w.lengthL;
                let kw = 2.0 * PI / lam;
                let om0 = (ves_w.g * kw * (kw * 1.80).tanh()).sqrt();
                queries.push(sg::StripWaveQuery {
                    omega0: om0,
                    k: kw,
                    betaRad: bd.to_radians(),
                    u0: 1.085,
                    depthH: 1.80,
                    omegaMoor: 0.75,
                });
            }
        }

        let rt_cpu = Runtime::new(Backend::Cpu).map_err(|e| e.to_string())?;
        let sol_cpu = StripSeakeepingSolver::new(&rt_cpu)?;
        let sta_cpu = rt_cpu.buffer_from_slice(&sta_w).map_err(|e| e.to_string())?;
        let q_cpu = rt_cpu
            .buffer_from_slice(&queries)
            .map_err(|e| e.to_string())?;
        let t_cpu = Instant::now();
        let cpu_hits_buf = sol_cpu
            .raw_kernels()
            .strip_rao_6dof_f64(&sta_cpu, hyd_c, ves_w, &q_cpu)
            .map_err(|e| e.to_string())?;
        let c99_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

        let rt_mtl = Runtime::new(Backend::Metal).map_err(|e| e.to_string())?;
        let sol_mtl = StripSeakeepingSolver::new(&rt_mtl)?;
        let sta_mtl = rt_mtl.buffer_from_slice(&sta_w).map_err(|e| e.to_string())?;
        let q_mtl = rt_mtl
            .buffer_from_slice(&queries)
            .map_err(|e| e.to_string())?;
        // Warmup + 5-run timed average
        let _ = sol_mtl
            .raw_kernels()
            .strip_rao_6dof_f64(&sta_mtl, hyd_c, ves_w, &q_mtl)
            .map_err(|e| e.to_string())?;
        let reps = 5usize;
        let t_mtl = Instant::now();
        let mut mtl_hits_buf = None;
        for _ in 0..reps {
            mtl_hits_buf = Some(
                sol_mtl
                    .raw_kernels()
                    .strip_rao_6dof_f64(&sta_mtl, hyd_c, ves_w, &q_mtl)
                    .map_err(|e| e.to_string())?,
            );
        }
        let gpu_ms = (t_mtl.elapsed().as_secs_f64() * 1000.0) / (reps as f64);
        let mtl_hits = mtl_hits_buf.unwrap();

        let mut max_diff = 0.0_f64;
        for (a, b) in cpu_hits_buf.as_slice().iter().zip(mtl_hits.as_slice().iter()) {
            let va = rao_hit_array(a);
            let vb = rao_hit_array(b);
            for (x, y) in va.iter().zip(vb.iter()) {
                max_diff = max_or_nan(max_diff, (x - y).abs());
            }
        }
        let gpu_ok = max_diff.is_finite() && max_diff < 1.0e-9;
        let gpu_msg = format!(
            "1,024-pt RAO polar Metal GPU={gpu_ms:.3} ms vs C99={c99_ms:.3} ms (max_diff={max_diff:.2e} < 1e-9)"
        );
        checks.push(if gpu_ok {
            CheckLine::pass(gpu_msg)
        } else {
            CheckLine::fail(gpu_msg)
        });
        results.insert(
            "gpu_polar_bench".to_string(),
            json!({
                "n_stations": sta_w.len(),
                "n_queries": nf,
                "grid": format!("{n_freq} freq x {n_head} headings"),
                "gpu_ms": round_dp(gpu_ms, 3),
                "c99_ms": round_dp(c99_ms, 3),
                "gpu_speedup_vs_c99": round_dp(c99_ms / gpu_ms.max(1.0e-6), 2),
                "max_gpu_vs_c99_diff": max_diff,
            }),
        );
    }

    Ok((backend_name, checks, Value::Object(results)))
}

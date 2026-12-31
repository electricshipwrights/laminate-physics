//! Pure-Rust port of `scripts/test_hydro_p1_9.py` (`lam_hydro/hydrostatics.lay`
//! closed-mesh `MeshTri[F64]` + `SE(3)` `RigidPose[F64]` equilibrium & stability solvers).
//!
//! Verifies:
//! 1. `hydro_mesh_eq_1dof` and `hydro_mesh_eq_2dof` converge with `Ok` (zero fault) and
//!    independent geometric physical residuals `< 1e-9` across light-draft V-wedge hulls
//!    (`T = 0.60, 0.15, 0.05, 0.02, 0.01`, dry start, trimmed + external pitching moment,
//!    heeled), steep-flare hulls, abrupt 100x keel+box transitions, tumblehome trapezoids,
//!    and end-loaded waterplanes.
//! 2. `hydro_mesh_gz_curve` and `hydro_mesh_stability` succeed with zero fault and exact
//!    volume & trim residuals `< 1e-8` on a box barge.
//! 3. Unreachable target volumes (`targetVol > volTotal` or `targetVol <= 0`) and
//!    inverted-winding meshes (`volTotal <= 0`) trigger `FAULT_ASSERT` (`0x10`).

use lam_hydro::hydrostatics_gen::{
    Complex_F64, HydrostaticsKernels, MeshTri_lay_F64, Quat2x2_F64, RigidPose_lay_F64, Vec3_F64,
};
use lam_rt::{Backend, LamError, Runtime};

const FAULT_ASSERT: u32 = 0x10;

type Pt3 = [f64; 3];
type Tri3 = [Pt3; 3];

fn v3_add(a: Pt3, b: Pt3) -> Pt3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn v3_sub(a: Pt3, b: Pt3) -> Pt3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn v3_dot(a: Pt3, b: Pt3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn v3_cross(a: Pt3, b: Pt3) -> Pt3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn quat_normalize(q: [f64; 4]) -> [f64; 4] {
    let inv = 1.0 / (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] + 1.0e-24).sqrt();
    [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn quat_roll_x(phi: f64) -> [f64; 4] {
    [(0.5 * phi).cos(), (0.5 * phi).sin(), 0.0, 0.0]
}

fn quat_pitch_y(theta: f64) -> [f64; 4] {
    [(0.5 * theta).cos(), 0.0, (0.5 * theta).sin(), 0.0]
}

fn quat_to_rot(q: [f64; 4]) -> [Pt3; 3] {
    let [w, x, y, z] = quat_normalize(q);
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

fn rot_mul_vec(rot: [Pt3; 3], v: Pt3) -> Pt3 {
    [v3_dot(rot[0], v), v3_dot(rot[1], v), v3_dot(rot[2], v)]
}

fn mesh_signed_volume(tris: &[Tri3]) -> f64 {
    tris.iter()
        .map(|&[a, b, c]| (1.0 / 6.0) * v3_dot(a, v3_cross(b, c)))
        .sum()
}

fn loft_sections_to_tris(sections: &[(f64, Vec<(f64, f64)>)]) -> Vec<Tri3> {
    assert!(sections.len() >= 2);
    let m = sections[0].1.len();
    let pts: Vec<Vec<Pt3>> = sections
        .iter()
        .map(|(x, poly)| poly.iter().map(|&(y, z)| [*x, y, z]).collect())
        .collect();
    let mut tris = Vec::new();
    for i in 0..(pts.len() - 1) {
        let (s0, s1) = (&pts[i], &pts[i + 1]);
        for k in 0..m {
            let kn = (k + 1) % m;
            let (a0, b0) = (s0[k], s0[kn]);
            let (a1, b1) = (s1[k], s1[kn]);
            tris.push([a0, b0, b1]);
            tris.push([a0, b1, a1]);
        }
    }
    let c0 = [
        pts[0][0][0],
        pts[0].iter().map(|p| p[1]).sum::<f64>() / (m as f64),
        pts[0].iter().map(|p| p[2]).sum::<f64>() / (m as f64),
    ];
    let last = pts.len() - 1;
    let c1 = [
        pts[last][0][0],
        pts[last].iter().map(|p| p[1]).sum::<f64>() / (m as f64),
        pts[last].iter().map(|p| p[2]).sum::<f64>() / (m as f64),
    ];
    for k in 0..m {
        let kn = (k + 1) % m;
        tris.push([c0, pts[0][kn], pts[0][k]]);
        tris.push([c1, pts[last][k], pts[last][kn]]);
    }
    if mesh_signed_volume(&tris) < 0.0 {
        for t in &mut tris {
            t.swap(1, 2);
        }
    }
    tris
}

fn make_box_tris(x0: f64, x1: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> Vec<Tri3> {
    let p000 = [x0, y0, z0];
    let p100 = [x1, y0, z0];
    let p110 = [x1, y1, z0];
    let p010 = [x0, y1, z0];
    let p001 = [x0, y0, z1];
    let p101 = [x1, y0, z1];
    let p111 = [x1, y1, z1];
    let p011 = [x0, y1, z1];
    vec![
        [p000, p010, p110],
        [p000, p110, p100],
        [p001, p101, p111],
        [p001, p111, p011],
        [p000, p001, p011],
        [p000, p011, p010],
        [p100, p110, p111],
        [p100, p111, p101],
        [p000, p100, p101],
        [p000, p101, p001],
        [p010, p011, p111],
        [p010, p111, p110],
    ]
}

fn make_vwedge_tris(length: f64, half_beam: f64, depth: f64) -> Vec<Tri3> {
    let poly = vec![(0.0, 0.0), (half_beam, depth), (-half_beam, depth)];
    loft_sections_to_tris(&[(0.0, poly.clone()), (length, poly)])
}

fn make_steep_flare_tris(length: f64) -> Vec<Tri3> {
    let poly = vec![
        (0.0, 0.0),
        (0.05, 0.5),
        (0.3, 1.0),
        (2.5, 2.0),
        (-2.5, 2.0),
        (-0.3, 1.0),
        (-0.05, 0.5),
    ];
    loft_sections_to_tris(&[(0.0, poly.clone()), (length, poly)])
}

fn make_keel_box_tris(length: f64) -> Vec<Tri3> {
    let poly = vec![
        (-0.02, 0.0),
        (0.02, 0.0),
        (0.02, 1.0),
        (2.00, 1.0),
        (2.00, 2.0),
        (-2.00, 2.0),
        (-2.00, 1.0),
        (-0.02, 1.0),
    ];
    loft_sections_to_tris(&[(0.0, poly.clone()), (length, poly)])
}

fn make_tumblehome_tris(length: f64) -> Vec<Tri3> {
    let poly = vec![(-2.0, 0.0), (2.0, 0.0), (0.2, 2.0), (-0.2, 2.0)];
    loft_sections_to_tris(&[(0.0, poly.clone()), (length, poly)])
}

fn make_end_loaded_tris(length: f64, n_stations: usize) -> Vec<Tri3> {
    let sts: Vec<(f64, Vec<(f64, f64)>)> = (0..n_stations)
        .map(|i| {
            let x = length * (i as f64) / ((n_stations - 1) as f64);
            let hb = if (2.0 * x / length - 1.0).abs() >= 0.7 {
                2.0
            } else {
                0.05
            };
            (x, vec![(-hb, 0.0), (hb, 0.0), (hb, 2.0), (-hb, 2.0)])
        })
        .collect();
    loft_sections_to_tris(&sts)
}

fn wet_tri_moments(p0: Pt3, p1: Pt3, p2: Pt3, s: f64) -> (f64, f64) {
    let e1 = v3_sub(p1, p0);
    let e2 = v3_sub(p2, p0);
    let cr = v3_cross(e1, e2);
    let a2z = s * cr[2];
    let (z0, z1, z2) = (p0[2], p1[2], p2[2]);
    let zsum = z0 + z1 + z2;
    let vol = (1.0 / 6.0) * a2z * zsum;
    let mx = (1.0 / 24.0)
        * a2z
        * (p0[0] * (zsum + z0) + p1[0] * (zsum + z1) + p2[0] * (zsum + z2));
    (vol, mx)
}

/// Independent 64-bit geometric clipping oracle for `(vol, cb_x)`.
fn eval_mesh_hydro_ref(tris: &[Tri3], cg: Pt3, pivot: Pt3, quat: [f64; 4]) -> (f64, f64) {
    let rot = quat_to_rot(quat);
    let mut vol = 0.0;
    let mut mx = 0.0;
    for &[a, b, c] in tris {
        let mut w = [
            v3_add(cg, rot_mul_vec(rot, v3_sub(a, pivot))),
            v3_add(cg, rot_mul_vec(rot, v3_sub(b, pivot))),
            v3_add(cg, rot_mul_vec(rot, v3_sub(c, pivot))),
        ];
        let mut s = 1.0;
        if w[0][2] > w[1][2] {
            w.swap(0, 1);
            s = -s;
        }
        if w[1][2] > w[2][2] {
            w.swap(1, 2);
            s = -s;
        }
        if w[0][2] > w[1][2] {
            w.swap(0, 1);
            s = -s;
        }
        let [p0, p1, p2] = w;
        if p0[2] >= 0.0 {
            continue;
        } else if p2[2] < 0.0 {
            let (dv, dmx) = wet_tri_moments(p0, p1, p2, s);
            vol += dv;
            mx += dmx;
        } else if p1[2] >= 0.0 {
            let t01 = -p0[2] / (p1[2] - p0[2]);
            let t02 = -p0[2] / (p2[2] - p0[2]);
            let q01 = [p0[0] + t01 * (p1[0] - p0[0]), p0[1] + t01 * (p1[1] - p0[1]), 0.0];
            let q02 = [p0[0] + t02 * (p2[0] - p0[0]), p0[1] + t02 * (p2[1] - p0[1]), 0.0];
            let (dv, dmx) = wet_tri_moments(p0, q01, q02, s);
            vol += dv;
            mx += dmx;
        } else {
            let t02 = -p0[2] / (p2[2] - p0[2]);
            let t12 = -p1[2] / (p2[2] - p1[2]);
            let q02 = [p0[0] + t02 * (p2[0] - p0[0]), p0[1] + t02 * (p2[1] - p0[1]), 0.0];
            let q12 = [p1[0] + t12 * (p2[0] - p1[0]), p1[1] + t12 * (p2[1] - p1[1]), 0.0];
            let (dv1, dmx1) = wet_tri_moments(p0, p1, q12, s);
            let (dv2, dmx2) = wet_tri_moments(p0, q12, q02, s);
            vol += dv1 + dv2;
            mx += dmx1 + dmx2;
        }
    }
    let cb_x = if vol.abs() > 1e-30 { mx / vol } else { cg[0] };
    (vol, cb_x)
}

fn pack_tris(rt: &Runtime, tris: &[Tri3]) -> lam_rt::Buffer<MeshTri_lay_F64> {
    let elems: Vec<MeshTri_lay_F64> = tris
        .iter()
        .map(|&[a, b, c]| MeshTri_lay_F64 {
            a: Vec3_F64 { x: a[0], y: a[1], z: a[2] },
            b: Vec3_F64 { x: b[0], y: b[1], z: b[2] },
            c: Vec3_F64 { x: c[0], y: c[1], z: c[2] },
        })
        .collect();
    rt.buffer_from_slice(&elems).expect("pack MeshTri buffer")
}

fn pack_pose(cg: Pt3, pivot: Pt3, q: [f64; 4]) -> RigidPose_lay_F64 {
    RigidPose_lay_F64 {
        cg: Vec3_F64 { x: cg[0], y: cg[1], z: cg[2] },
        pivot: Vec3_F64 { x: pivot[0], y: pivot[1], z: pivot[2] },
        quat: Quat2x2_F64 {
            wx: Complex_F64 { re: q[0], im: q[1] },
            yz: Complex_F64 { re: q[2], im: q[3] },
        },
    }
}

fn unpack_pose(p: RigidPose_lay_F64) -> (Pt3, Pt3, [f64; 4]) {
    (
        [p.cg.x, p.cg.y, p.cg.z],
        [p.pivot.x, p.pivot.y, p.pivot.z],
        [p.quat.wx.re, p.quat.wx.im, p.quat.yz.re, p.quat.yz.im],
    )
}

fn physical_residuals(
    tris: &[Tri3],
    pose_out: RigidPose_lay_F64,
    target_vol: f64,
    my_ext: f64,
) -> (f64, f64) {
    let (cg, pivot, quat) = unpack_pose(pose_out);
    let (vol, cb_x) = eval_mesh_hydro_ref(tris, cg, pivot, quat);
    let r_vol = vol - target_vol;
    let r_mom = vol * (cb_x - cg[0]) - my_ext;
    (r_vol, r_mom)
}

#[test]
fn hydro_eq_light_draft_and_discontinuity_convergence() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let kernels = HydrostaticsKernels::new(&rt).expect("HydrostaticsKernels");
    let hull_len = 10.0;

    // 1. V-wedge cases (T = 0.60 down to 0.01, dry start, trimmed + mY, heeled)
    let vw = make_vwedge_tris(10.0, 2.0, 2.0);
    let vw_buf = pack_tris(&rt, &vw);
    let vw_cases = [
        ("vw T=0.60 zero-trim", 0.60, 0.0, 5.00, 0.8, 0.0, -0.2, 0.0, true),
        ("vw T=0.15 zero-trim", 0.15, 0.0, 5.00, 0.8, 0.0, -0.2, 0.0, true),
        ("vw T=0.05 zero-trim", 0.05, 0.0, 5.00, 0.8, 0.0, -0.2, 0.0, true),
        ("vw T=0.02 zero-trim", 0.02, 0.0, 5.00, 0.8, 0.0, -0.2, 0.0, true),
        ("vw T=0.01 zero-trim", 0.01, 0.0, 5.00, 0.8, 0.0, -0.2, 0.0, true),
        ("vw T=0.02 dry-start +1.0", 0.02, 0.0, 5.00, 0.8, 0.0, 1.0, 0.0, true),
        ("vw T=0.60 trimmed+mY", 0.60, 0.0, 4.70, 0.8, 0.25, -0.2, 0.0, false),
        ("vw T=0.15 trimmed+mY", 0.15, 0.0, 4.85, 0.8, 0.02, 0.2, 0.0, false),
        ("vw T=0.05 trimmed+mY", 0.05, 0.0, 4.90, 0.8, 0.002, 0.3, 0.0, false),
        ("vw T=0.02 trimmed+mY", 0.02, 0.0, 4.95, 0.8, 0.0005, 0.3, 0.05, false),
        ("vw T=0.02 heeled phi=0.2", 0.02, 0.2, 4.95, 0.8, 0.0002, 0.3, 0.0, false),
    ];
    for (label, draft, phi, lcg, kg, my_ext, cgz0, th0, is_sym_level) in vw_cases {
        let tvol = 10.0 * draft * draft;
        let q0 = quat_mul(quat_pitch_y(th0), quat_roll_x(phi));
        let pose0 = pack_pose([lcg, 0.0, cgz0], [lcg, 0.0, kg], q0);
        let out = kernels
            .hydro_mesh_eq_2dof(&vw_buf, pose0, tvol, my_ext)
            .unwrap_or_else(|e| panic!("{label}: unexpected error {e}"));
        assert!(
            out.gz.is_finite()
                && out.pose.cg.x.is_finite()
                && out.pose.cg.y.is_finite()
                && out.pose.cg.z.is_finite()
                && out.pose.pivot.x.is_finite()
                && out.pose.pivot.y.is_finite()
                && out.pose.pivot.z.is_finite()
                && out.pose.quat.wx.re.is_finite()
                && out.pose.quat.wx.im.is_finite()
                && out.pose.quat.yz.re.is_finite()
                && out.pose.quat.yz.im.is_finite(),
            "{label}: non-finite output"
        );
        let (r_vol, r_mom) = physical_residuals(&vw, out.pose, tvol, my_ext);
        let rel_vol = r_vol.abs() / tvol;
        let rel_mom = r_mom.abs() / (tvol * hull_len);
        assert!(
            r_vol.abs() < 1e-9 && rel_vol < 1e-9,
            "{label}: vol residual too large ({r_vol:.3e}, rel {rel_vol:.3e})"
        );
        assert!(
            r_mom.abs() < 1e-9 && rel_mom < 1e-9,
            "{label}: mom residual too large ({r_mom:.3e}, rel {rel_mom:.3e})"
        );
        if is_sym_level {
            let zwl_eff = kg - out.pose.cg.z;
            assert!((zwl_eff - draft).abs() < 1e-9, "{label}: draft={zwl_eff} vs {draft}");
            assert!(out.gz.abs() < 1e-10, "{label}: gz={} != 0", out.gz);
        }
    }

    // 1-DOF heave equilibrium at light draft from dry start
    let pose1 = pack_pose([5.0, 0.0, 1.5], [5.0, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0]);
    let out1 = kernels
        .hydro_mesh_eq_1dof(&vw_buf, pose1, 10.0 * 0.05 * 0.05)
        .expect("1-DOF dry-start");
    assert!(((0.8 - out1.cg.z) - 0.05).abs() < 1e-10);

    // 2. Steep-flare narrow-keel hull
    let flare = make_steep_flare_tris(10.0);
    let flare_buf = pack_tris(&rt, &flare);
    for (draft, lcg, my_ext, cgz0) in [
        (0.60, 5.00, 0.0, -0.7),
        (0.20, 5.00, 0.0, -0.7),
        (0.05, 5.00, 0.0, -0.7),
        (0.05, 4.95, 0.0002, -0.2),
    ] {
        let (tvol, _) = eval_mesh_hydro_ref(&flare, [0.0, 0.0, -draft], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
        let pose0 = pack_pose([lcg, 0.0, cgz0], [lcg, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0]);
        let out = kernels
            .hydro_mesh_eq_2dof(&flare_buf, pose0, tvol, my_ext)
            .unwrap_or_else(|e| panic!("flare T={draft}: {e}"));
        let (r_vol, r_mom) = physical_residuals(&flare, out.pose, tvol, my_ext);
        assert!(r_vol.abs() < 1e-9 && r_vol.abs() / tvol < 1e-9);
        assert!(r_mom.abs() < 1e-9 && r_mom.abs() / (tvol * hull_len) < 1e-9);
    }

    // 3. Keel+box (abrupt 100x widening at z = 1.0)
    let kb = make_keel_box_tris(10.0);
    let kb_buf = pack_tris(&rt, &kb);
    for (label, draft, lcg, z0_draft, is_level) in [
        ("keel+box T=1.20 z0=1.5", 1.20, 5.00, 1.5, true),
        ("keel+box T=1.05 z0=1.5", 1.05, 5.00, 1.5, true),
        ("keel+box T=1.02 z0=1.5", 1.02, 5.00, 1.5, true),
        ("keel+box T=1.005 z0=1.5", 1.005, 5.00, 1.5, true),
        ("keel+box T=1.02 z0=0.9", 1.02, 5.00, 0.9, true),
        ("keel+box T=1.005 z0=0.9", 1.005, 5.00, 0.9, true),
        ("keel+box T=0.50 z0=1.5", 0.50, 5.00, 1.5, true),
        ("keel+box T=0.05 z0=1.5", 0.05, 5.00, 1.5, true),
        ("keel+box T=1.02 trim", 1.02, 4.95, 0.9, false),
    ] {
        let (tvol, _) = eval_mesh_hydro_ref(&kb, [0.0, 0.0, -draft], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
        let pose0 = pack_pose([lcg, 0.0, 0.8 - z0_draft], [lcg, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0]);
        let out = kernels
            .hydro_mesh_eq_2dof(&kb_buf, pose0, tvol, 0.0)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let (r_vol, r_mom) = physical_residuals(&kb, out.pose, tvol, 0.0);
        assert!(r_vol.abs() / tvol < 1e-11 && r_mom.abs() / (tvol * hull_len) < 1e-11, "{label}");
        if is_level {
            assert!(((0.8 - out.pose.cg.z) - draft).abs() < 1e-10, "{label}");
        }
    }

    // 4. Tumblehome trapezoid
    let th = make_tumblehome_tris(10.0);
    let th_buf = pack_tris(&rt, &th);
    for (label, draft, lcg, z0_draft, is_level) in [
        ("tumblehome T=0.50", 0.50, 5.00, 1.0, true),
        ("tumblehome T=1.50", 1.50, 5.00, 0.5, true),
        ("tumblehome T=1.90", 1.90, 5.00, 0.5, true),
        ("tumblehome T=1.50 trim", 1.50, 4.85, 0.5, false),
    ] {
        let (tvol, _) = eval_mesh_hydro_ref(&th, [0.0, 0.0, -draft], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
        let pose0 = pack_pose([lcg, 0.0, 0.8 - z0_draft], [lcg, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0]);
        let out = kernels
            .hydro_mesh_eq_2dof(&th_buf, pose0, tvol, 0.0)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let (r_vol, r_mom) = physical_residuals(&th, out.pose, tvol, 0.0);
        assert!(r_vol.abs() / tvol < 1e-11 && r_mom.abs() / (tvol * hull_len) < 1e-11, "{label}");
        if is_level {
            assert!(((0.8 - out.pose.cg.z) - draft).abs() < 1e-10, "{label}");
        }
    }

    // 5. End-loaded waterplane
    let el = make_end_loaded_tris(10.0, 9);
    let el_buf = pack_tris(&rt, &el);
    for (label, lcg, my_ext, th0) in [
        ("end-loaded T=1.0 sym", 5.00, 0.0, 0.1),
        ("end-loaded T=1.0 trim", 4.70, 0.5, 0.0),
    ] {
        let (tvol, _) = eval_mesh_hydro_ref(&el, [0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);
        let pose0 = pack_pose([lcg, 0.0, 0.8 - 0.5], [lcg, 0.0, 0.8], quat_pitch_y(th0));
        let out = kernels
            .hydro_mesh_eq_2dof(&el_buf, pose0, tvol, my_ext)
            .unwrap_or_else(|e| panic!("{label}: {e}"));
        let (r_vol, r_mom) = physical_residuals(&el, out.pose, tvol, my_ext);
        assert!(r_vol.abs() / tvol < 1e-11 && r_mom.abs() / (tvol * hull_len) < 1e-11, "{label}");
    }
}

#[test]
fn hydro_gz_curve_stability_and_fault_guards() {
    let rt = Runtime::new(Backend::Cpu).expect("CPU runtime");
    let kernels = HydrostaticsKernels::new(&rt).expect("HydrostaticsKernels");

    let box_tris = make_box_tris(-3.0, 3.0, -1.0, 1.0, -0.5, 0.5);
    let box_buf = pack_tris(&rt, &box_tris);
    let heels = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5];
    let heels_buf = rt.buffer_from_slice(&heels).expect("heels buf");
    let base_pose = pack_pose([0.2, 0.0, 0.0], [0.2, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]);

    // 1. Valid bracketed box barge GZ & stability
    let out_gz = kernels
        .hydro_mesh_gz_curve(&box_buf, base_pose, &heels_buf, 6.0)
        .expect("valid box GZ curve");
    let out_st = kernels
        .hydro_mesh_stability(&box_buf, base_pose, &heels_buf, 6.0)
        .expect("valid box stability");
    let mut max_rv = 0.0_f64;
    let mut max_rm = 0.0_f64;
    for pt in out_gz.as_slice() {
        let (rv, rm) = physical_residuals(&box_tris, pt.pose, 6.0, 0.0);
        max_rv = max_rv.max(rv.abs());
        max_rm = max_rm.max(rm.abs());
    }
    assert!(max_rv < 1e-8 && max_rm < 1e-8, "residuals ({max_rv:.2e}, {max_rm:.2e})");
    assert!(out_st.maxGz > 0.0 && out_st.gmT0 > 0.0 && out_st.avs > 0.0);

    // 2. Unreachable target volume (> V_max or <= 0) must set FAULT_ASSERT (0x10)
    fn assert_fault<T: std::fmt::Debug>(label: &str, res: Result<T, LamError>) {
        match res {
            Err(LamError::KernelFault { bits, .. }) => {
                assert_ne!(
                    bits.0 & FAULT_ASSERT,
                    0,
                    "{label}: expected FAULT_ASSERT (0x10), got 0x{:x}",
                    bits.0
                );
            }
            other => panic!("{label}: expected KernelFault(FAULT_ASSERT), got {other:?}"),
        }
    }
    for (label, bad_vol) in [("targetVol > V_max (15.0)", 15.0), ("targetVol <= 0 (-1.0)", -1.0)] {
        assert_fault(
            &format!("{label} eq"),
            kernels.hydro_mesh_eq_2dof(&box_buf, base_pose, bad_vol, 0.0),
        );
        assert_fault(
            &format!("{label} gz"),
            kernels.hydro_mesh_gz_curve(&box_buf, base_pose, &heels_buf, bad_vol),
        );
        assert_fault(
            &format!("{label} stab"),
            kernels.hydro_mesh_stability(&box_buf, base_pose, &heels_buf, bad_vol),
        );
    }

    // 3. Inverted-winding mesh (volTotal < 0) must set FAULT_ASSERT (0x10)
    let inv_box: Vec<Tri3> = box_tris.iter().map(|&[a, b, c]| [a, c, b]).collect();
    let inv_buf = pack_tris(&rt, &inv_box);
    assert_fault(
        "inverted-winding mesh eq",
        kernels.hydro_mesh_eq_2dof(&inv_buf, base_pose, 6.0, 0.0),
    );
}

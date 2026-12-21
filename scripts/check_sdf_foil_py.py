#!/usr/bin/env python3
"""Checks the Python H105 section distance (`scripts/sdf_foil_py.py`) that `stdlib/sdf_foil.lam` mirrors.

1. The port reproduces Chine's H105 contours (`lam_sdf_foil/h105_section_ref.json`, copied from
   Chine `Tests/ChineTests/Fixtures/h105_section.json`).
2. Jet derivatives agree with finite differences; curvature is continuous through the leading edge.
3. The reference distance is exact at known offsets and its sign agrees with ray casting.
4. The kernel algorithm (per side, 10 trust-region Newton steps from the nearest 2 of 4 samples) meets the brick
   contract against the reference, near the section, out to 50 chords and around the evolute (where several
   local feet compete), and its foot residual stays far inside the `.solves` tolerance `FoilFootTol` (1e-5)
   everywhere (100x margin), so the lam kernel never raises FAULT_NOCONVERGE.
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sdf_foil_py import (  # noqa: E402
    Foil3D,
    H105,
    J,
    csg_can_skip_chi_py,
    eval_two_level_craft_py,
    foot_residual,
    quat_to_rot_transpose_py,
    sdf_kernel,
    sdf_reference,
    smoothstep_chi_py,
)
from sdf_brick_py import build_two_level_brick_py  # noqa: E402

FOOT_TOL = 1e-5  # `FoilFootTol` in stdlib/sdf_foil.lam

FIX = os.path.join(ROOT, "lam_sdf_foil", "h105_section_ref.json")
ref = json.load(open(FIX))

# 1. Port matches the Swift/Python fixture contours.
for name, sec, n in [("baseline_n16", H105(), 16),
                     ("morphed_t010_c025_n12", H105(thickness=0.10, camber=0.025), 12)]:
    c = sec.contour(n)
    e = max(np.max(np.abs(c[:, 0] - ref[name]["x"])), np.max(np.abs(c[:, 1] - ref[name]["z"])))
    print(f"fixture {name}: max diff {e:.2e}")
    assert e < 1e-12

# 2. Jets agree with finite differences, including through the leading edge.
sec = H105()
for u in [-0.9, -0.3, -1e-3, 1e-3, 0.2, 0.7, 0.99]:  # u = 0 has a z'' jump
    x, z = sec.P(J(u, 1, 0))
    h = 1e-5
    xp, zp = sec.P(u + h); xm, zm = sec.P(u - h)
    fd = ((xp - xm) / (2 * h), (zp - zm) / (2 * h))
    assert abs(x.d - fd[0]) < 1e-6 and abs(z.d - fd[1]) < 1e-6, (u, x.d, fd)
print("jets vs FD ok")

# Curvature either side of the LE (claim: continuous; only the third derivative jumps).
def curv(u):
    x, z = sec.P(J(u, 1, 0))
    return (x.d * z.dd - z.d * x.dd) / (x.d ** 2 + z.d ** 2) ** 1.5
print(f"curvature at LE: left {curv(-1e-7):.4f}  right {curv(1e-7):.4f}  1/rLE = {-1/ref['scalars']['eff_rle_baseline']:.4f}")

def winding_inside(poly, q):
    x, z = poly[:, 0], poly[:, 1]
    x2, z2 = np.roll(x, -1), np.roll(z, -1)
    cond = ((z > q[1]) != (z2 > q[1])) & (q[0] < (x2 - x) * (q[1] - z) / (z2 - z + 1e-300) + x)
    return np.count_nonzero(cond) % 2 == 1

SECTIONS = {
    "baseline": H105(),
    "thick18_camber4": H105(thickness=0.18, camber=0.04, xCamber=0.75),
    "thin08": H105(thickness=0.08, camber=0.01),
    "symmetric12": H105(thickness=0.12, camber=0.0),
    "te_thick_1pct": H105(thickness=0.12, teThickness=0.01),
    "morphed_full": H105(thickness=0.11, xThickness=0.41, camber=0.022, xCamber=0.61, leRadius=0.0052,
                         teWedgeAngleDeg=11.0, leCamberAngleDeg=3.5, teCamberAngleDeg=-5.5),
    # Zero, positive and reflex TE camber: the aft lower surface is concave, so points below it can lie beyond
    # its centre of curvature, where the distance has several local minima.
    "te_camber0": H105(teCamberAngleDeg=0.0),
    "te_camber2": H105(teCamberAngleDeg=2.0),
    "reflex": H105(thickness=0.12, camber=0.02, leCamberAngleDeg=-5.0, teCamberAngleDeg=5.0),
    "reflex_thin": H105(thickness=0.08, camber=0.02, leCamberAngleDeg=-5.0, teCamberAngleDeg=8.0),
}


def evolute_points(sec, rng, n):
    """Points 0.7x to 2x of the way out to the centre of curvature of concave stretches."""
    out = []
    for u in rng.uniform(-0.999, 0.999, n):
        x, z = sec.P(J(u, 1, 0))
        l = math.hypot(x.d, z.d)
        k_out = (z.d * x.dd - x.d * z.dd) / l ** 3  # curvature against the outward normal (-z', x')
        if k_out >= 0 or -1 / k_out > 60:
            continue
        r = -1 / k_out
        for f in rng.uniform(0.7, 2.0, 3):
            out.append((x.v - f * r * z.d / l, z.v + f * r * x.d / l))
    return out

rng = np.random.default_rng(1)
ok = True
for name, sec in SECTIONS.items():
    uu = np.linspace(-1, 1, 20001)
    poly = np.array([sec.P(u) for u in uu])
    rle = 0.004  # conservative, below every section's LE radius

    # 3. Known distances: q = P(u) + delta * n(u), |delta| below the local radius of curvature.
    errs = []
    for u in rng.uniform(-0.98, 0.98, 300):
        x, z = sec.P(J(u, 1, 0))
        l = math.hypot(x.d, z.d)
        n = (-z.d / l, x.d / l)
        d = rng.uniform(-0.5, 1.0) * rle
        q = (x.v + d * n[0], z.v + d * n[1])
        errs.append(abs(sdf_reference(sec, q)[0] - d))
    print(f"\n[{name}] reference vs known offsets: max err {max(errs):.2e}")
    ok &= max(errs) < 1e-10

    # 4. Grid around the section: reference sign vs ray casting, kernel vs reference.
    qs = np.column_stack([rng.uniform(-0.15, 1.15, 3000), rng.uniform(-0.2, 0.25, 3000)])
    # plus points concentrated near the surface
    near = []
    for u in rng.uniform(-1, 1, 1500):
        x, z = sec.P(u)
        near.append((x + rng.normal(0, 0.01), z + rng.normal(0, 0.01)))
    # plus the far field: a box out to a few chords and a ring out to 50 chords
    box = np.column_stack([rng.uniform(-3, 4, 800), rng.uniform(-3, 3, 800)])
    ang, rad = rng.uniform(0, 2 * math.pi, 400), rng.uniform(5, 50, 400)
    ring = np.column_stack([0.5 + rad * np.cos(ang), rad * np.sin(ang)])
    # and the reviews' points (camber-line start, TE 2-cycles, Gauss-Newton crawl below a concave aft surface)
    extra = np.array([(0.934, -1.356), (0.966, -1.049), (2.63, -23.73), (1.002, -2.022), (0.990, -1.988),
                      (1.2049, -4.8544), (1.3135, -6.2019), (1.0675, -3.5282), (0.8895, -2.0569),
                      (0.8822, -1.9590), (1.7287, -18.7969), (0.0, 0.0), (1.0, 0.0)])
    ev = evolute_points(sec, rng, 300)
    qs = np.vstack([qs, np.array(near), box, ring, extra] + ([np.array(ev)] if ev else []))
    R = np.array([sdf_reference(sec, q)[0] for q in qs])
    sign_bad = sum((R[i] < 0) != winding_inside(poly, q) for i, q in enumerate(qs) if abs(R[i]) > 1e-9)
    print(f"  reference sign disagreements with ray casting: {sign_bad} / {len(qs)}")
    ok &= sign_bad == 0
    band = np.abs(R) < 0.05
    for seeds, steps, starts in [(4, 10, 1), (4, 10, 2)]:
        out = [sdf_kernel(sec, q, seeds, steps, starts) for q in qs]
        K = np.array([o[0] for o in out])
        res = max(abs(foot_residual(sec, q, o[2])) for q, o in zip(qs, out))
        e = np.abs(K - R)
        rel = (e[~band] / np.abs(R[~band])).max()
        flips = int(((np.sign(K) != np.sign(R)) & (np.abs(R) > 1e-12)).sum())
        print(f"  kernel {seeds} seeds, {steps} steps, {starts} start(s): foot residual {res:.1e}, band max err {e[band].max():.1e}, "
              f"outside max rel err {rel:.1e}, sign flips {flips}")
    # Defaults (4 seeds, 10 steps, 2 starts) must meet the brick contract: exact in the band (1e-7 chord), within 1e-5
    # outside, never a wrong sign, and the foot residual 100x inside the `.solves` tolerance (F32 rounding adds
    # ~1e-6).
    ok &= e[band].max() < 1e-7 and rel < 1e-5 and flips == 0 and res < 1e-2 * FOOT_TOL

# 5. 3D finite-span foil planform, Sampson unit-gradient check, OBB lower bound & bit-identical CSG skip.
print("\n--- 3D Finite-Span Foil, OBB Early-Out & Hybrid Brick+Foil CSG Checks ---")
q_roll_m90 = (math.cos(-0.25 * math.pi), math.sin(-0.25 * math.pi), 0.0, 0.0)
q_roll_30 = (math.cos(0.5 * math.radians(30.0)), math.sin(0.5 * math.radians(30.0)), 0.0, 0.0)
q_pitch_5 = (math.cos(0.5 * math.radians(5.0)), 0.0, math.sin(0.5 * math.radians(5.0)), 0.0)

foils_3d = {
    "mirrored_swept_main_foil": Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.025),
        span_min=0.0, span_max=0.65,
        chord_root=0.28, chord_tip=0.16,
        sweep_tip=0.18, dihedral_tip=0.09,
        twist_root=math.radians(3.5), twist_tip=math.radians(-1.5),
        d_thickness_tip=-0.02, d_camber_tip=-0.008,
        tip_radius=0.006, cap_min=False,
        mount_origin=(0.10, 0.0, -0.45), mount_quat=(1.0, 0.0, 0.0, 0.0),
        sym_axis=1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.03, active=True,
    ),
    "canted_v_foil_open_root": Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.02),
        span_min=0.0, span_max=0.55,
        chord_root=0.22, chord_tip=0.14,
        sweep_tip=0.10, dihedral_tip=0.0,
        twist_root=math.radians(2.0), twist_tip=math.radians(-1.0),
        d_thickness_tip=-0.02, d_camber_tip=-0.005,
        tip_radius=0.005, cap_min=False,
        mount_origin=(0.05, 0.0, -0.35), mount_quat=q_roll_30,
        sym_axis=1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.03, active=True,
    ),
    "vertical_t_strut": Foil3D(
        section_kwargs=dict(thickness=0.12, camber=0.0, teThickness=0.004),
        span_min=0.0, span_max=0.50,
        chord_root=0.22, chord_tip=0.18,
        sweep_tip=0.04, dihedral_tip=0.0,
        twist_root=0.0, twist_tip=0.0,
        tip_radius=0.004, cap_min=True,
        mount_origin=(0.12, 0.0, 0.02), mount_quat=q_roll_m90,
        sym_axis=-1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.025, active=True,
    ),
    "extreme_sweep_twist": Foil3D(
        section_kwargs=dict(thickness=0.16, camber=0.035, leCamberAngleDeg=-4.0, teCamberAngleDeg=5.0),
        span_min=-0.35, span_max=0.45,
        chord_root=0.32, chord_tip=0.12,
        sweep_tip=0.42, dihedral_tip=-0.18,
        twist_root=math.radians(12.0), twist_tip=math.radians(-10.0),
        d_thickness_tip=-0.05, d_camber_tip=-0.02,
        tip_radius=0.005, cap_min=True,
        mount_origin=(-0.2, 0.1, -0.3), mount_quat=q_pitch_5,
        sym_axis=-1, sym_value=0.0, demi_off=0.0, csg_op=1, smooth_k=0.04, active=True,
    ),
}

rot_t_id = quat_to_rot_transpose_py((1.0, 0.0, 0.0, 0.0))
for fname, foil in foils_3d.items():
    # (a) Conservative OBB bound: dBoxScaled <= phi_foil everywhere outside the OBB (2,000 pts near + far).
    pts_near = rng.uniform([-0.8, -1.0, -1.0], [1.2, 1.0, 0.4], (1500, 3))
    pts_far = rng.uniform([-12.0, -12.0, -12.0], [12.0, 12.0, 12.0], (500, 3))
    pts_all = np.vstack([pts_near, pts_far])
    violations = 0
    worst_gap = 0.0
    skipped = 0
    for p in pts_all:
        pt = (float(p[0]), float(p[1]), float(p[2]))
        d_box = foil.box_dist_body(pt)
        if d_box > 0.0:
            skipped += 1
            phi, _ = foil.eval_body(rot_t_id, pt)
            if d_box > phi + 1e-12:
                violations += 1
                worst_gap = max(worst_gap, d_box - phi)
    # (b) Surface unit-gradient AND analytic-grad vs central-FD check on exact surface points (phi == 0).
    # Verifies Sampson normalization (|grad_fd| == 1) and analytical gradWorld (including dThick/dCamb morph).
    h_fd = 1e-6
    surf_gnorms = []
    fd_grad_errs = []
    fd_norm_errs = []
    mount_rot_t = quat_to_rot_transpose_py(foil.mount_quat)
    for s_val in (0.25, 0.50, 0.75):
        y_f = foil.span_min + s_val * (foil.span_max - foil.span_min)
        c_s = foil.chord_root + s_val * (foil.chord_tip - foil.chord_root)
        a_s = foil.twist_root + s_val * (foil.twist_tip - foil.twist_root)
        x_piv = s_val * foil.sweep_tip + 0.25 * c_s
        z_piv = s_val * foil.dihedral_tip
        sec_kw = dict(foil.section_kwargs)
        sec_kw["thickness"] = sec_kw.get("thickness", 0.125780798001186) + s_val * foil.d_thickness_tip
        sec_kw["camber"] = sec_kw.get("camber", 0.016827654576420) + s_val * foil.d_camber_tip
        sec_s = H105(**sec_kw)
        ca, sa = math.cos(a_s), math.sin(a_s)
        for u_val in (-0.65, 0.55):
            ux, uz = sec_s.P(u_val)
            dxs = (ux - 0.25) * c_s
            dzs = uz * c_s
            p_f = (x_piv + dxs * ca + dzs * sa, y_f, z_piv - dxs * sa + dzs * ca)
            # Invert mount transform: b_fold = mount_origin + R_mount * p_f
            p_b = (
                foil.mount_origin[0] + mount_rot_t[0][0] * p_f[0] + mount_rot_t[1][0] * p_f[1] + mount_rot_t[2][0] * p_f[2],
                foil.mount_origin[1] + mount_rot_t[0][1] * p_f[0] + mount_rot_t[1][1] * p_f[1] + mount_rot_t[2][1] * p_f[2],
                foil.mount_origin[2] + mount_rot_t[0][2] * p_f[0] + mount_rot_t[1][2] * p_f[1] + mount_rot_t[2][2] * p_f[2],
            )
            if foil.sym_axis == 1 and p_b[1] <= foil.sym_value + 0.02:
                continue
            phi0, g0 = foil.eval_body(rot_t_id, p_b)
            assert abs(phi0) < 1e-12, f"{fname}: expected surface phi=0, got {phi0}"
            surf_gnorms.append(math.sqrt(g0[0] ** 2 + g0[1] ** 2 + g0[2] ** 2))
            g_fd = []
            for ax in range(3):
                pp = list(p_b); pm = list(p_b)
                pp[ax] += h_fd; pm[ax] -= h_fd
                g_fd.append((foil.eval_body(rot_t_id, tuple(pp))[0] - foil.eval_body(rot_t_id, tuple(pm))[0]) / (2.0 * h_fd))
            fd_grad_errs.append(max(abs(g0[k] - g_fd[k]) for k in range(3)))
            fd_norm_errs.append(abs(math.sqrt(sum(v * v for v in g_fd)) - 1.0))
    gn_err = max((abs(v - 1.0) for v in surf_gnorms), default=0.0)
    fd_err = max(fd_grad_errs, default=0.0)
    fdn_err = max(fd_norm_errs, default=0.0)
    print(
        f"[{fname}] OBB violations: {violations}/{skipped} (worst {worst_gap:.2e}), "
        f"|g|-1: {gn_err:.2e}, |g - g_fd|: {fd_err:.2e}, |g_fd|-1: {fdn_err:.2e}"
    )
    ok &= violations == 0 and gn_err < 1e-12 and fd_err < 1e-6 and fdn_err < 1e-6

# (c) Symmetry-plane root continuity on mirrored centerline half-wing (`capMin = False`).
mf = foils_3d["mirrored_swept_main_foil"]
phi_root, _ = mf.eval_body(rot_t_id, (0.20, 0.0, -0.45))
print(f"[mirrored_root] phi at root interior (y=0): {phi_root:.6f} (must be < -0.01)")
ok &= phi_root < -0.01

# (d) Hybrid TwoLevelBrick + Analytic Foils CSG (including canted open-root V-foil): verify bit-identical OBB skip!
hull_brick = build_two_level_brick_py(
    exact_fn=lambda x, y, z: math.hypot(x / 1.0, math.hypot(y / 0.22, (z - 0.05) / 0.16)) - 0.45,
    fine_dims=(6, 4, 4), fine_origin=(-0.6, 0.0, -0.25), fine_spacing=(0.24, 0.12, 0.14),
    coarse_dims=(4, 4, 4), coarse_origin=(-1.2, 0.0, -0.6), coarse_spacing=(0.8, 0.4, 0.4),
    block_size=2, band=0.15, sym_axis=1, sym_value=0.0,
)
craft_foils = [foils_3d["mirrored_swept_main_foil"], foils_3d["canted_v_foil_open_root"], foils_3d["vertical_t_strut"]]
max_skip_diff = 0.0
for p in rng.uniform([-1.0, -1.0, -1.0], [1.5, 1.0, 0.5], (250, 3)):
    pt = (float(p[0]), float(p[1]), float(p[2]))
    a = eval_two_level_craft_py(hull_brick, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0, craft_foils, pt, use_obb_skip=True)
    b = eval_two_level_craft_py(hull_brick, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), 0.0, craft_foils, pt, use_obb_skip=False)
    max_skip_diff = max(max_skip_diff, abs(a[0] - b[0]), max(abs(a[1][k] - b[1][k]) for k in range(3)))
print(f"[hybrid_craft_csg] OBB skip vs full eval max diff: {max_skip_diff:.2e}")
ok &= max_skip_diff == 0.0

print("\nALL OK" if ok else "\nFAILURES")
sys.exit(0 if ok else 1)

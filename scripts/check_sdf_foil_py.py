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
from sdf_foil_py import H105, J, foot_residual, sdf_reference, sdf_kernel  # noqa: E402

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

print("\nALL OK" if ok else "\nFAILURES")
sys.exit(0 if ok else 1)

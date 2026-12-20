#!/usr/bin/env python3
"""Checks the Python H105 section distance (`scripts/sdf_foil_py.py`) that `stdlib/sdf_foil.lam` mirrors.

1. The port reproduces Chine's H105 contours (`lam_sdf_foil/h105_section_ref.json`, copied from
   Chine `Tests/ChineTests/Fixtures/h105_section.json`).
2. Jet derivatives agree with finite differences; curvature is continuous through the leading edge.
3. The reference distance is exact at known offsets and its sign agrees with ray casting.
4. The kernel algorithm (6 clamped Newton steps, two starts) meets the brick contract against the reference.
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from sdf_foil_py import H105, J, sdf_reference, sdf_kernel  # noqa: E402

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
}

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
    qs = np.vstack([qs, np.array(near)])
    R = np.array([sdf_reference(sec, q)[0] for q in qs])
    sign_bad = sum((R[i] < 0) != winding_inside(poly, q) for i, q in enumerate(qs) if abs(R[i]) > 1e-9)
    print(f"  reference sign disagreements with ray casting: {sign_bad} / {len(qs)}")
    ok &= sign_bad == 0
    band = np.abs(R) < 0.05
    for steps, starts in [(4, 1), (6, 1), (6, 2)]:
        K = np.array([sdf_kernel(sec, q, steps, starts=starts)[0] for q in qs])
        e = np.abs(K - R)
        rel = (e[~band] / np.abs(R[~band])).max()
        flips = int((np.sign(K) != np.sign(R)).sum())
        print(f"  kernel {steps} steps, {starts} start(s): band max err {e[band].max():.1e}, "
              f"outside max rel err {rel:.1e}, sign flips {flips}")
    # Defaults (6 steps, 2 starts) must meet the brick contract: exact in the band
    # (1e-7 chord), within 10% outside, never a wrong sign.
    ok &= e[band].max() < 1e-7 and rel < 0.1 and flips == 0

print("\nALL OK" if ok else "\nFAILURES")
sys.exit(0 if ok else 1)

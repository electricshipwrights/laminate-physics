# Archived Solvers

These solver packages are preserved for historical reference but have been superseded by stronger active pipelines in the repository and removed from `//:studio_lamps`, CI, the solver feature matrix (`docs/SOLVERS.md`, `docs/solvers.html`), and the main validation dashboard (`docs/validation.html`).

- **`archive/lam_urans`** — Single-phase 3D HRR-D3Q19 LBM + SA-noft2 URANS. Superseded by `lam_les` (faster, DNS-validated 3D TGV, tighter tip-vortex wakes, higher SDF foil `L/D`) and `lam_interfoam` SDF + Menter (2003) `k-ω SST` (EFD-validated 2D/3D viscous hydrofoils and hulls).
- **`archive/lam_wave_ib`** — Linearized Dawson free-surface 3D SDF cut-cell potential solver (`nx ≤ 512`). Superseded by `lam_hullwave` (faster, nonlinear free surface, 6-DOF, dry-transom BC, WLS, VLM foils) and `lam_hullwave/hullwave_grad{,_2dof}.lay` (differentiable nonlinear 0/2-DOF `@grad` shape optimization without 20–38% upwind damping).
- **`archive/lam_rankine`** — Linearized Dawson free-surface panel BEM (`r1..r5`). Superseded by `lam_hullwave` + `hullwave_grad{,_2dof}.lay` (nonlinear free surface directly on CAD/SDF bricks without surface-panel meshing, better Wigley/CAD EFD, no `Fn ≥ 0.45` trim/sinkage breakdown).

`archive/` is listed in `.bazelignore` so Bazel `//...` ignores these packages cleanly.

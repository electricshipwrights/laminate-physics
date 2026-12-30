# Archived Solvers

These solver packages are preserved for historical reference but have been superseded by stronger active pipelines in the repository and removed from `//:studio_lamps`, CI, the solver feature matrix (`docs/SOLVERS.md`, `docs/solvers.html`), and the main validation dashboard (`docs/validation.html`).

- **`archive/lam_urans`** — Single-phase 3D HRR-D3Q19 LBM + SA-noft2 URANS. Superseded by `lam_les` (faster, DNS-validated 3D TGV, tighter tip-vortex wakes, higher SDF foil `L/D`) and `lam_interfoam` SDF + Menter (2003) `k-ω SST` (EFD-validated 2D/3D viscous hydrofoils and hulls).
- **`archive/lam_wave_ib`** — Linearized Dawson free-surface 3D SDF cut-cell potential solver (`nx ≤ 512`). Superseded by `lam_hullwave` (faster, nonlinear free surface, 6-DOF, dry-transom BC, WLS, VLM foils) and `lam_hullwave/hullwave_grad{,_2dof}.lay` (differentiable nonlinear 0/2-DOF `@grad` shape optimization without 20–38% upwind damping).
- **`archive/lam_rankine`** — Linearized Dawson free-surface panel BEM (`r1..r5`). Superseded by `lam_hullwave` + `hullwave_grad{,_2dof}.lay` (nonlinear free surface directly on CAD/SDF bricks without surface-panel meshing, better Wigley/CAD EFD, no `Fn ≥ 0.45` trim/sinkage breakdown).
- **`archive/lam_kochin`** — Linearized thin-ship (Michell/Havelock) far-field wave resistance and Kelvin wake (`k1..k5`). Superseded by `lam_hullwave` (fast GPU 3D nonlinear free surface, free 2-DOF sinkage+trim, wet-to-dry transom BC, catamaran tunnel guard, without thin-ship 2–5× breakdown on full/wide hulls).
- **`archive/lam_ad`** — Reverse-mode `@grad` thin-ship mesh-vertex wave drag (`kochin_ad.lay`, `ad0..ad2`, `kochinMeshRw`). Superseded by `lam_hullwave/hullwave_grad{,_2dof,_foiling}.lay` + `lam_cad/hull_cad.lay` (end-to-end `@grad` nonlinear 2-DOF hull & foiling co-design with AP214 STEP export).
- **`archive/lam_froude`** (and **`archive/stdlib/panels.{lam,lay}`**) — Katz–Plotkin / Morino 1-image and 4-image quad panel & trailing-wake influence matrix assembly kernels (`froude.{lam,lay}`, `froude_stage1.{lam,lay}`, plus shared panel quadrature/reflection library `stdlib/panels.{lam,lay}`). Not a standalone flow solver; superseded by SDF-brick `lam_hullwave` (3D nonlinear σ-grid potential flow without surface-panel meshing) and `lam_hullwave` VLM (`hullwave_vlm*`, `prop_vlm_grad`) for lifting foils and propellers.

`archive/` is listed in `.bazelignore` so Bazel `//...` ignores these packages cleanly.

## Archived Standalone Scripts (`archive/scripts/`)

Standalone fixture generators and render exporters belonging solely to archived solvers have also been moved here:

- `archive/scripts/gen_froude_problems.py`
- `archive/scripts/gen_froude_stage1_problems.py`
- `archive/scripts/gen_lam_ad.py`
- `archive/scripts/gen_lam_kochin.py`
- `archive/scripts/gen_lam_rankine.py`
- `archive/scripts/gen_lam_urans.py`
- `archive/scripts/gen_lam_wave_ib.py`
- `archive/scripts/export_wave_ib_render_fields.py`
- `archive/scripts/optimize_hull_ad.py`
- `archive/scripts/verify_stage1_g7.py`

*(Validation helpers `scripts/validate_kelvin_wake.py`, `scripts/validate_rankine_m2.py`, `scripts/validate_wave_ib.py`, and `scripts/run_urans_hydrofoil.py` remain in `scripts/` for now because active multi-solver literature/tandem-wake scripts import utility functions from them.)*

## Superseded Internal Kernels Still in Active `.lay` Files

A few legacy kernels remain in `lam_interfoam/interfoam.lay`, `lam_seakeeping/seakeeping.lay`, and `lam_vof/vof3d.lay` solely as golden parity oracles or historical regression baselines (annotated inline with `// LEGACY / PREFER` comments and documented in [`AGENTS.md`](../AGENTS.md) and [`docs/SOLVERS.md`](../docs/SOLVERS.md#7-superseded-solvers--internal-kernels-do-not-use-for-new-work)):

- **Jacobi Poisson** (`if4_prgh_poisson`, `if4_sdf_prgh_poisson`, `sk4_prgh_poisson`) → prefer `*_prgh_mg` or `*_prgh_poisson_pcg` (and stretched `if4_sdf_stretched_prgh_{mg,poisson_pcg}`, `sk4_stretched_prgh_{mg,poisson_pcg}`).
- **Split-step CICSAM–MULES / algebraic MULES** (`if1a/if1b_*cicsam*`, `sk1a/sk1b_cicsam*`, `vof1/vof2_mules*`) → prefer consistent Geometric MYC-PLIC (`if1_plic_advect`, `if1_sdf_stretched_plic_advect`, `sk1_{stretched_,}plic_advect`, `if5_sdf_{stretched_,}plic_vof_vel_step`, `vof4_plic_xyz`/`vof4_plic_zyx`) or coupled `if5_*vof_vel_step` / `sk5_{stretched_,}vof_vel_step`.
- **Whole-cell block-mask `lam_interfoam`** (`if1..if6`) on curved hulls/foils → prefer sharp GCIBM SDF (`if0_sdf..if6_sdf` and rectilinear stretched `if0..if6_sdf_stretched_*`).
- **Single-level dense SDF brick init** (`sk0_sdf_brick_{hull,craft}`) → prefer format-v2 two-level (`sk0_sdf_two_level_{hull,craft}` and stretched `sk0_sdf_stretched_two_level_hull`).
- **SA turbulence predictors** (`if2_sdf_mom_sa_predict`, `sk2_mom_sa_predict`) on irregular seas / separating foils → prefer Menter `k-ω SST` (`if2_sdf_mom_sst_predict`, `if2_sdf_stretched_mom_sst_predict`, `sk2_mom_sst_predict`, `sk2_stretched_mom_sst_predict`) and, for moving curved hulls on stretched grids, Stage-2 Hybrid (`sk2_stretched_mom_sst_hybrid_predict` paired with `sk6_stretched_forces_moments_hybrid`).

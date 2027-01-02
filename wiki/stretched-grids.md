+++
title = "Stretched Grids & Tank Limits"
slug = "stretched-grids"
category = "Methods & Formats"
summary = "Rectilinear stretched cut-cell grids (IfSdfSCell, SkSCell), dual-focus catamaran clustering, and open-water numerical tank confinement limits (W_eff/L, h/L, blockage, Fn_h)."
aliases = ["Tank Size Limits", "Rectilinear Stretched Grids", "Stretched Grids", "check_tank_size"]
nav_order = 4

[infobox]
subtitle = "Domain Sizing & Stretched Meshes"
[[infobox.rows]]
label = "Width limit"
value = "`W_eff / L >= 1.0`"
[[infobox.rows]]
label = "Depth limit"
value = "`h / L >= 0.45`"
[[infobox.rows]]
label = "Blockage limit"
value = "`A_hull / A_tank <= 1.5%`"
[[infobox.rows]]
label = "Depth Froude"
value = "`Fn_h = U / sqrt(g h) <= 0.55`"
[[infobox.rows]]
label = "Stretch ratio"
value = "Smooth geometric expansion `<= 1.16`"
[[infobox.rows]]
label = "Sources"
value = "`crates/lam-cfd/src/interfoam.rs`, `crates/lam-seakeeping/src/stretched_tank.rs`"
+++

Even when a hull sits dozens of grid cells away from every tank boundary, an overly narrow or shallow numerical towing tank can distort open-water resistance by **10–40%** through blockage and shallow-water wave dispersion. Laminate Physics addresses this with two complementary mechanisms: **automated open-water confinement thresholds** (`check_tank_size` in `crates/lam-seakeeping/src/tank_common.rs`) and **rectilinear stretched cut-cell grids** that reach wide, deep open water without inflating cell counts.

## Open-water confinement thresholds

| Metric | Default Limit | Meaning & Empirical Basis |
|---|---|---|
| `W_eff / L` | `>= 1.0` | Effective tank width (`2 * W_fluid` with `symmetry_wall`) over submerged hull length. Keeps width error within `~3%`; narrower tanks (`0.50–0.57`) shift drag by `+6.1%` to `−9.4%`. |
| `h / L` | `>= 0.45` | Water depth over hull length (free-surface runs). Keeps depth error near `~3%`; `h/L = 0.18–0.20` inflates drag by `+13%` to `+46%`. |
| `A_hull / A_tank` | `<= 1.5%` | Max submerged hull section area over wet tank cross-section (`W_fluid * h`), invariant under half-tank reflection. |
| `Fn_h = U / sqrt(g h)` | `<= 0.55` | Depth Froude number. Separates mild finite-depth effects (`Fn_h = 0.50`: `+3.4%`) from the transcritical wave-resistance surge (`Fn_h = 0.78`: `+41.1%`). |

Confined physical experiments where tank walls are intentional (such as [[MARIN Dam Break & LeVeque Swirl|MARIN SPHERIC Test 2]] or shallow wave basins) opt out explicitly via `allow_confined="<reason>"`. Full empirical sweep tables are preserved in [`docs/tank_size_limits.md`](tank_size_limits.md).

## Rectilinear stretched cut-cell grids

Meeting all four open-water limits on a uniform Cartesian grid at hull-resolving spacing inflates domains into millions of cells. Production [[InterFoam VOF]] (`IfSdfSCell`) and [[6-DOF Seakeeping]] (`SkSCell`) runs instead build **rectilinear stretched axes** (`make_stretched_axis` and `StretchedTankGrid::auto_for_brick`), clustering fine cells around the hull and free surface and expanding smoothly (ratio `<= 1.16`) into deep, wide far fields:

- **DARPA SUBOFF (`92×50×50 = 230k` cells):** Cuts blockage from `4.19%` (uniform) to `1.60%` at fewer cells, hitting `+0.9%..+6.3%` vs DTMB EFD across all 3 speeds.
- **Glasgow SWATH 1 & 3 (`96×66×36 = 228k` dual-focus stretched):** Clusters fine spacing independently on both demihulls (`dy_fine = 9.5 mm`, `dz_fine = 14 mm`) while stretching wide/deep to open water (`16/16` runs within 15% of EFD).
- **[[DTMB 5415]] static drift (`120×48×36 = 207k` cells):** Deepens water to `h = 4.02 m` (`T/dz = 7.1`) at identical cell count to uniform grids, raising SIMMAN 2008 targets met from `2/10` to `5/10`.
- **Series 62 planing (`144×32×44 = 203k` cells):** Deepens water from `0.49 m` to `6.01 m` at identical cell count, keeping `Fn_h = 0.210..0.475 < 0.50` across all 5 speeds.
- **12-case transom open-water tank (`128×48×40 = 246k` cells):** Satisfies `W >= 1.5 L` and `Fn_h <= 0.48` at fixed `246k` cells (`11/12` speeds met with `k–ω SST`).
- **Dual-focus catamaran warm-start (`lamx seakeeping multifidelity --demihull-offset`):** Matches stretched VOF water depth *h* directly with [[HullWave]] for zero-drift projection.

## See also

- [[Unified Hydrodynamic Architecture]] — how `IfSdfSCell` and `SkSCell` share `stdlib` operators
- [[GCIBM]] — sharp fluid-side immersed boundaries on stretched cells
- [[InterFoam VOF]] & [[6-DOF Seakeeping]] — solvers built on stretched grids

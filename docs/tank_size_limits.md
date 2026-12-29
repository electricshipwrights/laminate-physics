# Open-Water Numerical Tank Size Limits (`check_tank_size`)

`check_wall_clearance` in [`scripts/lam_sim.py`](../scripts/lam_sim.py) catches bodies that touch a tank wall or sit within 3 grid cells of one, but a tank can still distort open-water resistance by `10–40%` even when every wall is dozens of cells away (Issue `#129`).

`check_tank_size` in [`scripts/lam_sim.py`](../scripts/lam_sim.py) checks four hull-relative confinement metrics directly from an initialized `interfoam` (15-float) or `seakeeping` (17-float) state:

| Metric | Default Limit | Meaning |
|---|---|---|
| `W_eff / L` | `>= 1.0` | Effective fluid tank width divided by submerged body length (`2 * W_fluid` when `symmetry_wall` is `"-y"` or `"+y"`). |
| `h / L` | `>= 0.45` | Water depth divided by submerged body length (free-surface runs only). |
| `A_hull / A_tank` | `<= 1.5%` | Max submerged body transverse cross-section area divided by wet tank cross-section (`W_fluid * h`), invariant under half-tank reflection. |
| `Fn_h = U / sqrt(g h)` | `<= 0.55` | Depth Froude number (free-surface runs with `U > 0`), catching shallow-water / transcritical wave-resistance distortion. |

Runs where walls are part of the case (e.g., MARIN dam break, compact start-up regression tanks, or shallow wave basins) opt out explicitly via `allow_confined="<reason>"`, which silences the `stderr` warning while still returning all computed ratios.

> **Note on measured body length:** Unless `body_length_m` is passed explicitly, `check_tank_size` measures `L` from the `x`-extent of submerged `phi <= 0` cells. On sharp-ended hulls like Wigley at `dx = 4.2 cm`, discrete cell centers stop slightly short of the pointed bow/stern tips (`L_meas ≈ 2.27 m` vs. nominal `2.50 m`), making measured `W/L` and `h/L` about `9%` larger than the nominal-`L` sweep table values below (`0.63 / 0.35` vs. `0.57 / 0.32` for the original Wigley tank; `2.63 / 1.09` vs. `2.39 / 0.99` for `wigley_wide`).

---

## Empirical Basis (Apple M4 Max Metal GPU Sweeps)

All `interFoam` SDF sweeps below used `if0_sdf_two_level_geom` + `if2_sdf_mom_sa_predict` + 12 Poisson sweeps + `if5_sdf_vof_vel_step` (SA turbulence, 1× grids).

### 1. Standard Wigley Hull (`L = 2.5 m, B = 0.25 m, T = 0.156 m`, `dx = 4.2 cm`, settled `3.2–6.4 s` at `Fn = 0.25` and `2.4–4.8 s` at `Fn = 0.35`)

| Case | Grid | `W/L` | `h/L` | Blockage | `Fn_h` (`0.25` / `0.35`) | `C_T` (`Fn = 0.25`) | `Δ` vs. ref | `C_T` (`Fn = 0.35`) | `Δ` vs. ref |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `W2.4_h1.0` (`wigley_wide`) | `171×144×76` | `2.39` | `0.99` | `0.17%` | `0.25` / `0.35` | `0.00517` | ref | `0.00552` | ref |
| `W1.5_h1.0` | `171×90×76` | `1.48` | `0.99` | `0.27%` | `0.25` / `0.35` | `0.00512` | `-1.0%` | `0.00551` | `-0.2%` |
| `W1.0_h1.0` | `171×60×76` | `0.97` | `0.99` | `0.41%` | `0.25` / `0.35` | `0.00532` | `+2.9%` | `0.00546` | `-1.1%` |
| `W0.6_h1.0` | `171×36×76` | `0.57` | `0.99` | `0.70%` | `0.25` / `0.35` | `0.00550` | `+6.4%` | `0.00500` | `-9.4%` |
| `W2.0_h0.50` | `171×120×46` | `1.98` | `0.49` | `0.41%` | `0.36` / `0.50` | `0.00534` | `+3.3%` | `0.00571` | `+3.4%` |
| `W2.0_h0.34` | `171×120×36` | `1.98` | `0.32` | `0.62%` | `0.44` / `0.62` | `0.00563` | `+8.9%` | `0.00610` | `+10.5%` |
| `W2.0_h0.22` | `171×120×29` | `1.98` | `0.20` | `0.99%` | `0.56` / `0.78` | `0.00584` | `+13.0%` | `0.00779` | **`+41.1%`** |
| Original Wigley (`4.7×1.5×1.5 m`, `#81`) | `112×36×36` | `0.57` | `0.32` | `2.2%` | `0.44` / — | `0.00585` | **`+13.2%`** | — | — |

### 2. Hummingbird Catamaran Demihull (`L = 5.488 m, B = 0.370 m, T = 0.241 m`, `dx = 8.0 cm`, `U = 6.0 m/s`, `Fn = 0.818`)

| Case | Grid | `W/L` | `h/L` | Blockage | `Fn_h` | Demihull Drag (N) | `Δ` vs. widest |
|---|---|---:|---:|---:|---:|---:|---:|
| `hb_W1.50_h0.75` | `140×104×64` | `1.49` | `0.74` | `0.23%` | `0.95` | `281.37` | ref |
| `hb_W1.00_h0.50` | `140×70×47` | `0.99` | `0.50` | `0.52%` | `1.16` | `287.28` | `+2.1%` |
| `hb_W1.00_h0.25` | `140×70×30` | `0.99` | `0.25` | `1.04%` | `1.64` | `287.47` | `+2.2%` |
| `hb_orig_W0.51_h0.25` (HB-5) | `140×36×30` | `0.50` | `0.25` | `2.08%` | `1.64` | `298.46` | **`+6.1%`** |

### 3. Fuller Wigley IV (`L = 3.0 m, B = 0.60 m, T = 0.1875 m`, `L/B = 5`, `Fn = 0.20`, `lam_seakeeping/RESULTS.md` §6a)

- `basin164k` (`3.20 × 0.55 m` water, `W/L = 1.07, h/L = 0.18, blockage = 4.4%, Fn_h = 0.47`): `R_T = 8.79 N` (`+46%` above `delft553k`).
- `delft553k` (`4.80 × 1.40 m` water, `W/L = 1.60, h/L = 0.47, blockage = 1.1%, Fn_h = 0.29`): `R_T = 6.02 N` (`1.14×` Journée EFD `5.30 N`).

### Rationale for Thresholds
- **`W_eff / L >= 1.0`**: Keeps width error within `~3%` across Wigley (`Fn = 0.25, 0.35`) and Hummingbird (`Fn = 0.818`); narrower tanks (`0.50–0.57`) shift drag by `+6.1%` to `-9.4%`.
- **`h / L >= 0.45`**: Keeps subcritical depth error near `~3%` (`h/L = 0.47–0.50`) while flagging `h/L = 0.32` (`+8.9%` / `+10.5%`) and `h/L = 0.18–0.20` (`+13%` to `+46%`).
- **`blockage <= 1.5%`**: Catches the original Wigley tank (`2.2%`), HB-5 (`2.1%`), and shallow `basin164k` (`4.4%`) while passing `wigley_wide` (`0.17%`), `delft553k` (`1.1%`), and Hummingbird HB-7 half-tank (`~0.9%`).
- **`Fn_h <= 0.55`**: Separates mild finite-depth effects (`Fn_h = 0.50`: `+3.4%`) from the transcritical drag surge (`Fn_h = 0.62`: `+10.5%`, `Fn_h = 0.78`: `+41.1%`) and flags supercritical high-speed runs (`Fn_h > 1.2`) so callers know the depth regime.

---

## Audit of Existing Validation Runs

| Validation Run | Tank | Status |
|---|---|---|
| `validate_sdf_grid_convergence.py` Study F (stretched wide Wigley `128×64×48`) | `9.9 × 5.04 × 2.8 m` fluid (`h = 2.06 m`) | **PASS** (`W_eff/L = 2.02, h/L = 0.82, blk = 0.25%, Fn_h = 0.275`) |
| `study_sdf_position.py wigley` (`SETTLED_CASES["wigley"]`) | `4.7 × 1.5 × 1.5 m` (`h = 0.80 m`) | **WARNS** as intended (`W/L = 0.57, h/L = 0.32, blk = 2.2%`) |
| `validate_interfoam_sdf.py` Test 3 & Study C (`wigley`) | `4.7 × 1.5 × 1.5 m` (`1.3 s` regression) | **Opt-out** (legacy start-up regression; Study F covers settled wide-tank drag) |
| `validate_interfoam_sdf.py` Test 2 & Studies D/E (`h105`) | `3.84 × 1.92 × 1.92 m` (`h = 1.00 m`) | **Opt-out** (lifting foil + strut benchmark: projected foil blockage & `Fn_h = 0.62`) |
| `validate_hummingbird.py` HB-5 (`interfoam`) | `11.2 × 2.88 × 2.40 m` (`h = 1.44 m`) | **Opt-out** (compact cross-code check, supercritical `Fn_h = 1.64`; `-5.7%` drag shift in `W = 1.5 L, h = 0.75 L`) |
| `validate_hummingbird.py` HB-7 / HB-8 (`seakeeping`, half-tank) | `17.6 × 3.2 × 3.6 m`, `symmetry_wall="-y"` | **Opt-out** (`W_eff/L = 1.09, blk < 1%` pass; supercritical `Fn_h = 1.24` at `6 m/s`) |
| `validate_hummingbird.py` HB-9 (`interfoam`, half-span foil) | `0.90 × 1.08 × 0.72 m`, `symmetry_wall="-y"` | **Opt-out** (single-phase isolated foil box; projected-foil blockage) |
| `run_seakeeping_waves.py --calm-delft` (`delft553k`) | `8.0 × 4.8 × 1.8 m` (`h = 1.40 m`) | **PASS** (`W/L = 1.60, h/L = 0.47, blk = 1.1%, Fn_h = 0.29`) |
| `run_seakeeping_waves.py` / `run_seakeeping_irregular.py` (`basin164k`) | `6.4 × 3.2 × 1.0 m` (`h = 0.55 m`) | **Opt-out** (shallow `0.55 m` 4-wall wave basin; see `--calm-delft` for open-water calm drag) |

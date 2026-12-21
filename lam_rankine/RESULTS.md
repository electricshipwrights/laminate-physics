# Laminate v2 Free-Surface Rankine BEM (`lam_rankine/rankine.lay`) — Phase 2 (M2) Results

Typed `.lay` + `.lam` implementation of the coupled Morino rigid-lid + Dawson linearized Kelvin free-surface Rankine Boundary Element Method (`package hydro.rankine`), built on Laminate v2 Phase 2 (`tabulate2d` → `Buf2D`, `Solver.luSolve`, `Solver.converge`, `F64` / Metal `df64`, analytical `grad` overrides, IFT `@grad`, and Swift 6 Metal bindings).

## Architecture & Kernels (`5` `@grad` Entrypoints)

| Kernel | Signature | Role | GPU Dispatches | Dynamic Dispatches | `L_static` |
|---|---|---|---:|---:|---:|
| `r1_panel_sd_dx` | `[M, N](pts, panels, ySym) -> Buf2D[Complex[F64], M, N]` | Exact F64 Katz–Plotkin rigid-lid streamwise derivatives $(\partial_x B, \partial_x C)$ on $z = z_{\text{fs}}$ (`DualX`, far-field `rho >= 6.5` fast-path + smoothstep blend) | `1` | `1` | `3.85` |
| `r2_build_dawson_block` | `[NF](yGrid, dampW, nx, ny, dx, uInf, grav, centerlineSym) -> Buf[DawsonRow, NF]` | Sparse 6-tap curvilinear 4-point upstream Dawson stencil + $-\frac{dy}{dx}\frac{\partial}{\partial y}$ lateral metric + Rayleigh lateral sponge + inflow radiation BC | `1` | `1` | `262.05` |
| `r3_rankine_fs_solve` | `[NB, NF, M](body, fs, dawson, coupledIdx, uInf, grav, surfaceZ, ySym) -> (mu, sigmaFS, zetaFS)` | Coupled $(N_B + N_F)\times(N_B + N_F)$ Morino + Dawson linear system assembled via `tabulate2d` → `Buf2D` and solved via `Solver.luSolve` | `17` | `18` | `16.80` |
| `r4_rankine_fs_loads` | `[NB, NF, M, NW](body, gradSt, fs, dawson, wlSegs, coupledIdx, uInf, rho, grav, surfaceZ, xRef, ySym) -> RankineForces` | End-to-end Rankine BEM + rigid-lid tare subtraction + Bernoulli dynamic pressure loads $(F_x, F_z, M_y)$ + second-order waterline pressure-lip drag | `23` | `25` | `13.20` |
| `r5_rankine_equilibrium` | `[NB, NF, M, NW](..., kHeave, kPitch, kCross, sink0, trim0) -> (sinkEq, trimEq)` | In-kernel coupled 2-DOF sinkage–trim Rankine equilibrium via `Solver.converge` + `Solver.luSolve` + hoisted static `NF×NF` `aFF` + Implicit Function Theorem `@grad` | `14` | `262` | `177.05` |

Analytical custom `grad` blocks (`fastLn`, `fastAtan2`) eliminate inner Taylor/Horner AD blowup across Katz–Plotkin log/solid-angle edge sums, and checkpointed `grad` blocks (`quadSdF64`, `quadSdDxF64`, `quadSrcPlanarDxF64`, `bodyRigidLidPotF64`, `fsSourcePotF64`, `bodyOnFSDxF64`, `fsSourceDxF64`) keep branch tapes compact across the `rho >= 6.5` far-field fast-path and lazy `ySym` reflection branches.

---

## Backend Parity, AD & Swift 6 Verification

- **4-Backend Parity (`lam check -all -backend all`)**: **5/5** kernels (`r1..r5`) pass across VM, C99 (`-O3 -ffp-contract=off`), `c-emu`, and live Apple Silicon Metal GPU (`df64`) against an independent 64-bit Python/NumPy oracle ([`scripts/gen_lam_rankine.py`](../scripts/gen_lam_rankine.py)).
- **Large-Scale Live Apple Silicon Metal `df64` Parity**:
  - `r3_rankine_fs_solve` (`NB = 224, NF = 864, M = 1,088`, Kelvin 3D wake): **`rel_diff = 8.52e-14`** vs 64-bit C99 (`fault = 0x0`).
  - `r4_rankine_fs_loads` (`NB = 224, NF = 560, M = 784`, Kajitani Wigley): **`dWave rel_diff = 3.76e-14`** vs 64-bit C99 (`fault = 0x0`).
- **Exhaustive G4 Central-FD `@grad` Verification** (`14/14` passed, `0` skipped; `<= 1e-5` median / `<= 1e-4` max):
  - `r1_panel_sd_dx`: `coords = 46`, `med_rel = 6.31e-11`, `max_rel = 4.48e-08`
  - `r2_build_dawson_block`: `coords = 33`, `med_rel = 7.77e-11`, `max_rel = 1.29e-08`
  - `r3_rankine_fs_solve`: `coords = 353`, `med_rel = 3.68e-10`, `max_rel = 2.77e-07`
  - `r4_rankine_fs_loads`: `coords = 629`, `med_rel = 2.14e-09`, `max_rel = 6.28e-06`
  - `r5_rankine_equilibrium`: `coords = 408`, `med_rel = 1.53e-09`, `max_rel = 4.77e-05`
  - `fastLn`: `med_rel = 9.43e-12`, `max_rel = 9.43e-12`; `fastAtan2`: `med_rel = 3.65e-11`, `max_rel = 5.89e-11`
  - Checkpointed BEM `grad` helpers (`quadSdF64`, `bodyRigidLidPotF64`, `fsSourcePotF64`, `quadSdDxF64`, `quadSrcPlanarDxF64`, `bodyOnFSDxF64`, `fsSourceDxF64`): all `med_rel <= 3.49e-10`, `max_rel <= 4.96e-08`.
- **Swift 6 + Apple Metal Bindings (`lam compile -target swift`)**: Emits standalone `RankineKernels.swift` + `rankine.metal` (`828` Metal stage shaders across primal + `.fwd`/`.bwd`/`.vjp` for all 5 kernels, down from `996`) and passes `swiftc -swift-version 6 -typecheck`.

---

## Performance Summary (`#26`)

| Metric / Benchmark | Before (`c352369`) | After (`perf/rankine-opt`) | Delta / Speedup |
|---|---:|---:|---:|
| Corpus `W_dyn_total` (`lam stats`) | `4,385,821.7` | `2,333,774.7` | **`-46.8%`** |
| `r5_rankine_equilibrium` `W_dyn` | `3,906,271.8` | `1,882,082.5` | **`-51.8%`** |
| `r5_rankine_equilibrium` dispatches / DRAM | `600` / `477.8 KB` | `262` / `340.4 KB` | **`-56.3%` / `-28.8%`** |
| Swift/Metal stage shaders | `996` | `828` | **`-16.9%`** |
| Kelvin `r3` (`M=1,088`, C99 `Fn=0.289 / 0.354`) | `1300 / 1200 ms` | `460–500 / 349–388 ms` | **`2.6×–3.4×`** |
| Wigley `r4` (`M=784`, C99 steady `Fn`) | `638–730 ms` | `256–287 ms` | **`2.4×–2.8×`** |
| NPL 4b `r4` (C99 mono / cat) | `186 / 508 ms` | `96–100 / 220–252 ms` | **`1.9× / 2.2×`** |
| Series 64 `r5` (C99 in-kernel equilibrium) | `2995 ms` | `954 ms` | **`3.14×`** |
| Athena `r5` / `r4` (C99) | `4967 / 198 ms` | `1536–2723 / 101–104 ms` | **`1.8×–3.2× / 1.9×`** |

---

## Phase 2 (M2) Literature Validation Scorecard (`scripts/validate_rankine_m2.py`)

`scripts/validate_rankine_m2.py` enforces both the roadmap gates in [`validation/baselines.json`](../validation/baselines.json) (`future_phase_gates.M2_rankine_fs`) and tighter per-point regression bounds (`m2_regression_bounds`), exiting `2` on any regression and `1` on roadmap-gate gaps (or `0` under `--mode regression` when 0 regressions occur). Current C99 measurements against those gates (overall: **FAIL — 16 roadmap gate gaps, 0 regressions**):

| ID | Benchmark | Kernels | M2 Gate (`baselines.json`) | Measured Result (64-bit C99) | Gate Status |
|---|---|---|---|---|---|
| **M2-1** | **Lord Kelvin (1887)** 3D ship-wave dispersion & bow/midship signature (Wigley $L=4\text{ m}$, `M = 1,088`) | `r2`, `r3` | $\lambda$ rel err `<= 3.0%` | $F_n=0.289$: $\lambda = 2.049\text{ m}$ vs $2.099\text{ m}$ (`2.40%`, `PASS`), $z_{\text{bow}}=+28.5\text{ mm}$, $z_{\text{mid}}=-14.0\text{ mm}$; $F_n=0.354$: $\lambda = 3.043\text{ m}$ vs $3.150\text{ m}$ (`3.40%`, `GAP`), $z_{\text{bow}}=+37.4\text{ mm}$, $z_{\text{mid}}=-26.2\text{ mm}$ | **FAIL** (1/2) |
| **M2-2** | **Kajitani et al. (1983) / 17th ITTC** Standard Wigley wave resistance ($L=2.5\text{ m}$, $F_n=0.250\text{–}0.408$, `M = 784`) | `r2`, `r4` | $C_w$ vs EFD `<= 15.0%` / pt | $C_w \times 10^3 = 0.693 \to 2.234$ vs EFD $1.030 \to 2.690$ (`0.673–0.855×` EFD; rel err `32.72%`, `26.46%`, `27.55%`, `23.36%`, `14.51%`, `16.94%`; only $F_n=0.354$ passes), squat $F_z = -13.3 \to -43.3\text{ N}$ | **FAIL** (5/6) |
| **M2-3** | **Lamb (1932) / Duncan (1983)** submerged NACA0012 foil trailing wave train ($h/c = 1.034, U = 0.80\text{ m/s}$) | `r2`, `r3` | $\lambda \le 3.0\%$, amp $\le 10.0\%$ (2D Lamb ref) | $\lambda = 0.4094\text{ m}$ vs exact $0.4101\text{ m}$ (`0.15%`, `PASS`); 3D centerline trailing amplitude $A = 2.207\text{ mm}$ vs 2D infinite-span Lamb integral $3.143\text{ mm}$ (`29.79%`, `GAP` — includes known 3D lateral-spreading offset vs 2D reference) | **FAIL** (amp) |
| **M2-4** | **Molland et al. (1994, Report 71)** Southampton NPL 4b Catamaran multi-block interference $\tau(S/L)$ at $F_n=0.50$ | `r2`, `r4` | $\tau$ vs EFD `<= 10.0%` / pt | Tunnel (`centerlineSym=true`) + outer FS blocks: $\tau(0.2)=1.359$ vs EFD $1.563$ (`13.04%`, `GAP`); $\tau(0.3)=1.396$ vs EFD $1.423$ (`1.91%`, `PASS`); $\tau(0.4)=1.163$ vs EFD $1.285$ (`9.49%`, `PASS`); $\tau(0.5)=1.001$ vs EFD $1.221$ (`18.05%`, `GAP`) | **FAIL** (2/4) |
| **M2-5** | **Jenkins (1984, DTNSRDC-84/024)** R/V Athena Model 5365 hydrostatics & Rankine resistance/trim | `m1`, `m2`, `r4`, `r5` | $C_T$ vs EFD `<= 2.0%` / pt | Hydrostatics `PASS`: $C_{b,\text{mid}}=0.4632$ vs $0.4775$ (`2.99%`), `m2_hull_equilibrium` recovers equilibrium state `(zwl=9.6e-14, theta=2.6e-14, GZ=-2.1e-18)`; $C_T \times 10^3 = 3.106 / 3.735 / 3.599$ vs EFD $4.774 / 4.437 / 4.219$ (`34.95%` / `15.81%` / `14.70%`); bow-up trim `-0.061° -> +0.508° -> +1.139°` vs EFD `+0.069° -> +1.421° -> +2.017°`; `r5` at $F_n=0.28$: `+4.66 mm`, `-0.046°` | **FAIL** (3/3 $C_T$) |
| **M2-6** | **Wellicome et al. (1999, Report 106)** Series 64 Model 5s coupled 2-DOF sinkage–trim equilibrium | `m1`, `m2`, `r4`, `r5` | Trim vs EFD `<= 0.05°` / pt | Coupled `m2` sinkage: `+3.61%` ($0.30$), `-1.14%` ($0.45$), `-9.31%` ($0.60$), `-8.35% T` ($0.80$) vs EFD `+1.80%`, `+6.76%`, `+6.86%`, `+6.03% T` (wrong sign at 3/4 speeds; no recorded sinkage gate, regression-bounded); coupled `m2` trim `-0.068°`, `+0.300°`, `+0.681°`, `+0.583°` vs EFD `+0.499°`, `+1.254°`, `+1.468°`, `+1.684°` (`|dTrim| = 0.567°–1.101°`); in-kernel `r5` at $F_n=0.30$: sink `+1.84% T`, trim `-0.054°` | **FAIL** (4/4 trim) |

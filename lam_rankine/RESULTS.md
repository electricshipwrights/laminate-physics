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

| ID | Benchmark | Kernels | Measured Result (64-bit C99 / Metal `df64`) |
|---|---|---|---|
| **M2-1** | **Lord Kelvin (1887)** 3D ship-wave dispersion & bow/midship signature (Wigley $L=4\text{ m}$, `M = 1,088`) | `r2`, `r3` | $F_n=0.289$: $\lambda = 2.049\text{ m}$ vs $2.099\text{ m}$ (**`2.40%`**), $z_{\text{bow}}=+28.5\text{ mm}$, $z_{\text{mid}}=-14.0\text{ mm}$ (`Metal rel_diff = 7.55e-14`); $F_n=0.354$: $\lambda = 3.043\text{ m}$ vs $3.150\text{ m}$ (`3.40%`), $z_{\text{bow}}=+37.4\text{ mm}$, $z_{\text{mid}}=-26.2\text{ mm}$ |
| **M2-2** | **Kajitani et al. (1983) / 17th ITTC** Standard Wigley wave resistance ($L=2.5\text{ m}$, $F_n=0.250\text{–}0.408$, `M = 784`) | `r2`, `r4` | Captures full hump–hollow $C_w \times 10^3 = 0.693 \to 2.234$ vs EFD $1.030 \to 2.690$ (`0.67–0.86×` bare potential flow, squat $F_z = -13.3 \to -43.3\text{ N}$, `Metal rel_diff = 2.32e-14`) |
| **M2-3** | **Lamb (1932) / Duncan (1983)** submerged NACA0012 foil trailing wave train ($h/c = 1.034, U = 0.80\text{ m/s}$) | `r2`, `r3` | $\lambda = 0.4094\text{ m}$ vs exact $0.4101\text{ m}$ (**`0.15%`**); 3D trailing amplitude $A = 2.207\text{ mm}$ vs 2D infinite-span Lamb integral $3.143\text{ mm}$ |
| **M2-4** | **Molland et al. (1994, Report 71)** Southampton NPL 4b Catamaran multi-block interference $\tau(S/L)$ at $F_n=0.50$ | `r2`, `r4` | Tunnel (`centerlineSym=true`) + outer FS blocks: $\tau(0.2)=1.359$, **$\tau(0.3)=1.396$ vs EFD $1.423$ (`1.91%`)**, **$\tau(0.4)=1.163$ vs EFD $1.285$ (`9.49%`)**, $\tau(0.5)=1.001$ |
| **M2-5** | **Jenkins (1984, DTNSRDC-84/024)** R/V Athena Model 5365 hydrostatics & dynamic trim transition | `m1`, `m2`, `r4`, `r5` | `m2_hull_equilibrium` converges to `(9.6e-14, 2.6e-14)` ($C_{b,\text{mid}}=0.463$ vs $0.478$); bow-up trim rises `-0.023°` ($F_n=0.28$) $\to$ `+0.662°` ($F_n=0.48$) $\to$ `+1.362°` ($F_n=0.65$); `r5` converges at $F_n=0.28$ (`+4.66 mm`, `-0.046°`) |
| **M2-6** | **Wellicome et al. (1999, Report 106)** Series 64 Model 5s coupled 2-DOF sinkage–trim equilibrium | `m1`, `m2`, `r4`, `r5` | In-kernel `r5` at $F_n=0.30$: **`sink = +1.84% T` vs EFD `+1.80% T` (`2.2%`)**; coupled `m2` bow-up trim rises `-0.036°` ($F_n=0.30$) $\to$ `+0.825°` ($F_n=0.60$) |

---
title: Generalized 6-DOF STF Strip-Theory Seakeeping & Spectral Slamming
category: Seakeeping & Free-Surface CFD
summary: Frequency-domain 6-DOF Salvesen-Tuck-Faltinsen strip-theory RAOs, Gerritsma-Beukelman/Maruo added resistance, directional JONSWAP spectra, and Ochi slamming on arbitrary station tables with @grad differentiation.
---

# Generalized 6-DOF STF Strip-Theory Seakeeping & Spectral Slamming (`seakeeping_strip`)

Computes fast linear frequency-domain 6-DOF seakeeping response amplitude operators (RAOs),
phases, 2nd-order added resistance and lateral wave drift, finite-depth directional JONSWAP
spectra, irregular-sea RMS motions, vertical bow acceleration, and Ochi (1964) bow emergence and
slamming probabilities directly on arbitrary hull cross-section tables (`StripStation`). Three of
the four kernels are `@grad`-differentiable (`strip_hydrostatics_f64`, `strip_rao_6dof_f64`,
`strip_spectral_response_f64`), enabling rapid 1,000+-query RAO polar sweeps and hull-station
seakeeping optimization in milliseconds on Metal GPU (`df64`) or C99.

The model is linear potential strip theory with Lewis conformal 2D sectional added mass/damping and
empirical Ikeda bilge/chine viscous roll damping: it does not resolve nonlinear wave steepness,
green-water shipping, or 3D bulbous-bow / transom separation. For 3D nonlinear inviscid waves use
`hullwave` / `hullwave_rk4`; for full 3D viscous two-phase 6-DOF wave-basin CFD use `seakeeping`
or `seakeeping_fsi_grad`.

## Conventions

- **Axes and units.** SI units (`m`, `s`, `kg`, `N`, `rad`, `rad/s`, `deg` where noted), all values
  `f64`. `x < 0` is **forward toward the bow** and `x > 0` is **aft toward the stern** relative to
  midship / CG; `z < 0` is below the calm waterline (`z = 0`).
- **Wave heading `betaRad`.** Encounter heading in radians: `pi` (`180°`) = head seas,
  `3*pi/4` (`135°`) = bow-quartering seas, `pi/2` (`90°`) = beam seas, `0` = following seas.
  Encounter frequency is `omegaE = omega0 + k * cos(pi - betaRad) * u0`.
- **`stations` buffer (`Buf[StripStation, NS]`).** Allocate `alloc_buffer(dtype='f64', length=6*NS)`.
  Six `f64` per hull cross-section: `[x, dx, b, draft, area, zB]`:
  - `x`: longitudinal station coordinate (m; `< 0` forward).
  - `dx`: strip integration weight / spacing (m).
  - `b`: waterline half-beam at the station (`m >= 0`).
  - `draft`: local sectional draft (`m > 0`).
  - `area`: full (port + starboard) submerged cross-sectional area (`m^2`).
  - `zB`: sectional vertical centre of buoyancy relative to the waterline (`m <= 0`).
- **`vessel` (`StripVesselParams`).** JSON object:
  `{"rho", "g", "lengthL", "beamB", "draftT", "kg", "kxx", "kyy", "kzz", "chineFactor", "xBow", "zBowDraft", "vSlamCrit", "uRefDamp"}`.
  `kg` is vertical CG above keel (`z_G = kg - draftT`); `chineFactor` spans `0.0` (round bilge) to
  `0.75` (hard chine) for Ikeda vortex roll damping; `vSlamCrit` is typically `~0.093*sqrt(g*L)`.
- **`hydro` (`StripHydro`).** Returned by `strip_hydrostatics_f64` and passed directly to
  `strip_rao_6dof_f64`:
  `{"vol", "mass", "xB", "zB", "aWp", "xF", "c33", "c35", "c55", "c44", "i44", "i55", "i66"}`.
- **`queries` buffer (`Buf[StripWaveQuery, NF]`).** Allocate `6 * NF` `f64`: per wave condition
  `[omega0, k, betaRad, u0, depthH, omegaMoor]` (`omegaMoor = 0.0` for unrestrained surge/sway/yaw).
- **RAO output (`Buf[StripRaoHit, NF]`).** Pre-allocate `16 * NF` `f64` and pass via `out` to read
  flat: `[omegaE, surgeRao, swayRao, heaveRao, rollRao, pitchRao, yawRao, heavePhaseRad,
  pitchPhaseRad, rollPhaseRad, rawPerA2, sigmaAwX, sigmaAwY, zRelBowRao, vRelBowRao, zBowRao]`.
  Translational RAOs are `|xi| / A`; rotational RAOs (`roll`, `pitch`, `yaw`) are `|theta| / (k * A)`;
  `sigmaAwX` and `sigmaAwY` are normalized by `rho * g * B^2 / L`.
- **Spectrum grids (`strip_jonswap_grid_f64`).** Four `f64` buffers of length `NF` (`omegaGrid`,
  `betaGrid`, `dOmegaGrid`, `dBetaGrid`) plus `params` (`StripSpecParams`:
  `{"hs", "tp", "gamma", "betaMeanRad", "spreadS", "u0", "depthH", "g"}`; `spreadS <= 0` gives a
  long-crested sea). Pre-allocate `6 * NF` `f64` via `out` to read `[omega0, k, betaRad, omegaE,
  sDens, weightE]` per bin; `sum(weightE) == hs^2 / 16` identically.

## Kernels

| Kernel | Use | What it does |
|---|---|---|
| `strip_hydrostatics_f64` | station hydrostatics, `@grad` | Integrates `StripStation[NS]` to return `StripHydro` (`vol`, `mass`, `xB`, `zB`, `aWp`, `xF`, stiffnesses `c33`, `c35`, `c55`, `c44`, and moments of inertia `i44`, `i55`, `i66`). |
| `strip_rao_6dof_f64` | 6-DOF STF RAOs & drift, `@grad` | Vectorized 6-DOF directional STF strip-theory solver across `NF` wave queries: coupled heave–pitch, coupled sway–yaw, surge, roll with Ikeda viscous damping, Gerritsma–Beukelman/Maruo added resistance & lateral drift, and bow slamming kinematics. |
| `strip_jonswap_grid_f64` | directional sea spectrum | Solves finite-depth Airy dispersion `g*k*tanh(k*h) = omega^2` (16-step Newton) and evaluates normalized JONSWAP + Longuet–Higgins `cos^(2s)(theta/2)` directional spectral bins `StripSpecBin[NF]`. |
| `strip_spectral_response_f64` | irregular-sea RMS & slamming, `@grad` | Integrates `StripRaoHit[NF]` against discrete spectral variance weights `weightE[NF]` to return 6-DOF RMS motions (`rmsSurge..rmsYawDeg`), vertical bow acceleration (`g`), mean added resistance (`N`), and Ochi bow emergence & slamming probabilities. |

## Pipeline

1. **Discretize stations.** Slice `NS` hull cross-sections (from analytic offsets, MGF tables, or
   `hull_cad`) into `stations` (`6 * NS` `f64`) and populate `vessel`.
2. **Integrate hydrostatics.** Call `strip_hydrostatics_f64` to obtain `hydro`; verify displaced
   volume `vol`, `c33`, and positive `c44` (`GM_T > 0`).
3. **Generate wave spectrum or regular polar.** For an irregular sea, call `strip_jonswap_grid_f64`
   to compute exact finite-depth wavenumbers `k` and normalized variance weights `weightE`, then
   pack `(omega0, k, betaRad, u0, depthH, omegaMoor)` into `queries`. For a regular-wave sweep,
   populate `queries` directly.
4. **Evaluate 6-DOF RAOs.** Call `strip_rao_6dof_f64` with `(stations, hydro, vessel, queries)`.
5. **Compute irregular-sea statistics.** Pass `raos`, `queries`, `weightE`, and `vessel` into
   `strip_spectral_response_f64` to obtain 6-DOF RMS motions, bow acceleration, mean added
   resistance, and Ochi slamming probability.
6. **Differentiate (`@grad`).** Call `run_grad` on `strip_hydrostatics_f64`, `strip_rao_6dof_f64`,
   or `strip_spectral_response_f64` to obtain sensitivities with respect to station beam/draft/area
   or vessel particulars.

## Worked example

8-station Journée (1992) Wigley Hull IV (`L = 3.0 m`, `B = 0.6 m`, `T = 0.1875 m`, `KG = 0.1875 m`,
`k_xx = 0.192 m`, `k_yy = k_zz = 0.75 m`) at `Fr = 0.20` (`U = 1.085 m/s`, water depth `1.8 m`) in
bow-quartering `135°` waves (`beta = 2.3561945 rad`), evaluating all four kernels:

- `strip_hydrostatics_f64` gives `vol = 0.15117 m^3`, `aWp = 1.2094 m^2`, `c33 = 11,864 N/m`,
  `c44 = 137.78 N·m/rad`.
- `strip_rao_6dof_f64` across 3 bow-quartering frequencies returns `omegaE = 6.1372 rad/s`,
  `heaveRao = 0.9033`, `rollRao = 0.5669`, `pitchRao = 0.7615`, `sigmaAwX = 3.1061` at the first
  query.
- `strip_jonswap_grid_f64` evaluates a 6-bin short-crested JONSWAP spectrum (`Hs = 0.08 m`,
  `Tp = 1.45 s`, `gamma = 3.3`, `s = 8`), solving finite-depth `k = 0.87165 rad/m` at `omega = 2.8`.
- `strip_spectral_response_f64` integrates the 3 RAO bins against weights `[0.002, 0.0035, 0.0018]`
  to yield `rmsHeave = 0.07954 m`, `rmsRollDeg = 6.256°`, `rmsPitchDeg = 6.203°`,
  `rawMeanN = 21.81 N`, `pBowEmerge = 0.3899`, and `pSlam = 0.3029`.

```json lamp-example
[
  {"note": "8 Wigley IV stations (6 f64 each: x, dx, b, draft, area, zB; x < 0 forward).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"stations": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$stations", "values": [
    -1.3125, 0.375, 0.0703125, 0.1875, 0.017578125, -0.0703125,
    -0.9375, 0.375, 0.1828125, 0.1875, 0.045703125, -0.0703125,
    -0.5625, 0.375, 0.2578125, 0.1875, 0.064453125, -0.0703125,
    -0.1875, 0.375, 0.2953125, 0.1875, 0.073828125, -0.0703125,
     0.1875, 0.375, 0.2953125, 0.1875, 0.073828125, -0.0703125,
     0.5625, 0.375, 0.2578125, 0.1875, 0.064453125, -0.0703125,
     0.9375, 0.375, 0.1828125, 0.1875, 0.045703125, -0.0703125,
     1.3125, 0.375, 0.0703125, 0.1875, 0.017578125, -0.0703125]}},

  {"note": "1. Station hydrostatics & rigid-body inertia.",
   "tool": "run_kernel",
   "arguments": {"bundle": "seakeeping_strip", "kernel": "strip_hydrostatics_f64",
                 "inputs": {"stations": "$stations",
                            "vessel": {"rho": 1000.0, "g": 9.81, "lengthL": 3.0, "beamB": 0.6,
                                       "draftT": 0.1875, "kg": 0.1875, "kxx": 0.192, "kyy": 0.75,
                                       "kzz": 0.75, "chineFactor": 0.0, "xBow": -1.2,
                                       "zBowDraft": 0.1875, "vSlamCrit": 0.504519642828701,
                                       "uRefDamp": 1.085}}},
   "save": {"hydro": "outputs.out"},
   "expect": {"faultBits": 0,
              "outputs.out.vol": {"approx": 0.1511719, "rel": 1e-6},
              "outputs.out.c33": {"approx": 11863.96875, "rel": 1e-6},
              "outputs.out.c44": {"approx": 137.775968, "rel": 1e-5}}},

  {"note": "Three bow-quartering (135 deg) wave queries (6 f64 each: omega0, k, betaRad, u0, depthH, omegaMoor).",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 18}, "save": {"queries": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$queries", "values": [
    4.530362840763586, 2.0943951023931953, 2.356194490192345, 1.085, 1.8, 0.75,
    3.886572497766275, 1.551403779550515,  2.356194490192345, 1.085, 1.8, 0.75,
    3.327676826213551, 1.1635528346628863, 2.356194490192345, 1.085, 1.8, 0.75]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 48}, "save": {"raos": "id"}},

  {"note": "2. Evaluate 6-DOF directional STF RAOs and added resistance across the 3 queries.",
   "tool": "run_kernel",
   "arguments": {"bundle": "seakeeping_strip", "kernel": "strip_rao_6dof_f64",
                 "inputs": {"stations": "$stations", "hydro": "$hydro",
                            "vessel": {"rho": 1000.0, "g": 9.81, "lengthL": 3.0, "beamB": 0.6,
                                       "draftT": 0.1875, "kg": 0.1875, "kxx": 0.192, "kyy": 0.75,
                                       "kzz": 0.75, "chineFactor": 0.0, "xBow": -1.2,
                                       "zBowDraft": 0.1875, "vSlamCrit": 0.504519642828701,
                                       "uRefDamp": 1.085},
                            "queries": "$queries"},
                 "out": {"out": "$raos"}},
   "expect": {"faultBits": 0}},
  {"note": "Check query 0 (stride 16): omegaE=6.1372, heaveRao=0.9033, rollRao=0.5669, pitchRao=0.7615, sigmaAwX=3.1061.",
   "tool": "read_buffer", "arguments": {"id": "$raos", "count": 16},
   "expect": {"values.0": {"approx": 6.137206, "rel": 1e-5},
              "values.3": {"approx": 0.903295, "rel": 1e-5},
              "values.4": {"approx": 0.566865, "rel": 1e-5},
              "values.5": {"approx": 0.761512, "rel": 1e-5},
              "values.11": {"approx": 3.106080, "rel": 1e-5}}},

  {"note": "3. Evaluate a 6-bin finite-depth directional JONSWAP spectrum.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"omG": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$omG", "values": [2.8, 3.6, 4.4, 5.2, 6.0, 7.0]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"btG": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$btG", "values": [
    2.0943951023931953, 2.2689280275926285, 2.356194490192345,
    2.443460952792061, 2.530727415391778, 2.6179938779914944]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"dOm": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$dOm", "values": [0.8, 0.8, 0.8, 0.8, 0.8, 0.8]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 6}, "save": {"dBt": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$dBt", "values": [
    0.17453292519943295, 0.17453292519943295, 0.17453292519943295,
    0.17453292519943295, 0.17453292519943295, 0.17453292519943295]}},
  {"tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 36}, "save": {"bins": "id"}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "seakeeping_strip", "kernel": "strip_jonswap_grid_f64",
                 "inputs": {"omegaGrid": "$omG", "betaGrid": "$btG",
                            "dOmegaGrid": "$dOm", "dBetaGrid": "$dBt",
                            "params": {"hs": 0.08, "tp": 1.45, "gamma": 3.3,
                                       "betaMeanRad": 2.356194490192345, "spreadS": 8.0,
                                       "u0": 1.085, "depthH": 1.8, "g": 9.81}},
                 "out": {"out": "$bins"}},
   "expect": {"faultBits": 0}},
  {"note": "Bin 0: finite-depth wavenumber k = 0.87165 rad/m, encounter frequency omegaE = 3.2729 rad/s.",
   "tool": "read_buffer", "arguments": {"id": "$bins", "count": 6},
   "expect": {"values.1": {"approx": 0.871652, "rel": 1e-5},
              "values.3": {"approx": 3.272871, "rel": 1e-5}}},

  {"note": "4. Irregular-sea 6-DOF RMS motions, added resistance & Ochi slamming over the 3 RAO bins.",
   "tool": "alloc_buffer", "arguments": {"dtype": "f64", "length": 3}, "save": {"wE": "id"}},
  {"tool": "write_buffer", "arguments": {"id": "$wE", "values": [0.002, 0.0035, 0.0018]}},
  {"tool": "run_kernel",
   "arguments": {"bundle": "seakeeping_strip", "kernel": "strip_spectral_response_f64",
                 "inputs": {"raos": "$raos", "queries": "$queries", "weightE": "$wE",
                            "vessel": {"rho": 1000.0, "g": 9.81, "lengthL": 3.0, "beamB": 0.6,
                                       "draftT": 0.1875, "kg": 0.1875, "kxx": 0.192, "kyy": 0.75,
                                       "kzz": 0.75, "chineFactor": 0.0, "xBow": -1.2,
                                       "zBowDraft": 0.1875, "vSlamCrit": 0.504519642828701,
                                       "uRefDamp": 1.085}}},
   "expect": {"faultBits": 0,
              "outputs.out.rmsHeave": {"approx": 0.079537, "rel": 1e-5},
              "outputs.out.rmsRollDeg": {"approx": 6.255580, "rel": 1e-5},
              "outputs.out.rmsPitchDeg": {"approx": 6.202622, "rel": 1e-5},
              "outputs.out.rawMeanN": {"approx": 21.809945, "rel": 1e-5},
              "outputs.out.pBowEmerge": {"approx": 0.389895, "rel": 1e-5},
              "outputs.out.pSlam": {"approx": 0.302924, "rel": 1e-5}}}
]
```

## Viewing results

- RAO transfer functions: plot `heaveRao`, `pitchRao`, `rollRao`, and `sigmaAwX` (stride-16 offsets
  `3, 5, 4, 11` from `strip_rao_6dof_f64`) against `omega0` or `lambda / L` with `open_view_plot`.
- Directional RAO polars: evaluate a `(N_freq x N_heading)` grid in one `strip_rao_6dof_f64` call
  and visualize any RAO channel as a 2D heatmap via `open_view_field(dims=[N_freq, N_heading])`.
- Sea-state operability: sweep `(Hs, Tp, beta)` with `strip_jonswap_grid_f64` +
  `strip_spectral_response_f64` and plot `rmsRollDeg`, `rmsBowAccelG`, and `pSlam`.

## Pitfalls

- **Sign of `x` (`x < 0` is bow).** Unlike `hydrostatics` and `hullwave` (`+x` bow),
  `seakeeping_strip` uses `x < 0` forward toward the bow and `x > 0` aft toward the stern (so
  `xBow` is negative, e.g. `-0.4 * L`). Flipping the sign of `x` mirrors the bow/stern phase and
  evaluates slamming at the stern.
- **Full sectional area vs. half-beam.** `StripStation.b` is the **half-beam** (`B/2`), whereas
  `StripStation.area` is the **full** (port + starboard) submerged cross-sectional area so
  `sigS = area / (2 * b * draft)`. Passing half-area halves displacement and mis-maps the Lewis
  conformal section.
- **`zB` relative to waterline vs. `kg` above keel.** `StripStation.zB` is measured relative to the
  waterline (`<= 0`), while `StripVesselParams.kg` is measured **above the keel** (`z_G = kg - draftT`).
  Mixing these datums corrupts `GM_T` and roll natural frequency.
- **Struct outputs must be pre-allocated to read.** `strip_rao_6dof_f64` (`16 * NF` `f64`) and
  `strip_jonswap_grid_f64` (`6 * NF` `f64`) return struct buffers; pass a flat `f64` buffer via
  `out` before calling `read_buffer`.
- **Linear strip-theory limits.** Near steep head-sea resonance on fine hulls (e.g. Wigley IV),
  linear STF under-predicts pitch amplitude and omits 3D end effects and wave breaking; validate
  final operating points with `hullwave` or `seakeeping`.

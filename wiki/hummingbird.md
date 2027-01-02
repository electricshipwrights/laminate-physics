+++
title = "Hummingbird (NACRA F18)"
slug = "hummingbird"
category = "Benchmarks"
summary = "Cross-code verification campaign comparing Laminate Physics against OpenFOAM v2512 and Ventus on an open NACRA F18 foiling catamaran dataset (HB-1 through HB-9)."
aliases = ["Hummingbird", "NACRA F18", "HB-5", "HB-8", "OpenFOAM cross-code"]
nav_order = 3

[infobox]
subtitle = "Cross-Code Verification Campaign (E3)"
[[infobox.rows]]
label = "Vessel"
value = "NACRA F18 catamaran (`L = 5.488 m`, `S = 2.211 m`, `520.2 kg`)"
[[infobox.rows]]
label = "Operating point"
value = "`U = 6.0 m/s` (`Fn = 0.818`)"
[[infobox.rows]]
label = "References"
value = "OpenFOAM v2512 (2.83M cells) & Ventus (5.36M on H100)"
[[infobox.rows]]
label = "V&V classification"
value = "**Code Verification (`E3`)** — never counted as EFD"
[[infobox.rows]]
label = "Scorecard result"
value = "20 / 30 scored targets met (`Mean V = 0.893`, 27/27 regression pass)"
[[infobox.rows]]
label = "Runner"
value = "`lamx validate run hummingbird --bench-gpu`"
+++

**Hummingbird (NACRA F18)** is Electric Shipwrights' open cross-code CFD verification campaign (`validation/literature/hummingbird_openfoam.json`, `crates/lam-validate/src/hummingbird.rs`), comparing Laminate Physics on a single Apple Metal GPU against high-resolution OpenFOAM v2512 (96 CPU ranks) and Ventus (NVIDIA H100) runs for a 5.488 m foiling catamaran (`520.2 kg`, `U = 6.0 m/s`, *F*<sub>n</sub> = 0.818).

Following ASME V&V 20 and [[Blind vs. Calibration Split]], all Hummingbird cases are classified strictly under **Code Verification (*E*<sub>3</sub>)**—checking implementation consistency across independent PDE codes—and are never mixed into empirical towing-tank validation totals.

## Campaign results (`HB-1` through `HB-9`)

| Case | Mode (`lamx`) | OpenFOAM v2512 / Ventus Reference | Laminate Physics (Apple Metal) | Wall Time |
|---|---|---|---|---:|
| `HB-1` | [[Hydrostatics & Hull CAD\|Hydrostatics]] | *V*<sub>demi</sub> = `0.2536 m³`, LCB `2.809 m`, `BM_L = 11.78 m` | Scorecard panel mesh: `V` within `3.65%`, LCB `0.017%`, `BM_L` `3.77%` (all `≤ 5%`) | `< 5 ms` |
| `HB-3b` | [[HullWave]] | 3 free 2-DOF trims (`395.5 / 412.1 / 410.2 N`; `+1.36° / +0.17° / +0.19°`) | `V` within `0.0%`; drag `+5.7%..+8.2%` (`4/4` met), trim within `0.20°–0.24°` | `7–11 s / case` |
| `HB-5` | [[InterFoam VOF]] | 2.83M fine `interFoam` calm drag `374.79 N` (`145.5 p + 229.3 v`) | Sharp [[GCIBM]] stretched (`8 cm`): **`−5.7%` `k–ω SST`** (`353.3 N`), **`−6.5%` LES** (`350.5 N`) | `~0.85 s` |
| `HB-7` | [[6-DOF Seakeeping]] | Head waves (`H = 0.36 m`, `T = 2.4 s`): heave RAO `1.128`, pitch `0.820`, Δ*F*<sub>x</sub> `316.2 N` | Heave RAO **`1.057` (`−6.3%`)**, pitch RAO **`0.808` (`−1.5%`)**; Δ*F*<sub>x</sub> `230.5 N` (`−27.1%`, misses `±20%`) | `5.2–5.5 s / run` |
| `HB-8` | [[6-DOF Seakeeping]] | 6 calm foil LCG runs (`2.683°/m`) + 8 head-wave runs (`~26.4 h` on 96 CPU ranks) | Calm slope **`2.908°/m` (`+8.4%`)**; 8 wave runs: `7/16` heave/pitch within `±10%` (all 24 pax RMS within `0.00–0.05 g`) | **`~46 s` total (`~2,000×`)** |
| `HB-9` | [[InterFoam VOF]] | `simpleFoam` 5-angle T-foil polar (`−5°..+5°`, *Re*<sub>c</sub> = `1.15e6`, `484.3 N/deg`) | Sharp [[GCIBM]] stretched (`8 mm`): **`92.2%` LES** lift slope & `k–ω SST` polar (`4/4` z-shifts pass) | `3.6 s / angle` |

## Wall-clock context

For an 8-second regular head-wave run (`HB-7`), Laminate Physics solves a 202k-cell stretched Stage-2 Hybrid VOF basin in **5.2–5.5 s** on 1× Apple M4 Max Metal GPU, compared to ~3.3 hours (coarse) / ~11.2 hours (fine) on 96 OpenFOAM CPU ranks and 13.6 hours on 1× NVIDIA H100 in Ventus (5.36M meshed foil)—enabling the full 8-run parametric wave sweep (`HB-8`) in ~46 seconds.

## Reproduce locally

```bash
lamx validate run hummingbird --bench-gpu
```

## See also

- [[Verification & Validation]] — Code Verification vs Empirical Validation taxonomy
- [[Stretched Grids & Tank Limits]] — open-water confinement checks on `HB-5` and `HB-7`
- [[Unified Hydrodynamic Architecture]] — Stage-2 Hybrid VOF & dual-focus catamaran stretching

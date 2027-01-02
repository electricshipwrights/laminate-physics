window.__WIKI_INDEX__ = {"bazel-build":{"slug":"bazel-build","title":"Building with Bazel","category":"CLI & Workflows","summary":"How Laminate Physics builds and tests across Laminate .lam/.lay corpora, C99/Metal kernels, and 14+ Rust crates using Bazel 8 Bzlmod and cross-worktree caching.","aliases":["Bazel","BAZEL.md","Build from Source"],"facts":[{"label":"Build system","value":"Bazel 8 (.bazelversion, MODULE.bazel)"},{"label":"Rust toolchain","value":"rules_rust, Rust 1.91.0 (edition 2024)"},{"label":"Shared cache","value":"~/.cache/laminate-physics-bazel/"}]},"blind-validation":{"slug":"blind-validation","title":"Blind vs. Calibration Split","category":"Verification & Validation","summary":"Oberkampf & Trucano independence policy separating held-out blind empirical validation datasets from calibration/development datasets in CALIBRATION_MANIFEST.json.","aliases":["Blind Validation","Calibration Manifest","blind_validation","calibration_dev"],"facts":[{"label":"Manifest","value":"validation/CALIBRATION_MANIFEST.json"},{"label":"CI audit","value":"scorecard -- check"},{"label":"Blind EFD Mean V","value":"0.838 (n = 152)"}]},"dtmb-5415":{"slug":"dtmb-5415","title":"DTMB 5415","category":"Benchmarks","summary":"US Navy DDG-51 surface combatant benchmark featuring a bulbous sonar dome and raked transom stern, used to validate HullWave Kelvin wakes and 6-DOF VOF roll decay.","aliases":["5415","DTMB5415","Combatant"],"facts":[{"label":"Hull features","value":"Bulbous sonar dome, flared bow, raked transom stern"},{"label":"Calm-water EFD","value":"ITTC / Gothenburg resistance (Fn = 0.28, 0.41)"},{"label":"Roll-decay EFD","value":"Irvine et al. / PMM free-roll decay"}]},"gcibm":{"slug":"gcibm","title":"GCIBM","category":"Methods & Formats","summary":"Sharp fluid-side Ghost-Cell Immersed Boundary Method used by InterFoam VOF and 6-DOF Seakeeping to enforce no-slip and wall-function conditions directly on an SDFBrick.","aliases":["Ghost-Cell Immersed Boundary Method","gcibm","Immersed Boundary"],"facts":[{"label":"Used by","value":"InterFoam VOF, 6-DOF Seakeeping"},{"label":"Geometry input","value":"SDFBrick, analytic H105 foils"},{"label":"Wall law","value":"Spalding (1961) smooth equilibrium"}]},"hullwave":{"slug":"hullwave","title":"HullWave","category":"Solvers","summary":"Tier-1 nonlinear sigma-grid potential flow solver for steady wave resistance, lifting hydrofoils, 6-DOF seakeeping, and reverse-mode @grad shape optimization.","aliases":["hullwave","lamx hullwave","Potential Flow"],"facts":[{"label":"CLI commands","value":"lamx hullwave, lamx foil"},{"label":"Backends","value":"Apple Metal GPU (forward), C99 f64 (CPU / @grad)"},{"label":"Geometry","value":"SDFBrick, watertight .stl, VLM quad panels"}]},"hummingbird":{"slug":"hummingbird","title":"Hummingbird (NACRA F18)","category":"Benchmarks","summary":"Cross-code verification campaign comparing Laminate Physics against OpenFOAM v2512 and Ventus on an open NACRA F18 foiling catamaran dataset (HB-1 through HB-9).","aliases":["Hummingbird","NACRA F18","HB-5","HB-8","OpenFOAM cross-code"],"facts":[{"label":"Vessel","value":"NACRA F18 catamaran (L = 5.488 m, S = 2.211 m, 520.2 kg)"},{"label":"Operating point","value":"U = 6.0 m/s (Fn = 0.818)"},{"label":"References","value":"OpenFOAM v2512 (2.83M cells) & Ventus (5.36M on H100)"}]},"hydro-architecture":{"slug":"hydro-architecture","title":"Unified Hydrodynamic Architecture","category":"Methods & Formats","summary":"How Laminate Physics unifies geometry, turbulence, VOF advection, multigrid, and visualization in shared stdlib layers while connecting specialized PDE cores via Stage-2 Hybrid VOF and zero-translation HullWave-to-VOF warm-start.","aliases":["Architecture","Stage-2 Hybrid","stdlib"],"facts":[{"label":"Shared layers","value":"stdlib/{turbulence,vof,multigrid,lbm,...}.lam"},{"label":"PDE cores","value":"HullWave, InterFoam VOF, 6-DOF Seakeeping"},{"label":"Moving-hull VOF","value":"Stage-2 Hybrid (sk0..sk6, 20-float SkSCell)"}]},"hydrostatics":{"slug":"hydrostatics","title":"Hydrostatics & Hull CAD","category":"Solvers","summary":"Tier-0 closed-mesh SE(3) hydrostatics, free-trim GZ stability curves, native STEP/IGES/3DM CAD import, variational B-spline hull CAD, and direct GPU Newton SDF baking.","aliases":["Hydrostatics","lamx hydro","Hull CAD","lamx hull","lamx cad"],"facts":[{"label":"CLI commands","value":"lamx hydro, lamx hull, lamx cad"},{"label":"Backends","value":"Apple Metal (df64), C99 f64, Pure Rust"},{"label":"Geometry","value":"Closed .stl, STEP/IGES/3DM, .vbs.json, SDFBrick"}]},"index":{"slug":"index","title":"Laminate Physics","category":"Portal","summary":"Open-source marine hydrodynamics solvers written in Laminate and packaged into a single CLI, lamx, running on Apple Metal GPUs and C99 CPUs.","aliases":["Main Page","Overview"],"facts":[{"label":"CLI","value":"lamx (macOS arm64 & Linux x86_64)"},{"label":"Backends","value":"Apple Metal GPU, C99 CPU"},{"label":"Geometry","value":"Watertight .stl, SDFBrick v2"}]},"interfoam":{"slug":"interfoam","title":"InterFoam VOF","category":"Solvers","summary":"Tier-3 two-phase viscous Navier-Stokes VOF solver using rectilinear stretched cut-cell grids, sharp GCIBM immersed boundaries, MYC-PLIC interface advection, and k-omega SST or Vreman LES turbulence.","aliases":["interfoam","lamx interfoam","Two-Phase VOF","VOF"],"facts":[{"label":"CLI commands","value":"lamx interfoam tank, lamx foil viscous (lamx validate run dambreak)"},{"label":"Backends","value":"Apple Metal GPU, C99 CPU"},{"label":"Geometry","value":"SDFBrick, up to 4 analytic H105 foils"}]},"jbc-vp1304":{"slug":"jbc-vp1304","title":"JBC & PPTC VP1304","category":"Benchmarks","summary":"Tokyo 2015 JBC bulk carrier self-propulsion benchmark (Case 1.5a) and SVA Potsdam PPTC VP1304 5-blade skewed propeller benchmark used to validate lamx prop, lamx self-prop, and actuator-disk 3-DOF waves.","aliases":["JBC","PPTC VP1304","VP1304","Tokyo 2015 JBC"],"facts":[{"label":"Propeller EFD","value":"SVA Potsdam Report 3752 (PPTC VP1304, 5-blade)"},{"label":"Hull EFD","value":"Tokyo 2015 JBC Case 1.5a (L_pp = 7.0 m, Fn = 0.142)"},{"label":"Split status","value":"Blind EFD (held-out)"}]},"lamx":{"slug":"lamx","title":"CLI & Workflows (lamx)","category":"CLI & Workflows","summary":"Complete guide to the standalone lamx CLI: installation, all 37 workflow.toml operations organized by engineering domain (including generic parameter sweeps), shared lam-artifacts schemas, 37 native validation suites, Rust crate layout, and the local Qwen + Pi agent harness.","aliases":["lamx","CLI","lamx validate","lam-artifacts","Local Agent Harness"],"facts":[{"label":"Platforms","value":"macOS arm64 (Metal + C99), Linux x86_64 (C99)"},{"label":"Workflow ops","value":"37 typed ops (incl. generic sweep) across 15 Rust crates"},{"label":"Validation","value":"37 native Rust suites (15 fast + 22 full)"}]},"les":{"slug":"les","title":"Single-Phase LES","category":"Solvers","summary":"Tier-2 single-phase 3D D3Q19 Hybrid Recursive Regularized Lattice-Boltzmann Large-Eddy Simulation solver with Vreman and WALE subgrid-scale closures for turbulent wakes and vortex decay.","aliases":["LES","lamx les","Taylor-Green Vortex","LBM"],"facts":[{"label":"CLI commands","value":"lamx les wake (validation: lamx validate run les_tgv)"},{"label":"Backends","value":"Apple Metal GPU, C99 CPU"},{"label":"Discretization","value":"D3Q19 HRR LBM + Vreman / WALE SGS"}]},"marin-dambreak":{"slug":"marin-dambreak","title":"MARIN Dam Break & LeVeque Swirl","category":"Benchmarks","summary":"Core two-phase free-surface verification and slamming benchmarks: LeVeque (1996) 3D swirling sphere MYC-PLIC advection (spec vof_swirl) and MARIN SPHERIC Test 2 3D dam break impact.","aliases":["MARIN Dam Break","LeVeque Swirl","SPHERIC Test 2","vof_swirl"],"facts":[{"label":"Advection verif.","value":"LeVeque (1996) 3D swirl (vof_swirl, 0.41% L1, p = 2.03)"},{"label":"Slamming EFD","value":"MARIN SPHERIC Test 2 (3.22 m tank, box obstacle)"},{"label":"Split status","value":"Code Verif. (vof_swirl) & Calibration/Dev (MARIN)"}]},"mean-v":{"slug":"mean-v","title":"Mean V","category":"Verification & Validation","summary":"Continuous Oberkampf & Trucano (2002) validation metric V in [0, 1] used across Laminate Physics's automated V&V scorecard so errors never cancel across signs.","aliases":["V metric","Scorecard","Oberkampf & Trucano"],"facts":[{"label":"Definition","value":"V = 1 - (1/n) Σ tanh(|y_i - Y_i| / s_i)"},{"label":"Reference","value":"Oberkampf & Trucano (2002), Eq. 16"},{"label":"Empirical overall","value":"0.837 (n = 334)"}]},"propulsion":{"slug":"propulsion","title":"Propellers & Self-Propulsion","category":"Solvers","summary":"End-to-end differentiable cyclic-symmetric propeller vortex-lattice method (VLM), NURBS blade CAD lofting, ITTC-78 self-propulsion matching, and 3D GPU actuator-disk coupling.","aliases":["Propulsion","lamx prop","lamx self-prop","Propeller VLM","Self-Propulsion"],"facts":[{"label":"CLI commands","value":"lamx prop eval|opt|mesh, lamx self-prop solve"},{"label":"Backends","value":"C99 f64, Apple Metal GPU"},{"label":"Geometry","value":"Cyclic helical VLM quads, NACA a=0.8 NURBS/STL"}]},"result-larry-catamaran-hullwave":{"slug":"result-larry-catamaran-hullwave","title":"Larry Catamaran Wake","category":"3D Results · HullWave","summary":"Full-scale 7.25 m (24 ft) Larry bridgedeck power catamaran (2.0 t, L_wl = 6.46 m, B = 2.56 m, T = 0.39 m) swept across 5 steady speeds from U = 3.0 to 7.0 m/s (5.8–13.6 kt, Fn = 0.38–0.88). Drag the Speed slider at right (or the drag curve below) to sweep through the classic Fn = 0.50 catamaran hump wave at 4 m/s (+4.30° trim, 564 mm wave) into the Fn = 0.75 post-hump drag hollow at 6 m/s (R_T drops to 1.47 kN) and 100% dry-transom tunnel wake at 7 m/s.","aliases":["larry-catamaran-hullwave","Larry 7.25 m Catamaran Tunnel Wake (2.0 t, 3–7 m/s Speed Sweep)","lamx hullwave steady"],"facts":[{"label":"Geometry","value":"Larry 7.25 m catamaran (2.0 t)"},{"label":"Regime","value":"U = 7.0 m/s (13.6 kt), Fn = 0.88, 2-DOF"},{"label":"Key result","value":"R_T = 1.84 kN (12.9 kW), η -194..+136 mm"}]},"result-larry-storm-foiling":{"slug":"result-larry-storm-foiling","title":"Larry T-Foil Chop","category":"3D Results · Hydrofoils · @grad A/B","summary":"7.25 m Larry catamaran (2.0 t) fitted with tandem spanning hydrofoils optimized via reverse-mode @grad L-BFGS-B (1.06 s, VJP vs FD rel err 9.2e-10): 3.20 × 0.22 m bow main wing (x = -1.45 m, α = +4.35°) and 2.60 × 0.24 m aft stabilizer (x = +2.25 m, α = +3.30°) at z = -1.05 m on twin catamaran struts (y = ±0.85 m). Verified in the full 3D coupled M6 WLS + M7 VLM solver in the exact same oblique JONSWAP coastal chop (U = 6.5 m/s, Hs = 0.26 m, β = 150°), it lifts the hulls +160 mm higher while slashing heave Hs by 89% (75 vs 653 mm), pitch Hs by 89% (1.20° vs 10.59°), and roll Hs by 73% (0.76° vs 2.78°). Renders 4 live trailing 3D tip-vortex ribbons (try Under Keel view).","aliases":["larry-storm-foiling","@grad Tandem T-Foil Larry Catamaran in Coastal Chop (Hs = 0.26 m, 3-DOF vs Bare)","@grad VLM + HullWave M6/M7"],"facts":[{"label":"Geometry","value":"Larry 7.25 m + @grad tandem foils (3.2 m / 2.6 m)"},{"label":"Regime","value":"U = 6.5 m/s, oblique JONSWAP Hs = 0.26 m"},{"label":"Runtime","value":"1.06 s opt · 146.2 s sim"}]},"result-larry-storm-hullborne":{"slug":"result-larry-storm-hullborne","title":"Larry Hull-Borne Chop","category":"3D Results · Hull-Borne · A/B","summary":"Bare 7.25 m Larry bridgedeck catamaran (2.0 t, T = 0.39 m, no foils) advancing at U = 6.5 m/s (12.6 kt) through a 24-component oblique JONSWAP coastal chop (Hs = 0.26 m, Tp = 2.8 s, β = 150°) in a 24 m wide basin. Without foils, the cat experiences 653 mm significant heave and 10.6° significant pitch. Click Compare above to flip directly to the @grad Tandem T-Foil Larry at the exact same timestamp and camera angle.","aliases":["larry-storm-hullborne","Larry Catamaran Hull-Borne in Coastal Chop (Hs = 0.26 m, 3-DOF Baseline)","HullWave M6 WLS"],"facts":[{"label":"Geometry","value":"Larry 7.25 m bare catamaran (no foils)"},{"label":"Regime","value":"U = 6.5 m/s, oblique JONSWAP Hs = 0.26 m"},{"label":"Key result","value":"Heave Hs 653 mm, pitch 10.6°, roll 2.8°"}]},"result-larry-tfoil-takeoff":{"slug":"result-larry-tfoil-takeoff","title":"Larry Takeoff (HullWave)","category":"3D Results · Hydrofoils · Takeoff A/B","summary":"Self-propelled 3D HullWave + M7 Vortex-Lattice takeoff of the 2.0 t Larry catamaran accelerating from rest to 7.6 m/s (14.8 kt) along a 4.0 s cosine ramp in Hs = 0.10 m head seas with downwash-trimmed tandem spanning T-foils (5.1° bow / 6.1° aft). The foils carry 69% of displacement (13.5 kN, heave +212 mm, S_wet 13.7 → 7.7 m², pitch -1.05°). Coupled with lamx self-prop solve for twin D = 0.30 m direct-drive electric pods (η_shaft = 99%, η_motor×inv = 91%), battery draw peaks at 102.0 kW during the 4 s sprint (43.1 kW for a 10 s gentle takeoff; 67.4 Wh takeoff energy) and settles to 23.1 kW steady cruise (1.56 kWh/nm, 64.1 nm per 100 kWh). Open Side-by-side to compare against the matched two-phase k-ω SST VOF CFD run.","aliases":["larry-tfoil-takeoff","Larry Catamaran Self-Propelled T-Foil Takeoff (0 → 7.6 m/s, Electric Pods)","HullWave M6/M7 + self-prop"],"facts":[{"label":"Geometry","value":"Larry 7.25 m + T-Foils + Twin Electric Pods"},{"label":"Regime","value":"0 → 7.6 m/s takeoff, Hs = 0.10 m, HullWave + M7 VLM"},{"label":"Key result","value":"Heave +212 mm, 102 kW peak (43 kW 10s), 23.1 kW cruise"}]},"result-larry-tfoil-takeoff-vof":{"slug":"result-larry-tfoil-takeoff-vof","title":"Larry Takeoff (VOF CFD)","category":"3D Results · Two-Phase CFD · Takeoff A/B","summary":"Independent two-phase viscous CFD duplicate of the Larry 0 → 7.6 m/s self-propelled takeoff in the stretched GPU k-ω SST VOF basin (84×48×36 = 145k cells, dx_core = 0.24 m, 1,440 steps in 30.2 s on Metal — 2.7× faster than CPU HullWave, 0.049% volume drift, 0 clip hits). Uses Galilean/d'Alembert non-inertial frame acceleration on the bare catamaran hull (larry_2t.json, zero foil double-counting) coupled with sub-grid 3D lifting-line tandem T-foils (identical 5.1° / 6.1° trim, twin struts, incident wave orbitals, 2×2 heave-pitch added mass). Reproduces HullWave ride height within 2% (+200 vs +212 mm), pitch within 0.36° (-1.41° vs -1.05°), and 4 s sprint battery peak within 3.6% (98.3 vs 102.0 kW; 66.3 vs 67.4 Wh), while resolving +430 N of 3D transom separation & tunnel spray drag at cruise (28.8 vs 23.1 kW; 1.95 kWh/nm). Renders the live 3D k-ω SST turbulent wake volume.","aliases":["larry-tfoil-takeoff-vof","Larry Self-Propelled T-Foil Takeoff — Two-Phase k-ω SST VOF CFD (A/B)","lamx seakeeping tank --speed-ramp-t"],"facts":[{"label":"Geometry","value":"Larry 7.25 m + T-Foils (VOF CFD + Sub-grid)"},{"label":"Regime","value":"0 → 7.6 m/s takeoff, Hs = 0.10 m, k-ω SST VOF"},{"label":"Key result","value":"Heave +200 mm (-2%), 98.3 kW peak, 28.8 kW cruise"}]},"result-larry-vof-storm":{"slug":"result-larry-vof-storm","title":"Larry 90° Turn (Bare VOF)","category":"3D Results · Two-Phase CFD · Storm A/B","summary":"4-DOF two-phase viscous CFD (k-ω SST + 5-level MG + 4-wall active wave relaxation) driving the bare 7.25 m Larry catamaran (2.0 t) through a 24.0 s 90° starboard course turn at U = 6.5 m/s (12.6 kt) in steep 3D JONSWAP storm seas (Hs = 0.85 m, Tp = 3.4 s, 18° spread, 2.38 m max waves): 0–4 s head seas → 4–13 s 90° turn into bow-quartering seas → 13–24 s sustained port-beam storm seas. Watch the coastline, lighthouse, buoys, and wave trains swing 90° as bare Larry yaws -11.9° into the turn, rolls -16.1°..+14.2° (30.2° ptp, 30.5° beam-sea Hs), pitches to +12.7°, and burns 46.7 kW (3.57 kN mean drag). Open Side-by-side to compare against T-Foil Larry.","aliases":["larry-vof-storm","Larry 7.25 m Bare Catamaran — 24 s 90° Turn into Beam Storm Seas (VOF CFD, A/B)","lamx seakeeping tank"],"facts":[{"label":"Geometry","value":"Larry 7.25 m bare cat (4-DOF 90° storm turn)"},{"label":"Regime","value":"U = 6.5 m/s, 90° turn head→beam Hs = 0.85 m"},{"label":"Key result","value":"Roll 30.2° ptp, pitch +12.7°, 3.57 kN (46.7 kW)"}]},"result-larry-vof-storm-tfoil":{"slug":"result-larry-vof-storm-tfoil","title":"Larry 90° Turn (T-Foil VOF)","category":"3D Results · Two-Phase CFD · Storm A/B","summary":"4-DOF two-phase viscous CFD (k-ω SST VOF bare hull + 8-strip spanwise 3D lifting-line tandem T-foils & tilted vertical struts in exact relative-wind basis) carving the identical 24.0 s 90° starboard turn from 2.38 m head storm seas into sustained beam seas at U = 6.5 m/s (97.1 s on Metal, 0.67% vol err, 0 clips). Passive deep vertical struts heel the craft outward to +19.5° during the sharpest mid-turn rate (showing why active foilers bank inward with aileron flaps), then in sustained beam seas (13–24 s) the submerged wings trim roll ptp from 30.2° → 25.7° (-15%), lift mean ride height +149 mm higher (+209 vs +60 mm), cut pitch Hs by 42% (7.4° vs 12.7°), and halve storm drag (1.77 vs 3.57 kN, -50.3%; battery draw 22.1 vs 46.7 kW, -52.6%).","aliases":["larry-vof-storm-tfoil","Larry 7.25 m T-Foil Catamaran — 24 s 90° Turn into Beam Storm Seas (VOF CFD, A/B)","lamx seakeeping tank --tfoil-spec"],"facts":[{"label":"Geometry","value":"Larry 7.25 m + T-Foils (4-DOF 90° storm turn)"},{"label":"Regime","value":"U = 6.5 m/s, 90° turn head→beam Hs = 0.85 m"},{"label":"Key result","value":"Drag -50% (22.1 kW), pitch Hs -42%, beam roll -15%"}]},"result-nootka-hullwave":{"slug":"result-nootka-hullwave","title":"Nootka Kelvin Wake","category":"3D Results · HullWave","summary":"Steady nonlinear sigma-grid potential flow with free 2-DOF sinkage, bow-up running trim, and dry-transom ventilation on the full-scale 13.1 m (43 ft) Nootka Princess cruiser (20.0 t) swept across 6 speeds from U = 3.0 to 8.0 m/s (5.8–15.6 kt, Fn = 0.28–0.75). Drag the Speed slider at right (or the drag curve below) to watch the cruiser squat -133 mm into its hull-speed hump wave at 6 m/s, ventilate its transom, and climb out onto a 94–100% dry transom at 7–8 m/s.","aliases":["nootka-hullwave","Nootka Princess Kelvin Wake (20 t, 3–8 m/s Speed Sweep)","lamx hullwave steady"],"facts":[{"label":"Geometry","value":"Nootka Princess 13.1 m (20 t)"},{"label":"Regime","value":"U = 7.0 m/s (13.6 kt), Fn = 0.65, 2-DOF"},{"label":"Key result","value":"R_T = 16.5 kN (115.7 kW), trim +1.78°"}]},"result-nootka-hullwave-bulb":{"slug":"result-nootka-hullwave-bulb","title":"Nootka @grad Bulb","category":"3D Results · HullWave · @grad A/B","summary":"Reverse-mode @grad L-BFGS-B hull + Kracht bulbous-bow SDF optimization on the 13.1 m Nootka Princess at 20.0 t displacement and U = 7.0 m/s (dry-transom + live ITTC-78 wetted-area friction adjoint, 19 iterations in 28.6 s, central-FD max rel err 7.8e-5 across all 6 shape & bulb parameters). The optimizer sculpts a streamlined submerged bow bulb (r = 0.39 m, protruding 0.60 m ahead of the waterline stem at z = -0.37 m) and refines forebody shoulders; verified independently in the high-res M6 WLS steady solver at exact 20.00 t displacement, it slashes wave drag by 31.1% and total drag by 26.1% at 7 m/s (115.6 → 85.5 kW, saving 30.1 kW) and beats the baseline at every speed from 3 to 8 m/s. Open Side-by-side and orbit Under Keel to compare the sculpted bulbous bow against baseline Nootka.","aliases":["nootka-hullwave-bulb","Nootka Princess @grad Bulbous Bow (20 t, -26% Drag, 3–8 m/s A/B)","lamx hullwave opt --bulb"],"facts":[{"label":"Geometry","value":"Nootka Princess 13.1 m + @grad bulb (20 t)"},{"label":"Regime","value":"U = 3–8 m/s (opt at 7.0 m/s), 2-DOF"},{"label":"Runtime","value":"28.6 s opt · 17.3 s sim"}]},"result-nootka-hullwave-regular":{"slug":"result-nootka-hullwave-regular","title":"Nootka Head Waves · HW","category":"3D Results · HullWave TD · A/B","summary":"Direct time-domain nonlinear potential-flow (HullWave RK4 + M6 WLS + dry-transom BC) counterpart to the Two-Phase VOF CFD head-wave run on the 13.1 m Nootka Princess (20 t, U = 7.0 m/s, regular head waves A = 0.25 m, λ = 18.0 m, 8.0 s, 81 matched frames in a 48 m wide tank). Click Compare above to flip directly against viscous VOF CFD at the exact same timestamp and camera angle.","aliases":["nootka-hullwave-regular","Nootka Princess Head Waves — HullWave Time-Domain (vs VOF)","HullWave M6 WLS (TD 2-DOF)"],"facts":[{"label":"Geometry","value":"Nootka Princess 13.1 m (2-DOF A/B)"},{"label":"Regime","value":"U = 7.0 m/s, A = 0.25 m, λ = 18 m, HullWave TD"},{"label":"Key result","value":"Pitch +0.4..+5.7°, Fx 16.5 kN inviscid"}]},"result-nootka-seakeeping-jonswap":{"slug":"result-nootka-seakeeping-jonswap","title":"Nootka 6-DOF Broach","category":"3D Results · 6-DOF · Storm Sea","summary":"Full 6-DOF (surge, sway, heave, roll, pitch, yaw) coupled seakeeping on the 13.1 m Nootka Princess (20 t) advancing at U = 4.5 m/s into a 24-component oblique 3D directional JONSWAP storm sea (Hs = 0.90 m, Tp = 4.6 s, β = 130°, cos²ˢ spread s = 4, 1.83 m max peak-to-trough) over 17.6 s in a 50 m wide basin with zero position-limit hits. Destabilizing quartering-sea Munk yaw moments swing the cruiser from straight ahead through +19° at 12 s to a full +69.0° broach at 17.6 s while surging +3.58 m, swaying -2.73 m, and rolling -12.2°..+11.1°. Switch the telemetry plot below between Roll/Pitch/Yaw and Surge/Sway/Heave.","aliases":["nootka-seakeeping-jonswap","Nootka Princess 6-DOF Quartering Storm Broach (17.6 s, Yaw to +69°)","HullWave M6 WLS (6-DOF)"],"facts":[{"label":"Geometry","value":"Nootka Princess 13.1 m (20 t, 6-DOF)"},{"label":"Regime","value":"U = 4.5 m/s, β = 130° JONSWAP Hs = 0.90 m"},{"label":"Key result","value":"Yaw to +69.0° broach, surge +3.6 m, roll -12.2..+11.1°"}]},"result-nootka-seakeeping-regular":{"slug":"result-nootka-seakeeping-regular","title":"Nootka Head Waves · VOF","category":"3D Results · Two-Phase CFD · A/B","summary":"Time-stepped 3D two-phase viscous CFD (k-ω SST + MYC-PLIC) on the 13.1 m Nootka Princess (20 t, I_yy = 215,000 kg·m²) in matched regular head waves (A = 0.25 m, λ = 18.0 m, U = 7.0 m/s) over 8.0 s in a 114.5 m wide stretched GPU basin (26.9 s solve). Renders the live 3D k-ω SST turbulent stern wake volume (ν_t + submerged |ω|, 60×28×16 R8 across all 80 frames) — orbit Under Keel or click Compare above to contrast real viscous wake separation against irrotational HullWave potential flow.","aliases":["nootka-seakeeping-regular","Nootka Princess Head Waves — Two-Phase VOF CFD (vs HullWave)","lamx seakeeping tank"],"facts":[{"label":"Geometry","value":"Nootka Princess 13.1 m (2-DOF A/B)"},{"label":"Regime","value":"U = 7.0 m/s, A = 0.25 m, λ = 18 m, VOF CFD"},{"label":"Key result","value":"Pitch +1.2..+5.1°, Fx 36.3 kN total"}]},"result-nootka-self-prop":{"slug":"result-nootka-self-prop","title":"Nootka Self-Propulsion","category":"3D Results · Self-Propulsion · 3–8 m/s","summary":"Coupled ITTC-78 self-propulsion operating curve on the 13.1 m (20 t) Nootka Princess with the @grad bulbous bow, a D = 0.72 m stern propeller (w = 0.12, t = 0.08, η_R = 1.01, η_S = 0.98), and a live-steerable NACA 0015 spade rudder in the slipstream. Across 3–8 m/s, the bulb's -26.1% drag reduction unloads the propeller (J = 0.529 → 0.584 at 7 m/s, boosting η_D from 52.7% to 56.3%), amplifying the 30.1 kW effective power savings into -69.0 kW (-30.8%) engine brake power (223.9 → 154.9 kW, 971 → 880 RPM). Sweep speed 3–8 m/s and steer the rudder live.","aliases":["nootka-self-prop","Nootka Princess ITTC-78 Self-Propulsion (3–8 m/s, D = 0.72 m Prop + Rudder)","lamx self-prop solve"],"facts":[{"label":"Geometry","value":"Nootka 13.1 m + Bulb + 0.72 m Prop"},{"label":"Regime","value":"U = 3–8 m/s, ITTC-78 (w=0.12, t=0.08)"},{"label":"Key result","value":"880 RPM, P_B 154.9 kW (-30.8% vs base), η_D 56.3%"}]},"result-vp1304-prop-opt":{"slug":"result-vp1304-prop-opt","title":"5-Blade Prop @grad","category":"3D Results · Propeller · @grad VLM","summary":"Reverse-mode @grad L-BFGS-B blade pitch + camber optimization on the 5-blade VP1304 marine propeller (D = 0.25 m, n = 15 rps, J = 1.0, Va = 3.75 m/s) followed by a 10-point open-water VLM polar sweep (J = 0.4..1.3, η_O 63.8% → 67.7%, peak 71.5% in 361 ms). Volumetric flow renders the contracting Rankine streamtube inflow, 5 helical tip vortices (CT = 0.72, V_slip = 4.91 m/s), and a live-steerable NACA 0015 spade rudder (-30°..+30° helm slider at right) backed by a 6-point 3D viscous k-ω SST CFD helm polar (16.3 s on Metal GPU: Fy = 338.5 N, CL = 0.50 at 18°). Click Compare above to flip directly to the real 3D viscous CFD wake of the baked prop + 18° rudder.","aliases":["vp1304-prop-opt","VP1304 5-Blade Propeller (@grad VLM Optimization & Open-Water Polar)","lamx prop opt + polar"],"facts":[{"label":"Geometry","value":"VP1304 5-blade propeller (D = 0.25 m)"},{"label":"Regime","value":"n = 15 rps, J = 0.4..1.3, @grad pitch+camber"},{"label":"Runtime","value":"361 ms opt · 10 ms sim"}]},"result-vp1304-rudder-cfd":{"slug":"result-vp1304-rudder-cfd","title":"Prop + Rudder CFD","category":"3D Results · Two-Phase CFD · A/B","summary":"3D sharp-GCIBM two-phase viscous CFD (k-ω SST + 5-level MG + MYC-PLIC) on the baked 5-blade VP1304 propeller + 18° NACA 0015 spade rudder & stock in the V_slip = 4.91 m/s slipstream (Re_c = 9.3×10⁵, 92×51×84 stretched grid = 394k cells, 480 steps in 12.8 s on Apple M4 Max Metal with 0 clip hits and 0.27% volume drift). Renders the real 3D k-ω SST vorticity + eddy-viscosity wake volume (|ω| up to 408 s⁻¹, 64×32×20 R8 across 60 frames) streaming off the blades, deflecting across the 18° rudder, and disturbing the shallow free surface above the stock.","aliases":["vp1304-rudder-cfd","VP1304 Prop + 18° Spade Rudder — 3D Viscous VOF CFD Wake","lamx interfoam tank"],"facts":[{"label":"Geometry","value":"VP1304 prop + 18° NACA 0015 rudder"},{"label":"Regime","value":"V_slip = 4.91 m/s, 3D k-ω SST VOF CFD"},{"label":"Key result","value":"Fy 338.5 N (CL 0.50), |ω| 408 s⁻¹ deflected wake"}]},"results":{"slug":"results","title":"Interactive 3D Results","category":"Interactive Tools","summary":"Live WebGL2 SDFBrick and 6-DOF free-surface raymarch viewer for Nootka Princess, Larry catamaran/T-foil, and VP1304 propeller/rudder simulations.","aliases":["results","3d viewer","nootka","larry","webgl"],"facts":[]},"reverse-mode-grad":{"slug":"reverse-mode-grad","title":"Reverse-mode @grad","category":"Methods & Formats","summary":"Compile-time reverse-mode automatic differentiation in Laminate, enabling gradient-based optimization of hull shapes, hydrofoils, propellers, and 6-DOF seakeeping.","aliases":["@grad","Reverse-mode AD","Automatic Differentiation","grad"],"facts":[{"label":"Differentiable modes","value":"Hydrostatics, HullWave, Foils, Propellers, Strip Theory"},{"label":"Backend","value":"C99 f64 (default), Metal GPU"},{"label":"Time-domain AD","value":"Revolve binomial checkpointing"}]},"scorecard":{"slug":"scorecard","title":"Mean V Validation Scorecard","category":"Verification & Validation","summary":"Full continuous Mean V validation scorecard across every solver, blind/calibration split, L1-L5 measurement level, and per-suite breakdown.","aliases":["scorecard","mean v grid","suites"],"facts":[]},"sdf-brick":{"slug":"sdf-brick","title":"SDFBrick","category":"Methods & Formats","summary":"Format-v2 two-level sparse-fine plus coarse signed-distance field brick shared across HullWave, InterFoam VOF, 6-DOF Seakeeping, LES, and GPU raymarch rendering.","aliases":["SDF Brick","SDFBrick v2","sdf-brick","signed-distance brick"],"facts":[{"label":"Format","value":"v2 two-level (sparse fine blocks + dense coarse)"},{"label":"CLI creation","value":"lamx sdf bake, lamx hull solve"},{"label":"Interactive demo","value":"[SDF Brick Explorer](sdf-brick-explorer.html)"}]},"seakeeping":{"slug":"seakeeping","title":"6-DOF Seakeeping","category":"Solvers","summary":"Two-phase viscous 6-DOF numerical wave basin with Stage-2 hybrid stretched grids, regular and JONSWAP irregular seas, and HullWave-to-VOF warm-start coupling.","aliases":["seakeeping","lamx seakeeping","HullWave->VOF Warm-Start","Wave Basin"],"facts":[{"label":"CLI commands","value":"lamx seakeeping tank, multifidelity"},{"label":"Fast Tier-1 sibling","value":"lamx seakeeping rao, irregular, roll-opt"},{"label":"Geometry","value":"SDFBrick (rigid SE(3) motion), analytic foils"}]},"solvers":{"slug":"solvers","title":"Capability Matrix","category":"Methods & Formats","summary":"Symbol-by-symbol comparison of geometry inputs, DOFs, reverse-mode @grad, physical regimes, predicted forces, V&V status, and Apple M4 Max runtimes across all seven active lamx modes (1-to-1 parity with docs/SOLVERS.md).","aliases":["Solvers","Capabilities","Solver Capabilities","SOLVERS.md"],"facts":[{"label":"Legend","value":"✓ validated · ≈ trends · ◐ partial · △ low abs. · · none"},{"label":"Active modes","value":"7 canonical lamx modes across 4 tiers"},{"label":"Legacy kernels","value":"None (all retired)"}]},"stretched-grids":{"slug":"stretched-grids","title":"Stretched Grids & Tank Limits","category":"Methods & Formats","summary":"Rectilinear stretched cut-cell grids (IfSdfSCell, SkSCell), dual-focus catamaran clustering, and open-water numerical tank confinement limits (W_eff/L, h/L, blockage, Fn_h).","aliases":["Tank Size Limits","Rectilinear Stretched Grids","Stretched Grids","check_tank_size"],"facts":[{"label":"Width limit","value":"W_eff / L >= 1.0"},{"label":"Depth limit","value":"h / L >= 0.45"},{"label":"Blockage limit","value":"A_hull / A_tank <= 1.5%"}]},"strip-theory":{"slug":"strip-theory","title":"Strip Theory & Roll Co-Design","category":"Solvers","summary":"Millisecond frequency-domain 6-DOF Salvesen-Tuck-Faltinsen strip theory with Lewis added mass, Kato-Ikeda roll damping, directional JONSWAP spectra, Ochi slamming, and @grad shape co-design.","aliases":["Strip Theory","lamx seakeeping rao","Roll Co-Design","STF"],"facts":[{"label":"CLI commands","value":"lamx seakeeping rao|irregular|strip-opt|roll-opt"},{"label":"Backends","value":"C99 f64, Apple Metal GPU"},{"label":"Geometry","value":"2D StationsSpec (.stations.json), .vbs.json"}]},"validation":{"slug":"validation","title":"Verification & Validation","category":"Verification & Validation","summary":"ASME V&V 20 and Oberkampf & Trucano verification and validation framework for Laminate Physics: code/solution/cross-code verification, 4-tier empirical pyramids, L1-L5 specificity, and open PIRT gaps.","aliases":["V&V","Validation","Verification","ASME V&V 20","PIRT"],"facts":[{"label":"Empirical Mean V","value":"0.837 (n = 334)"},{"label":"Blind EFD Mean V","value":"0.838 (n = 152)"},{"label":"Empirical gates","value":"201 / 292 met"}]},"visualization":{"slug":"visualization","title":"Visualization (render, serve, view)","category":"CLI & Workflows","summary":"Three ways to inspect Laminate Physics runs: headless cross-platform lamx render (PNG/APNG/MP4/.vtr), remote WebGL2 + SSE browser streaming via lamx serve / --serve, and native macOS Metal Lam Studio via lamx view.","aliases":["Visualization","lamx render","lamx serve","lamx view","Lam Studio"],"facts":[{"label":"Headless","value":"lamx render sdf|slice|wave|isosurface|sequence"},{"label":"Remote browser","value":"lamx serve & --serve (WebGL2 + SSE, Tailscale)"},{"label":"Native macOS","value":"lamx view mesh|sdf|play|plot|snapshot (Lam Studio)"}]},"wigley-hull":{"slug":"wigley-hull","title":"Wigley Hull","category":"Benchmarks","summary":"Classical parabolic mathematical hull used across Laminate Physics to validate steady wave resistance (Kajitani 1983) and 6-DOF head-seas seakeeping (Journee 1992 Wigley IV).","aliases":["Wigley","Wigley IV","Kajitani 1983","Journee 1992"],"facts":[{"label":"Geometry","value":"Analytic parabolic hull (preset = \"wigley\")"},{"label":"Calm-water EFD","value":"Kajitani et al. (1983) — 6 speeds"},{"label":"Seakeeping EFD","value":"Journée (1992) Wigley IV — head seas"}]},"workflow-toml":{"slug":"workflow-toml","title":"workflow.toml","category":"CLI & Workflows","summary":"Declarative multi-step workflow format for lamx that passes typed meshes, SDFBricks, wave fields, and optimization results in memory between solvers and renderers.","aliases":["Workflows","lamx run","workflow"],"facts":[{"label":"Runner","value":"lamx run <file.toml>"},{"label":"Dry-run check","value":"lamx run <file.toml> --dry-run (< 5 ms)"},{"label":"Live viewer","value":"--serve (HTML + SSE over SSH/Tailscale)"}]}};
window.__WIKI_NAV__ = [{"category":"Solvers","items":[{"slug":"hullwave","title":"HullWave"},{"slug":"hydrostatics","title":"Hydrostatics & Hull CAD"},{"slug":"propulsion","title":"Propellers & Self-Propulsion"},{"slug":"strip-theory","title":"Strip Theory & Roll Co-Design"},{"slug":"les","title":"Single-Phase LES"},{"slug":"interfoam","title":"InterFoam VOF"},{"slug":"seakeeping","title":"6-DOF Seakeeping"}]},{"category":"Methods & Formats","items":[{"slug":"sdf-brick","title":"SDFBrick"},{"slug":"gcibm","title":"GCIBM"},{"slug":"reverse-mode-grad","title":"Reverse-mode @grad"},{"slug":"stretched-grids","title":"Stretched Grids & Tank Limits"},{"slug":"hydro-architecture","title":"Unified Hydrodynamic Architecture"},{"slug":"solvers","title":"Capability Matrix"}]},{"category":"Benchmarks","items":[{"slug":"wigley-hull","title":"Wigley Hull"},{"slug":"dtmb-5415","title":"DTMB 5415"},{"slug":"hummingbird","title":"Hummingbird (NACRA F18)"},{"slug":"jbc-vp1304","title":"JBC & PPTC VP1304"},{"slug":"marin-dambreak","title":"MARIN Dam Break & LeVeque Swirl"}]},{"category":"Verification & Validation","items":[{"slug":"validation","title":"Verification & Validation"},{"slug":"mean-v","title":"Mean V"},{"slug":"blind-validation","title":"Blind vs. Calibration Split"}]},{"category":"CLI & Workflows","items":[{"slug":"lamx","title":"CLI & Workflows (lamx)"},{"slug":"workflow-toml","title":"workflow.toml"},{"slug":"visualization","title":"Visualization (render, serve, view)"},{"slug":"bazel-build","title":"Building with Bazel"}]},{"category":"3D Results","items":[{"slug":"result-nootka-hullwave","title":"Nootka Kelvin Wake"},{"slug":"result-nootka-hullwave-bulb","title":"Nootka @grad Bulb"},{"slug":"result-larry-catamaran-hullwave","title":"Larry Catamaran Wake"},{"slug":"result-nootka-hullwave-regular","title":"Nootka Head Waves · HW"},{"slug":"result-nootka-seakeeping-regular","title":"Nootka Head Waves · VOF"},{"slug":"result-larry-storm-hullborne","title":"Larry Hull-Borne Chop"},{"slug":"result-larry-storm-foiling","title":"Larry T-Foil Chop"},{"slug":"result-larry-tfoil-takeoff","title":"Larry Takeoff (HullWave)"},{"slug":"result-larry-tfoil-takeoff-vof","title":"Larry Takeoff (VOF CFD)"},{"slug":"result-larry-vof-storm","title":"Larry 90° Turn (Bare VOF)"},{"slug":"result-larry-vof-storm-tfoil","title":"Larry 90° Turn (T-Foil VOF)"},{"slug":"result-vp1304-prop-opt","title":"5-Blade Prop @grad"},{"slug":"result-vp1304-rudder-cfd","title":"Prop + Rudder CFD"},{"slug":"result-nootka-self-prop","title":"Nootka Self-Propulsion"},{"slug":"result-nootka-seakeeping-jonswap","title":"Nootka 6-DOF Broach"}]}];

// Laminate Physics Wiki — instant search, Wikipedia-style hover previews, TOC scroll-spy, theme toggle
(function () {
  "use strict";

  // 1. Light / Dark theme toggle
  var root = document.documentElement;
  var savedTheme = localStorage.getItem("lam_wiki_theme");
  if (savedTheme === "light" || savedTheme === "dark") {
    root.setAttribute("data-theme", savedTheme);
  }
  var themeBtn = document.getElementById("wiki-theme-toggle");
  function updateThemeLabel() {
    if (!themeBtn) return;
    var cur = root.getAttribute("data-theme");
    var dark = cur === "dark" || (!cur && window.matchMedia("(prefers-color-scheme: dark)").matches);
    themeBtn.textContent = dark ? "Light" : "Dark";
  }
  updateThemeLabel();
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var cur = root.getAttribute("data-theme");
      var dark = cur === "dark" || (!cur && window.matchMedia("(prefers-color-scheme: dark)").matches);
      var next = dark ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("lam_wiki_theme", next);
      updateThemeLabel();
    });
  }

  // 2. Load previews & search data lazily (also works via inline fallback for file:// viewing)
  var indexData = window.__WIKI_INDEX__ || null;
  function loadIndex(cb) {
    if (indexData) return cb(indexData);
    fetch("wiki-previews.json")
      .then(function (r) { return r.json(); })
      .then(function (d) { indexData = d; cb(d); })
      .catch(function () {});
  }

  // 2.5 Hydrate shared Topics sidebar & bottom Navbox on standalone wiki-chrome pages (scorecard.html, results.html)
  var navGroups = window.__WIKI_NAV__ || null;
  if (navGroups) {
    var topicsMount = document.getElementById("wiki-topics-mount");
    if (topicsMount) {
      topicsMount.innerHTML =
        '<div class="sidebar-section"><div class="sidebar-heading">Topics</div>' +
        navGroups
          .map(function (g) {
            return (
              '<div class="browse-group"><div class="browse-group-title">' +
              escapeHtml(g.category) +
              '</div><ul class="browse-list">' +
              g.items
                .map(function (it) {
                  return (
                    '<li><a class="wikilink" href="' +
                    it.slug +
                    '.html" data-wiki-slug="' +
                    it.slug +
                    '">' +
                    escapeHtml(it.title) +
                    "</a></li>"
                  );
                })
                .join("") +
              "</ul></div>"
            );
          })
          .join("") +
        "</div>";
    }
    var navboxMount = document.getElementById("wiki-navbox-mount");
    if (navboxMount) {
      navboxMount.innerHTML =
        '<nav class="navbox" aria-label="Wiki directory"><div class="navbox-title"><a href="index.html">Laminate Physics Wiki</a></div><table><tbody>' +
        navGroups
          .map(function (g) {
            return (
              '<tr><th scope="row">' +
              escapeHtml(g.category) +
              '</th><td class="navbox-items">' +
              g.items
                .map(function (it) {
                  return (
                    '<span><a class="wikilink" href="' +
                    it.slug +
                    '.html" data-wiki-slug="' +
                    it.slug +
                    '">' +
                    escapeHtml(it.title) +
                    "</a></span>"
                  );
                })
                .join("") +
              "</td></tr>"
            );
          })
          .join("") +
        "</tbody></table></nav>";
    }
  }

  // 3. Instant search (/ or Cmd+K)
  var input = document.getElementById("wiki-search");
  var resultsEl = document.getElementById("wiki-search-results");
  var activeIdx = -1;
  var currentMatches = [];

  function escapeHtml(s) {
    return String(s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderSearch(query) {
    if (!resultsEl) return;
    var q = query.trim().toLowerCase();
    if (!q) {
      resultsEl.classList.remove("open");
      resultsEl.innerHTML = "";
      currentMatches = [];
      activeIdx = -1;
      return;
    }
    loadIndex(function (data) {
      var pages = Object.values(data);
      currentMatches = pages
        .map(function (p) {
          var t = p.title.toLowerCase();
          var s = p.summary.toLowerCase();
          var c = p.category.toLowerCase();
          var a = (p.aliases || []).join(" ").toLowerCase();
          var score = 0;
          if (t === q) score += 100;
          else if (t.startsWith(q)) score += 60;
          else if (t.includes(q)) score += 40;
          if (a.includes(q)) score += 30;
          if (c.includes(q)) score += 15;
          if (s.includes(q)) score += 10;
          return { page: p, score: score };
        })
        .filter(function (m) { return m.score > 0; })
        .sort(function (a, b) { return b.score - a.score || a.page.title.localeCompare(b.page.title); })
        .slice(0, 8);

      activeIdx = currentMatches.length ? 0 : -1;
      if (!currentMatches.length) {
        resultsEl.innerHTML = '<div class="wiki-search-item"><div class="wiki-search-desc">No matching articles.</div></div>';
      } else {
        resultsEl.innerHTML = currentMatches
          .map(function (m, idx) {
            var p = m.page;
            return (
              '<a class="wiki-search-item' + (idx === 0 ? " active" : "") + '" href="' + p.slug + '.html">' +
              '<span class="wiki-search-title">' + escapeHtml(p.title) + "</span>" +
              '<span class="wiki-search-cat">' + escapeHtml(p.category) + "</span>" +
              '<div class="wiki-search-desc">' + escapeHtml(p.summary) + "</div>" +
              "</a>"
            );
          })
          .join("");
      }
      resultsEl.classList.add("open");
    });
  }

  if (input) {
    input.addEventListener("input", function () { renderSearch(input.value); });
    input.addEventListener("focus", function () { if (input.value.trim()) renderSearch(input.value); });
    input.addEventListener("keydown", function (e) {
      if (!resultsEl || !resultsEl.classList.contains("open")) return;
      var items = resultsEl.querySelectorAll("a.wiki-search-item");
      if (!items.length) return;
      if (e.key === "ArrowDown") {
        e.preventDefault();
        activeIdx = (activeIdx + 1) % items.length;
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        activeIdx = (activeIdx - 1 + items.length) % items.length;
      } else if (e.key === "Enter" && activeIdx >= 0) {
        e.preventDefault();
        window.location.href = items[activeIdx].getAttribute("href");
        return;
      } else if (e.key === "Escape") {
        resultsEl.classList.remove("open");
        input.blur();
        return;
      }
      items.forEach(function (el, idx) {
        el.classList.toggle("active", idx === activeIdx);
      });
    });
    document.addEventListener("click", function (e) {
      if (resultsEl && !resultsEl.contains(e.target) && e.target !== input) {
        resultsEl.classList.remove("open");
      }
    });
  }

  document.addEventListener("keydown", function (e) {
    if (!input) return;
    var tag = document.activeElement ? document.activeElement.tagName : "";
    var typing = tag === "INPUT" || tag === "TEXTAREA";
    if ((e.key === "/" && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k")) {
      e.preventDefault();
      input.focus();
      input.select();
    }
  });

  // 4. Wikipedia-style Hover Page Previews
  var card = document.createElement("div");
  card.className = "wiki-preview-card";
  card.setAttribute("role", "tooltip");
  document.body.appendChild(card);

  var hoverTimer = null;
  function hidePreview() {
    clearTimeout(hoverTimer);
    card.classList.remove("visible");
  }

  document.querySelectorAll("a.wikilink[data-wiki-slug]").forEach(function (link) {
    link.addEventListener("mouseenter", function () {
      var slug = link.getAttribute("data-wiki-slug");
      hoverTimer = setTimeout(function () {
        loadIndex(function (data) {
          var p = data[slug];
          if (!p) return;
          var factsHtml = "";
          if (p.facts && p.facts.length) {
            factsHtml =
              '<div class="wiki-preview-facts">' +
              p.facts
                .slice(0, 3)
                .map(function (f) {
                  return "<div><strong>" + escapeHtml(f.label) + ":</strong> " + escapeHtml(f.value) + "</div>";
                })
                .join("") +
              "</div>";
          }
          card.innerHTML =
            '<div class="wiki-preview-cat">' + escapeHtml(p.category) + "</div>" +
            '<div class="wiki-preview-title">' + escapeHtml(p.title) + "</div>" +
            '<p class="wiki-preview-summary">' + escapeHtml(p.summary) + "</p>" +
            factsHtml;

          var rect = link.getBoundingClientRect();
          var cardW = 320;
          var left = Math.min(window.innerWidth - cardW - 14, Math.max(14, rect.left));
          var top = rect.bottom + 8;
          if (top + 180 > window.innerHeight && rect.top > 200) {
            top = Math.max(14, rect.top - 170);
          }
          card.style.left = left + "px";
          card.style.top = top + "px";
          card.classList.add("visible");
        });
      }, 210);
    });
    link.addEventListener("mouseleave", hidePreview);
    link.addEventListener("click", hidePreview);
  });
  window.addEventListener("scroll", hidePreview, { passive: true });

  // 5. Scroll-spy active TOC highlight
  var tocLinks = Array.from(document.querySelectorAll(".toc-list a"));
  if (tocLinks.length && "IntersectionObserver" in window) {
    var headings = tocLinks
      .map(function (a) {
        var id = a.getAttribute("href").slice(1);
        return { a: a, el: document.getElementById(id) };
      })
      .filter(function (x) { return x.el; });

    var observer = new IntersectionObserver(
      function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            tocLinks.forEach(function (a) { a.classList.remove("active"); });
            var match = headings.find(function (h) { return h.el === entry.target; });
            if (match) match.a.classList.add("active");
          }
        });
      },
      { rootMargin: "-64px 0px -70% 0px", threshold: 0 }
    );
    headings.forEach(function (h) { observer.observe(h.el); });
  }
})();

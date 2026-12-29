//! Generalized 6-DOF frequency-domain STF strip-theory seakeeping & JONSWAP irregular-sea `@grad`
//! optimization (`lam_seakeeping/seakeeping_strip.lay`), variational B-spline + Kato/Ikeda/bilge-keel
//! roll-damping `@grad` co-design (`lam_hydro/hull_roll_opt.lay`), differentiable 3D two-phase cut-cell
//! FSI & 6-DOF wave-tank adjoint (`lam_seakeeping/seakeeping_fsi_grad.lay`), and forward turbulent
//! `k-omega SST` + 5-level MG wave-basin simulation (`lam_seakeeping/seakeeping.lay`).

pub mod fsi_grad;
pub mod roll_opt;
pub mod stretched_tank;
pub mod strip;
pub mod wave_tank;

pub use lam_gen_hull_roll_opt as hull_roll_opt_gen;
pub use lam_gen_seakeeping as seakeeping_gen;
pub use lam_gen_seakeeping_fsi_grad as seakeeping_fsi_grad_gen;
pub use lam_gen_seakeeping_strip as seakeeping_strip_gen;

pub use fsi_grad::{
    Fsi6DofGradResult, Fsi6DofResult, FsiDomainKind, FsiDragGradResult, FsiDragResult,
    FsiOptConfig, FsiOptReport, FsiPhysSpec, FsiRigidSpec, FsiTankSpec, FsiWaveSpec,
    SeakeepingFsiSolver,
};
pub use roll_opt::{
    HullRollOptSolver, RollHydroGrad, RollHydroMetrics, RollOptConfig, RollOptReport,
    RollPhysConfig,
};
pub use strip::{
    IrregularSeaConfig, IrregularSeaGrad, IrregularSeaResult, StripHydroSummary, StripOptConfig,
    StripOptReport, StripPolarConfig, StripPolarSummary, StripSection, StripSeakeepingSolver,
    StripVesselSpec,
};
pub use stretched_tank::{
    StretchedTankGrid, StretchedWaveTankConfig, VofWarmStart, WarmStartStats,
    compute_sigma_grad_phi, estimate_brick_dimensions, hw_to_sk_pose, make_stretched_axis,
    measure_settling_step, project_hullwave_to_vof_ic,
};
pub use wave_tank::{
    SeakeepingStepDiag, SeakeepingTankResult, SeakeepingWaveTankSolver, WaveTankConfig,
    WaveTankFrameSnapshot, WaveTankHullKind, WaveTankIrregularSeaSpec, WaveTankWaveSpec,
};

pub const SEAKEEPING_GUIDE_MD: &str = r#"# 6-DOF Seakeeping, Irregular Seas, Roll Co-Design & Two-Phase FSI (`lamx seakeeping`)

Provides fast 6-DOF Salvesen–Tuck–Faltinsen (STF) frequency-domain RAO polars, directional JONSWAP
irregular-sea RMS motion/acceleration/slamming & ISO 2631-1 seasickness (`seakeeping_strip`),
variational B-spline + Kato/Ikeda/bilge-keel roll-damping `@grad` co-design (`hull_roll_opt`),
differentiable 3D two-phase cut-cell FSI & 6-DOF wave-tank rollouts (`seakeeping_fsi_grad`), and
forward two-phase `k-omega SST` + 5-level multigrid wave-basin steps (`seakeeping`).

## Commands

```bash
# 6-DOF frequency x heading RAO polar + Gerritsma-Beukelman added resistance from .stations.json or preset
lamx seakeeping rao --preset wigley --speed 1.085 --headings 90,135,180 -o wigley_rao.table.json

# Directional JONSWAP irregular-sea 6-DOF RMS motions, bow accel (g), MSI (%) & Ochi slamming
lamx seakeeping irregular --stations hull.stations.json --hs 2.5 --tp 8.0 --heading-deg 135 --speed 5.0 --json

# @grad L-BFGS-B station-beam seakeeping optimization (minimizes bow accel & added wave drag at fixed volume)
lamx seakeeping strip-opt hull.stations.json --hs 0.12 --tp 1.5 --speed 1.2 --check-fd -o seakeep_opt.stations.json

# @grad B-spline hull + bilge-keel roll-damping co-design (`hull_roll_opt`)
lamx seakeeping roll-opt --preset wigley --zeta-target 0.085 --speed 1.2 --check-fd -o roll_opt.vbs.json

# Differentiable 3D cut-cell two-phase FSI / 6-DOF wave-tank rollout (`seakeeping_fsi_grad`)
lamx seakeeping fsi hull.sdf --steps 20 --speed 1.0 --grad --json

# @grad L-BFGS-B two-phase FSI trim & SDF hull shape optimization
lamx seakeeping fsi-opt hull.sdf --steps 10 --speed 1.0 --check-fd -o opt_fsi.sdf

# Forward two-phase k-omega SST + 5-level MG wave-basin simulation (`seakeeping`)
lamx seakeeping tank --brick hull.sdf --steps 25 --speed 1.2 --wave-amp 0.03 --wave-len 3.0 -o tank_hist.table.json

# Multi-fidelity HullWave -> Stage-2 Stretched Hybrid VOF warm-start pipeline
lamx seakeeping multifidelity hull.sdf --speed 1.2 --steps 40 --free-2dof --compare-cold -o mf.table.json
```
"#;

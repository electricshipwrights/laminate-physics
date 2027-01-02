//! Generalized 6-DOF frequency-domain STF strip-theory seakeeping & JONSWAP irregular-sea `@grad`
//! optimization (`lam_seakeeping/seakeeping_strip.lay`), variational B-spline + Kato/Ikeda/bilge-keel
//! roll-damping `@grad` co-design (`lam_hydro/hull_roll_opt.lay`), and forward turbulent
//! `k-omega SST` + 5-level MG wave-basin simulation (`lam_seakeeping/seakeeping.lay`).

pub mod roll_opt;
pub mod stretched_tank;
pub mod strip;
pub mod tank_common;
pub mod wave_tank;

pub use lam_gen_hull_roll_opt as hull_roll_opt_gen;
pub use lam_gen_seakeeping as seakeeping_gen;
pub use lam_gen_seakeeping_strip as seakeeping_strip_gen;
pub use tank_common::{
    ANG_LIMITS_RAD, AccFilterDampingBias, POS_LIMITS_M, RigidState6Dof, SkCell, SkCfg, SkDims,
    SkFrame, SkImplicitFsiConfig, SkImplicitFsiRow, SkImplicitFsiTrace, SkSCell, SkSea,
    SkStretchedFsiRunner, SkWrench8, SymmetryWall, TANK_MAX_BLOCKAGE, TANK_MAX_DEPTH_FROUDE,
    TANK_MIN_DEPTH_OVER_L, TANK_MIN_WIDTH_OVER_L, TankDiagCell, TankLayout, TankSizeConfig,
    TankSizeReport, TankWallClearance, acc_filter_damping_bias, advance_fsi_6dof, check_tank_size,
    check_wall_clearance, euler_zyx_to_quat, make_sk_cell, make_sk_scell, pack_sk_cfg,
    pack_sk_cfg_full, pack_sk_dims, pack_sk_frame, pack_sk_frame_inertial, quat_to_euler_zyx,
    shift_brick_origin, validate_acc_filter_gamma,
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
    StretchedTankGrid, StretchedWaveTankConfig, SubgridFoilSpec, VofWarmStart, WarmStartStats,
    compute_frame_rot_couplings, compute_sigma_grad_phi, estimate_brick_dimensions, hw_to_sk_pose,
    ittc57_cf, ittc57_friction_drag, make_dual_focus_axis, make_stretched_axis,
    measure_settling_step, project_hullwave_to_vof_ic,
};
pub use wave_tank::{
    SeakeepingStepDiag, SeakeepingTankResult, SeakeepingWaveTankSolver, WaveTankConfig,
    WaveTankFrameSnapshot, WaveTankHullKind, WaveTankIrregularSeaSpec, WaveTankWaveSpec,
};

pub const SEAKEEPING_GUIDE_MD: &str = r#"# 6-DOF Seakeeping, Irregular Seas, Roll Co-Design & Two-Phase Wave Basin (`lamx seakeeping`)

Provides fast 6-DOF Salvesen–Tuck–Faltinsen (STF) frequency-domain RAO polars, directional JONSWAP
irregular-sea RMS motion/acceleration/slamming & ISO 2631-1 seasickness (`seakeeping_strip`),
variational B-spline + Kato/Ikeda/bilge-keel roll-damping `@grad` co-design (`hull_roll_opt`), and
forward two-phase `k-omega SST` + 5-level multigrid wave-basin steps (`seakeeping`). For
differentiable time-domain 6-DOF potential-flow seakeeping and `@grad` hull optimization, use
`lamx hullwave seakeeping` (`hullwave_grad_td`).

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

# Forward two-phase k-omega SST + 5-level MG wave-basin simulation (`seakeeping`)
lamx seakeeping tank --brick hull.sdf --steps 25 --speed 1.2 --wave-amp 0.03 --wave-len 3.0 -o tank_hist.table.json

# Multi-fidelity HullWave -> Stage-2 Stretched Hybrid VOF warm-start pipeline
lamx seakeeping multifidelity hull.sdf --speed 1.2 --steps 40 --free-2dof --compare-cold -o mf.table.json
```
"#;

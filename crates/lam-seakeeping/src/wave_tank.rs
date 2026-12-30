//! Forward turbulent two-phase wave-basin solver (`lam_seakeeping/seakeeping.lay`).
//!
//! Uses only active preferred `AGENTS.md` stages:
//! - Format-v2 two-level SDF brick (`sk0_sdf_two_level_hull`) or analytic Wigley (`sk0_sdf_hull`),
//! - Menter (2003) two-equation `k-omega SST` with Larsen–Fuhrman (2018) wave limiter & Egorov
//!   free-surface damping (`sk2_mom_sst_predict`),
//! - Sync-free 5-level Exact-Galerkin multigrid (`sk4_prgh_mg`) or 8-level MG-PCG (`sk4_prgh_poisson_pcg`),
//! - Sub-cycled VOF + velocity projection (`sk5_vof_vel_step`),
//! - Control-volume forces/moments (`sk6_forces_moments`) & CFL diagnostics (`sk6_cfl_diag`).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use lam_artifacts::{SdfBrickArtifact, TableArtifact, VolumeFieldArtifact, WaveFieldArtifact};
use lam_rt::Runtime;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::seakeeping_gen as sk;

#[derive(Clone, Debug)]
pub enum WaveTankHullKind {
    /// Analytic Wigley / chine hull (`L`, `B`, `T`, `F`, `chine`).
    Analytic {
        length_m: f64,
        beam_m: f64,
        draft_m: f64,
        freeboard_m: f64,
        chine: f64,
    },
    /// Format-v2 two-level `SDFBrick` (`sk0_sdf_two_level_hull`).
    Brick(SdfBrickArtifact),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WaveTankWaveSpec {
    #[serde(default)]
    pub amp_m: f64,
    #[serde(default = "default_wlen")]
    pub wavelength_m: f64,
    #[serde(default)]
    pub direction_deg: f64,
    /// Smooth linear ramp duration [s] from calm water (`0` = full amplitude immediately).
    #[serde(default = "default_ramp_s")]
    pub ramp_s: f64,
}

fn default_wlen() -> f64 {
    3.0
}
fn default_ramp_s() -> f64 {
    0.5
}

impl Default for WaveTankWaveSpec {
    fn default() -> Self {
        Self {
            amp_m: 0.0,
            wavelength_m: default_wlen(),
            direction_deg: 0.0,
            ramp_s: default_ramp_s(),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WaveTankIrregularSeaSpec {
    /// Significant wave height `H_s` [m] (must be finite and > 0).
    pub hs_m: f64,
    /// Peak spectral period `T_p` [s] (must be finite and > 0).
    pub tp_s: f64,
    /// JONSWAP peak enhancement factor `gamma` (typically `3.3`).
    #[serde(default = "default_jonswap_gamma")]
    pub gamma: f64,
    /// Mean propagation direction [deg] (`0` = `+x` head sea in tank coordinates).
    #[serde(default)]
    pub direction_deg: f64,
    /// Directional spreading half-angle [deg] (`0` = long-crested, `15..30` = short-crested 3D sea).
    #[serde(default)]
    pub spread_deg: f64,
    /// Number of discrete JONSWAP wave components (clamped to `1..=32`, default `24`).
    #[serde(default = "default_n_sea_comp")]
    pub n_components: usize,
    /// Deterministic PRNG seed for component phases and directional offsets.
    #[serde(default = "default_sea_seed")]
    pub seed: u64,
    /// Smooth startup ramp duration [s] from calm water (`0` = full energy immediately).
    #[serde(default = "default_irreg_ramp_s")]
    pub ramp_s: f64,
}

fn default_jonswap_gamma() -> f64 {
    3.3
}
fn default_n_sea_comp() -> usize {
    24
}
fn default_sea_seed() -> u64 {
    42
}
fn default_irreg_ramp_s() -> f64 {
    0.35
}

impl WaveTankIrregularSeaSpec {
    pub fn validate(&self) -> Result<(), String> {
        if !self.hs_m.is_finite() || self.hs_m <= 0.0 {
            return Err(format!("irregular sea `hs_m` must be finite and > 0 (got {})", self.hs_m));
        }
        if !self.tp_s.is_finite() || self.tp_s <= 0.0 {
            return Err(format!("irregular sea `tp_s` must be finite and > 0 (got {})", self.tp_s));
        }
        if !self.gamma.is_finite() || self.gamma < 1.0 {
            return Err(format!("irregular sea `gamma` must be finite and >= 1.0 (got {})", self.gamma));
        }
        if !self.direction_deg.is_finite() || !self.spread_deg.is_finite() || !self.ramp_s.is_finite() || self.ramp_s < 0.0 {
            return Err("irregular sea direction, spread, and ramp_s must be finite (ramp_s >= 0)".to_string());
        }
        Ok(())
    }
}

/// Live snapshot passed to the per-frame callback during [`SeakeepingWaveTankSolver::run_simulation_with_frames`].
#[derive(Clone, Debug)]
pub struct WaveTankFrameSnapshot {
    pub step: usize,
    pub t_s: f64,
    pub cg: [f64; 3],
    pub pitch_rad: f64,
    pub heave_m: f64,
    pub fx_n: f64,
    pub fz_n: f64,
    pub my_nm: f64,
    pub max_co: f64,
    pub field: VolumeFieldArtifact,
    pub wave: WaveFieldArtifact,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct WaveTankConfig {
    pub dims: [usize; 3],
    pub dx: f64,
    pub dt: f64,
    /// Water depth `h` [m] (`z = 0` is placed on an exact horizontal cell face `iz = water_layers`).
    pub water_layers: usize,
    #[serde(default)]
    pub u_inf: f64,
    #[serde(default)]
    pub wave: WaveTankWaveSpec,
    /// Optional 32-component directional JONSWAP irregular sea state (`SkSea`).
    #[serde(default)]
    pub irregular_sea: Option<WaveTankIrregularSeaSpec>,
    #[serde(default)]
    pub cg0: [f64; 3],
    #[serde(default)]
    pub demihull_offset: f64,
    /// Use 8-level MG-PCG (`sk4_prgh_poisson_pcg`) instead of sync-free 5-level MG (`sk4_prgh_mg`).
    #[serde(default)]
    pub use_pcg: bool,
    /// Include longitudinal wave-maker & absorbing beach ramps on `x` ends (otherwise closed walls).
    #[serde(default = "default_true")]
    pub wave_sponges: bool,
    /// Optional 2-DOF heave+pitch host coupling (`Some((mass_kg, i_yy_kg_m2))` integrates heave & pitch).
    #[serde(default)]
    pub free_heave_pitch: Option<(f64, f64)>,
    /// When true and `free_heave_pitch` is `None`, auto-estimates `(mass_kg, i_yy)` from rest buoyancy & length.
    #[serde(default)]
    pub free_heave_pitch_auto: bool,
}

fn default_true() -> bool {
    true
}

impl WaveTankConfig {
    /// Builds a compact free-surface head-sea wave channel around a hull of length `l_ref`.
    pub fn auto_head_sea_channel(l_ref: f64, dx: f64, u_inf: f64, wave: WaveTankWaveSpec) -> Self {
        let nx = (((2.8 * l_ref.max(0.8)) / dx).ceil() as usize).clamp(24, 160);
        let ny = (((0.9 * l_ref.max(0.6)) / dx).ceil() as usize).clamp(8, 40);
        let water_layers = (((0.45 * l_ref.max(0.5)) / dx).ceil() as usize).clamp(4, 24);
        let air_layers = (water_layers / 2).max(3);
        // +1 bed wall at iz=0, +1 atmosphere at iz=nz-1
        let nz = 1 + water_layers + air_layers + 1;
        let dt = (0.15 * dx / u_inf.abs().max(1.5)).min(0.01);
        Self {
            dims: [nx, ny, nz],
            dx,
            dt,
            water_layers,
            u_inf,
            wave,
            irregular_sea: None,
            cg0: [0.0, 0.0, 0.0],
            demihull_offset: 0.0,
            use_pcg: false,
            wave_sponges: true,
            free_heave_pitch: None,
            free_heave_pitch_auto: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SeakeepingStepDiag {
    pub step: usize,
    pub t_s: f64,
    pub water_vol_m3: f64,
    pub kin_energy_j: f64,
    pub force_n: [f64; 3],
    pub moment_nm: [f64; 3],
    pub max_co: f64,
    pub max_u_water_mps: f64,
    pub vel_clip_hits: f64,
    pub vof_clip_hits: f64,
    pub heave_m: f64,
    pub pitch_deg: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SeakeepingTankResult {
    pub backend: String,
    pub n_cells: usize,
    pub steps: usize,
    pub initial_water_vol_m3: f64,
    pub final_water_vol_m3: f64,
    pub mass_conservation_rel_err: f64,
    pub mean_fx_n: f64,
    pub mean_fz_n: f64,
    pub mean_my_nm: f64,
    pub max_co: f64,
    pub total_clip_hits: f64,
    pub last_step: SeakeepingStepDiag,
}

/// Forward turbulent `k-omega SST` + 5-level MG wave-basin solver (`lam_seakeeping/seakeeping.lay`).
pub struct SeakeepingWaveTankSolver {
    kernels: sk::SeakeepingKernels,
}

impl SeakeepingWaveTankSolver {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = sk::SeakeepingKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn raw_kernels(&self) -> &sk::SeakeepingKernels {
        &self.kernels
    }

    /// Runs `steps` time steps of the two-phase `k-omega SST` + 5-level MG wave tank and emits a
    /// time-history `TableArtifact`.
    pub fn run_simulation(
        &self,
        hull: &WaveTankHullKind,
        cfg: &WaveTankConfig,
        steps: usize,
    ) -> Result<(SeakeepingTankResult, TableArtifact), String> {
        let mut noop = |_frame: WaveTankFrameSnapshot| -> Result<(), String> { Ok(()) };
        let (res, tbl, _) = self.run_simulation_impl(hull, cfg, steps, false, 0, &mut noop)?;
        Ok((res, tbl))
    }

    /// Runs `run_simulation` and also captures the final 3D [`VolumeFieldArtifact`] and
    /// column-integrated free-surface [`WaveFieldArtifact`] (`eta(x, y)` relative to `z = 0`).
    pub fn run_simulation_with_field(
        &self,
        hull: &WaveTankHullKind,
        cfg: &WaveTankConfig,
        steps: usize,
    ) -> Result<
        (
            SeakeepingTankResult,
            TableArtifact,
            VolumeFieldArtifact,
            WaveFieldArtifact,
        ),
        String,
    > {
        let mut noop = |_frame: WaveTankFrameSnapshot| -> Result<(), String> { Ok(()) };
        let (res, tbl, fields) = self.run_simulation_impl(hull, cfg, steps, true, 0, &mut noop)?;
        let (vf, wf) = fields.expect("fields requested");
        Ok((res, tbl, vf, wf))
    }

    /// Runs `run_simulation` and invokes `on_frame` every `frame_every` steps (plus step `steps`)
    /// with the live 3D volume field, free-surface wave field, and 2-DOF hull `(cg, pitch_rad)`
    /// pose for in-loop raymarched animation / video / storyboard generation.
    pub fn run_simulation_with_frames<F>(
        &self,
        hull: &WaveTankHullKind,
        cfg: &WaveTankConfig,
        steps: usize,
        frame_every: usize,
        mut on_frame: F,
    ) -> Result<
        (
            SeakeepingTankResult,
            TableArtifact,
            VolumeFieldArtifact,
            WaveFieldArtifact,
        ),
        String,
    >
    where
        F: FnMut(WaveTankFrameSnapshot) -> Result<(), String>,
    {
        let stride = frame_every.max(1);
        let (res, tbl, fields) =
            self.run_simulation_impl(hull, cfg, steps, true, stride, &mut on_frame)?;
        let (vf, wf) = fields.expect("fields requested");
        Ok((res, tbl, vf, wf))
    }

    fn run_simulation_impl<F>(
        &self,
        hull: &WaveTankHullKind,
        cfg: &WaveTankConfig,
        steps: usize,
        capture_field: bool,
        frame_every: usize,
        on_frame: &mut F,
    ) -> Result<
        (
            SeakeepingTankResult,
            TableArtifact,
            Option<(VolumeFieldArtifact, WaveFieldArtifact)>,
        ),
        String,
    >
    where
        F: FnMut(WaveTankFrameSnapshot) -> Result<(), String>,
    {
        let rt = self.runtime();
        let [nx, ny, nz] = cfg.dims;
        if nx < 4 || ny < 3 || cfg.water_layers < 1 {
            return Err(format!(
                "invalid wave tank dims={:?}, water_layers={} (require nx>=4, ny>=3, water_layers>=1)",
                cfg.dims, cfg.water_layers
            ));
        }
        if nz < cfg.water_layers + 3 {
            return Err(format!(
                "nz={nz} must be >= water_layers ({}) + 3 (bed + water + air + atmosphere)",
                cfg.water_layers
            ));
        }
        if !cfg.dx.is_finite() || cfg.dx <= 0.0 || !cfg.dt.is_finite() || cfg.dt <= 0.0 {
            return Err(format!(
                "invalid wave tank spacing/step dx={}, dt={} (must be finite and > 0)",
                cfg.dx, cfg.dt
            ));
        }
        if let Some((mass_kg, i_yy)) = cfg.free_heave_pitch
            && (!mass_kg.is_finite() || mass_kg <= 0.0 || !i_yy.is_finite() || i_yy <= 0.0)
        {
            return Err(format!(
                "invalid free_heave_pitch=(mass_kg={mass_kg}, i_yy={i_yy}) (must be finite and > 0)"
            ));
        }
        if let Some(irreg) = &cfg.irregular_sea {
            irreg.validate()?;
        }
        let n = nx * ny * nz;
        let dx = cfg.dx as f32;
        let water_depth = (cfg.water_layers as f32) * dx;
        let dims_tup = sk::Tuple2_7 {
            _1: nx as i32,
            _2: sk::Tuple2_8 {
                _1: ny as i32,
                _2: nz as i32,
            },
        };

        // Place x = 0 at tank mid-length, y = 0 at mid-width, z = 0 on the exact face above `iz = water_layers`
        let x0 = -0.5 * ((nx as f32) - 1.0) * dx;
        let y0 = -0.5 * ((ny as f32) - 1.0) * dx;
        let z0 = -((cfg.water_layers as f32) + 0.5) * dx;

        let wm_len = if cfg.wave_sponges { (nx / 6).max(2) } else { 0 };
        let bc_len = if cfg.wave_sponges { (nx / 6).max(2) } else { 0 };

        let mut init_cells = Vec::with_capacity(n);
        for ix in 0..nx {
            let x = x0 + (ix as f32) * dx;
            for iy in 0..ny {
                let y = y0 + (iy as f32) * dx;
                for iz in 0..nz {
                    let z = z0 + (iz as f32) * dx;
                    let bc = if iz == 0 {
                        -1.25f32
                    } else if iz == nz - 1 {
                        -2.0f32
                    } else if iy == 0 || iy == ny - 1 {
                        -1.25f32
                    } else if !cfg.wave_sponges && (ix == 0 || ix == nx - 1) {
                        -1.25f32
                    } else if cfg.wave_sponges && ix < wm_len {
                        let s = 1.0 - (ix as f32) / (wm_len as f32);
                        s * s
                    } else if cfg.wave_sponges && ix >= nx - bc_len {
                        let s = ((ix - (nx - bc_len) + 1) as f32) / (bc_len as f32);
                        -(s * s)
                    } else {
                        0.0f32
                    };

                    let is_fluid = bc > -1.125 && bc > -1.75;
                    let alpha = if bc <= -1.125 {
                        0.0
                    } else if iz >= 1 && iz <= cfg.water_layers {
                        1.0
                    } else {
                        0.0
                    };
                    let u_x = if bc > -1.125 || bc < -1.75 {
                        cfg.u_inf as f32
                    } else {
                        0.0
                    };
                    let nu_t = if is_fluid { 1.0e-5f32 } else { 0.0f32 };

                    init_cells.push(sk::Tuple2 {
                        _1: sk::Tuple2_2 {
                            _1: sk::Tuple2_3 {
                                _1: sk::Complex {
                                    re: alpha,
                                    im: nu_t,
                                },
                                _2: bc,
                            },
                            _2: sk::Complex { re: 10.0, im: 0.0 },
                        },
                        _2: sk::Tuple2_4 {
                            _1: sk::Vec3 { x, y, z },
                            _2: sk::Tuple2_5 {
                                _1: sk::Vec3 {
                                    x: u_x,
                                    y: 0.0,
                                    z: 0.0,
                                },
                                _2: sk::Tuple2_6 {
                                    _1: sk::Vec3::default(),
                                    _2: sk::Vec3 {
                                        x: 1.0,
                                        y: 1.0,
                                        z: 1.0,
                                    },
                                },
                            },
                        },
                    });
                }
            }
        }

        let mut grid = rt
            .buffer_from_slice(&init_cells)
            .map_err(|e| e.to_string())?;
        let mut kw = rt
            .alloc_zeroed::<sk::Complex>(n)
            .map_err(|e| e.to_string())?;

        let mg_len = |lvl: u32| -> usize {
            let mut d = [nx, ny, nz];
            for _ in 0..lvl {
                d = [d[0].div_ceil(2), d[1].div_ceil(2), d[2].div_ceil(2)];
            }
            d[0] * d[1] * d[2]
        };
        let s1 = rt
            .alloc_zeroed::<i32>(mg_len(1))
            .map_err(|e| e.to_string())?;
        let s2 = rt
            .alloc_zeroed::<i32>(mg_len(2))
            .map_err(|e| e.to_string())?;
        let s3 = rt
            .alloc_zeroed::<i32>(mg_len(3))
            .map_err(|e| e.to_string())?;
        let s4 = rt
            .alloc_zeroed::<i32>(mg_len(4))
            .map_err(|e| e.to_string())?;

        let brick_bufs = match hull {
            WaveTankHullKind::Analytic { .. } => None,
            WaveTankHullKind::Brick(art) => {
                let pool_v = if art.pool.is_empty() {
                    vec![0.0f32]
                } else {
                    art.pool.clone()
                };
                let pool_b = rt.buffer_from_slice(&pool_v).map_err(|e| e.to_string())?;
                let slots_b = rt
                    .buffer_from_slice(&art.slots)
                    .map_err(|e| e.to_string())?;
                let coarse_b = rt
                    .buffer_from_slice(&art.coarse)
                    .map_err(|e| e.to_string())?;
                let m = &art.meta;
                let bdims = sk::SdfTwoLevelDims {
                    nx: m.dims[0] as i32,
                    ny: m.dims[1] as i32,
                    nz: m.dims[2] as i32,
                    blockSize: m.block_size as i32,
                    bdx: m.block_dims[0] as i32,
                    bdy: m.block_dims[1] as i32,
                    bdz: m.block_dims[2] as i32,
                    cnx: m.coarse.dims[0] as i32,
                    cny: m.coarse.dims[1] as i32,
                    cnz: m.coarse.dims[2] as i32,
                    symAxis: m.sym_axis,
                };
                let bgeom = sk::SdfTwoLevelGeom_lay_F32 {
                    fineOrigin: sk::Vec3 {
                        x: m.origin[0] as f32,
                        y: m.origin[1] as f32,
                        z: m.origin[2] as f32,
                    },
                    fineSpacing: sk::Vec3 {
                        x: m.spacing[0] as f32,
                        y: m.spacing[1] as f32,
                        z: m.spacing[2] as f32,
                    },
                    coarseOrigin: sk::Vec3 {
                        x: m.coarse.origin[0] as f32,
                        y: m.coarse.origin[1] as f32,
                        z: m.coarse.origin[2] as f32,
                    },
                    coarseSpacing: sk::Vec3 {
                        x: m.coarse.spacing[0] as f32,
                        y: m.coarse.spacing[1] as f32,
                        z: m.coarse.spacing[2] as f32,
                    },
                    symValue: m.sym_value as f32,
                };
                Some((pool_b, slots_b, coarse_b, bdims, bgeom))
            }
        };

        let (k_wave, kx_w, ky_w, om0_w) =
            if cfg.wave.amp_m.abs() > 1.0e-9 && cfg.wave.wavelength_m > 1.0e-4 {
                let k = 2.0 * PI / cfg.wave.wavelength_m;
                let dir = cfg.wave.direction_deg.to_radians();
                let kx = k * dir.cos();
                let ky = k * dir.sin();
                let om0 = (9.81 * k * (k * (water_depth as f64)).tanh()).sqrt();
                (k, kx as f32, ky as f32, om0 as f32)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
        let _ = k_wave;

        let (ana_l, ana_b, ana_t, ana_f, ana_ch) = match hull {
            WaveTankHullKind::Analytic {
                length_m,
                beam_m,
                draft_m,
                freeboard_m,
                chine,
            } => (
                *length_m as f32,
                *beam_m as f32,
                *draft_m as f32,
                *freeboard_m as f32,
                *chine as f32,
            ),
            WaveTankHullKind::Brick(_) => (3.0, 0.6, 0.2, 0.2, 0.0),
        };

        let mut cg = cfg.cg0;
        let mut pitch_rad = 0.0f64;
        let mut vz = 0.0f64;
        let mut wy = 0.0f64;

        let make_sk_cfg =
            |t_s: f64, cg_cur: [f64; 3], pitch: f64, vz_cur: f64, wy_cur: f64| -> sk::Tuple2_9 {
                let ramp = if cfg.wave.ramp_s > 1.0e-6 {
                    (t_s / cfg.wave.ramp_s).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let amp_eff = (cfg.wave.amp_m * ramp) as f32;
                let ome = (om0_w as f64) + (kx_w as f64) * cfg.u_inf;
                let phase = (ome * t_s) as f32;
                let (sp, cp) = (0.5 * pitch).sin_cos();
                sk::Tuple2_9 {
                    _1: sk::Tuple2_10 {
                        _1: sk::Tuple2_11 {
                            _1: sk::Complex {
                                re: cfg.dt as f32,
                                im: dx,
                            },
                            _2: sk::Tuple2_12 {
                                _1: sk::Complex {
                                    re: cfg.u_inf as f32,
                                    im: 1.0,
                                },
                                _2: sk::Complex {
                                    re: 0.78,
                                    im: 0.42,
                                },
                            },
                        },
                        _2: sk::Tuple2_13 {
                            _1: sk::Tuple2_14 {
                                _1: sk::Tuple2_15 {
                                    _1: amp_eff,
                                    _2: sk::Complex { re: kx_w, im: ky_w },
                                },
                                _2: sk::Complex {
                                    re: om0_w,
                                    im: phase,
                                },
                            },
                            _2: water_depth,
                        },
                    },
                    _2: sk::Tuple2_16 {
                        _1: sk::Tuple2_17 {
                            _1: sk::Tuple2_12 {
                                _1: sk::Complex {
                                    re: ana_l,
                                    im: ana_b,
                                },
                                _2: sk::Complex {
                                    re: ana_t,
                                    im: ana_f,
                                },
                            },
                            _2: sk::Complex {
                                re: ana_ch,
                                im: 0.85 * dx,
                            },
                        },
                        _2: sk::Tuple2_18 {
                            _1: sk::Tuple2_19 {
                                _1: sk::Vec3 {
                                    x: cg_cur[0] as f32,
                                    y: cg_cur[1] as f32,
                                    z: cg_cur[2] as f32,
                                },
                                _2: sk::Tuple2_12 {
                                    _1: sk::Complex {
                                        re: cp as f32,
                                        im: 0.0,
                                    },
                                    _2: sk::Complex {
                                        re: sp as f32,
                                        im: 0.0,
                                    },
                                },
                            },
                            _2: sk::Tuple2_6 {
                                _1: sk::Vec3 {
                                    x: 0.0,
                                    y: 0.0,
                                    z: vz_cur as f32,
                                },
                                _2: sk::Vec3 {
                                    x: 0.0,
                                    y: wy_cur as f32,
                                    z: 0.0,
                                },
                            },
                        },
                    },
                }
            };

        let irreg_comps = match &cfg.irregular_sea {
            Some(spec) => Some(synthesize_jonswap_components(spec, water_depth as f64)),
            None => None,
        };
        let make_sk_sea = |t_s: f64| -> sk::Tuple2_20 {
            let Some(comps) = &irreg_comps else {
                return sk::Tuple2_20::default();
            };
            let spec = cfg.irregular_sea.as_ref().unwrap();
            let ramp = if spec.ramp_s > 1.0e-6 {
                (t_s / spec.ramp_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let mut arr = [sk::Tuple2_14::default(); 32];
            for (slot, c) in arr.iter_mut().zip(comps.iter()) {
                let ome = c.omega0 + c.kx * cfg.u_inf;
                let phase = ome * t_s + c.eps;
                *slot = sk::Tuple2_14 {
                    _1: sk::Tuple2_15 {
                        _1: (c.amp * ramp) as f32,
                        _2: sk::Complex {
                            re: c.kx as f32,
                            im: c.ky as f32,
                        },
                    },
                    _2: sk::Complex {
                        re: c.omega0 as f32,
                        im: phase as f32,
                    },
                };
            }
            sk::Tuple2_20 { _1: 1.0, _2: arr }
        };

        let cfg0 = make_sk_cfg(0.0, cg, pitch_rad, vz, wy);
        grid = match &brick_bufs {
            None => self
                .kernels
                .sk0_sdf_hull(&grid, dims_tup, cfg0)
                .map_err(|e| e.to_string())?,
            Some((pool_b, slots_b, coarse_b, bdims, bgeom)) => self
                .kernels
                .sk0_sdf_two_level_hull(
                    &grid,
                    pool_b,
                    slots_b,
                    coarse_b,
                    *bdims,
                    *bgeom,
                    cfg.demihull_offset as f32,
                    cfg0,
                )
                .map_err(|e| e.to_string())?,
        };

        let fm0 = self
            .kernels
            .sk6_forces_moments(&grid, dims_tup, cfg0)
            .map_err(|e| e.to_string())?;
        let fz_tare_init = fm0._2._1.z as f64;
        let initial_vol = fm0._1.re as f64;

        let l_est = match hull {
            WaveTankHullKind::Analytic { length_m, .. } => *length_m,
            WaveTankHullKind::Brick(art) => {
                (((art.meta.dims[0].saturating_sub(1)) as f64) * art.meta.spacing[0]).max(0.5)
            }
        };
        let eff_free_heave_pitch = cfg.free_heave_pitch.or_else(|| {
            if cfg.free_heave_pitch_auto {
                let m_kg = (fz_tare_init / 9.81).max(1.0);
                let i_yy = m_kg * (0.25 * l_est).powi(2);
                Some((m_kg, i_yy))
            } else {
                None
            }
        });

        let xs_axis: Vec<f64> = (0..nx)
            .map(|i| (x0 as f64) + (i as f64) * cfg.dx)
            .collect();
        let ys_axis: Vec<f64> = (0..ny)
            .map(|j| (y0 as f64) + (j as f64) * cfg.dx)
            .collect();
        let zs_axis: Vec<f64> = (0..nz)
            .map(|k| (z0 as f64) + (k as f64) * cfg.dx)
            .collect();

        let extract_snapshot =
            |grid_buf: &lam_rt::Buffer<sk::Tuple2>| -> Result<(VolumeFieldArtifact, WaveFieldArtifact), String> {
                let cells = grid_buf.to_vec();
                let mut alpha = Vec::with_capacity(n);
                let mut nu_t = Vec::with_capacity(n);
                let mut bc = Vec::with_capacity(n);
                let mut phi = Vec::with_capacity(n);
                let mut chi = Vec::with_capacity(n);
                let mut p_rgh = Vec::with_capacity(n);
                let mut velocity = Vec::with_capacity(n);
                for c in &cells {
                    alpha.push(c._1._1._1.re);
                    nu_t.push(c._1._1._1.im);
                    bc.push(c._1._1._2);
                    phi.push(c._1._2.re);
                    chi.push(c._1._2.im);
                    p_rgh.push(c._2._2._2._1.x);
                    velocity.push([c._2._2._1.x, c._2._2._1.y, c._2._2._1.z]);
                }
                let mut scalars = BTreeMap::new();
                scalars.insert("alpha".to_string(), alpha);
                scalars.insert("p_rgh".to_string(), p_rgh);
                scalars.insert("nu_t".to_string(), nu_t);
                scalars.insert("phi".to_string(), phi);
                scalars.insert("chi".to_string(), chi);
                scalars.insert("bc".to_string(), bc);
                let mut vectors = BTreeMap::new();
                vectors.insert("velocity".to_string(), velocity);
                let mut vf = VolumeFieldArtifact {
                    name: "seakeeping_wave_tank".to_string(),
                    xs: xs_axis.clone(),
                    ys: ys_axis.clone(),
                    zs: zs_axis.clone(),
                    scalars,
                    vectors,
                };
                vf.compute_derived_velocity_fields();
                let wf = vf.extract_wave_field(0.0, false)?;
                Ok((vf, wf))
            };

        let n_steps = steps.max(1);
        let mut az_eff = 0.0f64;
        let mut ay_eff = 0.0f64;
        let mut rows = Vec::with_capacity(n_steps);
        let mut sum_fx = 0.0;
        let mut sum_fz = 0.0;
        let mut sum_my = 0.0;
        let mut peak_co = 0.0f64;
        let mut total_clips = 0.0f64;
        let mut last_diag = SeakeepingStepDiag {
            step: 0,
            t_s: 0.0,
            water_vol_m3: initial_vol,
            kin_energy_j: 0.0,
            force_n: [0.0; 3],
            moment_nm: [0.0; 3],
            max_co: 0.0,
            max_u_water_mps: 0.0,
            vel_clip_hits: 0.0,
            vof_clip_hits: 0.0,
            heave_m: 0.0,
            pitch_deg: 0.0,
        };
        let mut final_fields: Option<(VolumeFieldArtifact, WaveFieldArtifact)> = None;

        for step_idx in 1..=n_steps {
            let t_s = (step_idx as f64) * cfg.dt;
            let sk_cfg = make_sk_cfg(t_s, cg, pitch_rad, vz, wy);
            let sk_sea = make_sk_sea(t_s);

            let (g2, kw_next) = self
                .kernels
                .sk2_mom_sst_predict(&grid, &kw, dims_tup, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?;
            kw = kw_next;
            let g3 = self
                .kernels
                .sk3_prgh_rhs_init(&g2, dims_tup, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?;
            let g4 = if cfg.use_pcg {
                self.kernels
                    .sk4_prgh_poisson_pcg(&g3, dims_tup, sk_cfg, sk_sea)
                    .map_err(|e| e.to_string())?
            } else {
                self.kernels
                    .sk4_prgh_mg(&g3, dims_tup, sk_cfg, sk_sea, &s1, &s2, &s3, &s4)
                    .map_err(|e| e.to_string())?
            };
            grid = self
                .kernels
                .sk5_vof_vel_step(&g4, dims_tup, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?;

            let fm = self
                .kernels
                .sk6_forces_moments(&grid, dims_tup, sk_cfg)
                .map_err(|e| e.to_string())?;
            let cfl = self
                .kernels
                .sk6_cfl_diag(&grid, dims_tup, sk_cfg)
                .map_err(|e| e.to_string())?;

            let f = [
                fm._2._1.x as f64,
                fm._2._1.y as f64,
                fm._2._1.z as f64,
            ];
            let m = [
                fm._2._2.x as f64,
                fm._2._2.y as f64,
                fm._2._2.z as f64,
            ];

            if let Some((mass_kg, i_yy)) = eff_free_heave_pitch {
                let fz_tare = if fz_tare_init.is_finite() && fz_tare_init > 1.0e-6 {
                    fz_tare_init
                } else {
                    mass_kg * 9.81
                };
                let gamma_relax = 0.5;
                let az_raw = (f[2] - fz_tare) / mass_kg;
                let ay_raw = m[1] / i_yy;
                az_eff = (1.0 - gamma_relax) * az_eff + gamma_relax * az_raw;
                ay_eff = (1.0 - gamma_relax) * ay_eff + gamma_relax * ay_raw;
                vz = (vz + az_eff * cfg.dt).clamp(-2.0, 2.0);
                wy = (wy + ay_eff * cfg.dt).clamp(-2.0, 2.0);
                let z_lim = (0.45 * (water_depth as f64)).max(0.1);
                cg[2] = (cg[2] + vz * cfg.dt).clamp(cfg.cg0[2] - z_lim, cfg.cg0[2] + z_lim);
                pitch_rad = (pitch_rad + wy * cfg.dt).clamp(-0.35, 0.35);
                if step_idx < n_steps || capture_field || frame_every > 0 {
                    let next_cfg = make_sk_cfg(t_s, cg, pitch_rad, vz, wy);
                    grid = match &brick_bufs {
                        None => self
                            .kernels
                            .sk0_sdf_hull(&grid, dims_tup, next_cfg)
                            .map_err(|e| e.to_string())?,
                        Some((pool_b, slots_b, coarse_b, bdims, bgeom)) => self
                            .kernels
                            .sk0_sdf_two_level_hull(
                                &grid,
                                pool_b,
                                slots_b,
                                coarse_b,
                                *bdims,
                                *bgeom,
                                cfg.demihull_offset as f32,
                                next_cfg,
                            )
                            .map_err(|e| e.to_string())?,
                    };
                }
            }

            let max_co = cfl._1.re as f64;
            let vel_clips = cfl._2._1.im as f64;
            let vof_clips = cfl._2._2.re as f64;
            peak_co = peak_co.max(max_co);
            total_clips += vel_clips + vof_clips;
            sum_fx += f[0];
            sum_fz += f[2];
            sum_my += m[1];

            let heave_m = cg[2] - cfg.cg0[2];
            let pitch_deg = pitch_rad.to_degrees();
            last_diag = SeakeepingStepDiag {
                step: step_idx,
                t_s,
                water_vol_m3: fm._1.re as f64,
                kin_energy_j: fm._1.im as f64,
                force_n: f,
                moment_nm: m,
                max_co,
                max_u_water_mps: cfl._1.im as f64,
                vel_clip_hits: vel_clips,
                vof_clip_hits: vof_clips,
                heave_m,
                pitch_deg,
            };
            rows.push(vec![
                t_s,
                last_diag.water_vol_m3,
                last_diag.kin_energy_j,
                f[0],
                f[2],
                m[1],
                max_co,
                heave_m,
                pitch_deg,
            ]);

            if frame_every > 0 && (step_idx % frame_every == 0 || step_idx == n_steps) {
                let (vf, wf) = extract_snapshot(&grid)?;
                if step_idx == n_steps && capture_field {
                    final_fields = Some((vf.clone(), wf.clone()));
                }
                on_frame(WaveTankFrameSnapshot {
                    step: step_idx,
                    t_s,
                    cg,
                    pitch_rad,
                    heave_m,
                    fx_n: f[0],
                    fz_n: f[2],
                    my_nm: m[1],
                    max_co,
                    field: vf,
                    wave: wf,
                })?;
            }
        }

        let inv = 1.0 / (n_steps as f64);
        let rel_vol_err = if initial_vol > 1.0e-12 {
            (last_diag.water_vol_m3 - initial_vol).abs() / initial_vol
        } else {
            0.0
        };

        let result = SeakeepingTankResult {
            backend: rt.backend().to_string(),
            n_cells: n,
            steps: n_steps,
            initial_water_vol_m3: initial_vol,
            final_water_vol_m3: last_diag.water_vol_m3,
            mass_conservation_rel_err: rel_vol_err,
            mean_fx_n: sum_fx * inv,
            mean_fz_n: sum_fz * inv,
            mean_my_nm: sum_my * inv,
            max_co: peak_co,
            total_clip_hits: total_clips,
            last_step: last_diag,
        };

        let mut summary = BTreeMap::new();
        summary.insert("mean_fx_n".to_string(), result.mean_fx_n);
        summary.insert("mean_fz_n".to_string(), result.mean_fz_n);
        summary.insert("max_co".to_string(), result.max_co);
        summary.insert("mass_rel_err".to_string(), result.mass_conservation_rel_err);

        let table = TableArtifact {
            title: "Two-Phase k-omega SST Seakeeping Wave Tank".to_string(),
            columns: vec![
                "t_s".to_string(),
                "water_vol_m3".to_string(),
                "kin_energy_j".to_string(),
                "fx_n".to_string(),
                "fz_n".to_string(),
                "my_nm".to_string(),
                "max_co".to_string(),
                "heave_m".to_string(),
                "pitch_deg".to_string(),
            ],
            units: vec![
                "s".to_string(),
                "m^3".to_string(),
                "J".to_string(),
                "N".to_string(),
                "N".to_string(),
                "N*m".to_string(),
                "-".to_string(),
                "m".to_string(),
                "deg".to_string(),
            ],
            rows,
            summary,
        };
        let fields = if capture_field {
            if let Some(cached) = final_fields {
                Some(cached)
            } else {
                Some(extract_snapshot(&grid)?)
            }
        } else {
            None
        };
        Ok((result, table, fields))
    }
}

pub(crate) struct JonswapComp {
    pub(crate) amp: f64,
    pub(crate) kx: f64,
    pub(crate) ky: f64,
    pub(crate) omega0: f64,
    pub(crate) eps: f64,
}

fn splitmix64(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // Map top 53 bits uniformly into [0, 1)
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

pub(crate) fn solve_dispersion_k(omega: f64, depth: f64) -> f64 {
    const G: f64 = 9.81;
    let om2 = omega * omega;
    let mut k = (om2 / G).max(1.0e-5);
    let h = depth.max(0.05);
    for _ in 0..12 {
        let kh = (k * h).clamp(1.0e-6, 50.0);
        let th = kh.tanh();
        let sech2 = 1.0 - th * th;
        let f = G * k * th - om2;
        let df = G * (th + kh * sech2);
        if df.abs() < 1.0e-12 {
            break;
        }
        k = (k - f / df).max(1.0e-5);
    }
    k
}

pub(crate) fn synthesize_jonswap_components(
    spec: &WaveTankIrregularSeaSpec,
    water_depth: f64,
) -> Vec<JonswapComp> {
    let n = spec.n_components.clamp(1, 32);
    let omega_p = 2.0 * PI / spec.tp_s.max(0.05);
    let om_min = 0.55 * omega_p;
    let om_max = 2.25 * omega_p;
    let mut rng = spec.seed ^ 0xA5A5_5A5A_1234_5678;

    let mut freqs = Vec::with_capacity(n);
    if n == 1 {
        freqs.push(omega_p);
    } else {
        let r = (om_max / om_min).ln();
        for i in 0..n {
            let frac = (i as f64 + 0.5) / (n as f64);
            freqs.push(om_min * (r * frac).exp());
        }
    }

    let mut energies = Vec::with_capacity(n);
    let mut m0 = 0.0_f64;
    for i in 0..n {
        let om = freqs[i];
        let d_om = if n == 1 {
            0.2 * omega_p
        } else if i == 0 {
            freqs[1] - freqs[0]
        } else if i + 1 == n {
            freqs[n - 1] - freqs[n - 2]
        } else {
            0.5 * (freqs[i + 1] - freqs[i - 1])
        };
        let sigma = if om <= omega_p { 0.07 } else { 0.09 };
        let diff = (om - omega_p) / (sigma * omega_p);
        let peak_exp = (-0.5 * diff * diff).exp();
        let s_raw = om.powi(-5) * (-1.25 * (omega_p / om).powi(4)).exp() * spec.gamma.powf(peak_exp);
        let e_i = (s_raw * d_om).max(0.0);
        energies.push(e_i);
        m0 += e_i;
    }

    let target_m0 = (spec.hs_m / 4.0).powi(2);
    let scale = if m0 > 1.0e-30 { target_m0 / m0 } else { 0.0 };
    let mean_dir = spec.direction_deg.to_radians();
    let spread_rad = spec.spread_deg.abs().to_radians();

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let om = freqs[i];
        let amp = (2.0 * energies[i] * scale).sqrt();
        let k = solve_dispersion_k(om, water_depth);
        let eps = 2.0 * PI * splitmix64(&mut rng);
        let dtheta = if spread_rad > 1.0e-6 {
            let u = 2.0 * splitmix64(&mut rng) - 1.0;
            spread_rad * u
        } else {
            0.0
        };
        let th = mean_dir + dtheta;
        out.push(JonswapComp {
            amp,
            kx: k * th.cos(),
            ky: k * th.sin(),
            omega0: om,
            eps,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jonswap_energy_normalization_and_dispersion_accuracy() {
        let spec = WaveTankIrregularSeaSpec {
            hs_m: 0.12,
            tp_s: 1.8,
            gamma: 3.3,
            direction_deg: 15.0,
            spread_deg: 20.0,
            n_components: 28,
            seed: 99,
            ramp_s: 0.25,
        };
        let depth = 1.25;
        let comps = synthesize_jonswap_components(&spec, depth);
        assert_eq!(comps.len(), 28);
        let m0: f64 = comps.iter().map(|c| 0.5 * c.amp * c.amp).sum();
        let hs_rec = 4.0 * m0.sqrt();
        assert!(
            (hs_rec - spec.hs_m).abs() < 1.0e-12,
            "Hs normalization mismatch: got {hs_rec}, expected {}",
            spec.hs_m
        );
        for c in &comps {
            let k = (c.kx * c.kx + c.ky * c.ky).sqrt();
            let resid = (9.81 * k * (k * depth).tanh() - c.omega0 * c.omega0).abs();
            assert!(resid < 1.0e-9, "dispersion residual too large: {resid}");
        }
    }
}

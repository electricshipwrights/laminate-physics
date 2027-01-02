//! Shared GPU buffer upload, kernel config packing, named generated-type aliases, and snapshot
//! unpacking helpers for stretched-grid VOF wave-basin solvers (`wave_tank.rs`, `stretched_tank.rs`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::ffi::CStr;

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta, VolumeFieldArtifact};
use lam_rt::{Buffer, LoadedBundle, Runtime};

unsafe extern "C" {
    fn lam_rust_bundle_seakeeping() -> *const lam_rt::ffi::LamRustBundleDesc;
}

#[cfg(target_os = "macos")]
pub(crate) struct AutoreleasePool(*mut std::ffi::c_void);

#[cfg(target_os = "macos")]
impl AutoreleasePool {
    #[inline]
    pub(crate) fn new() -> Self {
        #[link(name = "objc")]
        unsafe extern "C" {
            fn objc_autoreleasePoolPush() -> *mut std::ffi::c_void;
        }
        Self(unsafe { objc_autoreleasePoolPush() })
    }
}

#[cfg(target_os = "macos")]
impl Drop for AutoreleasePool {
    #[inline]
    fn drop(&mut self) {
        #[link(name = "objc")]
        unsafe extern "C" {
            fn objc_autoreleasePoolPop(pool: *mut std::ffi::c_void);
        }
        unsafe { objc_autoreleasePoolPop(self.0) };
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) struct AutoreleasePool;

#[cfg(not(target_os = "macos"))]
impl AutoreleasePool {
    #[inline]
    pub(crate) fn new() -> Self {
        Self
    }
}

use crate::seakeeping_gen as sk;
use crate::wave_tank::{
    JonswapComp, WaveTankIrregularSeaSpec, WaveTankWaveSpec, synthesize_jonswap_components,
};

pub type SkSCell = sk::Tuple2;
pub type SkCell = sk::Tuple2_2;
pub type SkDims = sk::Tuple2_19;
pub type SkCfg = sk::Tuple2_8;
pub type SkSea = sk::Tuple2_21;
pub type SkWrench8 = sk::Tuple2_22;
pub type SkFrame = sk::FrameKin_lay_F32;

/// Packs a non-inertial moving/turning tank-frame `SkFrame` (`stdlib.frame.FrameKin[F32]`).
/// Convention (`-x = bow`, `+x = aft/freestream`, `+y = stbd`, `+z = up`):
/// - `vel_xy = [U, V]` [m/s]: undisturbed calm-ocean velocity at tank origin (`u_ocean = (U + r*y, V - r*x, 0)`).
/// - `acc_xy = [dU/dt, dV/dt]` [m/s^2]: step-secant frame origin acceleration over the current step `dt`.
/// - `yaw_rate_acc = [r, dr/dt]` [rad/s, rad/s^2]: yaw angular rate & step-secant acceleration about `+z` (negative = starboard).
/// - `heading_rad`: cumulative course heading `psi` [rad] about `+z`.
/// - `pos_xy = [X_earth, Y_earth]` [m]: Earth-frame tank-origin position.
///
/// Precondition: when `r != 0` or `V != 0`, all 4 lateral boundary rings of the basin grid must
/// have nonzero sponge tags (`bc != 0`) so the open lateral wall fluxes in `sk3`/`sk5` activate.
pub fn pack_sk_frame(
    vel_xy: [f64; 2],
    acc_xy: [f64; 2],
    yaw_rate_acc: [f64; 2],
    heading_rad: f64,
    pos_xy: [f64; 2],
) -> SkFrame {
    let (sh, ch) = heading_rad.sin_cos();
    SkFrame {
        velXY: sk::Complex {
            re: vel_xy[0] as f32,
            im: vel_xy[1] as f32,
        },
        accXY: sk::Complex {
            re: acc_xy[0] as f32,
            im: acc_xy[1] as f32,
        },
        yawRateAcc: sk::Complex {
            re: yaw_rate_acc[0] as f32,
            im: yaw_rate_acc[1] as f32,
        },
        heading: sk::Complex {
            re: ch as f32,
            im: sh as f32,
        },
        posXY: sk::Complex {
            re: pos_xy[0] as f32,
            im: pos_xy[1] as f32,
        },
    }
}

/// Packs an inertial constant-velocity `SkFrame` (`velXY = (u_inf, 0)`, zero acceleration/rotation).
pub fn pack_sk_frame_inertial(u_inf: f64) -> SkFrame {
    pack_sk_frame([u_inf, 0.0], [0.0, 0.0], [0.0, 0.0], 0.0, [0.0, 0.0])
}

pub(crate) struct SkBrickGpu {
    pub pool: Buffer<f32>,
    pub slots: Buffer<i32>,
    pub coarse: Buffer<f32>,
    pub dims: sk::SdfTwoLevelDims,
    pub geom: sk::SdfTwoLevelGeom_lay_F32,
}

impl SkBrickGpu {
    pub fn upload(rt: &Runtime, art: &SdfBrickArtifact) -> Result<Self, String> {
        if art.slots.is_empty() || art.coarse.is_empty() {
            return Err("SkBrickGpu::upload: brick slots and coarse grids must be non-empty".to_string());
        }
        let pool_v = if art.pool.is_empty() {
            vec![0.0f32]
        } else {
            art.pool.clone()
        };
        let pool = rt.buffer_from_slice(&pool_v).map_err(|e| e.to_string())?;
        let slots = rt
            .buffer_from_slice(&art.slots)
            .map_err(|e| e.to_string())?;
        let coarse = rt
            .buffer_from_slice(&art.coarse)
            .map_err(|e| e.to_string())?;
        let m = &art.meta;
        let dims = sk::SdfTwoLevelDims {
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
        let geom = sk::SdfTwoLevelGeom_lay_F32 {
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
        Ok(Self {
            pool,
            slots,
            coarse,
            dims,
            geom,
        })
    }
}

pub(crate) struct SkMgScratch {
    pub s1: Buffer<i32>,
    pub s2: Buffer<i32>,
    pub s3: Buffer<i32>,
    pub s4: Buffer<i32>,
}

impl SkMgScratch {
    pub fn alloc(rt: &Runtime, dims: [usize; 3]) -> Result<Self, String> {
        let mg_len = |lvl: u32| -> usize {
            let mut d = dims;
            for _ in 0..lvl {
                d = [d[0].div_ceil(2), d[1].div_ceil(2), d[2].div_ceil(2)];
            }
            d[0] * d[1] * d[2]
        };
        Ok(Self {
            s1: rt.alloc_zeroed::<i32>(mg_len(1)).map_err(|e| e.to_string())?,
            s2: rt.alloc_zeroed::<i32>(mg_len(2)).map_err(|e| e.to_string())?,
            s3: rt.alloc_zeroed::<i32>(mg_len(3)).map_err(|e| e.to_string())?,
            s4: rt.alloc_zeroed::<i32>(mg_len(4)).map_err(|e| e.to_string())?,
        })
    }
}

/// Shared stretched-grid GPU PIMPLE pipeline driver (`sk0 -> sk2 -> sk3 -> sk4 -> sk5 -> sk6`)
/// used by both `wave_tank.rs` and `stretched_tank.rs`.
pub(crate) struct SkStretchedStepper<'a> {
    kernels: &'a sk::SeakeepingKernels,
    dims: SkDims,
    brick: SkBrickGpu,
    mg: SkMgScratch,
    demihull_offset: f32,
    use_pcg: bool,
}

impl<'a> SkStretchedStepper<'a> {
    pub fn new(
        rt: &Runtime,
        kernels: &'a sk::SeakeepingKernels,
        brick: &SdfBrickArtifact,
        dims: [usize; 3],
        demihull_offset: f64,
        use_pcg: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            kernels,
            dims: pack_sk_dims(dims),
            brick: SkBrickGpu::upload(rt, brick)?,
            mg: SkMgScratch::alloc(rt, dims)?,
            demihull_offset: demihull_offset as f32,
            use_pcg,
        })
    }

    pub fn slice_hull(
        &self,
        grid: &Buffer<SkSCell>,
        sk_cfg: SkCfg,
    ) -> Result<Buffer<SkSCell>, String> {
        self.kernels
            .sk0_sdf_stretched_two_level_hull(
                grid,
                &self.brick.pool,
                &self.brick.slots,
                &self.brick.coarse,
                self.brick.dims,
                self.brick.geom,
                self.demihull_offset,
                sk_cfg,
            )
            .map_err(|e| e.to_string())
    }

    pub fn step(
        &self,
        grid: &Buffer<SkSCell>,
        kw: &Buffer<sk::Complex>,
        sk_cfg: SkCfg,
        sk_sea: SkSea,
    ) -> Result<(Buffer<SkSCell>, Buffer<sk::Complex>), String> {
        let (g2, kw_next) = self
            .kernels
            .sk2_stretched_mom_sst_hybrid_predict(grid, kw, self.dims, sk_cfg, sk_sea)
            .map_err(|e| e.to_string())?;
        let g3 = self
            .kernels
            .sk3_stretched_prgh_rhs_init(&g2, self.dims, sk_cfg, sk_sea)
            .map_err(|e| e.to_string())?;
        let g4 = if self.use_pcg {
            self.kernels
                .sk4_stretched_prgh_poisson_pcg(&g3, self.dims, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?
        } else {
            self.kernels
                .sk4_stretched_prgh_mg(
                    &g3,
                    self.dims,
                    sk_cfg,
                    sk_sea,
                    &self.mg.s1,
                    &self.mg.s2,
                    &self.mg.s3,
                    &self.mg.s4,
                )
                .map_err(|e| e.to_string())?
        };
        let g5 = self
            .kernels
            .sk5_stretched_vof_vel_step(&g4, self.dims, sk_cfg, sk_sea)
            .map_err(|e| e.to_string())?;
        Ok((g5, kw_next))
    }

    /// Executes one full PIMPLE step (`sk2 -> sk3 -> sk4 -> sk5`) in a non-inertial
    /// moving/turning tank frame (`stdlib.frame.FrameKin[F32]`): exact d'Alembert + Coriolis +
    /// centrifugal + Euler body forces, frame-objective SST vorticity, and rotating-frame wave
    /// sponges run entirely on the GPU with zero host-side velocity copies.
    pub fn step_with_frame(
        &self,
        grid: &Buffer<SkSCell>,
        kw: &Buffer<sk::Complex>,
        sk_cfg: SkCfg,
        sk_sea: SkSea,
        sk_frame: SkFrame,
    ) -> Result<(Buffer<SkSCell>, Buffer<sk::Complex>), String> {
        let (g2, kw_next) = self
            .kernels
            .sk2_stretched_mom_sst_hybrid_frame_predict(
                grid, kw, self.dims, sk_cfg, sk_sea, sk_frame,
            )
            .map_err(|e| e.to_string())?;
        let g3 = self
            .kernels
            .sk3_stretched_prgh_rhs_frame_init(&g2, self.dims, sk_cfg, sk_sea, sk_frame)
            .map_err(|e| e.to_string())?;
        let g4 = if self.use_pcg {
            self.kernels
                .sk4_stretched_prgh_poisson_pcg(&g3, self.dims, sk_cfg, sk_sea)
                .map_err(|e| e.to_string())?
        } else {
            self.kernels
                .sk4_stretched_prgh_mg(
                    &g3,
                    self.dims,
                    sk_cfg,
                    sk_sea,
                    &self.mg.s1,
                    &self.mg.s2,
                    &self.mg.s3,
                    &self.mg.s4,
                )
                .map_err(|e| e.to_string())?
        };
        let g5 = self
            .kernels
            .sk5_stretched_vof_vel_frame_step(&g4, self.dims, sk_cfg, sk_sea, sk_frame)
            .map_err(|e| e.to_string())?;
        Ok((g5, kw_next))
    }

    pub fn eval_forces(&self, grid: &Buffer<SkSCell>, sk_cfg: SkCfg) -> Result<SkWrench8, String> {
        self.kernels
            .sk6_stretched_forces_moments_hybrid(grid, self.dims, sk_cfg)
            .map_err(|e| e.to_string())
    }
}

/// Shared regular-wave dispersion + JONSWAP irregular-sea packing helper for `SkCfg`/`SkSea`.
pub(crate) struct SkWaveForcing {
    dt: f32,
    dx_ref: f32,
    water_depth: f32,
    hull_dims: [f32; 5],
    eps_sdf: f32,
    ramp_s: f64,
    w_kx: f32,
    w_ky: f32,
    w_om0: f64,
    jonswap_comps: Option<Vec<JonswapComp>>,
    irregular_sea: Option<WaveTankIrregularSeaSpec>,
}

impl SkWaveForcing {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dt: f64,
        dx_ref: f32,
        water_depth: f32,
        hull_dims: [f32; 5],
        eps_sdf: f32,
        wave: &WaveTankWaveSpec,
        irregular_sea: Option<&WaveTankIrregularSeaSpec>,
    ) -> Self {
        let (w_kx, w_ky, w_om0) = if wave.amp_m.abs() > 1.0e-9 && wave.wavelength_m > 1.0e-4 {
            let k_mag = 2.0 * PI / wave.wavelength_m.max(0.25);
            let dir_rad = wave.direction_deg.to_radians();
            let kh = (k_mag * (water_depth as f64)).min(50.0);
            let om0 = (9.81 * k_mag * kh.tanh()).sqrt();
            (
                (k_mag * dir_rad.cos()) as f32,
                (k_mag * dir_rad.sin()) as f32,
                om0,
            )
        } else {
            (0.0, 0.0, 0.0)
        };
        let jonswap_comps =
            irregular_sea.map(|s| synthesize_jonswap_components(s, water_depth as f64));
        Self {
            dt: dt as f32,
            dx_ref,
            water_depth,
            hull_dims,
            eps_sdf,
            ramp_s: wave.ramp_s,
            w_kx,
            w_ky,
            w_om0,
            jonswap_comps,
            irregular_sea: irregular_sea.cloned(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_cfg(
        &self,
        u_val: f64,
        w_amp_val: f64,
        t_s: f64,
        cg_cur: [f64; 3],
        pitch: f64,
        vz_cur: f64,
        wy_cur: f64,
        suppress_regular_if_irreg: bool,
    ) -> SkCfg {
        self.pack_cfg_with_travel(
            u_val,
            u_val * t_s,
            w_amp_val,
            t_s,
            cg_cur,
            pitch,
            vz_cur,
            wy_cur,
            suppress_regular_if_irreg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_cfg_with_travel(
        &self,
        u_val: f64,
        travel_x: f64,
        w_amp_val: f64,
        t_s: f64,
        cg_cur: [f64; 3],
        pitch: f64,
        vz_cur: f64,
        wy_cur: f64,
        suppress_regular_if_irreg: bool,
    ) -> SkCfg {
        let ramp = if self.ramp_s > 1.0e-6 {
            (t_s / self.ramp_s).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let amp_eff = if suppress_regular_if_irreg && self.jonswap_comps.is_some() {
            0.0f32
        } else {
            (w_amp_val * ramp) as f32
        };
        let phase = (self.w_om0 * t_s + (self.w_kx as f64) * travel_x) as f32;
        pack_sk_cfg(
            self.dt,
            self.dx_ref,
            u_val as f32,
            amp_eff,
            self.w_kx,
            self.w_ky,
            self.w_om0 as f32,
            phase,
            self.water_depth,
            self.hull_dims,
            self.eps_sdf,
            cg_cur,
            pitch,
            vz_cur,
            wy_cur,
        )
    }

    /// Packs full 6-DOF `SkCfg` with rotating course heading `course_yaw` [rad] around `+z`
    /// and Earth-frame ship position `ship_xy = [X_earth, Y_earth]` [m].
    #[allow(clippy::too_many_arguments)]
    pub fn pack_cfg_turning(
        &self,
        u_val: f64,
        course_yaw: f64,
        ship_xy: [f64; 2],
        w_amp_val: f64,
        t_s: f64,
        cg_cur: [f64; 3],
        quat: [f64; 4],
        vel: [f64; 3],
        omega: [f64; 3],
        suppress_regular_if_irreg: bool,
    ) -> SkCfg {
        let ramp = if self.ramp_s > 1.0e-6 {
            (t_s / self.ramp_s).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let amp_eff = if suppress_regular_if_irreg && self.jonswap_comps.is_some() {
            0.0f32
        } else {
            (w_amp_val * ramp) as f32
        };
        let (sy, cy) = course_yaw.sin_cos();
        let kx_e = self.w_kx as f64;
        let ky_e = self.w_ky as f64;
        let kx_b = (kx_e * cy + ky_e * sy) as f32;
        let ky_b = (-kx_e * sy + ky_e * cy) as f32;
        let phase = (self.w_om0 * t_s - (kx_e * ship_xy[0] + ky_e * ship_xy[1]))
            .rem_euclid(2.0 * PI) as f32;
        pack_sk_cfg_full(
            self.dt,
            self.dx_ref,
            u_val as f32,
            amp_eff,
            kx_b,
            ky_b,
            self.w_om0 as f32,
            phase,
            self.water_depth,
            self.hull_dims,
            self.eps_sdf,
            cg_cur,
            quat,
            vel,
            omega,
        )
    }

    pub fn pack_sea(&self, u_inf: f64, t_s: f64) -> SkSea {
        self.pack_sea_with_travel(u_inf * t_s, t_s)
    }

    pub fn pack_sea_with_travel(&self, travel_x: f64, t_s: f64) -> SkSea {
        pack_sk_sea_turning(
            self.jonswap_comps.as_deref(),
            self.irregular_sea.as_ref(),
            0.0,
            [-travel_x, 0.0],
            t_s,
        )
    }

    pub fn pack_sea_turning(&self, course_yaw: f64, ship_xy: [f64; 2], t_s: f64) -> SkSea {
        pack_sk_sea_turning(
            self.jonswap_comps.as_deref(),
            self.irregular_sea.as_ref(),
            course_yaw,
            ship_xy,
            t_s,
        )
    }

    /// Evaluates linear Airy incident wave surface elevation `eta` and 3D orbital velocities
    /// `(u_orb_x, u_orb_y, w_orb)` in the boat's rotated frame at `(x, y, z)`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_kinematics_turning(
        &self,
        x: f64,
        y: f64,
        z: f64,
        w_amp_val: f64,
        course_yaw: f64,
        ship_xy: [f64; 2],
        t_s: f64,
        suppress_regular_if_irreg: bool,
    ) -> (f64, f64, f64, f64) {
        let h = (self.water_depth as f64).max(0.05);
        let (sy, cy) = course_yaw.sin_cos();
        let mut eta = 0.0;
        let mut u_orb = 0.0;
        let mut v_orb = 0.0;
        let mut w_orb = 0.0;

        let eval_comp =
            |amp: f64, kx_e: f64, ky_e: f64, om0: f64, phase: f64| -> (f64, f64, f64, f64) {
                if amp.abs() <= 1.0e-12 {
                    return (0.0, 0.0, 0.0, 0.0);
                }
                let kx = kx_e * cy + ky_e * sy;
                let ky = -kx_e * sy + ky_e * cy;
                let k = (kx * kx + ky * ky).sqrt();
                if k <= 1.0e-9 {
                    return (0.0, 0.0, 0.0, 0.0);
                }
                let psi = kx * x + ky * y - phase;
                let (sp, cp) = psi.sin_cos();
                let e_i = amp * cp;
                let sz = (z.min(0.0) + h).clamp(0.0, h);
                let kh = (k * h).min(50.0);
                let ep = (k * (sz - h)).exp();
                let em = (-k * (sz + h)).exp();
                let e0 = (-2.0 * kh).exp();
                let inv_den = 1.0 / (1.0 - e0).max(1.0e-6);
                let a_om = amp * om0;
                let u_mag = a_om * (ep + em) * inv_den * cp;
                let w_v = a_om * (ep - em) * inv_den * sp;
                (e_i, u_mag * (kx / k), u_mag * (ky / k), w_v)
            };

        if let (Some(comps), Some(spec)) =
            (self.jonswap_comps.as_deref(), self.irregular_sea.as_ref())
        {
            let ramp = if spec.ramp_s > 1.0e-6 {
                (t_s / spec.ramp_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            for c in comps {
                let phase = c.omega0 * t_s - (c.kx * ship_xy[0] + c.ky * ship_xy[1]) + c.eps;
                let (e_i, u_i, v_i, w_i) = eval_comp(c.amp * ramp, c.kx, c.ky, c.omega0, phase);
                eta += e_i;
                u_orb += u_i;
                v_orb += v_i;
                w_orb += w_i;
            }
        }
        if !(suppress_regular_if_irreg && self.jonswap_comps.is_some())
            && w_amp_val.abs() > 1.0e-12
        {
            let ramp = if self.ramp_s > 1.0e-6 {
                (t_s / self.ramp_s).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let kx_e = self.w_kx as f64;
            let ky_e = self.w_ky as f64;
            let phase = self.w_om0 * t_s - (kx_e * ship_xy[0] + ky_e * ship_xy[1]);
            let (e_i, u_i, v_i, w_i) =
                eval_comp(w_amp_val * ramp, kx_e, ky_e, self.w_om0, phase);
            eta += e_i;
            u_orb += u_i;
            v_orb += v_i;
            w_orb += w_i;
        }
        (eta, u_orb, v_orb, w_orb)
    }
}

pub fn pack_sk_dims(dims: [usize; 3]) -> SkDims {
    SkDims {
        _1: dims[0] as i32,
        _2: sk::Tuple2_20 {
            _1: dims[1] as i32,
            _2: dims[2] as i32,
        },
    }
}

pub fn make_sk_cell(
    alpha: f32,
    nu_t: f32,
    bc: f32,
    pos: [f32; 3],
    vel: [f32; 3],
) -> SkCell {
    SkCell {
        _1: sk::Tuple2_3 {
            _1: sk::Tuple2_4 {
                _1: sk::Complex {
                    re: alpha,
                    im: nu_t,
                },
                _2: bc,
            },
            _2: sk::Complex { re: 10.0, im: 0.0 },
        },
        _2: sk::Tuple2_5 {
            _1: sk::Vec3 {
                x: pos[0],
                y: pos[1],
                z: pos[2],
            },
            _2: sk::Tuple2_6 {
                _1: sk::Vec3 {
                    x: vel[0],
                    y: vel[1],
                    z: vel[2],
                },
                _2: sk::Tuple2_7 {
                    _1: sk::Vec3::default(),
                    _2: sk::Vec3 {
                        x: 1.0,
                        y: 1.0,
                        z: 1.0,
                    },
                },
            },
        },
    }
}

pub fn make_sk_scell(
    alpha: f32,
    nu_t: f32,
    bc: f32,
    pos: [f32; 3],
    vel: [f32; 3],
    dxyz: [f32; 3],
) -> SkSCell {
    SkSCell {
        _1: make_sk_cell(alpha, nu_t, bc, pos, vel),
        _2: sk::Vec3 {
            x: dxyz[0],
            y: dxyz[1],
            z: dxyz[2],
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub fn pack_sk_cfg(
    dt: f32,
    dx_ref: f32,
    u_val: f32,
    amp_eff: f32,
    kx: f32,
    ky: f32,
    om0: f32,
    phase: f32,
    water_depth: f32,
    hull_dims: [f32; 5],
    eps_sdf: f32,
    cg: [f64; 3],
    pitch: f64,
    vz: f64,
    wy: f64,
) -> SkCfg {
    let (sp, cp) = (0.5 * pitch).sin_cos();
    SkCfg {
        _1: sk::Tuple2_9 {
            _1: sk::Tuple2_10 {
                _1: sk::Complex { re: dt, im: dx_ref },
                _2: sk::Tuple2_11 {
                    _1: sk::Complex {
                        re: u_val,
                        im: 1.0,
                    },
                    _2: sk::Complex { re: 0.78, im: 0.42 },
                },
            },
            _2: sk::Tuple2_12 {
                _1: sk::Tuple2_13 {
                    _1: sk::Tuple2_14 {
                        _1: amp_eff,
                        _2: sk::Complex { re: kx, im: ky },
                    },
                    _2: sk::Complex { re: om0, im: phase },
                },
                _2: water_depth,
            },
        },
        _2: sk::Tuple2_15 {
            _1: sk::Tuple2_16 {
                _1: sk::Tuple2_11 {
                    _1: sk::Complex {
                        re: hull_dims[0],
                        im: hull_dims[1],
                    },
                    _2: sk::Complex {
                        re: hull_dims[2],
                        im: hull_dims[3],
                    },
                },
                _2: sk::Complex {
                    re: hull_dims[4],
                    im: eps_sdf,
                },
            },
            _2: sk::Tuple2_17 {
                _1: sk::Tuple2_18 {
                    _1: sk::Vec3 {
                        x: cg[0] as f32,
                        y: cg[1] as f32,
                        z: cg[2] as f32,
                    },
                    _2: sk::Tuple2_11 {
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
                _2: sk::Tuple2_7 {
                    _1: sk::Vec3 {
                        x: 0.0,
                        y: 0.0,
                        z: vz as f32,
                    },
                    _2: sk::Vec3 {
                        x: 0.0,
                        y: wy as f32,
                        z: 0.0,
                    },
                },
            },
        },
    }
}

pub(crate) fn pack_sk_sea_turning(
    comps: Option<&[JonswapComp]>,
    spec: Option<&WaveTankIrregularSeaSpec>,
    course_yaw: f64,
    ship_xy: [f64; 2],
    t_s: f64,
) -> SkSea {
    let (Some(comps), Some(spec)) = (comps, spec) else {
        return SkSea::default();
    };
    let ramp = if spec.ramp_s > 1.0e-6 {
        (t_s / spec.ramp_s).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let (sy, cy) = course_yaw.sin_cos();
    let mut arr = [sk::Tuple2_13::default(); 32];
    for (slot, c) in arr.iter_mut().zip(comps.iter()) {
        let kx_b = c.kx * cy + c.ky * sy;
        let ky_b = -c.kx * sy + c.ky * cy;
        let phase = (c.omega0 * t_s - (c.kx * ship_xy[0] + c.ky * ship_xy[1]) + c.eps)
            .rem_euclid(2.0 * PI) as f32;
        *slot = sk::Tuple2_13 {
            _1: sk::Tuple2_14 {
                _1: (c.amp * ramp) as f32,
                _2: sk::Complex {
                    re: kx_b as f32,
                    im: ky_b as f32,
                },
            },
            _2: sk::Complex {
                re: c.omega0 as f32,
                im: phase,
            },
        };
    }
    SkSea { _1: 1.0f32, _2: arr }
}

/// Evaluates the exact analytic Wigley / chine hull signed distance matching `hullSdfPhiBody`
/// and bakes it into a symmetric coarse-grid format-v2 `SdfBrickArtifact` for
/// `sk0_sdf_stretched_two_level_hull`.
pub(crate) fn bake_analytic_hull_brick(
    length_m: f64,
    beam_m: f64,
    draft_m: f64,
    freeboard_m: f64,
    chine: f64,
) -> SdfBrickArtifact {
    let l_h = length_m.max(0.05);
    let b_h = beam_m.max(0.02);
    let t_h = draft_m.max(0.02);
    let f_h = freeboard_m.max(0.02);
    let ch = chine.clamp(0.0, 1.0);
    let half_l = 0.5 * l_h;
    let half_b = 0.5 * b_h;
    let inv_l = 1.0 / l_h;
    let inv_t = 1.0 / t_h;
    let omc = 1.0 - ch;

    let hull_sdf = |xb: f64, yb: f64, zb: f64| -> f64 {
        let hx = xb.clamp(-half_l, half_l);
        let hz = zb.clamp(-t_h, f_h);
        let dx_box = xb.abs() - half_l;
        let dz_box = (-t_h - zb).max(zb - f_h);
        let xi = 2.0 * hx * inv_l;
        let fx = (1.0 - xi * xi).max(0.0);
        let dfx_dx = -4.0 * inv_l * xi;
        let s = (-hz * inv_t).max(0.0);
        let fz = omc * (1.0 - s * s) + ch * (1.0 - s);
        let w_sub = (0.5 - zb * 2.0 * inv_t).clamp(0.0, 1.0);
        let dfz_dz = w_sub * ((omc * 2.0 * s + ch) * inv_t);
        let yh = half_b * fx * fz;
        let hy_x = half_b * dfx_dx * fz;
        let hy_z = half_b * fx * dfz_dz;
        let d_skin = (yb.abs() - yh) / (1.0 + hy_x * hy_x + hy_z * hy_z).sqrt();
        let out_sq = d_skin.max(0.0).powi(2) + dx_box.max(0.0).powi(2) + dz_box.max(0.0).powi(2);
        let in_neg = d_skin.max(dx_box.max(dz_box)).min(0.0);
        out_sq.sqrt() + in_neg
    };

    let cnx = 33usize;
    let cny = 13usize;
    let cnz = 17usize;
    let pad_x = 0.15 * l_h;
    let pad_y = 0.25 * half_b;
    let pad_z = 0.20 * (t_h + f_h);
    let ox = -half_l - pad_x;
    let oy = 0.0;
    let oz = -t_h - pad_z;
    let sx = (l_h + 2.0 * pad_x) / ((cnx - 1) as f64);
    let sy = (half_b + pad_y) / ((cny - 1) as f64);
    let sz = (t_h + f_h + 2.0 * pad_z) / ((cnz - 1) as f64);

    let mut coarse = Vec::with_capacity((cnx + 2) * (cny + 2) * (cnz + 2));
    for ix in 0..(cnx + 2) {
        let x = ox + ((ix as isize - 1) as f64) * sx;
        for iy in 0..(cny + 2) {
            let y = oy + ((iy as isize - 1) as f64) * sy;
            for iz in 0..(cnz + 2) {
                let z = oz + ((iz as isize - 1) as f64) * sz;
                coarse.push(hull_sdf(x, y, z) as f32);
            }
        }
    }

    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [cnx, cny, cnz],
            origin: [ox, oy, oz],
            spacing: [sx, sy, sz],
            block_size: 8,
            block_dims: [1, 1, 1],
            active_blocks: 0,
            sym_axis: 1,
            sym_value: 0.0,
            band: sx.max(sy).max(sz),
            coarse: SdfCoarseMeta {
                dims: [cnx, cny, cnz],
                origin: [ox, oy, oz],
                spacing: [sx, sy, sz],
            },
        },
        slots: vec![-1],
        pool: vec![0.0],
        coarse,
    }
}

/// Computes `(max_co, max_u_water_mps, vel_clip_hits, vof_clip_hits)` across active fluid cells
/// on a stretched `SkSCell` grid.
pub(crate) fn compute_stretched_sk_cfl(grid: &Buffer<SkSCell>, dt: f64) -> (f64, f64, f64, f64) {
    let cells = grid.to_vec();
    let mut max_co = 0.0f64;
    let mut max_u_w = 0.0f64;
    let mut vel_clips = 0usize;
    let mut vof_clips = 0usize;
    let dt_safe = dt.max(1.0e-12);
    for sc in &cells {
        let c = &sc._1;
        let alpha = c._1._1._1.re as f64;
        let bc = c._1._1._2 as f64;
        let phi = c._1._2.re as f64;
        let dx = (sc._2.x as f64).max(1.0e-9);
        let dy = (sc._2.y as f64).max(1.0e-9);
        let dz = (sc._2.z as f64).max(1.0e-9);
        if bc <= -1.125 || phi <= -0.45 * dx.min(dy).min(dz) {
            continue;
        }
        let u = c._2._2._1;
        let ux = u.x as f64;
        let uy = u.y as f64;
        let uz = u.z as f64;
        let u_mag = (ux * ux + uy * uy + uz * uz).sqrt();
        if !ux.is_finite()
            || !uy.is_finite()
            || !uz.is_finite()
            || ux.abs() >= 2.5 * dx / dt_safe - 1.0e-6
            || uy.abs() >= 2.5 * dy / dt_safe - 1.0e-6
            || uz.abs() >= 2.5 * dz / dt_safe - 1.0e-6
        {
            vel_clips += 1;
        }
        if !alpha.is_finite() || alpha < -1.0e-4 || alpha > 1.0 + 1.0e-4 {
            vof_clips += 1;
        }
        let co = (ux.abs() / dx + uy.abs() / dy + uz.abs() / dz) * dt;
        if co.is_finite() {
            max_co = max_co.max(co);
        }
        if alpha >= 0.5 {
            max_u_w = max_u_w.max(u_mag);
        }
    }
    (max_co, max_u_w, vel_clips as f64, vof_clips as f64)
}

pub(crate) fn unpack_sk_volume_field<'a>(
    name: &str,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    cells: impl ExactSizeIterator<Item = &'a SkCell>,
) -> VolumeFieldArtifact {
    let n = cells.len();
    let mut alpha = Vec::with_capacity(n);
    let mut nu_t = Vec::with_capacity(n);
    let mut bc = Vec::with_capacity(n);
    let mut phi = Vec::with_capacity(n);
    let mut chi = Vec::with_capacity(n);
    let mut p_rgh = Vec::with_capacity(n);
    let mut velocity = Vec::with_capacity(n);
    for c in cells {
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
        name: name.to_string(),
        xs,
        ys,
        zs,
        scalars,
        vectors,
    };
    vf.compute_derived_velocity_fields();
    vf
}

/// Returns a copy of `brick` with its fine and coarse origins shifted by `(dx, dy, dz)` [m]
/// (matching `scripts/sdf_brick_py.py:shift_brick_origin`).
pub fn shift_brick_origin(brick: &SdfBrickArtifact, dx: f64, dy: f64, dz: f64) -> SdfBrickArtifact {
    let mut out = brick.clone();
    out.meta.origin[0] += dx;
    out.meta.origin[1] += dy;
    out.meta.origin[2] += dz;
    out.meta.coarse.origin[0] += dx;
    out.meta.coarse.origin[1] += dy;
    out.meta.coarse.origin[2] += dz;
    out
}

/// Converts intrinsic ZYX Euler angles `(roll, pitch, yaw)` [rad] to unit quaternion `[qw, qx, qy, qz]`.
pub fn euler_zyx_to_quat(roll: f64, pitch: f64, yaw: f64) -> [f64; 4] {
    let (sr, cr) = (0.5 * roll).sin_cos();
    let (sp, cp) = (0.5 * pitch).sin_cos();
    let (sy, cy) = (0.5 * yaw).sin_cos();
    [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
}

/// Full 6-DOF `SkCfg` packer accepting arbitrary unit quaternion `quat = [qw, qx, qy, qz]`
/// and 3D linear/angular velocities `vel`, `omega`.
#[allow(clippy::too_many_arguments)]
pub fn pack_sk_cfg_full(
    dt: f32,
    dx_ref: f32,
    u_val: f32,
    amp_eff: f32,
    kx: f32,
    ky: f32,
    om0: f32,
    phase: f32,
    water_depth: f32,
    hull_dims: [f32; 5],
    eps_sdf: f32,
    cg: [f64; 3],
    quat: [f64; 4],
    vel: [f64; 3],
    omega: [f64; 3],
) -> SkCfg {
    SkCfg {
        _1: sk::Tuple2_9 {
            _1: sk::Tuple2_10 {
                _1: sk::Complex { re: dt, im: dx_ref },
                _2: sk::Tuple2_11 {
                    _1: sk::Complex {
                        re: u_val,
                        im: 1.0,
                    },
                    _2: sk::Complex { re: 0.78, im: 0.42 },
                },
            },
            _2: sk::Tuple2_12 {
                _1: sk::Tuple2_13 {
                    _1: sk::Tuple2_14 {
                        _1: amp_eff,
                        _2: sk::Complex { re: kx, im: ky },
                    },
                    _2: sk::Complex { re: om0, im: phase },
                },
                _2: water_depth,
            },
        },
        _2: sk::Tuple2_15 {
            _1: sk::Tuple2_16 {
                _1: sk::Tuple2_11 {
                    _1: sk::Complex {
                        re: hull_dims[0],
                        im: hull_dims[1],
                    },
                    _2: sk::Complex {
                        re: hull_dims[2],
                        im: hull_dims[3],
                    },
                },
                _2: sk::Complex {
                    re: hull_dims[4],
                    im: eps_sdf,
                },
            },
            _2: sk::Tuple2_17 {
                _1: sk::Tuple2_18 {
                    _1: sk::Vec3 {
                        x: cg[0] as f32,
                        y: cg[1] as f32,
                        z: cg[2] as f32,
                    },
                    _2: sk::Tuple2_11 {
                        _1: sk::Complex {
                            re: quat[0] as f32,
                            im: quat[1] as f32,
                        },
                        _2: sk::Complex {
                            re: quat[2] as f32,
                            im: quat[3] as f32,
                        },
                    },
                },
                _2: sk::Tuple2_7 {
                    _1: sk::Vec3 {
                        x: vel[0] as f32,
                        y: vel[1] as f32,
                        z: vel[2] as f32,
                    },
                    _2: sk::Vec3 {
                        x: omega[0] as f32,
                        y: omega[1] as f32,
                        z: omega[2] as f32,
                    },
                },
            },
        },
    }
}

fn resolve_sk_kernel_index(
    desc: *const lam_rt::ffi::LamRustBundleDesc,
    qual_name: &str,
) -> Result<u32, String> {
    let manifest_c = unsafe {
        let d = desc.as_ref().ok_or("null LamRustBundleDesc for seakeeping")?;
        if d.manifest_json.is_null() {
            return Err("null manifest_json in seakeeping bundle".to_string());
        }
        CStr::from_ptr(d.manifest_json)
    };
    let manifest_str = manifest_c.to_str().map_err(|e| e.to_string())?;
    let val: serde_json::Value = serde_json::from_str(manifest_str).map_err(|e| e.to_string())?;
    val["kernels"][qual_name]["index"]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| format!("missing kernel index for `{qual_name}` in seakeeping manifest"))
}

/// Configuration for [`SkStretchedFsiRunner::run_implicit_fsi`], matching
/// Configuration for `SkStretchedFsiRunner::run_implicit_fsi` (native Rust implicit FSI solver).
#[derive(Clone, Debug)]
pub struct SkImplicitFsiConfig {
    pub steps: usize,
    pub dof_mask: u32,
    pub dt: f64,
    pub dx_ref: f64,
    pub u_inf: f64,
    pub w_amp_target: f64,
    pub w_kx: f64,
    pub w_ky: f64,
    pub w_om0: f64,
    pub omega_e: f64,
    pub water_depth: f64,
    pub hull_dims: [f64; 5],
    pub eps_sdf: f64,
    pub z_cg0: f64,
    pub mass_full: f64,
    pub i44_full: f64,
    pub i55_full: f64,
    pub fz_tare: f64,
    pub my_tare: f64,
    pub init_roll_rad: f64,
    pub init_pitch_rad: f64,
    pub init_yaw_rad: f64,
    pub gamma_r: f64,
    pub ramp_steps: usize,
    /// Step index (`0`-based) at which free motion begins; `None` keeps body fixed (`free_step = -1`).
    pub free_step: Option<usize>,
    pub fsi_iters: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct SkImplicitFsiRow {
    pub step: usize,
    pub t_s: f64,
    pub heave_m: f64,
    pub roll_deg: f64,
    pub pitch_deg: f64,
    pub fx_n: f64,
    pub fy_n: f64,
    pub fz_n: f64,
    pub mx_nm: f64,
    pub my_nm: f64,
    pub mz_nm: f64,
}

#[derive(Clone, Debug)]
pub struct SkImplicitFsiTrace {
    pub rows: Vec<SkImplicitFsiRow>,
    pub clamp_hits: usize,
    pub fsi_avg_iters: f64,
    pub fsi_max_resid: f64,
    pub fsi_unconverged: usize,
}

fn trap_clamp_dof(
    x0: f64,
    v0: f64,
    a: f64,
    dt: f64,
    lo: f64,
    hi: f64,
    hits: Option<&mut usize>,
) -> (f64, f64) {
    let mut vn = v0 + dt * a;
    let mut xn = x0 + 0.5 * dt * (v0 + vn);
    let mut clamped = false;
    if xn > hi {
        xn = hi;
        if vn > 0.0 {
            vn = 0.0;
        }
        clamped = true;
    } else if xn < lo {
        xn = lo;
        if vn < 0.0 {
            vn = 0.0;
        }
        clamped = true;
    }
    if clamped && let Some(h) = hits {
        *h += 1;
    }
    (xn, vn)
}

/// Static-bundle stretched-grid seakeeping runner (`sk0 -> sk2 -> sk3 -> sk4_mg -> sk5 -> sk6`)
/// with zero-allocation GPU buffer ping-pong for `slice_hull`/`step_fluid_n`, per-step macOS
/// `AutoreleasePool` draining, and implicit added-mass FSI (`run_implicit_fsi`).
pub struct SkStretchedFsiRunner {
    rt: Runtime,
    kernels: sk::SeakeepingKernels,
    bundle: LoadedBundle,
    k_sk0: u32,
    k_sk2: u32,
    k_sk3: u32,
    k_sk4_mg: u32,
    k_sk5: u32,
    dims: [usize; 3],
    dims_raw: SkDims,
    brick: SkBrickGpu,
    demihull_offset: f32,
    mg: SkMgScratch,
    grid_scratch: Buffer<SkSCell>,
    kw_scratch: Buffer<sk::Complex>,
}

impl SkStretchedFsiRunner {
    pub fn new(
        rt: &Runtime,
        brick: &SdfBrickArtifact,
        dims: [usize; 3],
        demihull_offset: f64,
    ) -> Result<Self, String> {
        let n_cells = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| format!("SkStretchedFsiRunner dims overflow: {dims:?}"))?;
        if n_cells == 0 {
            return Err(format!("SkStretchedFsiRunner requires non-empty dims, got {dims:?}"));
        }
        let _ = i32::try_from(n_cells)
            .map_err(|_| format!("SkStretchedFsiRunner cell count {n_cells} overflows i32"))?;
        if !demihull_offset.is_finite() || demihull_offset < 0.0 {
            return Err(format!(
                "SkStretchedFsiRunner: invalid demihull_offset {demihull_offset}"
            ));
        }
        let kernels = sk::SeakeepingKernels::new(rt).map_err(|e| e.to_string())?;
        let desc = unsafe { lam_rust_bundle_seakeeping() };
        let bundle = unsafe { rt.load_static_bundle(desc) }.map_err(|e| e.to_string())?;
        let k_sk0 =
            resolve_sk_kernel_index(desc, "cfd.seakeeping.sk0_sdf_stretched_two_level_hull")?;
        let k_sk2 = resolve_sk_kernel_index(
            desc,
            "cfd.seakeeping.sk2_stretched_mom_sst_hybrid_predict",
        )?;
        let k_sk3 = resolve_sk_kernel_index(desc, "cfd.seakeeping.sk3_stretched_prgh_rhs_init")?;
        let k_sk4_mg = resolve_sk_kernel_index(desc, "cfd.seakeeping.sk4_stretched_prgh_mg")?;
        let k_sk5 = resolve_sk_kernel_index(desc, "cfd.seakeeping.sk5_stretched_vof_vel_step")?;

        let brick_gpu = SkBrickGpu::upload(rt, brick)?;
        let mg = SkMgScratch::alloc(rt, dims)?;
        for (label, len) in [
            ("brick.pool", brick_gpu.pool.len()),
            ("brick.slots", brick_gpu.slots.len()),
            ("brick.coarse", brick_gpu.coarse.len()),
            ("mg.s1", mg.s1.len()),
            ("mg.s2", mg.s2.len()),
            ("mg.s3", mg.s3.len()),
            ("mg.s4", mg.s4.len()),
        ] {
            if i32::try_from(len).is_err() {
                return Err(format!(
                    "SkStretchedFsiRunner: `{label}` length {len} overflows i32"
                ));
            }
        }
        let grid_scratch = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;
        let kw_scratch = rt.alloc_zeroed(n_cells).map_err(|e| e.to_string())?;

        Ok(Self {
            rt: rt.clone(),
            kernels,
            bundle,
            k_sk0,
            k_sk2,
            k_sk3,
            k_sk4_mg,
            k_sk5,
            dims,
            dims_raw: pack_sk_dims(dims),
            brick: brick_gpu,
            demihull_offset: demihull_offset as f32,
            mg,
            grid_scratch,
            kw_scratch,
        })
    }

    pub fn dims(&self) -> [usize; 3] {
        self.dims
    }

    pub fn runtime(&self) -> &Runtime {
        &self.rt
    }

    /// Replaces the uploaded two-level hull SDF brick and catamaran demihull offset while
    /// reusing the compiled `lam_seakeeping` kernels and scratch GPU buffers.
    pub fn set_brick(&mut self, brick: &SdfBrickArtifact, demihull_offset: f64) -> Result<(), String> {
        if !demihull_offset.is_finite() || demihull_offset < 0.0 {
            return Err(format!(
                "SkStretchedFsiRunner::set_brick: invalid demihull_offset={demihull_offset}"
            ));
        }
        brick.validate()?;
        for (label, len) in [
            ("brick.pool", brick.pool.len().max(1)),
            ("brick.slots", brick.slots.len()),
            ("brick.coarse", brick.coarse.len()),
        ] {
            if i32::try_from(len).is_err() {
                return Err(format!(
                    "SkStretchedFsiRunner::set_brick: `{label}` length {len} overflows i32"
                ));
            }
        }
        let brick_gpu = SkBrickGpu::upload(&self.rt, brick)?;
        self.brick = brick_gpu;
        self.demihull_offset = demihull_offset as f32;
        Ok(())
    }

    fn n_cells(&self) -> usize {
        self.dims[0] * self.dims[1] * self.dims[2]
    }

    /// Slices the two-level hull SDF into `grid` in-place via zero-alloc ping-pong.
    pub fn slice_hull(&mut self, grid: &mut Buffer<SkSCell>, sk_cfg: SkCfg) -> Result<(), String> {
        let n = self.n_cells();
        if grid.len() != n {
            return Err(format!(
                "SkStretchedFsiRunner::slice_hull: grid len {} != expected {n}",
                grid.len()
            ));
        }
        let dims_sk0 = [
            i32::try_from(n).map_err(|_| "N overflow")?,
            i32::try_from(self.brick.pool.len()).map_err(|_| "P overflow")?,
            i32::try_from(self.brick.slots.len()).map_err(|_| "S overflow")?,
            i32::try_from(self.brick.coarse.len()).map_err(|_| "C overflow")?,
        ];
        let sc_sk0: [*const u8; 4] = [
            (&self.brick.dims as *const sk::SdfTwoLevelDims as *const u8),
            (&self.brick.geom as *const sk::SdfTwoLevelGeom_lay_F32 as *const u8),
            (&self.demihull_offset as *const f32 as *const u8),
            (&sk_cfg as *const SkCfg as *const u8),
        ];
        let _pool = AutoreleasePool::new();
        unsafe {
            self.bundle
                .call_primal(
                    self.k_sk0,
                    &dims_sk0,
                    &[
                        grid.raw(),
                        self.brick.pool.raw(),
                        self.brick.slots.raw(),
                        self.brick.coarse.raw(),
                    ],
                    &sc_sk0,
                    &mut [self.grid_scratch.raw_mut()],
                    &[],
                )
                .map_err(|e| e.to_string())?;
        }
        std::mem::swap(grid, &mut self.grid_scratch);
        Ok(())
    }

    /// Executes `steps` fluid-only stretched SST+MG+VOF steps (`sk2 -> sk3 -> sk4_mg -> sk5`)
    /// with zero per-step GPU allocations.
    pub fn step_fluid_n(
        &mut self,
        grid: &mut Buffer<SkSCell>,
        kw: &mut Buffer<sk::Complex>,
        sk_cfg: SkCfg,
        sk_sea: SkSea,
        steps: usize,
    ) -> Result<(), String> {
        let n = self.n_cells();
        if grid.len() != n || kw.len() != n {
            return Err(format!(
                "SkStretchedFsiRunner::step_fluid_n: grid ({}) / kw ({}) mismatch expected {n}",
                grid.len(),
                kw.len()
            ));
        }
        let dim_n = i32::try_from(n).map_err(|_| "N overflow")?;
        let dims_1 = [dim_n];
        let dims_mg = [
            dim_n,
            i32::try_from(self.mg.s1.len()).map_err(|_| "s1 overflow")?,
            i32::try_from(self.mg.s2.len()).map_err(|_| "s2 overflow")?,
            i32::try_from(self.mg.s3.len()).map_err(|_| "s3 overflow")?,
            i32::try_from(self.mg.s4.len()).map_err(|_| "s4 overflow")?,
        ];
        let sc_args: [*const u8; 3] = [
            (&self.dims_raw as *const SkDims as *const u8),
            (&sk_cfg as *const SkCfg as *const u8),
            (&sk_sea as *const SkSea as *const u8),
        ];
        for _ in 0..steps {
            let _pool = AutoreleasePool::new();
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_sk2,
                        &dims_1,
                        &[grid.raw(), kw.raw()],
                        &sc_args,
                        &mut [self.grid_scratch.raw_mut(), self.kw_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut self.grid_scratch);
            std::mem::swap(kw, &mut self.kw_scratch);
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_sk3,
                        &dims_1,
                        &[grid.raw()],
                        &sc_args,
                        &mut [self.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut self.grid_scratch);
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_sk4_mg,
                        &dims_mg,
                        &[
                            grid.raw(),
                            self.mg.s1.raw(),
                            self.mg.s2.raw(),
                            self.mg.s3.raw(),
                            self.mg.s4.raw(),
                        ],
                        &sc_args,
                        &mut [self.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut self.grid_scratch);
            unsafe {
                self.bundle
                    .call_primal(
                        self.k_sk5,
                        &dims_1,
                        &[grid.raw()],
                        &sc_args,
                        &mut [self.grid_scratch.raw_mut()],
                        &[],
                    )
                    .map_err(|e| e.to_string())?;
            }
            std::mem::swap(grid, &mut self.grid_scratch);
        }
        Ok(())
    }

    pub fn eval_forces(&self, grid: &Buffer<SkSCell>, sk_cfg: SkCfg) -> Result<SkWrench8, String> {
        let n = self.n_cells();
        if grid.len() != n {
            return Err(format!(
                "SkStretchedFsiRunner::eval_forces: grid len {} != expected {n}",
                grid.len()
            ));
        }
        self.kernels
            .sk6_stretched_forces_moments_hybrid(grid, self.dims_raw, sk_cfg)
            .map_err(|e| e.to_string())
    }

    /// Runs the coupled stretched 3-DOF (heave / roll / pitch) implicit added-mass FSI time-stepping
    /// Implicit added-mass fixed-point FSI loop (native Rust 2-DOF/3-DOF stretched-grid solver).
    pub fn run_implicit_fsi(
        &mut self,
        init_cells: &[SkSCell],
        cfg: &SkImplicitFsiConfig,
    ) -> Result<SkImplicitFsiTrace, String> {
        let n = self.n_cells();
        if init_cells.len() != n {
            return Err(format!(
                "run_implicit_fsi: init_cells len {} != expected {n}",
                init_cells.len()
            ));
        }
        if (cfg.dof_mask & !(4 | 8 | 16)) != 0 {
            return Err(format!(
                "run_implicit_fsi: unsupported dof_mask bits 0x{:x} (only 4|8|16 supported)",
                cfg.dof_mask
            ));
        }
        if !cfg.dt.is_finite()
            || cfg.dt <= 0.0
            || !cfg.dx_ref.is_finite()
            || cfg.dx_ref <= 0.0
            || !cfg.eps_sdf.is_finite()
            || cfg.eps_sdf <= 0.0
            || !cfg.water_depth.is_finite()
            || cfg.water_depth <= 0.0
            || !cfg.mass_full.is_finite()
            || cfg.mass_full <= 0.0
            || !cfg.i44_full.is_finite()
            || cfg.i44_full <= 0.0
            || !cfg.i55_full.is_finite()
            || cfg.i55_full <= 0.0
            || !cfg.gamma_r.is_finite()
            || cfg.gamma_r <= 0.0
            || cfg.gamma_r > 1.0
            || ![
                cfg.u_inf,
                cfg.w_amp_target,
                cfg.w_kx,
                cfg.w_ky,
                cfg.w_om0,
                cfg.omega_e,
                cfg.z_cg0,
                cfg.fz_tare,
                cfg.my_tare,
                cfg.init_roll_rad,
                cfg.init_pitch_rad,
                cfg.init_yaw_rad,
            ]
            .into_iter()
            .all(f64::is_finite)
            || !cfg.hull_dims.into_iter().all(f64::is_finite)
        {
            return Err(
                "run_implicit_fsi: invalid non-finite or out-of-range SkImplicitFsiConfig"
                    .to_string(),
            );
        }

        let mut grid = self
            .rt
            .buffer_from_slice(init_cells)
            .map_err(|e| e.to_string())?;
        let mut kw: Buffer<sk::Complex> =
            self.rt.alloc_zeroed(n).map_err(|e| e.to_string())?;
        let sk_sea = SkSea::default();

        let l_hull = cfg.hull_dims[0];
        let b_hull = cfg.hull_dims[1];
        let hull_f32 = [
            cfg.hull_dims[0] as f32,
            cfg.hull_dims[1] as f32,
            cfg.hull_dims[2] as f32,
            cfg.hull_dims[3] as f32,
            cfg.hull_dims[4] as f32,
        ];
        let z_cg0 = cfg.z_cg0;
        let mut z_cg = z_cg0;
        let mut roll = cfg.init_roll_rad;
        let mut pitch = cfg.init_pitch_rad;
        let yaw = cfg.init_yaw_rad;
        let mut vz = 0.0_f64;
        let mut wx = 0.0_f64;
        let mut wy = 0.0_f64;
        let mut az_eff = 0.0_f64;
        let mut ax_eff = 0.0_f64;
        let mut ay_eff = 0.0_f64;
        let z_lim = (0.45 * l_hull).max(0.25);
        let av_z = cfg
            .mass_full
            .max((PI / 8.0) * 1000.0 * b_hull * b_hull * l_hull);
        let av_x = 0.25 * cfg.i44_full;
        let av_y = cfg
            .i55_full
            .max((PI / 96.0) * 1000.0 * b_hull * b_hull * l_hull * l_hull * l_hull);

        let mut cur_amp = if cfg.ramp_steps > 0 {
            0.0
        } else {
            cfg.w_amp_target
        };
        let mut cur_phase = 0.0_f64;
        let mut clamp_hits = 0usize;
        let mut fsi_steps = 0usize;
        let mut fsi_total_iters = 0usize;
        let mut fsi_unconverged = 0usize;
        let mut fsi_max_resid = 0.0_f64;
        let mut rows = Vec::with_capacity(cfg.steps);

        for step in 0..cfg.steps {
            let t_next = ((step + 1) as f64) * cfg.dt;
            let ramp = if cfg.ramp_steps > 0 && step < cfg.ramp_steps {
                ((step + 1) as f64) / (cfg.ramp_steps as f64)
            } else {
                1.0
            };
            let is_free = cfg.free_step.is_some_and(|fs| step >= fs) && cfg.dof_mask != 0;
            let use_implicit_fsi = is_free && cfg.fsi_iters > 1;
            let n_fsi = if use_implicit_fsi { cfg.fsi_iters } else { 1 };

            let (z0, r0, p0) = (z_cg, roll, pitch);
            let (vz0, wx0, wy0) = (vz, wx, wy);
            let (mut az_k, mut ax_k, mut ay_k) = (az_eff, ax_eff, ay_eff);
            let mut iters_used = 0usize;
            let mut converged = false;
            let mut last_rmax = 0.0_f64;
            let mut last_w = SkWrench8::default();

            let (backup_grid, backup_kw) = if use_implicit_fsi {
                (Some(grid.to_vec()), Some(kw.to_vec()))
            } else {
                (None, None)
            };

            for it in 0..n_fsi {
                let _pool = AutoreleasePool::new();
                if use_implicit_fsi && it > 0 {
                    grid = self
                        .rt
                        .buffer_from_slice(backup_grid.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                    kw = self
                        .rt
                        .buffer_from_slice(backup_kw.as_ref().unwrap())
                        .map_err(|e| e.to_string())?;
                }

                let (z_t, vz_t, r_t, wx_t, p_t, wy_t) = if use_implicit_fsi {
                    let (zt, vzt) = if (cfg.dof_mask & 4) != 0 {
                        trap_clamp_dof(z0, vz0, az_k, cfg.dt, z_cg0 - z_lim, z_cg0 + z_lim, None)
                    } else {
                        (z0, 0.0)
                    };
                    let (rt_a, wxt) = if (cfg.dof_mask & 8) != 0 {
                        trap_clamp_dof(r0, wx0, ax_k, cfg.dt, -0.70, 0.70, None)
                    } else {
                        (r0, 0.0)
                    };
                    let (pt_a, wyt) = if (cfg.dof_mask & 16) != 0 {
                        trap_clamp_dof(p0, wy0, ay_k, cfg.dt, -0.65, 0.65, None)
                    } else {
                        (p0, 0.0)
                    };
                    (zt, vzt, rt_a, wxt, pt_a, wyt)
                } else {
                    (z_cg, vz, roll, wx, pitch, wy)
                };

                let q = euler_zyx_to_quat(r_t, p_t, yaw);
                let sk_cfg = pack_sk_cfg_full(
                    cfg.dt as f32,
                    cfg.dx_ref as f32,
                    cfg.u_inf as f32,
                    cur_amp as f32,
                    cfg.w_kx as f32,
                    cfg.w_ky as f32,
                    cfg.w_om0 as f32,
                    cur_phase as f32,
                    cfg.water_depth as f32,
                    hull_f32,
                    cfg.eps_sdf as f32,
                    [0.0, 0.0, z_t],
                    q,
                    [0.0, 0.0, vz_t],
                    [wx_t, wy_t, 0.0],
                );

                self.slice_hull(&mut grid, sk_cfg)?;
                self.step_fluid_n(&mut grid, &mut kw, sk_cfg, sk_sea, 1)?;
                last_w = self.eval_forces(&grid, sk_cfg)?;
                let it_forces = [
                    last_w._2._1.x as f64,
                    last_w._2._1.y as f64,
                    last_w._2._1.z as f64,
                    last_w._2._2.x as f64,
                    last_w._2._2.y as f64,
                    last_w._2._2.z as f64,
                ];
                if !it_forces.into_iter().all(f64::is_finite) {
                    return Err(format!(
                        "run_implicit_fsi produced non-finite forces at step {} iter {}",
                        step + 1,
                        it + 1
                    ));
                }

                if use_implicit_fsi {
                    let fz = it_forces[2];
                    let mx = it_forces[3];
                    let my = it_forces[4];
                    let az_n = if (cfg.dof_mask & 4) != 0 {
                        (fz - cfg.fz_tare + av_z * az_k) / (cfg.mass_full + av_z)
                    } else {
                        0.0
                    };
                    let ax_n = if (cfg.dof_mask & 8) != 0 {
                        (mx + av_x * ax_k) / (cfg.i44_full + av_x)
                    } else {
                        0.0
                    };
                    let ay_n = if (cfg.dof_mask & 16) != 0 {
                        (my - cfg.my_tare + av_y * ay_k) / (cfg.i55_full + av_y)
                    } else {
                        0.0
                    };
                    let dz_r = (az_n - az_k).abs() / (az_n.abs() + 0.1);
                    let dx_r = (ax_n - ax_k).abs() / (ax_n.abs() + 0.1);
                    let dy_r = (ay_n - ay_k).abs() / (ay_n.abs() + 0.1);
                    if ![az_n, ax_n, ay_n, dz_r, dx_r, dy_r]
                        .into_iter()
                        .all(f64::is_finite)
                    {
                        return Err(format!(
                            "run_implicit_fsi produced non-finite FSI update at step {} iter {}",
                            step + 1,
                            it + 1
                        ));
                    }
                    let rmax = dz_r.max(dx_r).max(dy_r);
                    iters_used = it + 1;
                    last_rmax = rmax;
                    az_k = az_n;
                    ax_k = ax_n;
                    ay_k = ay_n;
                    if it >= 1 && rmax < 0.02 {
                        converged = true;
                        break;
                    }
                }
            }

            if use_implicit_fsi {
                fsi_steps += 1;
                fsi_total_iters += iters_used;
                if last_rmax > fsi_max_resid {
                    fsi_max_resid = last_rmax;
                }
                if !converged {
                    fsi_unconverged += 1;
                }
            }

            let fx = last_w._2._1.x as f64;
            let fy = last_w._2._1.y as f64;
            let fz = last_w._2._1.z as f64;
            let mx = last_w._2._2.x as f64;
            let my = last_w._2._2.y as f64;
            let mz = last_w._2._2.z as f64;
            if ![fx, fy, fz, mx, my, mz].into_iter().all(f64::is_finite) {
                return Err(format!(
                    "run_implicit_fsi produced non-finite forces at step {}",
                    step + 1
                ));
            }

            if is_free {
                if use_implicit_fsi {
                    az_eff = az_k;
                    ax_eff = ax_k;
                    ay_eff = ay_k;
                } else {
                    if (cfg.dof_mask & 4) != 0 {
                        az_eff = cfg.gamma_r * ((fz - cfg.fz_tare) / cfg.mass_full)
                            + (1.0 - cfg.gamma_r) * az_eff;
                    }
                    if (cfg.dof_mask & 8) != 0 {
                        ax_eff = cfg.gamma_r * (mx / cfg.i44_full) + (1.0 - cfg.gamma_r) * ax_eff;
                    }
                    if (cfg.dof_mask & 16) != 0 {
                        ay_eff = cfg.gamma_r * ((my - cfg.my_tare) / cfg.i55_full)
                            + (1.0 - cfg.gamma_r) * ay_eff;
                    }
                }
                if (cfg.dof_mask & 4) != 0 {
                    (z_cg, vz) = trap_clamp_dof(
                        z0,
                        vz0,
                        az_eff,
                        cfg.dt,
                        z_cg0 - z_lim,
                        z_cg0 + z_lim,
                        Some(&mut clamp_hits),
                    );
                }
                if (cfg.dof_mask & 8) != 0 {
                    (roll, wx) =
                        trap_clamp_dof(r0, wx0, ax_eff, cfg.dt, -0.70, 0.70, Some(&mut clamp_hits));
                }
                if (cfg.dof_mask & 16) != 0 {
                    (pitch, wy) =
                        trap_clamp_dof(p0, wy0, ay_eff, cfg.dt, -0.65, 0.65, Some(&mut clamp_hits));
                }
            }

            cur_amp = cfg.w_amp_target * ramp;
            cur_phase = cfg.omega_e * t_next;
            if ![z_cg, vz, roll, wx, pitch, wy].into_iter().all(f64::is_finite) {
                return Err(format!(
                    "run_implicit_fsi produced non-finite kinematics at step {}",
                    step + 1
                ));
            }

            rows.push(SkImplicitFsiRow {
                step: step + 1,
                t_s: t_next,
                heave_m: z_cg - z_cg0,
                roll_deg: roll.to_degrees(),
                pitch_deg: pitch.to_degrees(),
                fx_n: fx,
                fy_n: fy,
                fz_n: fz,
                mx_nm: mx,
                my_nm: my,
                mz_nm: mz,
            });
        }

        let fsi_avg_iters = if fsi_steps > 0 {
            (fsi_total_iters as f64) / (fsi_steps as f64)
        } else {
            1.0
        };
        Ok(SkImplicitFsiTrace {
            rows,
            clamp_hits,
            fsi_avg_iters,
            fsi_max_resid,
            fsi_unconverged,
        })
    }
}

// ============================================================================
// Uniform-Grid Tank Wall Clearance & Open-Water Confinement Diagnostics
// (Native Rust port of `lam_sim.check_wall_clearance` & `lam_sim.check_tank_size`)
// ============================================================================

/// Default open-water tank-size thresholds (`docs/tank_size_limits.md`).
pub const TANK_MIN_WIDTH_OVER_L: f64 = 1.0;
pub const TANK_MIN_DEPTH_OVER_L: f64 = 0.45;
pub const TANK_MAX_BLOCKAGE: f64 = 0.015;
pub const TANK_MAX_DEPTH_FROUDE: f64 = 0.55;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TankLayout {
    InterFoam,
    Seakeeping,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymmetryWall {
    NegY,
    PosY,
}

/// Minimal per-cell fields required by uniform-grid wall-clearance and tank-size diagnostics.
#[derive(Clone, Copy, Debug)]
pub struct TankDiagCell {
    pub alpha: f64,
    pub bc: f64,
    pub phi: f64,
    pub z: f64,
}

impl From<&SkSCell> for TankDiagCell {
    fn from(c: &SkSCell) -> Self {
        Self {
            alpha: c._1._1._1._1.re as f64,
            bc: c._1._1._1._2 as f64,
            phi: c._1._1._2.re as f64,
            z: c._1._2._1.z as f64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TankWallClearance {
    /// Smallest gap (in cells) between the SDF body and each active solid tank wall (`-x`, `+x`, `-y`, `+y`, `floor`, `lid`).
    pub gaps: BTreeMap<String, f64>,
    pub touching: Vec<(String, f64)>,
    pub close: Vec<(String, f64)>,
}

/// Computes the smallest SDF gap (in grid cells) between a body and each solid tank wall.
/// A negative gap means the body passes through the wall; returns `Err` when `raise_on_contact`
/// is true and any non-allowed wall has `gap < 0.5`.
pub fn check_wall_clearance(
    cells: &[TankDiagCell],
    dims: [usize; 3],
    dx: f64,
    layout: TankLayout,
    min_cells: f64,
    allow: &[&str],
    raise_on_contact: bool,
) -> Result<TankWallClearance, String> {
    let [nx, ny, nz] = dims;
    if cells.len() != nx * ny * nz || nx < 2 || ny < 2 || nz < 2 || !dx.is_finite() || dx <= 0.0 {
        return Err("invalid grid dimensions or dx for check_wall_clearance".to_string());
    }
    let (lo, hi) = match layout {
        TankLayout::InterFoam => (-1.125_f64, -0.5_f64),
        TankLayout::Seakeeping => (-1.75_f64, -1.125_f64),
    };
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let mut gaps = BTreeMap::new();

    let mut check_face = |name: &str, axis: usize, edge: usize, inner: usize| {
        let mut min_phi = f64::INFINITY;
        let mut any_wall = false;
        match axis {
            0 => {
                for j in 0..ny {
                    for k in 0..nz {
                        let ce = &cells[idx(edge, j, k)];
                        let ci = &cells[idx(inner, j, k)];
                        if ce.bc > lo && ce.bc <= hi && ci.bc > hi {
                            any_wall = true;
                            if ce.phi < min_phi {
                                min_phi = ce.phi;
                            }
                        }
                    }
                }
            }
            1 => {
                for i in 0..nx {
                    for k in 0..nz {
                        let ce = &cells[idx(i, edge, k)];
                        let ci = &cells[idx(i, inner, k)];
                        if ce.bc > lo && ce.bc <= hi && ci.bc > hi {
                            any_wall = true;
                            if ce.phi < min_phi {
                                min_phi = ce.phi;
                            }
                        }
                    }
                }
            }
            _ => {
                for i in 0..nx {
                    for j in 0..ny {
                        let ce = &cells[idx(i, j, edge)];
                        let ci = &cells[idx(i, j, inner)];
                        if ce.bc > lo && ce.bc <= hi && ci.bc > hi {
                            any_wall = true;
                            if ce.phi < min_phi {
                                min_phi = ce.phi;
                            }
                        }
                    }
                }
            }
        }
        if any_wall {
            gaps.insert(name.to_string(), min_phi / dx - 0.5);
        }
    };

    check_face("-x", 0, 0, 1);
    check_face("+x", 0, nx - 1, nx - 2);
    check_face("-y", 1, 0, 1);
    check_face("+y", 1, ny - 1, ny - 2);
    check_face("floor", 2, 0, 1);
    check_face("lid", 2, nz - 1, nz - 2);

    let mut touching = Vec::new();
    let mut close = Vec::new();
    for (k, &g) in &gaps {
        if allow.contains(&k.as_str()) {
            continue;
        }
        if !g.is_finite() || g < 0.5 {
            touching.push((k.clone(), g));
        } else if g < min_cells {
            close.push((k.clone(), g));
        }
    }
    if !touching.is_empty() && raise_on_contact {
        let where_s: Vec<String> = touching
            .iter()
            .map(|(k, g)| format!("{k} (gap {g:.2} cells)"))
            .collect();
        return Err(format!(
            "body touches the tank: {}; use a larger tank, or allow it if intended",
            where_s.join(", ")
        ));
    }
    Ok(TankWallClearance {
        gaps,
        touching,
        close,
    })
}

#[derive(Clone, Debug)]
pub struct TankSizeConfig {
    pub layout: TankLayout,
    pub u_inf: f64,
    pub symmetry_wall: Option<SymmetryWall>,
    pub body_length_m: Option<f64>,
    pub hull_area_m2: Option<f64>,
    pub min_width_over_l: f64,
    pub min_depth_over_l: f64,
    pub max_blockage: f64,
    pub max_depth_froude: f64,
    pub allow_confined: Option<String>,
    pub raise_on_confined: bool,
}

impl Default for TankSizeConfig {
    fn default() -> Self {
        Self {
            layout: TankLayout::Seakeeping,
            u_inf: 0.0,
            symmetry_wall: None,
            body_length_m: None,
            hull_area_m2: None,
            min_width_over_l: TANK_MIN_WIDTH_OVER_L,
            min_depth_over_l: TANK_MIN_DEPTH_OVER_L,
            max_blockage: TANK_MAX_BLOCKAGE,
            max_depth_froude: TANK_MAX_DEPTH_FROUDE,
            allow_confined: None,
            raise_on_confined: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TankSizeReport {
    pub has_free_surface: bool,
    pub width_m: f64,
    pub effective_width_m: f64,
    pub water_depth_m: f64,
    pub body_length_m: f64,
    pub hull_area_m2: Option<f64>,
    pub tank_area_m2: f64,
    pub width_over_l: f64,
    pub depth_over_l: f64,
    pub blockage: Option<f64>,
    pub depth_froude: f64,
    pub confined: bool,
    pub issues: Vec<String>,
    pub opt_out_reason: Option<String>,
}

/// Checks whether a uniform-grid numerical towing tank satisfies the four open-water confinement
/// criteria (`W_eff/L >= 1.0`, `h/L >= 0.45`, `blockage <= 1.5%`, `Fn_h <= 0.55`; `docs/tank_size_limits.md`).
pub fn check_tank_size(
    cells: &[TankDiagCell],
    dims: [usize; 3],
    dx: f64,
    cfg: &TankSizeConfig,
) -> Result<TankSizeReport, String> {
    let [nx, ny, nz] = dims;
    if cells.len() != nx * ny * nz || nx == 0 || ny == 0 || nz == 0 || !dx.is_finite() || dx <= 0.0 {
        return Err("invalid grid dimensions or dx for check_tank_size".to_string());
    }
    let fl_thresh = match cfg.layout {
        TankLayout::InterFoam => -0.5_f64,
        TankLayout::Seakeeping => -1.125_f64,
    };
    let idx = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let is_fl = |c: &TankDiagCell| c.bc > fl_thresh;

    let mut any_air = false;
    let mut any_water = false;
    for c in cells {
        if is_fl(c) {
            if c.alpha < 0.5 {
                any_air = true;
            }
            if c.alpha > 0.5 {
                any_water = true;
            }
        }
    }
    let has_fs = any_air && any_water;

    let mut ny_fluid = 0usize;
    for j in 0..ny {
        let mut active = false;
        'y_loop: for i in 0..nx {
            for k in 0..nz {
                if is_fl(&cells[idx(i, j, k)]) {
                    active = true;
                    break 'y_loop;
                }
            }
        }
        if active {
            ny_fluid += 1;
        }
    }

    let mut nz_wet = 0usize;
    for k in 0..nz {
        let mut active = false;
        'z_loop: for i in 0..nx {
            for j in 0..ny {
                let c = &cells[idx(i, j, k)];
                if is_fl(c) && (!has_fs || c.z < 0.0) {
                    active = true;
                    break 'z_loop;
                }
            }
        }
        if active {
            nz_wet += 1;
        }
    }

    let w_fluid = (ny_fluid as f64) * dx;
    let h_water = (nz_wet as f64) * dx;
    let w_eff = if cfg.symmetry_wall.is_some() {
        2.0 * w_fluid
    } else {
        w_fluid
    };

    let mut any_body_sub = false;
    for c in cells {
        if is_fl(c) && c.phi <= 0.0 && (!has_fs || c.z < 0.0) {
            any_body_sub = true;
            break;
        }
    }
    let is_body_sel = |c: &TankDiagCell| {
        if any_body_sub {
            is_fl(c) && c.phi <= 0.0 && (!has_fs || c.z < 0.0)
        } else {
            is_fl(c) && c.phi <= 0.0
        }
    };

    let mut ix_min = usize::MAX;
    let mut ix_max = 0usize;
    let mut max_yz_count = 0usize;
    for i in 0..nx {
        let mut cnt = 0usize;
        for j in 0..ny {
            for k in 0..nz {
                if is_body_sel(&cells[idx(i, j, k)]) {
                    cnt += 1;
                }
            }
        }
        if cnt > 0 {
            ix_min = ix_min.min(i);
            ix_max = ix_max.max(i);
            max_yz_count = max_yz_count.max(cnt);
        }
    }

    let length_m = match cfg.body_length_m {
        Some(l) => l,
        None if ix_min <= ix_max => ((ix_max - ix_min + 1) as f64) * dx,
        None => 0.0,
    };
    let a_hull = match cfg.hull_area_m2 {
        Some(a) => Some(a),
        None if max_yz_count > 0 => Some((max_yz_count as f64) * dx * dx),
        None => None,
    };
    let a_tank = w_fluid * h_water;
    let width_over_l = if length_m > 0.0 {
        w_eff / length_m
    } else {
        f64::INFINITY
    };
    let depth_over_l = if has_fs && length_m > 0.0 {
        h_water / length_m
    } else {
        f64::INFINITY
    };
    let blockage = a_hull.and_then(|ah| (a_tank > 0.0).then_some(ah / a_tank));
    let depth_froude = if has_fs && cfg.u_inf != 0.0 && h_water > 0.0 {
        cfg.u_inf.abs() / (9.81 * h_water).sqrt()
    } else {
        0.0
    };

    let mut issues = Vec::new();
    if length_m > 0.0 {
        if width_over_l < cfg.min_width_over_l {
            let sym_note = if cfg.symmetry_wall.is_some() {
                " (reflected half-tank)"
            } else {
                ""
            };
            issues.push(format!(
                "W/L={width_over_l:.2}{sym_note} < {} (W={w_eff:.2} m, L={length_m:.2} m)",
                cfg.min_width_over_l
            ));
        }
        if has_fs && depth_over_l < cfg.min_depth_over_l {
            issues.push(format!(
                "h/L={depth_over_l:.2} < {} (h={h_water:.2} m, L={length_m:.2} m)",
                cfg.min_depth_over_l
            ));
        }
        if let Some(blk) = blockage
            && blk > cfg.max_blockage
        {
            issues.push(format!(
                "blockage={:.2}% > {}% (A_hull={:.4} m^2, A_tank={a_tank:.2} m^2)",
                100.0 * blk,
                100.0 * cfg.max_blockage,
                a_hull.unwrap_or(0.0),
            ));
        }
        if has_fs && depth_froude > cfg.max_depth_froude {
            let regime = if depth_froude > 1.2 {
                "supercritical"
            } else {
                "transcritical/shallow"
            };
            issues.push(format!(
                "Fn_h={depth_froude:.2} > {} ({regime}, U={:.2} m/s, h={h_water:.2} m)",
                cfg.max_depth_froude, cfg.u_inf
            ));
        }
    }

    let confined = !issues.is_empty();
    if confined && cfg.allow_confined.is_none() && cfg.raise_on_confined {
        return Err(format!(
            "tank may be too small for open-water forces: {}",
            issues.join("; ")
        ));
    }

    Ok(TankSizeReport {
        has_free_surface: has_fs,
        width_m: w_fluid,
        effective_width_m: w_eff,
        water_depth_m: h_water,
        body_length_m: length_m,
        hull_area_m2: a_hull,
        tank_area_m2: a_tank,
        width_over_l,
        depth_over_l,
        blockage,
        depth_froude,
        confined,
        issues,
        opt_out_reason: cfg.allow_confined.clone(),
    })
}

// ============================================================================
// 6-DOF Rigid-Body FSI Integrator & Causal Acceleration Filter Diagnostics
// (ported from `scripts/seakeeping_helpers.py` & `scripts/test_seakeeping_6dof.py`)
// ============================================================================

/// Default translational excursion clamps `(surge, sway, heave)` [m].
pub const POS_LIMITS_M: [f64; 3] = [0.35, 0.45, 0.14];

/// Default rotational excursion clamps `(roll, pitch, yaw)` [rad].
pub const ANG_LIMITS_RAD: [f64; 3] = [
    std::f64::consts::FRAC_PI_4,
    std::f64::consts::FRAC_PI_4,
    std::f64::consts::FRAC_PI_2,
];

/// Validate causal acceleration under-relaxation factor `gamma in (0, 1]`.
pub fn validate_acc_filter_gamma(gamma: f64) -> Result<f64, String> {
    if !gamma.is_finite() || gamma <= 0.0 || gamma > 1.0 {
        return Err(format!("acc_filter_gamma must be in (0, 1], got {gamma}"));
    }
    Ok(gamma)
}

#[derive(Clone, Copy, Debug)]
pub struct AccFilterDampingBias {
    pub acc_filter_gamma: f64,
    pub omega_n_rad_s: f64,
    pub dt_s: f64,
    pub filter_delay_steps: f64,
    pub explicit_delay_steps: f64,
    pub total_delay_steps: f64,
    pub delta_zeta_filter: f64,
    pub delta_zeta_total: f64,
}

/// First-order pure-restoring-force estimate of damping shift caused by causal acceleration filtering.
pub fn acc_filter_damping_bias(
    omega_n: f64,
    dt: f64,
    gamma: f64,
) -> Result<AccFilterDampingBias, String> {
    let g = validate_acc_filter_gamma(gamma)?;
    if !omega_n.is_finite() || omega_n < 0.0 || !dt.is_finite() || dt <= 0.0 {
        return Err(format!(
            "invalid oscillator parameters: omega_n={omega_n}, dt={dt}"
        ));
    }
    let filter_delay_steps = (1.0 - g) / g;
    let explicit_delay_steps = 0.5;
    let total_delay_steps = explicit_delay_steps + filter_delay_steps;
    let delta_zeta_filter = -0.5 * omega_n * dt * filter_delay_steps;
    let delta_zeta_total = -0.5 * omega_n * dt * total_delay_steps;
    Ok(AccFilterDampingBias {
        acc_filter_gamma: g,
        omega_n_rad_s: omega_n,
        dt_s: dt,
        filter_delay_steps,
        explicit_delay_steps,
        total_delay_steps,
        delta_zeta_filter,
        delta_zeta_total,
    })
}

fn quat_normalize(q: &mut [f64; 4]) {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n.is_finite() && n > 1.0e-15 {
        let inv = 1.0 / n;
        for c in q.iter_mut() {
            *c *= inv;
        }
    } else {
        *q = [1.0, 0.0, 0.0, 0.0];
    }
}

fn quat_to_rot_matrix(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [qw, qx, qy, qz] = q;
    let (xx, yy, zz) = (qx * qx, qy * qy, qz * qz);
    let (xy, xz, yz) = (qx * qy, qx * qz, qy * qz);
    let (wx, wy, wz) = (qw * qx, qw * qy, qw * qz);
    [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
    ]
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Extracts intrinsic ZYX Euler angles `(roll, pitch, yaw)` [rad] from unit quaternion `[qw, qx, qy, qz]`.
pub fn quat_to_euler_zyx(q: [f64; 4]) -> [f64; 3] {
    let [qw, qx, qy, qz] = q;
    let roll = (2.0 * (qw * qx + qy * qz)).atan2(1.0 - 2.0 * (qx * qx + qy * qy));
    let sinp = (2.0 * (qw * qy - qz * qx)).clamp(-1.0, 1.0);
    let pitch = sinp.asin();
    let yaw = (2.0 * (qw * qz + qx * qy)).atan2(1.0 - 2.0 * (qy * qy + qz * qz));
    [roll, pitch, yaw]
}

/// 6-DOF rigid-body state for explicit trapezoidal + quaternion midpoint FSI stepping.
#[derive(Clone, Debug)]
pub struct RigidState6Dof {
    pub pos: [f64; 3],
    pub quat: [f64; 4],
    pub vel: [f64; 3],
    pub omega: [f64; 3],
    pub acc_eff: [f64; 3],
    pub alpha_b_eff: [f64; 3],
    pub clamp_hits: [usize; 6],
    pub k_munk_nm_per_rad: f64,
}

impl Default for RigidState6Dof {
    fn default() -> Self {
        Self {
            pos: [0.0; 3],
            quat: [1.0, 0.0, 0.0, 0.0],
            vel: [0.0; 3],
            omega: [0.0; 3],
            acc_eff: [0.0; 3],
            alpha_b_eff: [0.0; 3],
            clamp_hits: [0; 6],
            k_munk_nm_per_rad: 0.0,
        }
    }
}

/// Advance 6-DOF rigid-body FSI state one timestep with optional causal acceleration filtering,
/// soft surge/sway/yaw mooring, tare offsets, Euler-equation gyroscopic coupling, midpoint
/// quaternion integration, and instrumented translational/angular excursion clamps.
#[allow(clippy::too_many_arguments)]
pub fn advance_fsi_6dof(
    st: &mut RigidState6Dof,
    dof_mask: u32,
    dt: f64,
    omega_moor: f64,
    mass_kg: f64,
    inertia_b: [f64; 3],
    gamma_relax: f64,
    force_world_n: [f64; 3],
    moment_world_nm: [f64; 3],
    tare_fx_fz_mx_my: [f64; 4],
) -> Result<(), String> {
    let g = validate_acc_filter_gamma(gamma_relax)?;
    if !dt.is_finite() || dt <= 0.0 || !mass_kg.is_finite() || mass_kg <= 0.0 {
        return Err(format!("invalid dt={dt} or mass_kg={mass_kg}"));
    }
    if !omega_moor.is_finite() || omega_moor < 0.0 {
        return Err(format!("invalid omega_moor={omega_moor} (must be finite and >= 0)"));
    }
    if !inertia_b.iter().all(|&v| v.is_finite() && v > 0.0) {
        return Err(format!("invalid inertia_b={inertia_b:?}"));
    }
    if !force_world_n.iter().all(|v| v.is_finite())
        || !moment_world_nm.iter().all(|v| v.is_finite())
        || !tare_fx_fz_mx_my.iter().all(|v| v.is_finite())
    {
        return Err("non-finite force, moment, or tare input to advance_fsi_6dof".to_string());
    }
    if !st.pos.iter().all(|v| v.is_finite())
        || !st.vel.iter().all(|v| v.is_finite())
        || !st.omega.iter().all(|v| v.is_finite())
        || !st.acc_eff.iter().all(|v| v.is_finite())
        || !st.alpha_b_eff.iter().all(|v| v.is_finite())
        || !st.k_munk_nm_per_rad.is_finite()
        || st.k_munk_nm_per_rad < 0.0
    {
        return Err("invalid non-finite or negative state field in RigidState6Dof".to_string());
    }
    if !st.quat.iter().all(|v| v.is_finite()) {
        return Err(format!("non-finite quaternion in RigidState6Dof: {:?}", st.quat));
    }
    let qn0 =
        (st.quat[0].powi(2) + st.quat[1].powi(2) + st.quat[2].powi(2) + st.quat[3].powi(2)).sqrt();
    if !qn0.is_finite() || qn0 <= 1.0e-15 {
        return Err(format!("degenerate quaternion norm {qn0} in RigidState6Dof"));
    }
    quat_normalize(&mut st.quat);

    let [_, _, yaw_cur] = quat_to_euler_zyx(st.quat);
    let k_xy = if omega_moor > 0.0 {
        1.25 * mass_kg * omega_moor * omega_moor
    } else {
        0.0
    };
    let c_xy = if omega_moor > 0.0 {
        2.0 * 0.42 * (1.25 * mass_kg * k_xy).sqrt()
    } else {
        0.0
    };
    let k_psi_eff = if omega_moor > 0.0 {
        1.25 * inertia_b[2] * omega_moor * omega_moor
    } else {
        0.0
    };
    let k_munk = if omega_moor > 0.0 && st.k_munk_nm_per_rad > 0.0 {
        st.k_munk_nm_per_rad
    } else {
        0.0
    };
    let k_psi = k_psi_eff + k_munk;
    let c_psi = if omega_moor > 0.0 {
        2.0 * 0.42 * (1.25 * inertia_b[2] * k_psi_eff).sqrt()
    } else {
        0.0
    };

    let [fx_tare, fz_tare, mx_tare, my_tare] = tare_fx_fz_mx_my;
    let f_net = [
        force_world_n[0] - fx_tare - k_xy * st.pos[0] - c_xy * st.vel[0],
        force_world_n[1] - k_xy * st.pos[1] - c_xy * st.vel[1],
        force_world_n[2] - fz_tare,
    ];
    let m_world = [
        moment_world_nm[0] - mx_tare,
        moment_world_nm[1] - my_tare,
        moment_world_nm[2] - k_psi * yaw_cur - c_psi * st.omega[2],
    ];

    for a in 0..3 {
        if (dof_mask & (1 << a)) != 0 {
            let a_raw = f_net[a] / mass_kg;
            st.acc_eff[a] = g * a_raw + (1.0 - g) * st.acc_eff[a];
            let v_new = st.vel[a] + dt * st.acc_eff[a];
            st.pos[a] += 0.5 * dt * (st.vel[a] + v_new);
            st.vel[a] = v_new;
            if st.pos[a] > POS_LIMITS_M[a] {
                st.pos[a] = POS_LIMITS_M[a];
                if st.vel[a] > 0.0 {
                    st.vel[a] = 0.0;
                }
                st.clamp_hits[a] += 1;
            }
            if st.pos[a] < -POS_LIMITS_M[a] {
                st.pos[a] = -POS_LIMITS_M[a];
                if st.vel[a] < 0.0 {
                    st.vel[a] = 0.0;
                }
                st.clamp_hits[a] += 1;
            }
        } else {
            st.acc_eff[a] = 0.0;
            st.vel[a] = 0.0;
        }
    }

    let r_mat = quat_to_rot_matrix(st.quat);
    let mut wb = [0.0_f64; 3];
    let mut mb = [0.0_f64; 3];
    for a in 0..3 {
        wb[a] = r_mat[0][a] * st.omega[0] + r_mat[1][a] * st.omega[1] + r_mat[2][a] * st.omega[2];
        mb[a] = r_mat[0][a] * m_world[0] + r_mat[1][a] * m_world[1] + r_mat[2][a] * m_world[2];
        if (dof_mask & (1 << (3 + a))) == 0 {
            wb[a] = 0.0;
        }
    }
    let gyro = [
        (inertia_b[2] - inertia_b[1]) * wb[1] * wb[2],
        (inertia_b[0] - inertia_b[2]) * wb[2] * wb[0],
        (inertia_b[1] - inertia_b[0]) * wb[0] * wb[1],
    ];
    let mut wb_mid = [0.0_f64; 3];
    let mut wb_new = [0.0_f64; 3];
    for a in 0..3 {
        if (dof_mask & (1 << (3 + a))) != 0 {
            let alpha_raw = (mb[a] - gyro[a]) / inertia_b[a];
            st.alpha_b_eff[a] = g * alpha_raw + (1.0 - g) * st.alpha_b_eff[a];
            wb_new[a] = wb[a] + dt * st.alpha_b_eff[a];
            wb_mid[a] = 0.5 * (wb[a] + wb_new[a]);
        } else {
            st.alpha_b_eff[a] = 0.0;
            wb_new[a] = 0.0;
            wb_mid[a] = 0.0;
        }
    }

    let dth_b = [wb_mid[0] * dt, wb_mid[1] * dt, wb_mid[2] * dt];
    let th_mag = (dth_b[0] * dth_b[0] + dth_b[1] * dth_b[1] + dth_b[2] * dth_b[2]).sqrt();
    let dq_b = if th_mag > 1.0e-12 {
        let s = (0.5 * th_mag).sin() / th_mag;
        [(0.5 * th_mag).cos(), s * dth_b[0], s * dth_b[1], s * dth_b[2]]
    } else {
        [1.0, 0.5 * dth_b[0], 0.5 * dth_b[1], 0.5 * dth_b[2]]
    };
    let mut q_next = quat_mul(st.quat, dq_b);
    quat_normalize(&mut q_next);
    st.quat = q_next;

    let mut ang_new = quat_to_euler_zyx(st.quat);
    let mut ang_clamped = false;
    for a in 0..3 {
        if (dof_mask & (1 << (3 + a))) != 0 {
            if ang_new[a] > ANG_LIMITS_RAD[a] {
                ang_new[a] = ANG_LIMITS_RAD[a];
                if wb_new[a] > 0.0 {
                    wb_new[a] = 0.0;
                }
                st.clamp_hits[3 + a] += 1;
                ang_clamped = true;
            }
            if ang_new[a] < -ANG_LIMITS_RAD[a] {
                ang_new[a] = -ANG_LIMITS_RAD[a];
                if wb_new[a] < 0.0 {
                    wb_new[a] = 0.0;
                }
                st.clamp_hits[3 + a] += 1;
                ang_clamped = true;
            }
        }
    }
    if ang_clamped {
        st.quat = euler_zyx_to_quat(ang_new[0], ang_new[1], ang_new[2]);
        quat_normalize(&mut st.quat);
    }

    let r_new = quat_to_rot_matrix(st.quat);
    for i in 0..3 {
        st.omega[i] = r_new[i][0] * wb_new[0] + r_new[i][1] * wb_new[1] + r_new[i][2] * wb_new[2];
    }
    Ok(())
}

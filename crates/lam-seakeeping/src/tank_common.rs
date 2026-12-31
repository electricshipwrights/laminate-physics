//! Shared GPU buffer upload, kernel config packing, named generated-type aliases, and snapshot
//! unpacking helpers for stretched-grid VOF wave-basin solvers (`wave_tank.rs`, `stretched_tank.rs`).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta, VolumeFieldArtifact};
use lam_rt::{Buffer, Runtime};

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

pub(crate) struct SkBrickGpu {
    pub pool: Buffer<f32>,
    pub slots: Buffer<i32>,
    pub coarse: Buffer<f32>,
    pub dims: sk::SdfTwoLevelDims,
    pub geom: sk::SdfTwoLevelGeom_lay_F32,
}

impl SkBrickGpu {
    pub fn upload(rt: &Runtime, art: &SdfBrickArtifact) -> Result<Self, String> {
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
        let ome = self.w_om0 + (self.w_kx as f64) * u_val;
        let phase = (ome * t_s) as f32;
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

    pub fn pack_sea(&self, u_inf: f64, t_s: f64) -> SkSea {
        pack_sk_sea(
            self.jonswap_comps.as_deref(),
            self.irregular_sea.as_ref(),
            u_inf,
            t_s,
        )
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

pub(crate) fn pack_sk_sea(
    comps: Option<&[JonswapComp]>,
    spec: Option<&WaveTankIrregularSeaSpec>,
    u_inf: f64,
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
    let mut arr = [sk::Tuple2_13::default(); 32];
    for (slot, c) in arr.iter_mut().zip(comps.iter()) {
        let ome = c.omega0 + c.kx * u_inf;
        let phase = ome * t_s + c.eps;
        *slot = sk::Tuple2_13 {
            _1: sk::Tuple2_14 {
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

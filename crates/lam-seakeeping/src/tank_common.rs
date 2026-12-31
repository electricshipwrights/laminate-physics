//! Shared GPU buffer upload, kernel config packing, and snapshot unpacking helpers for
//! uniform (`wave_tank.rs`) and stretched (`stretched_tank.rs`) VOF wave-basin solvers.

use std::collections::BTreeMap;

use lam_artifacts::{SdfBrickArtifact, VolumeFieldArtifact};
use lam_rt::{Buffer, Runtime};

use crate::seakeeping_gen as sk;
use crate::wave_tank::{JonswapComp, WaveTankIrregularSeaSpec};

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

pub(crate) fn make_sk_cell(
    alpha: f32,
    nu_t: f32,
    bc: f32,
    pos: [f32; 3],
    vel: [f32; 3],
) -> sk::Tuple2 {
    sk::Tuple2 {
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
            _1: sk::Vec3 {
                x: pos[0],
                y: pos[1],
                z: pos[2],
            },
            _2: sk::Tuple2_5 {
                _1: sk::Vec3 {
                    x: vel[0],
                    y: vel[1],
                    z: vel[2],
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
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_sk_cfg(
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
) -> sk::Tuple2_9 {
    let (sp, cp) = (0.5 * pitch).sin_cos();
    sk::Tuple2_9 {
        _1: sk::Tuple2_10 {
            _1: sk::Tuple2_11 {
                _1: sk::Complex { re: dt, im: dx_ref },
                _2: sk::Tuple2_12 {
                    _1: sk::Complex {
                        re: u_val,
                        im: 1.0,
                    },
                    _2: sk::Complex { re: 0.78, im: 0.42 },
                },
            },
            _2: sk::Tuple2_13 {
                _1: sk::Tuple2_14 {
                    _1: sk::Tuple2_15 {
                        _1: amp_eff,
                        _2: sk::Complex { re: kx, im: ky },
                    },
                    _2: sk::Complex { re: om0, im: phase },
                },
                _2: water_depth,
            },
        },
        _2: sk::Tuple2_16 {
            _1: sk::Tuple2_17 {
                _1: sk::Tuple2_12 {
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
            _2: sk::Tuple2_18 {
                _1: sk::Tuple2_19 {
                    _1: sk::Vec3 {
                        x: cg[0] as f32,
                        y: cg[1] as f32,
                        z: cg[2] as f32,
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
) -> sk::Tuple2_20 {
    let (Some(comps), Some(spec)) = (comps, spec) else {
        return sk::Tuple2_20::default();
    };
    let ramp = if spec.ramp_s > 1.0e-6 {
        (t_s / spec.ramp_s).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut arr = [sk::Tuple2_14::default(); 32];
    for (slot, c) in arr.iter_mut().zip(comps.iter()) {
        let ome = c.omega0 + c.kx * u_inf;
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
    sk::Tuple2_20 { _1: 1.0f32, _2: arr }
}

pub(crate) fn unpack_sk_volume_field<'a>(
    name: &str,
    xs: Vec<f64>,
    ys: Vec<f64>,
    zs: Vec<f64>,
    cells: impl ExactSizeIterator<Item = &'a sk::Tuple2>,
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

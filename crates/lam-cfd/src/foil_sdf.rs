//! Shared 3D parametric H105 / NACA hydrofoil SDF geometry, poses, far-away hull bricks,
//! and Zarruk et al. (2014) AMC NACA 0009 water-tunnel EFD reference polars.

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_rt::LamBool;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{interfoam_gen as ifg, les_gen as lg};

// H105 baseline default constants matching `stdlib/sdf_foil.lam`.
const H_ETA_T0: f64 = 0.379438116534871;
const H_T0: f64 = 0.125780798001186;
const H_ETA_C0: f64 = 0.645935633293794;
const H_F0: f64 = 0.016827654576420;

macro_rules! impl_foil_gen_bindings {
    ($mod:ident, $to_fn:ident, $pack_fn:ident) => {
        impl SdfPoseSpec {
            pub fn $to_fn(&self) -> $mod::SdfPose_lay_F32 {
                $mod::SdfPose_lay_F32 {
                    cg: $mod::Vec3 {
                        x: self.cg[0] as f32,
                        y: self.cg[1] as f32,
                        z: self.cg[2] as f32,
                    },
                    pivot: $mod::Vec3 {
                        x: self.pivot[0] as f32,
                        y: self.pivot[1] as f32,
                        z: self.pivot[2] as f32,
                    },
                    quat: $mod::Quat2x2 {
                        wx: $mod::Complex {
                            re: self.quat[0] as f32,
                            im: self.quat[1] as f32,
                        },
                        yz: $mod::Complex {
                            re: self.quat[2] as f32,
                            im: self.quat[3] as f32,
                        },
                    },
                    demihullOffset: self.demihull_offset as f32,
                }
            }
        }

        impl H105SectionSpec {
            pub fn $to_fn(&self) -> $mod::H105Params {
                $mod::H105Params {
                    thickness: self.thickness as f32,
                    xThickness: self.x_thickness as f32,
                    camber: self.camber as f32,
                    xCamber: self.x_camber as f32,
                    leRadius: self.le_radius.unwrap_or(0.0) as f32,
                    teWedge: self.te_wedge_deg.map_or(0.0, f64::to_radians) as f32,
                    leCamberAngle: self.le_camber_angle_deg.map_or(0.0, f64::to_radians) as f32,
                    teCamberAngle: self.te_camber_angle_deg.map_or(0.0, f64::to_radians) as f32,
                    teThickness: self.te_thickness as f32,
                    hasLeRadius: if self.le_radius.is_some() { 1.0 } else { 0.0 },
                    hasTeWedge: if self.te_wedge_deg.is_some() { 1.0 } else { 0.0 },
                    hasLeCamberAngle: if self.le_camber_angle_deg.is_some() { 1.0 } else { 0.0 },
                    hasTeCamberAngle: if self.te_camber_angle_deg.is_some() { 1.0 } else { 0.0 },
                }
            }
        }

        impl SdfFoil3DSpec {
            pub fn $to_fn(&self) -> $mod::SdfFoil3D_lay_F32 {
                $mod::SdfFoil3D_lay_F32 {
                    section: self.section.$to_fn(),
                    planform: $mod::FoilPlanform_lay_F32 {
                        spanMin: self.span_min as f32,
                        spanMax: self.span_max as f32,
                        chordRoot: self.chord_root as f32,
                        chordTip: self.chord_tip as f32,
                        sweepTip: self.sweep_tip as f32,
                        dihedralTip: self.dihedral_tip as f32,
                        twistRoot: self.twist_root_deg.to_radians() as f32,
                        twistTip: self.twist_tip_deg.to_radians() as f32,
                        dThicknessTip: self.d_thickness_tip as f32,
                        dCamberTip: self.d_camber_tip as f32,
                        tipRadius: self.tip_radius as f32,
                        capMin: LamBool::from(self.cap_min),
                    },
                    mountOrigin: $mod::Vec3 {
                        x: self.mount_origin[0] as f32,
                        y: self.mount_origin[1] as f32,
                        z: self.mount_origin[2] as f32,
                    },
                    mountQuat: $mod::Quat2x2 {
                        wx: $mod::Complex {
                            re: self.mount_quat[0] as f32,
                            im: self.mount_quat[1] as f32,
                        },
                        yz: $mod::Complex {
                            re: self.mount_quat[2] as f32,
                            im: self.mount_quat[3] as f32,
                        },
                    },
                    symAxis: self.sym_axis,
                    symValue: self.sym_value as f32,
                    demiOff: self.demi_off as f32,
                    csgOp: self.csg_op,
                    smoothK: self.smooth_k as f32,
                    active: LamBool::from(self.active),
                }
            }
        }

        pub fn $pack_fn(foils: &[SdfFoil3DSpec]) -> [$mod::SdfFoil3D_lay_F32; 4] {
            let mut out = [SdfFoil3DSpec::inactive().$to_fn(); 4];
            for (i, f) in foils.iter().take(4).enumerate() {
                out[i] = f.$to_fn();
            }
            out
        }
    };
}

macro_rules! define_upload_brick {
    ($fn_name:ident, $mod:ident) => {
        fn $fn_name(
            rt: &Runtime,
            brick: &SdfBrickArtifact,
        ) -> Result<
            (
                Buffer<f32>,
                Buffer<i32>,
                Buffer<f32>,
                $mod::SdfTwoLevelDims,
                $mod::SdfTwoLevelGeom_lay_F32,
            ),
            String,
        > {
            let pool_slice = if brick.pool.is_empty() {
                &[0.0f32; 8][..]
            } else {
                brick.pool.as_slice()
            };
            let slots_slice = if brick.slots.is_empty() {
                &[-1i32; 1][..]
            } else {
                brick.slots.as_slice()
            };
            let pool = rt.buffer_from_slice(pool_slice).map_err(|e| e.to_string())?;
            let slots = rt
                .buffer_from_slice(slots_slice)
                .map_err(|e| e.to_string())?;
            let coarse = rt
                .buffer_from_slice(&brick.coarse)
                .map_err(|e| e.to_string())?;
            let m = &brick.meta;
            let bdims = $mod::SdfTwoLevelDims {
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
            let bgeom = $mod::SdfTwoLevelGeom_lay_F32 {
                fineOrigin: $mod::Vec3 {
                    x: m.origin[0] as f32,
                    y: m.origin[1] as f32,
                    z: m.origin[2] as f32,
                },
                fineSpacing: $mod::Vec3 {
                    x: m.spacing[0] as f32,
                    y: m.spacing[1] as f32,
                    z: m.spacing[2] as f32,
                },
                coarseOrigin: $mod::Vec3 {
                    x: m.coarse.origin[0] as f32,
                    y: m.coarse.origin[1] as f32,
                    z: m.coarse.origin[2] as f32,
                },
                coarseSpacing: $mod::Vec3 {
                    x: m.coarse.spacing[0] as f32,
                    y: m.coarse.spacing[1] as f32,
                    z: m.coarse.spacing[2] as f32,
                },
                symValue: m.sym_value as f32,
            };
            Ok((pool, slots, coarse, bdims, bgeom))
        }
    };
}
pub(crate) use define_upload_brick;

impl_foil_gen_bindings!(ifg, to_interfoam, pack_interfoam_foils);
impl_foil_gen_bindings!(lg, to_les, pack_les_foils);

#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfPoseSpec {
    #[serde(default)]
    pub cg: [f64; 3],
    #[serde(default)]
    pub pivot: [f64; 3],
    /// Unit quaternion `[w, x, y, z]`.
    #[serde(default = "default_quat")]
    pub quat: [f64; 4],
    #[serde(default)]
    pub demihull_offset: f64,
}

fn default_quat() -> [f64; 4] {
    [1.0, 0.0, 0.0, 0.0]
}

impl Default for SdfPoseSpec {
    fn default() -> Self {
        Self {
            cg: [0.0, 0.0, 0.0],
            pivot: [0.0, 0.0, 0.0],
            quat: default_quat(),
            demihull_offset: 0.0,
        }
    }
}



/// Parametric H105 / NACA 2D foil section specification (unit chord).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct H105SectionSpec {
    #[serde(default = "default_t0")]
    pub thickness: f64,
    #[serde(default = "default_eta_t0")]
    pub x_thickness: f64,
    #[serde(default = "default_f0")]
    pub camber: f64,
    #[serde(default = "default_eta_c0")]
    pub x_camber: f64,
    pub le_radius: Option<f64>,
    pub te_wedge_deg: Option<f64>,
    pub le_camber_angle_deg: Option<f64>,
    pub te_camber_angle_deg: Option<f64>,
    #[serde(default)]
    pub te_thickness: f64,
}

fn default_t0() -> f64 {
    H_T0
}
fn default_eta_t0() -> f64 {
    H_ETA_T0
}
fn default_f0() -> f64 {
    H_F0
}
fn default_eta_c0() -> f64 {
    H_ETA_C0
}

impl Default for H105SectionSpec {
    fn default() -> Self {
        Self {
            thickness: H_T0,
            x_thickness: H_ETA_T0,
            camber: H_F0,
            x_camber: H_ETA_C0,
            le_radius: None,
            te_wedge_deg: None,
            le_camber_angle_deg: None,
            te_camber_angle_deg: None,
            te_thickness: 0.0,
        }
    }
}

impl H105SectionSpec {
    /// NACA 0009 section fitted to `max |dz| <= 0.0011c` (`validate_viscous_hydrofoil.py`).
    pub fn naca0009() -> Self {
        Self {
            thickness: 0.09,
            x_thickness: 0.30,
            camber: 0.0,
            x_camber: 0.40,
            le_radius: Some(0.00536),
            te_wedge_deg: Some(12.03),
            le_camber_angle_deg: None,
            te_camber_angle_deg: None,
            te_thickness: 0.0,
        }
    }

    /// Symmetric NACA 00xx section (`thickness` e.g. `0.12` for NACA 0012).
    pub fn naca00xx(thickness: f64) -> Self {
        // Classic NACA 4-digit LE radius `1.1019 * t^2` and closed-TE wedge `2 * atan(1.16925 * t)`.
        let le_r = 1.1019 * thickness * thickness;
        let te_w_deg = 2.0 * (1.16925 * thickness).atan().to_degrees();
        Self {
            thickness,
            x_thickness: 0.30,
            camber: 0.0,
            x_camber: 0.40,
            le_radius: Some(le_r),
            te_wedge_deg: Some(te_w_deg),
            le_camber_angle_deg: None,
            te_camber_angle_deg: None,
            te_thickness: 0.0,
        }
    }
}

/// 3D finite-span H105/NACA hydrofoil or strut appendage (`SdfFoil3D`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfFoil3DSpec {
    #[serde(default)]
    pub section: H105SectionSpec,
    #[serde(default)]
    pub span_min: f64,
    #[serde(default = "default_span_max")]
    pub span_max: f64,
    #[serde(default = "default_chord")]
    pub chord_root: f64,
    #[serde(default = "default_chord")]
    pub chord_tip: f64,
    #[serde(default)]
    pub sweep_tip: f64,
    #[serde(default)]
    pub dihedral_tip: f64,
    #[serde(default)]
    pub twist_root_deg: f64,
    #[serde(default)]
    pub twist_tip_deg: f64,
    #[serde(default)]
    pub d_thickness_tip: f64,
    #[serde(default)]
    pub d_camber_tip: f64,
    #[serde(default)]
    pub tip_radius: f64,
    #[serde(default = "default_true")]
    pub cap_min: bool,
    #[serde(default)]
    pub mount_origin: [f64; 3],
    #[serde(default = "default_quat")]
    pub mount_quat: [f64; 4],
    #[serde(default = "default_neg_one")]
    pub sym_axis: i32,
    #[serde(default)]
    pub sym_value: f64,
    #[serde(default)]
    pub demi_off: f64,
    #[serde(default)]
    pub csg_op: i32,
    #[serde(default)]
    pub smooth_k: f64,
    #[serde(default = "default_true")]
    pub active: bool,
}

fn default_span_max() -> f64 {
    0.30
}
fn default_chord() -> f64 {
    0.12
}
fn default_true() -> bool {
    true
}
fn default_neg_one() -> i32 {
    -1
}

impl Default for SdfFoil3DSpec {
    fn default() -> Self {
        Self::inactive()
    }
}

impl SdfFoil3DSpec {
    pub fn inactive() -> Self {
        Self {
            section: H105SectionSpec::default(),
            span_min: 0.0,
            span_max: 0.1,
            chord_root: 0.1,
            chord_tip: 0.1,
            sweep_tip: 0.0,
            dihedral_tip: 0.0,
            twist_root_deg: 0.0,
            twist_tip_deg: 0.0,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.01,
            cap_min: true,
            mount_origin: [0.0, 0.0, 0.0],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            sym_axis: -1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 0,
            smooth_k: 0.0,
            active: false,
        }
    }

    /// Australian Maritime College (Zarruk et al. 2014) 300 mm tapered NACA 0009 stainless-steel
    /// hydrofoil, cantilevered from ceiling `y = 0` and pitched nose-up by `alpha_deg` about the
    /// `y` axis through mid-root-chord `(0, 0, 0)`.
    pub fn amc_naca0009(alpha_deg: f64) -> Self {
        let c_root = 0.12;
        let c_tip = 0.06;
        let a = alpha_deg.to_radians();
        Self {
            section: H105SectionSpec::naca0009(),
            span_min: 0.0,
            span_max: 0.30,
            chord_root: c_root,
            chord_tip: c_tip,
            sweep_tip: 0.5 * (c_root - c_tip), // straight mid-chord line
            dihedral_tip: 0.0,
            twist_root_deg: 0.0,
            twist_tip_deg: 0.0,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.0,
            cap_min: false, // flat-cut tip; root runs flush into tunnel ceiling y = 0
            mount_origin: [-0.5 * c_root * a.cos(), 0.0, 0.5 * c_root * a.sin()],
            mount_quat: [(0.5 * a).cos(), 0.0, (0.5 * a).sin(), 0.0],
            sym_axis: -1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 0,
            smooth_k: 0.0,
            active: true,
        }
    }

    /// Helmbold (1942) 3D rectangular NACA 0012 half-wing of full aspect ratio `aspect_ratio`,
    /// cantilevered / mirrored from `y = 0` with mid-chord at `(0, 0, 0)`.
    pub fn helmbold_naca0012(aspect_ratio: f64, chord_m: f64, alpha_deg: f64) -> Self {
        let half_span = 0.5 * aspect_ratio * chord_m;
        let a = alpha_deg.to_radians();
        Self {
            section: H105SectionSpec::naca00xx(0.12),
            span_min: 0.0,
            span_max: half_span,
            chord_root: chord_m,
            chord_tip: chord_m,
            sweep_tip: 0.0,
            dihedral_tip: 0.0,
            twist_root_deg: 0.0,
            twist_tip_deg: 0.0,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.0,
            cap_min: false,
            mount_origin: [-0.5 * chord_m * a.cos(), 0.0, 0.5 * chord_m * a.sin()],
            mount_quat: [(0.5 * a).cos(), 0.0, (0.5 * a).sin(), 0.0],
            sym_axis: -1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 0,
            smooth_k: 0.0,
            active: true,
        }
    }

    /// Submerged cambered H105 lifting hydrofoil + surface-piercing vertical T-strut (`validate_interfoam_sdf.py`).
    pub fn h105_with_tstrut(alpha_deg: f64) -> Vec<Self> {
        let wing = Self {
            section: H105SectionSpec {
                thickness: 0.16,
                camber: 0.04,
                x_camber: 0.45,
                ..H105SectionSpec::default()
            },
            span_min: 0.0,
            span_max: 0.48,
            chord_root: 0.64,
            chord_tip: 0.64,
            sweep_tip: 0.0,
            dihedral_tip: 0.0,
            twist_root_deg: alpha_deg,
            twist_tip_deg: alpha_deg,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.02,
            cap_min: false,
            mount_origin: [1.24, 0.0, -0.42],
            mount_quat: [1.0, 0.0, 0.0, 0.0],
            sym_axis: 1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 0,
            smooth_k: 0.0,
            active: true,
        };
        let roll_90 = -0.5 * std::f64::consts::FRAC_PI_2;
        let strut = Self {
            section: H105SectionSpec {
                thickness: 0.15,
                camber: 0.0,
                ..H105SectionSpec::default()
            },
            span_min: 0.0,
            span_max: 0.76,
            chord_root: 0.48,
            chord_tip: 0.48,
            sweep_tip: 0.0,
            dihedral_tip: 0.0,
            twist_root_deg: 0.0,
            twist_tip_deg: 0.0,
            d_thickness_tip: 0.0,
            d_camber_tip: 0.0,
            tip_radius: 0.02,
            cap_min: true,
            mount_origin: [1.32, 0.0, 0.34],
            mount_quat: [roll_90.cos(), roll_90.sin(), 0.0, 0.0],
            sym_axis: -1,
            sym_value: 0.0,
            demi_off: 0.0,
            csg_op: 1,
            smooth_k: 0.03,
            active: true,
        };
        vec![wing, strut]
    }

    pub fn mean_chord(&self) -> f64 {
        0.5 * (self.chord_root + self.chord_tip)
    }

    pub fn span(&self) -> f64 {
        (self.span_max - self.span_min).max(0.0)
    }

    pub fn planform_area(&self) -> f64 {
        let base = self.mean_chord() * self.span();
        if (0..=2).contains(&self.sym_axis) {
            2.0 * base
        } else {
            base
        }
    }
}

/// Builds a tiny coarse-only format-v2 `SdfBrickArtifact` far outside the flow domain (`x = 50 m`)
/// for appendage-only craft calls (`if0_sdf_two_level_craft_geom` / `les0_sdf_two_level_craft_geom`).
pub fn far_away_hull_brick() -> SdfBrickArtifact {
    let mut coarse = Vec::with_capacity(64);
    for ix in 0..4 {
        for iy in 0..4 {
            for iz in 0..4 {
                let x = 49.0 + (ix as f64) * 1.0;
                let y = -1.5 + (iy as f64) * 1.0;
                let z = -1.5 + (iz as f64) * 1.0;
                let d = ((x - 50.5).powi(2) + y * y + z * z).sqrt() - 0.05;
                coarse.push(d.max(5.0) as f32);
            }
        }
    }
    SdfBrickArtifact {
        meta: SdfBrickMeta {
            format_version: 2,
            dims: [1, 1, 1],
            origin: [49.0, 0.0, 0.0],
            spacing: [1.0, 1.0, 1.0],
            block_size: 0,
            block_dims: [1, 1, 1],
            active_blocks: 0,
            sym_axis: -1,
            sym_value: 0.0,
            band: 0.1,
            coarse: SdfCoarseMeta {
                dims: [2, 2, 2],
                origin: [50.0, -0.5, -0.5],
                spacing: [1.0, 1.0, 1.0],
            },
        },
        slots: vec![-1],
        pool: vec![0.0; 8],
        coarse,
    }
}

/// Published EFD data point for the AMC 3D tapered NACA 0009 stainless-steel hydrofoil
/// (Zarruk, Brandner, Pearce & Phillips 2014, *J. Fluids Struct.* 51, 326-343).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema)]
pub struct AmcEfdPoint {
    pub alpha_deg: f64,
    pub cl: f64,
    pub cd: Option<f64>,
    pub cm: f64,
}

/// Brador flat-plate ceiling fairing-disk skin-friction increment `dCD` included in the AMC
/// water-tunnel balance drag reading (`0.0016` at `Re = 1.0e6`, `0.0017` at `0.6e6`, `0.0019` at `0.4e6`).
pub fn amc_fairing_disk_dcd(reynolds: f64) -> f64 {
    let re = reynolds.round() as i64;
    match re {
        900_000..=1_200_000 => 0.0016,
        700_000..=899_999 => 0.00165,
        500_000..=699_999 => 0.0017,
        300_000..=499_999 => 0.0019,
        _ => 0.0021,
    }
}

/// Returns the digitized Zarruk et al. (2014) AMC NACA 0009 EFD polar for `Re` (`0.6e6`, `0.8e6`, or `1.0e6`).
pub fn amc_zarruk_efd_polar(reynolds: f64) -> &'static [AmcEfdPoint] {
    let re = reynolds.round() as i64;
    if re >= 900_000 {
        &AMC_RE_1P0E6
    } else if re >= 700_000 {
        &AMC_RE_0P8E6
    } else {
        &AMC_RE_0P6E6
    }
}

const AMC_RE_1P0E6: [AmcEfdPoint; 14] = [
    AmcEfdPoint { alpha_deg: -0.5, cl: -0.03892, cd: None, cm: -0.00967 },
    AmcEfdPoint { alpha_deg: 0.0, cl: -0.00074, cd: Some(0.01041), cm: 0.00233 },
    AmcEfdPoint { alpha_deg: 0.5, cl: 0.03844, cd: Some(0.01138), cm: 0.01237 },
    AmcEfdPoint { alpha_deg: 1.0, cl: 0.07614, cd: Some(0.01041), cm: 0.02338 },
    AmcEfdPoint { alpha_deg: 1.5, cl: 0.11531, cd: Some(0.01041), cm: 0.03513 },
    AmcEfdPoint { alpha_deg: 2.0, cl: 0.15447, cd: Some(0.01041), cm: 0.04615 },
    AmcEfdPoint { alpha_deg: 2.5, cl: 0.19512, cd: Some(0.01138), cm: 0.05716 },
    AmcEfdPoint { alpha_deg: 3.0, cl: 0.23624, cd: Some(0.01236), cm: 0.06818 },
    AmcEfdPoint { alpha_deg: 3.5, cl: 0.28127, cd: Some(0.01335), cm: 0.07895 },
    AmcEfdPoint { alpha_deg: 4.0, cl: 0.32632, cd: Some(0.01432), cm: 0.08899 },
    AmcEfdPoint { alpha_deg: 4.5, cl: 0.37332, cd: Some(0.01628), cm: 0.09903 },
    AmcEfdPoint { alpha_deg: 5.0, cl: 0.41934, cd: Some(0.01824), cm: 0.10882 },
    AmcEfdPoint { alpha_deg: 5.5, cl: 0.46243, cd: Some(0.02020), cm: 0.11983 },
    AmcEfdPoint { alpha_deg: 6.0, cl: 0.50208, cd: Some(0.02216), cm: 0.13085 },
];

const AMC_RE_0P8E6: [AmcEfdPoint; 20] = [
    AmcEfdPoint { alpha_deg: -0.5, cl: -0.03794, cd: None, cm: -0.00967 },
    AmcEfdPoint { alpha_deg: 0.0, cl: 0.00025, cd: Some(0.01138), cm: 0.00135 },
    AmcEfdPoint { alpha_deg: 0.5, cl: 0.03746, cd: Some(0.01236), cm: 0.01237 },
    AmcEfdPoint { alpha_deg: 1.0, cl: 0.07418, cd: Some(0.01138), cm: 0.02338 },
    AmcEfdPoint { alpha_deg: 1.5, cl: 0.11334, cd: Some(0.01138), cm: 0.03513 },
    AmcEfdPoint { alpha_deg: 2.0, cl: 0.15202, cd: Some(0.01138), cm: 0.04713 },
    AmcEfdPoint { alpha_deg: 2.5, cl: 0.19511, cd: Some(0.01138), cm: 0.05912 },
    AmcEfdPoint { alpha_deg: 3.0, cl: 0.23917, cd: Some(0.01236), cm: 0.06916 },
    AmcEfdPoint { alpha_deg: 3.5, cl: 0.28519, cd: Some(0.01335), cm: 0.07993 },
    AmcEfdPoint { alpha_deg: 4.0, cl: 0.33220, cd: Some(0.01432), cm: 0.08899 },
    AmcEfdPoint { alpha_deg: 4.5, cl: 0.37822, cd: Some(0.01628), cm: 0.09903 },
    AmcEfdPoint { alpha_deg: 5.0, cl: 0.41935, cd: Some(0.01823), cm: 0.10882 },
    AmcEfdPoint { alpha_deg: 5.5, cl: 0.46048, cd: Some(0.02118), cm: 0.11983 },
    AmcEfdPoint { alpha_deg: 6.0, cl: 0.49720, cd: Some(0.02338), cm: 0.13085 },
    AmcEfdPoint { alpha_deg: 6.5, cl: 0.53440, cd: Some(0.02534), cm: 0.14162 },
    AmcEfdPoint { alpha_deg: 7.0, cl: 0.57112, cd: Some(0.02730), cm: 0.15263 },
    AmcEfdPoint { alpha_deg: 7.5, cl: 0.60832, cd: Some(0.02926), cm: 0.16267 },
    AmcEfdPoint { alpha_deg: 8.0, cl: 0.64602, cd: Some(0.03219), cm: 0.17369 },
    AmcEfdPoint { alpha_deg: 8.5, cl: 0.68324, cd: Some(0.03513), cm: 0.18348 },
    AmcEfdPoint { alpha_deg: 9.0, cl: 0.72044, cd: Some(0.03709), cm: 0.19254 },
];

const AMC_RE_0P6E6: [AmcEfdPoint; 23] = [
    AmcEfdPoint { alpha_deg: -0.5, cl: -0.03794, cd: Some(0.01335), cm: -0.00869 },
    AmcEfdPoint { alpha_deg: 0.0, cl: 0.00025, cd: Some(0.01237), cm: 0.00233 },
    AmcEfdPoint { alpha_deg: 0.5, cl: 0.03648, cd: Some(0.01237), cm: 0.01335 },
    AmcEfdPoint { alpha_deg: 1.0, cl: 0.07321, cd: Some(0.01237), cm: 0.02534 },
    AmcEfdPoint { alpha_deg: 1.5, cl: 0.11433, cd: Some(0.01335), cm: 0.03513 },
    AmcEfdPoint { alpha_deg: 2.0, cl: 0.15644, cd: Some(0.01335), cm: 0.04713 },
    AmcEfdPoint { alpha_deg: 2.5, cl: 0.20148, cd: Some(0.01237), cm: 0.05912 },
    AmcEfdPoint { alpha_deg: 3.0, cl: 0.24848, cd: Some(0.01139), cm: 0.07112 },
    AmcEfdPoint { alpha_deg: 3.5, cl: 0.29548, cd: Some(0.01237), cm: 0.08189 },
    AmcEfdPoint { alpha_deg: 4.0, cl: 0.34003, cd: Some(0.01432), cm: 0.09193 },
    AmcEfdPoint { alpha_deg: 4.5, cl: 0.38018, cd: Some(0.01726), cm: 0.10098 },
    AmcEfdPoint { alpha_deg: 5.0, cl: 0.41738, cd: Some(0.01824), cm: 0.10980 },
    AmcEfdPoint { alpha_deg: 5.5, cl: 0.45312, cd: Some(0.02118), cm: 0.11885 },
    AmcEfdPoint { alpha_deg: 6.0, cl: 0.49130, cd: Some(0.02436), cm: 0.12889 },
    AmcEfdPoint { alpha_deg: 6.5, cl: 0.52704, cd: Some(0.02632), cm: 0.13966 },
    AmcEfdPoint { alpha_deg: 7.0, cl: 0.56425, cd: Some(0.02730), cm: 0.15165 },
    AmcEfdPoint { alpha_deg: 7.5, cl: 0.59999, cd: Some(0.02926), cm: 0.16365 },
    AmcEfdPoint { alpha_deg: 8.0, cl: 0.63623, cd: Some(0.03220), cm: 0.17368 },
    AmcEfdPoint { alpha_deg: 8.5, cl: 0.67246, cd: Some(0.03513), cm: 0.18348 },
    AmcEfdPoint { alpha_deg: 9.0, cl: 0.70722, cd: Some(0.03930), cm: 0.19254 },
    AmcEfdPoint { alpha_deg: 9.5, cl: 0.74101, cd: Some(0.04223), cm: 0.20257 },
    AmcEfdPoint { alpha_deg: 10.0, cl: 0.77429, cd: Some(0.04517), cm: 0.21138 },
    AmcEfdPoint { alpha_deg: 10.5, cl: 0.80417, cd: Some(0.04908), cm: 0.22044 },
];


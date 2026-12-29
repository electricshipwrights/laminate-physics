//! Shared 3D parametric H105 / NACA hydrofoil SDF geometry, poses, far-away hull bricks,
//! and Zarruk et al. (2014) AMC NACA 0009 water-tunnel EFD reference polars.

use lam_artifacts::{SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_rt::LamBool;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{interfoam_gen as ifg, les_gen as lg};

// H105 baseline constants matching `stdlib/sdf_foil.lam`.
const H_BT: [f64; 6] = [0.095931, 0.101461, 0.207744, 0.141241, 0.214563, 0.105691];
const H_BNOSE: f64 = 0.199820;
const H_BC: [f64; 5] = [0.080249, -0.003853, 0.105852, 0.032940, 0.154909];
const H_ETA_T0: f64 = 0.379438116534871;
const H_T0: f64 = 0.125780798001186;
const H_ETA_C0: f64 = 0.645935633293794;
const H_F0: f64 = 0.016827654576420;
const H_PC: [f64; 5] = [0.080249, -0.336408, 1.162842, -1.505696, 0.753922];
const H_DC: [f64; 6] = [0.080249, -0.833314, 4.497750, -10.674152, 11.298090, -4.523532];
const H_PT: [f64; 6] = [0.095931, 0.027650, 1.007530, -2.735390, 2.930750, -1.220780];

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

impl SdfPoseSpec {
    /// Transforms a world-space point into craft body coordinates:
    /// `p_body = pivot + R(quat)^T * (p_world - cg)` (matching `stdlib/sdf_brick.lay`).
    pub fn world_to_body(&self, p: [f64; 3]) -> [f64; 3] {
        let [w, x, y, z] = self.quat;
        let qn = (w * w + x * x + y * y + z * z).sqrt();
        let q = if qn > 1.0e-12 {
            [w / qn, x / qn, y / qn, z / qn]
        } else {
            [1.0, 0.0, 0.0, 0.0]
        };
        let rot_t = quat_to_rot_t(q);
        let d = [p[0] - self.cg[0], p[1] - self.cg[1], p[2] - self.cg[2]];
        let r = mat3_mul(rot_t, d);
        [
            self.pivot[0] + r[0],
            self.pivot[1] + r[1],
            self.pivot[2] + r[2],
        ]
    }

    pub fn to_interfoam(&self) -> ifg::SdfPose_lay_F32 {
        ifg::SdfPose_lay_F32 {
            cg: ifg::Vec3 {
                x: self.cg[0] as f32,
                y: self.cg[1] as f32,
                z: self.cg[2] as f32,
            },
            pivot: ifg::Vec3 {
                x: self.pivot[0] as f32,
                y: self.pivot[1] as f32,
                z: self.pivot[2] as f32,
            },
            quat: ifg::Quat2x2 {
                wx: ifg::Complex {
                    re: self.quat[0] as f32,
                    im: self.quat[1] as f32,
                },
                yz: ifg::Complex {
                    re: self.quat[2] as f32,
                    im: self.quat[3] as f32,
                },
            },
            demihullOffset: self.demihull_offset as f32,
        }
    }

    pub fn to_les(&self) -> lg::SdfPose_lay_F32 {
        lg::SdfPose_lay_F32 {
            cg: lg::Vec3 {
                x: self.cg[0] as f32,
                y: self.cg[1] as f32,
                z: self.cg[2] as f32,
            },
            pivot: lg::Vec3 {
                x: self.pivot[0] as f32,
                y: self.pivot[1] as f32,
                z: self.pivot[2] as f32,
            },
            quat: lg::Quat2x2 {
                wx: lg::Complex {
                    re: self.quat[0] as f32,
                    im: self.quat[1] as f32,
                },
                yz: lg::Complex {
                    re: self.quat[2] as f32,
                    im: self.quat[3] as f32,
                },
            },
            demihullOffset: self.demihull_offset as f32,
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

    pub fn to_interfoam(&self) -> ifg::H105Params {
        ifg::H105Params {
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
            hasLeCamberAngle: if self.le_camber_angle_deg.is_some() {
                1.0
            } else {
                0.0
            },
            hasTeCamberAngle: if self.te_camber_angle_deg.is_some() {
                1.0
            } else {
                0.0
            },
        }
    }

    pub fn to_les(&self) -> lg::H105Params {
        lg::H105Params {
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
            hasLeCamberAngle: if self.le_camber_angle_deg.is_some() {
                1.0
            } else {
                0.0
            },
            hasTeCamberAngle: if self.te_camber_angle_deg.is_some() {
                1.0
            } else {
                0.0
            },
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

    pub fn to_interfoam(&self) -> ifg::SdfFoil3D_lay_F32 {
        ifg::SdfFoil3D_lay_F32 {
            section: self.section.to_interfoam(),
            planform: ifg::FoilPlanform_lay_F32 {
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
            mountOrigin: ifg::Vec3 {
                x: self.mount_origin[0] as f32,
                y: self.mount_origin[1] as f32,
                z: self.mount_origin[2] as f32,
            },
            mountQuat: ifg::Quat2x2 {
                wx: ifg::Complex {
                    re: self.mount_quat[0] as f32,
                    im: self.mount_quat[1] as f32,
                },
                yz: ifg::Complex {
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

    pub fn to_les(&self) -> lg::SdfFoil3D_lay_F32 {
        lg::SdfFoil3D_lay_F32 {
            section: self.section.to_les(),
            planform: lg::FoilPlanform_lay_F32 {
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
            mountOrigin: lg::Vec3 {
                x: self.mount_origin[0] as f32,
                y: self.mount_origin[1] as f32,
                z: self.mount_origin[2] as f32,
            },
            mountQuat: lg::Quat2x2 {
                wx: lg::Complex {
                    re: self.mount_quat[0] as f32,
                    im: self.mount_quat[1] as f32,
                },
                yz: lg::Complex {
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

    /// Exact analytic 3D signed distance `phi(pos)` [m] (`phi < 0` inside foil, `phi > 0` in fluid)
    /// matching `stdlib/sdf_foil.lam` (`SdfFoil3D` OBB Lipschitz bound + H105 section foot solver).
    /// Used when rasterizing analytic 3D hydrofoils onto rectilinear stretched grids (`IfSdfSCell`).
    pub fn eval_world_phi(&self, pos: [f64; 3]) -> f64 {
        if !self.active {
            return 10.0;
        }
        let rot_t = quat_to_rot_t(self.mount_quat);
        let b_fold = fold_point(pos, self.sym_axis, self.sym_value, self.demi_off);
        let rel = [
            b_fold[0] - self.mount_origin[0],
            b_fold[1] - self.mount_origin[1],
            b_fold[2] - self.mount_origin[2],
        ];
        let p_foil = mat3_mul(rot_t, rel);

        let span_len = (self.span_max - self.span_min).max(1.0e-12);
        let s_raw = (p_foil[1] - self.span_min) / span_len;
        let s = s_raw.clamp(0.0, 1.0);

        let c = (self.chord_root + (self.chord_tip - self.chord_root) * s).max(1.0e-12);
        let d_chord = self.chord_tip - self.chord_root;
        let tw0 = self.twist_root_deg.to_radians();
        let tw1 = self.twist_tip_deg.to_radians();
        let a = tw0 + (tw1 - tw0) * s;
        let d_twist = tw1 - tw0;
        let x_piv = s * self.sweep_tip + 0.25 * c;
        let z_piv = s * self.dihedral_tip;

        let (sa, ca) = a.sin_cos();
        let dxf = p_foil[0] - x_piv;
        let dzf = p_foil[2] - z_piv;
        let dxs = dxf * ca - dzf * sa;
        let dzs = dxf * sa + dzf * ca;
        let q = [0.25 + dxs / c, dzs / c];

        let mut sec_spec = self.section;
        sec_spec.thickness += s * self.d_thickness_tip;
        sec_spec.camber += s * self.d_camber_tip;
        let coeffs = H105Resolved::from_spec(&sec_spec);
        let (phi2, g2, u_star) = coeffs.sdf2_with_foot(q);

        // Spanwise slope correction `1 / sqrt(1 + (df/dy)^2)` matching `stdlib/sdf_foil.lam`.
        let x_surf_u = (q[0] - phi2 * g2[0]) - 0.25;
        let z_surf_u = q[1] - phi2 * g2[1];
        let dx_piv_ds = self.sweep_tip + 0.25 * d_chord;
        let rot_piv_x = -dx_piv_ds * ca + self.dihedral_tip * sa;
        let rot_piv_z = -dx_piv_ds * sa - self.dihedral_tip * ca;
        let dp_ds = coeffs.point_deriv_s(&sec_spec, self.d_thickness_tip, self.d_camber_tip, u_star);
        let v_sec_x = rot_piv_x - c * z_surf_u * d_twist - x_surf_u * d_chord - c * dp_ds[0];
        let v_sec_z = rot_piv_z + c * x_surf_u * d_twist - z_surf_u * d_chord - c * dp_ds[1];
        let df_dy_surf = (g2[0] * v_sec_x + g2[1] * v_sec_z) / span_len;
        let inv_norm = 1.0 / (1.0 + df_dy_surf * df_dy_surf).sqrt();
        let d_sec = (c * phi2) * inv_norm;

        let d_lo = self.span_min - p_foil[1];
        let d_hi = p_foil[1] - self.span_max;
        let d_span = if self.cap_min && d_lo > d_hi {
            d_lo
        } else {
            d_hi
        };

        let r = self.tip_radius.max(0.0);
        let ra = d_sec + r;
        let rb = d_span + r;
        let pa = ra.max(0.0);
        let pb = rb.max(0.0);
        let h = (pa * pa + pb * pb).sqrt();
        ra.max(rb).min(0.0) + h - r
    }

    /// Fast Lipschitz OBB lower bound on `phi(pos)` (`<= eval_world_phi(pos)` everywhere outside OBB).
    pub fn box_lower_bound_phi(&self, pos: [f64; 3]) -> f64 {
        if !self.active {
            return 10.0;
        }
        let rot_t = quat_to_rot_t(self.mount_quat);
        let b_fold = fold_point(pos, self.sym_axis, self.sym_value, self.demi_off);
        let rel = [
            b_fold[0] - self.mount_origin[0],
            b_fold[1] - self.mount_origin[1],
            b_fold[2] - self.mount_origin[2],
        ];
        let p_foil = mat3_mul(rot_t, rel);

        let span_len = (self.span_max - self.span_min).max(1.0e-12);
        let c_max = self.chord_root.max(self.chord_tip).max(1.0e-12);
        let max_t = self
            .section
            .thickness
            .abs()
            .max((self.section.thickness + self.d_thickness_tip).abs())
            + 0.5 * self.section.te_thickness.abs();
        let max_c = self
            .section
            .camber
            .abs()
            .max((self.section.camber + self.d_camber_tip).abs());
        let x_piv0 = 0.25 * self.chord_root;
        let x_piv1 = self.sweep_tip + 0.25 * self.chord_tip;
        let z_piv0: f64 = 0.0;
        let z_piv1 = self.dihedral_tip;
        let rx = 0.85 * c_max;
        let rz = (0.18 + 0.85 * max_t + 1.5 * max_c) * c_max;
        let tw0 = self.twist_root_deg.to_radians();
        let tw1 = self.twist_tip_deg.to_radians();
        let d_tw = (tw1 - tw0).abs();
        let sin_max = if d_tw > 0.5 {
            1.0
        } else {
            tw0.sin().abs().max(tw1.sin().abs())
        };
        let ex_half = rx + rz * sin_max;
        let ez_half = rz + rx * sin_max;
        let min_x = x_piv0.min(x_piv1) - ex_half;
        let max_x = x_piv0.max(x_piv1) + ex_half;
        let min_z = z_piv0.min(z_piv1) - ez_half;
        let max_z = z_piv0.max(z_piv1) + ez_half;

        let overshoot = |v: f64, lo: f64, hi: f64| -> f64 {
            if v < lo {
                v - lo
            } else if v > hi {
                v - hi
            } else {
                0.0
            }
        };
        let ex = overshoot(p_foil[0], min_x, max_x);
        let ey = if self.cap_min {
            overshoot(p_foil[1], self.span_min, self.span_max)
        } else {
            (p_foil[1] - self.span_max).max(0.0)
        };
        let ez = overshoot(p_foil[2], min_z, max_z);
        let d2 = ex * ex + ey * ey + ez * ez;
        if d2 <= 0.0 {
            return 0.0;
        }
        let d_chord = self.chord_tip - self.chord_root;
        let piv_slope = (self.sweep_tip + 0.25 * d_chord).hypot(self.dihedral_tip);
        let morph = c_max * (1.2 * self.d_thickness_tip.abs() + 2.5 * self.d_camber_tip.abs());
        let slope = (piv_slope + 0.90 * d_chord.abs() + 0.90 * c_max * d_tw + morph) / span_len;
        let inv_lip = 1.0 / (1.0 + slope * slope).sqrt();
        d2.sqrt() * inv_lip
    }
}

pub fn pack_interfoam_foils(foils: &[SdfFoil3DSpec]) -> [ifg::SdfFoil3D_lay_F32; 4] {
    let mut out = [SdfFoil3DSpec::inactive().to_interfoam(); 4];
    for (i, f) in foils.iter().take(4).enumerate() {
        out[i] = f.to_interfoam();
    }
    out
}

pub fn pack_les_foils(foils: &[SdfFoil3DSpec]) -> [lg::SdfFoil3D_lay_F32; 4] {
    let mut out = [SdfFoil3DSpec::inactive().to_les(); 4];
    for (i, f) in foils.iter().take(4).enumerate() {
        out[i] = f.to_les();
    }
    out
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

// -----------------------------------------------------------------------------
// Internal 2nd-order Jet & H105 section foot-finder (`stdlib/sdf_foil.lam`)
// -----------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Jet {
    v: f64,
    d: f64,
    dd: f64,
}

impl Jet {
    fn var(u: f64) -> Self {
        Self { v: u, d: 1.0, dd: 0.0 }
    }
    fn c(v: f64) -> Self {
        Self { v, d: 0.0, dd: 0.0 }
    }
    fn add(self, o: Self) -> Self {
        Self { v: self.v + o.v, d: self.d + o.d, dd: self.dd + o.dd }
    }
    fn sub(self, o: Self) -> Self {
        Self { v: self.v - o.v, d: self.d - o.d, dd: self.dd - o.dd }
    }
    fn mul(self, o: Self) -> Self {
        Self {
            v: self.v * o.v,
            d: self.d * o.v + self.v * o.d,
            dd: self.dd * o.v + 2.0 * self.d * o.d + self.v * o.dd,
        }
    }
    fn scale(self, s: f64) -> Self {
        Self { v: self.v * s, d: self.d * s, dd: self.dd * s }
    }
    fn recip(self) -> Self {
        let r = 1.0 / self.v;
        let r2 = r * r;
        Self {
            v: r,
            d: -self.d * r2,
            dd: 2.0 * self.d * self.d * r2 * r - self.dd * r2,
        }
    }
    fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        let inv2s = 0.5 / s;
        let d2s = self.d * inv2s;
        Self {
            v: s,
            d: d2s,
            dd: self.dd * inv2s - d2s * d2s / s,
        }
    }
}

struct H105Resolved {
    g_t: f64,
    s_t: f64,
    da_le: f64,
    ds_te: f64,
    g_c: f64,
    s_c: f64,
    dm_le: f64,
    dm_te: f64,
    te_thk: f64,
}

impl H105Resolved {
    fn from_spec(spec: &H105SectionSpec) -> Self {
        let g_c = (H_ETA_C0 * (1.0 - spec.x_camber)) / (spec.x_camber * (1.0 - H_ETA_C0));
        let s_c = spec.camber / H_F0;
        let t_le = spec
            .le_camber_angle_deg
            .map_or(g_c * s_c * H_BC[0], |d| d.to_radians().tan());
        let t_te = spec
            .te_camber_angle_deg
            .map_or(-(s_c * H_BC[4]) / g_c, |d| d.to_radians().tan());
        let dm_le = t_le / g_c - s_c * H_BC[0];
        let dm_te = -g_c * t_te - s_c * H_BC[4];

        let g_t = (H_ETA_T0 * (1.0 - spec.x_thickness)) / (spec.x_thickness * (1.0 - H_ETA_T0));
        let s_t = spec.thickness / H_T0;
        let cos_le = 1.0 / (1.0 + t_le * t_le).sqrt();
        let da_le = spec.le_radius.map_or(0.0, |r| {
            let b0 = (2.0 * r.max(1.0e-12) / cos_le).sqrt();
            b0 / g_t.sqrt() - s_t * H_BT[0]
        });
        let ds_te = spec.te_wedge_deg.map_or(0.0, |w| {
            let th = (0.5 * w.to_radians()).tan();
            g_t * (th + 0.5 * spec.te_thickness) - s_t * H_BT[5]
        });
        Self {
            g_t,
            s_t,
            da_le,
            ds_te,
            g_c,
            s_c,
            dm_le,
            dm_te,
            te_thk: spec.te_thickness,
        }
    }

    fn point_jet(&self, u_val: f64) -> (Jet, Jet) {
        let u = Jet::var(u_val);
        let xi = u.mul(u);
        let den_c = Jet::c(1.0).add(xi.scale(self.g_c - 1.0));
        let inv_den_c = den_c.recip();
        let eta_c = xi.scale(self.g_c).mul(inv_den_c);
        let deta_c = inv_den_c.mul(inv_den_c).scale(self.g_c);
        let ev = eta_c.v;
        let om_v = 1.0 - ev;
        let s_v = (((H_PC[4] * ev + H_PC[3]) * ev + H_PC[2]) * ev + H_PC[1]) * ev + H_PC[0];
        let ds = eta_c
            .scale(H_DC[5])
            .add(Jet::c(H_DC[4]))
            .mul(eta_c)
            .add(Jet::c(H_DC[3]))
            .mul(eta_c)
            .add(Jet::c(H_DC[2]))
            .mul(eta_c)
            .add(Jet::c(H_DC[1]))
            .mul(eta_c)
            .add(Jet::c(H_DC[0]));
        let is_l = ev <= H_ETA_C0;
        let w = if is_l {
            eta_c.scale(-1.0 / H_ETA_C0).add(Jet::c(1.0))
        } else {
            eta_c
                .scale(1.0 / (1.0 - H_ETA_C0))
                .add(Jet::c(-H_ETA_C0 / (1.0 - H_ETA_C0)))
        };
        let w2 = w.mul(w);
        let yc_v = (ev * om_v * s_v) * self.s_c
            + (if is_l { ev * self.dm_le } else { om_v * self.dm_te }) * (w2.v * w.v);
        let mod_d = w2
            .mul(w.scale(4.0).add(Jet::c(-3.0)))
            .scale(if is_l { self.dm_le } else { -self.dm_te });
        let dyc = ds.scale(self.s_c).add(mod_d).mul(deta_c);
        let yc = Jet {
            v: yc_v,
            d: dyc.v * xi.d,
            dd: dyc.d * xi.d + dyc.v * xi.dd,
        };

        let den_t = Jet::c(1.0).add(xi.scale(self.g_t - 1.0));
        let inv_den_t = den_t.recip();
        let eta_t = xi.scale(self.g_t).mul(inv_den_t);
        let om_t = Jet::c(1.0).sub(eta_t);
        let sgn = if u_val >= 0.0 { 1.0 } else { -1.0 };
        let sse = u.mul(inv_den_t.scale(self.g_t).sqrt());
        let om3 = om_t.mul(om_t).mul(om_t);
        let s_t_poly = eta_t
            .scale(H_PT[5])
            .add(Jet::c(H_PT[4]))
            .mul(eta_t)
            .add(Jet::c(H_PT[3]))
            .mul(eta_t)
            .add(Jet::c(H_PT[2]))
            .mul(eta_t)
            .add(Jet::c(H_PT[1]))
            .mul(eta_t)
            .add(Jet::c(H_PT[0]));
        let y_base = sse
            .mul(om_t)
            .mul(s_t_poly)
            .add(eta_t.mul(om3).mul(om3).scale(sgn * H_BNOSE))
            .scale(self.s_t)
            .add(xi.scale(sgn * 0.5 * self.te_thk));
        let is_lt = eta_t.v <= H_ETA_T0;
        let wt = if is_lt {
            eta_t.scale(-1.0 / H_ETA_T0).add(Jet::c(1.0))
        } else {
            eta_t
                .scale(1.0 / (1.0 - H_ETA_T0))
                .add(Jet::c(-H_ETA_T0 / (1.0 - H_ETA_T0)))
        };
        let wt3 = wt.mul(wt).mul(wt);
        let m_base = if is_lt { sse } else { om_t };
        let ys = y_base.add(m_base.mul(wt3).scale(if is_lt {
            self.da_le
        } else {
            sgn * self.ds_te
        }));

        let inv_h = Jet::c(1.0).add(dyc.mul(dyc)).sqrt().recip();
        let px = xi.sub(ys.mul(dyc).mul(inv_h));
        let pz = yc.add(ys.mul(inv_h));
        (px, pz)
    }

    fn sdf2_with_foot(&self, q: [f64; 2]) -> (f64, [f64; 2], f64) {
        let mut u_best = 1.0;
        let mut d2_best = f64::INFINITY;
        // 8 upper/lower cell seeds + endpoints `u = +-1` + trust-region Newton polish.
        let seeds = [-1.0, -0.875, -0.625, -0.375, -0.125, 0.125, 0.375, 0.625, 0.875, 1.0];
        for &u0 in &seeds {
            let mut u = u0;
            for _ in 0..10 {
                let (px, pz) = self.point_jet(u);
                let dx = px.v - q[0];
                let dz = pz.v - q[1];
                let d2 = dx * dx + dz * dz;
                if d2 < d2_best {
                    d2_best = d2;
                    u_best = u;
                }
                let f = dx * px.d + dz * pz.d;
                let df = (px.d * px.d + pz.d * pz.d) + (dx * px.dd + dz * pz.dd);
                let step = if df > 1.0e-14 {
                    (-f / df).clamp(-0.25, 0.25)
                } else {
                    let gn = (px.d * px.d + pz.d * pz.d).max(1.0e-14);
                    (-f / gn).clamp(-0.15, 0.15)
                };
                u = (u + step).clamp(-1.0, 1.0);
                if step.abs() < 1.0e-9 {
                    break;
                }
            }
            let (px, pz) = self.point_jet(u);
            let d2 = (px.v - q[0]).powi(2) + (pz.v - q[1]).powi(2);
            if d2 < d2_best {
                d2_best = d2;
                u_best = u;
            }
        }

        let (px, pz) = self.point_jet(u_best);
        let dx = q[0] - px.v;
        let dz = q[1] - pz.v;
        // Curve parameter `u` runs from lower TE (-1) through LE (0) to upper TE (+1),
        // so outward unit normal is `(-pz.d, px.d) / |P'|`.
        let tp_norm = (px.d * px.d + pz.d * pz.d).sqrt().max(1.0e-14);
        let n_out = [-pz.d / tp_norm, px.d / tp_norm];

        // Closed-form cancellation-free TE segment unit tangent `pU -> pL` and outward normal
        // matching `h105TeMeta` / `h105Classify` / `h105FinalizeFromFoot` in `stdlib/sdf_foil.lam`.
        let dyc1 = -(self.s_c * H_BC[4] + self.dm_te) / self.g_c;
        let inv_h1 = 1.0 / (1.0 + dyc1 * dyc1).sqrt();
        let t_unit = [dyc1 * inv_h1, -inv_h1];
        let n_seg = [inv_h1, dyc1 * inv_h1];

        let (phi_c, g_c) = if u_best.abs() > 1.0 - 1.0e-6 {
            let (pu_x, pu_z) = self.point_jet(1.0);
            let (pl_x, pl_z) = self.point_jet(-1.0);
            let nu_len = (pu_x.d * pu_x.d + pu_z.d * pu_z.d).sqrt().max(1.0e-14);
            let nl_len = (pl_x.d * pl_x.d + pl_z.d * pl_z.d).sqrt().max(1.0e-14);
            let n_u = [-pu_z.d / nu_len, pu_x.d / nu_len];
            let n_l = [-pl_z.d / nl_len, pl_x.d / nl_len];
            let is_u = u_best > 0.0;
            let (p_te_x, p_te_z, n1) = if is_u {
                (pu_x.v, pu_z.v, n_u)
            } else {
                (pl_x.v, pl_z.v, n_l)
            };
            let n2 = if self.te_thk > 0.0 {
                n_seg
            } else if is_u {
                n_l
            } else {
                n_u
            };
            let dtx = q[0] - p_te_x;
            let dtz = q[1] - p_te_z;
            let d_te = (dtx * dtx + dtz * dtz).sqrt();
            let proj1 = dtx * n1[0] + dtz * n1[1];
            let proj2 = dtx * n2[0] + dtz * n2[1];
            let sgn = if proj1 < 0.0 && proj2 < 0.0 {
                -1.0
            } else {
                1.0
            };
            let g_te = if d_te > 1.0e-12 {
                [sgn * dtx / d_te, sgn * dtz / d_te]
            } else {
                n1
            };
            (sgn * d_te, g_te)
        } else {
            (dx * n_out[0] + dz * n_out[1], n_out)
        };

        if self.te_thk > 0.0 {
            let (pu_x, pu_z) = self.point_jet(1.0);
            let qx = q[0] - pu_x.v;
            let qz = q[1] - pu_z.v;
            let w = ((qx * t_unit[0] + qz * t_unit[1]) / self.te_thk.max(1.0e-12)).clamp(0.0, 1.0);
            let phi_seg = qx * n_seg[0] + qz * n_seg[1];
            if phi_seg.abs() < phi_c.abs() && w > 0.0 && w < 1.0 {
                return (phi_seg, n_seg, u_best);
            }
        }
        (phi_c, g_c, u_best)
    }

    fn point_deriv_s(
        &self,
        spec: &H105SectionSpec,
        d_thick_tip: f64,
        d_camb_tip: f64,
        u: f64,
    ) -> [f64; 2] {
        if d_thick_tip.abs() < 1.0e-14 && d_camb_tip.abs() < 1.0e-14 {
            return [0.0, 0.0];
        }
        let eps = 1.0e-5;
        let mut s_hi = *spec;
        s_hi.thickness += eps * d_thick_tip;
        s_hi.camber += eps * d_camb_tip;
        let mut s_lo = *spec;
        s_lo.thickness -= eps * d_thick_tip;
        s_lo.camber -= eps * d_camb_tip;
        let (px_hi, pz_hi) = Self::from_spec(&s_hi).point_jet(u);
        let (px_lo, pz_lo) = Self::from_spec(&s_lo).point_jet(u);
        [(px_hi.v - px_lo.v) / (2.0 * eps), (pz_hi.v - pz_lo.v) / (2.0 * eps)]
    }
}

pub(crate) fn quat_to_rot_t(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    let r00 = 1.0 - 2.0 * (y * y + z * z);
    let r01 = 2.0 * (x * y - w * z);
    let r02 = 2.0 * (x * z + w * y);
    let r10 = 2.0 * (x * y + w * z);
    let r11 = 1.0 - 2.0 * (x * x + z * z);
    let r12 = 2.0 * (y * z - w * x);
    let r20 = 2.0 * (x * z - w * y);
    let r21 = 2.0 * (y * z + w * x);
    let r22 = 1.0 - 2.0 * (x * x + y * y);
    [[r00, r10, r20], [r01, r11, r21], [r02, r12, r22]]
}

pub(crate) fn mat3_mul(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

pub(crate) fn fold_point(pt: [f64; 3], sym_axis: i32, sym_val: f64, demi: f64) -> [f64; 3] {
    let mut out = pt;
    if (0..=2).contains(&sym_axis) {
        let ax = sym_axis as usize;
        let d_outer = out[ax] - sym_val;
        let c1 = if d_outer < 0.0 {
            sym_val - d_outer
        } else {
            out[ax]
        };
        let c2 = c1 - demi;
        let delta = c2 - sym_val;
        out[ax] = if delta < 0.0 { sym_val - delta } else { c2 };
    }
    out
}

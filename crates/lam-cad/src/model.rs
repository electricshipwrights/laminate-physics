//! Trimmed NURBS B-Rep intermediate model (`CadModel`, `CadFace`, `CadEdge`, `Triangle`, `LengthUnit`).

use std::collections::BTreeMap;

use crate::math::{Affine, Bounds3, V2, V3, cross};
use crate::nurbs::{Bspline, NurbsCurve, NurbsSurface};

#[derive(Clone, Debug)]
pub enum EdgeGeometry {
    UvCurve(NurbsCurve),
    XyzCurve(NurbsCurve),
    UvPoints(Vec<V2>),
    XyzPoints(Vec<V3>),
}

#[derive(Clone, Debug)]
pub struct CadEdge {
    pub geometry: EdgeGeometry,
    pub t0: Option<f64>,
    pub t1: Option<f64>,
    pub reversed: bool,
    pub edge_key: Option<i64>,
    pub start_vertex: Option<V3>,
    pub end_vertex: Option<V3>,
}

impl CadEdge {
    pub fn new(geometry: EdgeGeometry) -> Self {
        Self {
            geometry,
            t0: None,
            t1: None,
            reversed: false,
            edge_key: None,
            start_vertex: None,
            end_vertex: None,
        }
    }

    pub fn is_parameter_space(&self) -> bool {
        matches!(
            self.geometry,
            EdgeGeometry::UvCurve(_) | EdgeGeometry::UvPoints(_)
        )
    }

    pub fn is_usable(&self) -> bool {
        let limit = Bspline::MAX_MAGNITUDE;
        if !self.start_vertex.is_none_or(|v| v.is_within(limit))
            || !self.end_vertex.is_none_or(|v| v.is_within(limit))
            || !self.t0.is_none_or(f64::is_finite)
            || !self.t1.is_none_or(f64::is_finite)
        {
            return false;
        }
        match &self.geometry {
            EdgeGeometry::UvCurve(c) | EdgeGeometry::XyzCurve(c) => c.is_usable(),
            EdgeGeometry::UvPoints(pts) => pts.iter().all(|p| p.is_within(limit)),
            EdgeGeometry::XyzPoints(pts) => pts.iter().all(|p| p.is_within(limit)),
        }
    }

    pub fn transformed(&self, m: Affine) -> Self {
        if m.is_identity() {
            return self.clone();
        }
        let geometry = match &self.geometry {
            EdgeGeometry::XyzCurve(c) => EdgeGeometry::XyzCurve(c.transformed(m)),
            EdgeGeometry::XyzPoints(pts) => {
                EdgeGeometry::XyzPoints(pts.iter().map(|&p| m.point(p)).collect())
            }
            EdgeGeometry::UvCurve(_) | EdgeGeometry::UvPoints(_) => self.geometry.clone(),
        };
        Self {
            geometry,
            t0: self.t0,
            t1: self.t1,
            reversed: self.reversed,
            edge_key: self.edge_key,
            start_vertex: self.start_vertex.map(|p| m.point(p)),
            end_vertex: self.end_vertex.map(|p| m.point(p)),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrimSide {
    LeftInUv,
    RightInUv,
    #[default]
    Unknown,
}

impl TrimSide {
    pub fn transposed(self) -> Self {
        match self {
            Self::LeftInUv => Self::RightInUv,
            Self::RightInUv => Self::LeftInUv,
            Self::Unknown => Self::Unknown,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CadFace {
    pub surface: NurbsSurface,
    pub loops: Vec<Vec<CadEdge>>,
    pub flip: bool,
    pub trim_side: TrimSide,
    pub natural_outer: bool,
    pub name: String,
    pub layer: i32,
    pub body: i32,
    pub oriented: bool,
    pub source_id: i64,
}

impl CadFace {
    pub fn new(surface: NurbsSurface) -> Self {
        Self {
            surface,
            loops: Vec::new(),
            flip: false,
            trim_side: TrimSide::Unknown,
            natural_outer: false,
            name: String::new(),
            layer: -1,
            body: -1,
            oriented: false,
            source_id: 0,
        }
    }

    pub fn transformed(&self, m: Affine) -> Self {
        if m.is_identity() {
            return self.clone();
        }
        let mut out = self.clone();
        out.surface = self.surface.transformed(m);
        out.loops = self
            .loops
            .iter()
            .map(|lp| lp.iter().map(|e| e.transformed(m)).collect())
            .collect();
        if m.determinant() < 0.0 {
            out.flip = !out.flip;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Triangle {
    pub a: V3,
    pub b: V3,
    pub c: V3,
}

impl Triangle {
    #[inline]
    pub const fn new(a: V3, b: V3, c: V3) -> Self {
        Self { a, b, c }
    }

    #[inline]
    pub fn area_vector(&self) -> V3 {
        cross(self.b - self.a, self.c - self.a) * 0.5
    }

    #[inline]
    pub const fn flipped(&self) -> Self {
        Self {
            a: self.a,
            b: self.c,
            c: self.b,
        }
    }

    #[inline]
    pub fn to_f32_9(&self) -> [f32; 9] {
        [
            self.a.x as f32,
            self.a.y as f32,
            self.a.z as f32,
            self.b.x as f32,
            self.b.y as f32,
            self.b.z as f32,
            self.c.x as f32,
            self.c.y as f32,
            self.c.z as f32,
        ]
    }
}

#[derive(Clone, Debug)]
pub struct CadMesh {
    pub triangles: Vec<Triangle>,
    pub name: String,
    pub layer: i32,
    pub body: i32,
}

impl CadMesh {
    pub fn new(triangles: Vec<Triangle>) -> Self {
        Self {
            triangles,
            name: String::new(),
            layer: -1,
            body: -1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CadFormat {
    Step,
    Iges,
    Rhino3dm,
}

impl CadFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Iges => "iges",
            Self::Rhino3dm => "3dm",
        }
    }
}

#[derive(Clone, Debug)]
pub struct CadModel {
    pub format: CadFormat,
    pub faces: Vec<CadFace>,
    pub meshes: Vec<CadMesh>,
    pub layers: Vec<String>,
    pub unit_scale: f64,
    pub unit_name: String,
    pub warnings: Vec<String>,
    pub skipped: BTreeMap<String, usize>,
    mesh_triangles_added: usize,
}

impl CadModel {
    pub const MAX_FACES: usize = 250_000;
    pub const MAX_MESH_TRIANGLES: usize = 16_000_000;

    pub fn new(format: CadFormat) -> Self {
        Self {
            format,
            faces: Vec::new(),
            meshes: Vec::new(),
            layers: Vec::new(),
            unit_scale: 1.0,
            unit_name: "m".to_string(),
            warnings: Vec::new(),
            skipped: BTreeMap::new(),
            mesh_triangles_added: 0,
        }
    }

    pub fn warn(&mut self, message: impl Into<String>) {
        let msg = message.into();
        if !self.warnings.contains(&msg) {
            self.warnings.push(msg);
        }
    }

    pub fn skip(&mut self, kind: impl Into<String>) {
        *self.skipped.entry(kind.into()).or_insert(0) += 1;
    }

    pub fn is_full(&self) -> bool {
        self.faces.len() >= Self::MAX_FACES
    }

    pub fn add_face(&mut self, face: CadFace) {
        if self.faces.len() >= Self::MAX_FACES {
            self.skip(format!("face beyond the limit of {} faces", Self::MAX_FACES));
            return;
        }
        self.faces.push(face);
    }

    pub fn add_mesh(&mut self, mesh: CadMesh) {
        if self.mesh_triangles_added.saturating_add(mesh.triangles.len()) > Self::MAX_MESH_TRIANGLES
        {
            self.skip(format!(
                "mesh beyond the limit of {} triangles",
                Self::MAX_MESH_TRIANGLES
            ));
            return;
        }
        self.mesh_triangles_added += mesh.triangles.len();
        self.meshes.push(mesh);
    }

    pub fn finish(&mut self) {
        let limit = Bspline::MAX_MAGNITUDE;
        if !(self.unit_scale > 0.0 && self.unit_scale.is_finite()) {
            self.warn("the file's length unit is not usable; assuming millimetres");
            self.unit_scale = 1e-3;
            self.unit_name = "mm".to_string();
        }
        let orig_faces = self.faces.len();
        self.faces.retain(|f| {
            f.surface.is_usable()
                && f.loops
                    .iter()
                    .all(|lp| lp.iter().all(CadEdge::is_usable))
        });
        for _ in self.faces.len()..orig_faces {
            self.skip("face with coordinates that are not finite");
        }
        let mut dropped_mesh_tris = 0usize;
        for m in &mut self.meshes {
            let before = m.triangles.len();
            m.triangles
                .retain(|t| t.a.is_within(limit) && t.b.is_within(limit) && t.c.is_within(limit));
            if m.triangles.len() < before {
                dropped_mesh_tris += 1;
            }
        }
        for _ in 0..dropped_mesh_tris {
            self.skip("mesh triangles with coordinates that are not finite");
        }
        let summary: Vec<(String, usize)> = self
            .skipped
            .iter()
            .map(|(k, &n)| (k.clone(), n))
            .collect();
        for (kind, n) in summary {
            self.warn(format!("skipped {n} x {kind}"));
        }
    }

    pub fn control_bounds(&self) -> Bounds3 {
        let mut b = Bounds3::new();
        for f in &self.faces {
            for &c in &f.surface.ctrl {
                b.add(c);
            }
        }
        for m in &self.meshes {
            for t in &m.triangles {
                b.add(t.a);
                b.add(t.b);
                b.add(t.c);
            }
        }
        b
    }
}

pub struct LengthUnit;

impl LengthUnit {
    pub fn metres_per(name: &str) -> Option<f64> {
        match name.trim().to_ascii_lowercase().as_str() {
            "m" | "meter" | "metre" | "meters" | "metres" | "mtr" => Some(1.0),
            "mm" | "millimeter" | "millimetre" | "millimeters" | "millimetres" => Some(1e-3),
            "cm" | "centimeter" | "centimetre" | "centimeters" | "centimetres" => Some(1e-2),
            "dm" | "decimeter" | "decimetre" => Some(0.1),
            "km" | "kilometer" | "kilometre" | "kilometers" | "kilometres" => Some(1e3),
            "um" | "micron" | "microns" | "micrometer" | "micrometre" => Some(1e-6),
            "nm" | "nanometer" | "nanometre" => Some(1e-9),
            "in" | "inch" | "inches" => Some(0.0254),
            "ft" | "foot" | "feet" => Some(0.3048),
            "yd" | "yard" | "yards" => Some(0.9144),
            "mi" | "mile" | "miles" => Some(1609.344),
            "mil" | "mils" => Some(2.54e-5),
            "uin" | "microinch" | "microinches" => Some(2.54e-8),
            _ => None,
        }
    }
}

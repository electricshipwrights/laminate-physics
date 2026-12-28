//! STEP (ISO 10303-21) B-Rep and assembly reader for AP203, AP214, and AP242.
//!
//! Reads solids (`MANIFOLD_SOLID_BREP`, `BREP_WITH_VOIDS`, `FACETED_BREP`), surface models
//! (`SHELL_BASED_SURFACE_MODEL`), and loose B-spline surfaces over elementary, swept, and
//! B-spline surface types, placing them through the assembly structure. Trim loops come from
//! the 3D edge curves, so the parameter-space copies (`PCURVE`) are never needed.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::rc::Rc;

use crate::analytic::Analytic;
use crate::math::{Affine, Frame, V3, cross, dot, length, length_sq, normalize};
use crate::model::{CadEdge, CadFace, CadFormat, CadModel, EdgeGeometry, TrimSide};
use crate::nurbs::{Bspline, CadError, NurbsCurve, NurbsSurface};
use crate::step_file::{StepFile, StepRecord, StepValue};

pub fn read(data: &[u8]) -> Result<CadModel, CadError> {
    let mut reader = StepReader::new(StepFile::new(data)?);
    reader.build();
    Ok(reader.model)
}

/// A stretch of a curve, traversed from `t0` to `t1` (`t0 > t1` runs against the parameter).
#[derive(Clone, Debug)]
struct Piece {
    curve: NurbsCurve,
    t0: f64,
    t1: f64,
}

#[derive(Clone, Debug)]
enum Curve {
    /// `origin + t * dir`
    Line { origin: V3, dir: V3 },
    /// `origin + a * cos(t) * x + b * sin(t) * y`
    Ellipse(Frame, f64, f64),
    /// `origin + f * t^2 * x + 2 * f * t * y`
    Parabola(Frame, f64),
    /// `origin + a * cosh(t) * x + b * sinh(t) * y`
    Hyperbola(Frame, f64, f64),
    Nurbs(NurbsCurve),
    Trimmed {
        basis: Rc<Curve>,
        t1: Option<f64>,
        p1: Option<V3>,
        t2: Option<f64>,
        p2: Option<V3>,
        sense: bool,
    },
    Composite(Vec<(Rc<Curve>, bool)>),
}

#[derive(Clone, Debug)]
struct StepEdgeGeometry {
    pieces: Vec<Piece>,
    start: Option<V3>,
    end: Option<V3>,
}

#[derive(Clone, Debug)]
struct Representation {
    items: Vec<i64>,
    /// Metres per length unit, radians per plane-angle unit.
    length: Option<f64>,
    angle: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
struct Placement {
    child: i64,
    /// Axis placements (entity ids) in the parent and in the child, and the representations
    /// whose units their coordinates are in.
    parent_frame: i64,
    child_frame: i64,
    parent_rep: i64,
    child_rep: i64,
}

struct PlaceContext<'a> {
    reps: &'a HashMap<i64, Representation>,
    groups: &'a HashMap<i64, Vec<i64>>,
    children: &'a HashMap<i64, Vec<Placement>>,
    product_of_rep: &'a HashMap<i64, String>,
    parent_of: &'a HashMap<i64, i64>,
    file_length: f64,
    default_angle: Option<f64>,
    visiting: HashSet<i64>,
    placements: usize,
}

struct StepReader {
    file: StepFile,
    model: CadModel,
    /// Radians per plane-angle unit of the representation being read.
    angle: f64,
    curve_cache: HashMap<i64, Rc<Curve>>,
    vertex_cache: HashMap<i64, V3>,
    edge_cache: HashMap<i64, StepEdgeGeometry>,
    surface_cache: HashMap<i64, NurbsSurface>,
    item_cache: HashMap<i64, Vec<CadFace>>,
    layer_of: HashMap<i64, i32>,
    emitted: HashSet<i64>,
    next_body: i32,
    /// Curve expansions left for the edge being read. A composite curve can share its segments,
    /// so without a budget a short file could ask for any number of pieces.
    span_budget: isize,
}

impl StepReader {
    const SPAN_BUDGET_PER_EDGE: isize = 20_000;
    /// Wrappers (`ORIENTED_FACE`, `ORIENTED_CLOSED_SHELL`) allowed around a face or shell.
    const MAX_WRAPPER_DEPTH: usize = 8;
    /// Component placements one file may expand to.
    const MAX_PLACEMENTS: usize = 200_000;

    const SPLINE_CURVE_NAMES: [&'static str; 6] = [
        "B_SPLINE_CURVE_WITH_KNOTS",
        "B_SPLINE_CURVE",
        "BEZIER_CURVE",
        "QUASI_UNIFORM_CURVE",
        "UNIFORM_CURVE",
        "RATIONAL_B_SPLINE_CURVE",
    ];

    const SPLINE_SURFACE_NAMES: [&'static str; 6] = [
        "B_SPLINE_SURFACE_WITH_KNOTS",
        "B_SPLINE_SURFACE",
        "BEZIER_SURFACE",
        "QUASI_UNIFORM_SURFACE",
        "UNIFORM_SURFACE",
        "RATIONAL_B_SPLINE_SURFACE",
    ];

    const BODY_TYPES: [&'static str; 7] = [
        "MANIFOLD_SOLID_BREP",
        "BREP_WITH_VOIDS",
        "FACETED_BREP",
        "SHELL_BASED_SURFACE_MODEL",
        "CLOSED_SHELL",
        "OPEN_SHELL",
        "ORIENTED_CLOSED_SHELL",
    ];

    fn new(file: StepFile) -> Self {
        Self {
            file,
            model: CadModel::new(CadFormat::Step),
            angle: 1.0,
            curve_cache: HashMap::new(),
            vertex_cache: HashMap::new(),
            edge_cache: HashMap::new(),
            surface_cache: HashMap::new(),
            item_cache: HashMap::new(),
            layer_of: HashMap::new(),
            emitted: HashSet::new(),
            next_body: 0,
            span_budget: 0,
        }
    }

    // MARK: Points and placements

    fn triple(&mut self, id: i64, type_name: &str) -> Option<V3> {
        let r = self.file.record(id)?;
        let a = r.args(type_name)?;
        if a.len() < 2 {
            return None;
        }
        let c = a[1].as_list()?;
        let at = |i: usize| -> f64 { c.get(i).and_then(StepValue::as_double).unwrap_or(0.0) };
        Some(V3::new(at(0), at(1), at(2)))
    }

    fn point(&mut self, id: i64) -> Option<V3> {
        self.triple(id, "CARTESIAN_POINT")
    }

    fn direction(&mut self, id: i64) -> Option<V3> {
        self.triple(id, "DIRECTION")
    }

    fn vector(&mut self, id: i64) -> Option<V3> {
        let r = self.file.record(id)?;
        let a = r.args("VECTOR")?;
        if a.len() < 3 {
            return None;
        }
        let did = a[1].as_ref_id()?;
        let m = a[2].as_double()?;
        let d = self.direction(did)?;
        let l = length(d);
        if l > 0.0 { Some(d * (m / l)) } else { None }
    }

    fn frame(&mut self, id: i64) -> Option<Frame> {
        let r = self.file.record(id)?;
        if r.parts.len() != 1 {
            return None;
        }
        let (ref name, ref a) = r.parts[0];
        match name.as_str() {
            "AXIS2_PLACEMENT_3D" => {
                if a.len() < 2 {
                    return None;
                }
                let oid = a[1].as_ref_id()?;
                let o = self.point(oid)?;
                let mut axis = V3::new(0.0, 0.0, 1.0);
                if a.len() >= 3
                    && let Some(zid) = a[2].as_ref_id()
                    && let Some(z) = self.direction(zid)
                    && length(z) > 0.0
                {
                    axis = z;
                }
                let mut ref_dir = V3::new(1.0, 0.0, 0.0);
                if a.len() >= 4
                    && let Some(xid) = a[3].as_ref_id()
                    && let Some(x) = self.direction(xid)
                    && length(x) > 0.0
                {
                    ref_dir = x;
                }
                Some(Frame::from_axis(o, axis, Some(ref_dir)))
            }
            "AXIS2_PLACEMENT_2D" => {
                if a.len() < 2 {
                    return None;
                }
                let oid = a[1].as_ref_id()?;
                let o = self.point(oid)?;
                let mut ref_dir = V3::new(1.0, 0.0, 0.0);
                if a.len() >= 3
                    && let Some(xid) = a[2].as_ref_id()
                    && let Some(x) = self.direction(xid)
                    && length(x) > 0.0
                {
                    ref_dir = x;
                }
                Some(Frame::from_axis(o, V3::new(0.0, 0.0, 1.0), Some(ref_dir)))
            }
            "AXIS1_PLACEMENT" => {
                if a.len() < 2 {
                    return None;
                }
                let oid = a[1].as_ref_id()?;
                let o = self.point(oid)?;
                let mut axis = V3::new(0.0, 0.0, 1.0);
                if a.len() >= 3
                    && let Some(zid) = a[2].as_ref_id()
                    && let Some(z) = self.direction(zid)
                    && length(z) > 0.0
                {
                    axis = z;
                }
                Some(Frame::from_axis(o, axis, Some(V3::new(1.0, 0.0, 0.0))))
            }
            _ => None,
        }
    }

    fn vertex(&mut self, id: i64) -> Option<V3> {
        if let Some(&v) = self.vertex_cache.get(&id) {
            return Some(v);
        }
        let r = self.file.record(id)?;
        let a = r.args("VERTEX_POINT")?;
        if a.len() < 2 {
            return None;
        }
        let pid = a[1].as_ref_id()?;
        let p = self.point(pid)?;
        self.vertex_cache.insert(id, p);
        Some(p)
    }

    // MARK: Units

    fn si_prefix(name: Option<&str>) -> f64 {
        match name {
            Some("EXA") => 1e18,
            Some("PETA") => 1e15,
            Some("TERA") => 1e12,
            Some("GIGA") => 1e9,
            Some("MEGA") => 1e6,
            Some("KILO") => 1e3,
            Some("HECTO") => 1e2,
            Some("DECA") => 1e1,
            Some("DECI") => 1e-1,
            Some("CENTI") => 1e-2,
            Some("MILLI") => 1e-3,
            Some("MICRO") => 1e-6,
            Some("NANO") => 1e-9,
            Some("PICO") => 1e-12,
            Some("FEMTO") => 1e-15,
            Some("ATTO") => 1e-18,
            _ => 1.0,
        }
    }

    /// Size of a unit entity in its SI base unit (`METRE` or `RADIAN`); `None` for any other kind.
    fn unit(&mut self, id: i64, base: &str, depth: usize) -> Option<f64> {
        if depth >= 8 {
            return None;
        }
        let r = self.file.record(id)?;
        if let Some(si) = r.args("SI_UNIT") {
            // Simple instances carry the inherited `dimensions` attribute first.
            let a = if r.parts.len() == 1 {
                si.get(1..).unwrap_or(&[])
            } else {
                si
            };
            if a.len() < 2 || a[1].as_name() != Some(base) {
                return None;
            }
            return Some(Self::si_prefix(a[0].as_name()));
        }
        if let Some(cb) = r.args("CONVERSION_BASED_UNIT") {
            let a = if r.parts.len() == 1 {
                cb.get(1..).unwrap_or(&[])
            } else {
                cb
            };
            if a.len() < 2 {
                return None;
            }
            let mid = a[1].as_ref_id()?;
            let m = self.file.record(mid)?;
            for (_, part_args) in &m.parts {
                if part_args.len() >= 2
                    && let Some(v) = part_args[0].as_double()
                    && let Some(uid) = part_args[1].as_ref_id()
                    && let Some(b) = self.unit(uid, base, depth + 1)
                {
                    return Some(v * b);
                }
            }
        }
        None
    }

    fn units_of_context(&mut self, id: i64) -> (Option<f64>, Option<f64>) {
        let Some(r) = self.file.record(id) else {
            return (None, None);
        };
        let Some(a) = r.args("GLOBAL_UNIT_ASSIGNED_CONTEXT") else {
            return (None, None);
        };
        let Some(list) = a.last() else {
            return (None, None);
        };
        let uids = list.refs();
        let mut len: Option<f64> = None;
        let mut ang: Option<f64> = None;
        for uid in uids {
            if len.is_none()
                && let Some(l) = self.unit(uid, "METRE", 0)
                && l > 0.0
            {
                len = Some(l);
            }
            if ang.is_none()
                && let Some(g) = self.unit(uid, "RADIAN", 0)
                && g > 0.0
            {
                ang = Some(g);
            }
        }
        (len, ang)
    }

    // MARK: Curves

    fn curve(&mut self, id: i64, depth: usize) -> Option<Rc<Curve>> {
        if let Some(c) = self.curve_cache.get(&id) {
            return Some(Rc::clone(c));
        }
        let c = Rc::new(self.make_curve(id, depth)?);
        self.curve_cache.insert(id, Rc::clone(&c));
        Some(c)
    }

    fn is_spline_curve_name(name: &str) -> bool {
        Self::SPLINE_CURVE_NAMES.contains(&name)
    }

    fn is_spline_surface_name(name: &str) -> bool {
        Self::SPLINE_SURFACE_NAMES.contains(&name)
    }

    fn is_body_type(name: &str) -> bool {
        Self::BODY_TYPES.contains(&name)
    }

    fn make_curve(&mut self, id: i64, depth: usize) -> Option<Curve> {
        if depth >= 16 {
            return None;
        }
        let r = self.file.record(id)?;
        if r.has("B_SPLINE_CURVE") || Self::is_spline_curve_name(r.name()) {
            return match self.spline_curve(&r) {
                Ok(nurbs) => Some(Curve::Nurbs(nurbs)),
                Err(err) => {
                    self.model.skip(format!("STEP B-spline curve ({err})"));
                    None
                }
            };
        }
        if r.parts.len() != 1 {
            self.model.skip("STEP complex curve entity");
            return None;
        }
        let (ref name, ref a) = r.parts[0];
        match name.as_str() {
            "LINE" => {
                if a.len() < 3 {
                    return None;
                }
                let pid = a[1].as_ref_id()?;
                let vid = a[2].as_ref_id()?;
                let o = self.point(pid)?;
                let v = self.vector(vid)?;
                Some(Curve::Line { origin: o, dir: v })
            }
            "CIRCLE" => {
                if a.len() < 3 {
                    return None;
                }
                let fid = a[1].as_ref_id()?;
                let f = self.frame(fid)?;
                let rad = a[2].as_double()?;
                if !(rad > 0.0) {
                    return None;
                }
                Some(Curve::Ellipse(f, rad, rad))
            }
            "ELLIPSE" => {
                if a.len() < 4 {
                    return None;
                }
                let fid = a[1].as_ref_id()?;
                let f = self.frame(fid)?;
                let r1 = a[2].as_double()?;
                let r2 = a[3].as_double()?;
                if !(r1 > 0.0 && r2 > 0.0) {
                    return None;
                }
                Some(Curve::Ellipse(f, r1, r2))
            }
            "PARABOLA" => {
                if a.len() < 3 {
                    return None;
                }
                let fid = a[1].as_ref_id()?;
                let f = self.frame(fid)?;
                let focal = a[2].as_double()?;
                if !(focal > 0.0) {
                    return None;
                }
                Some(Curve::Parabola(f, focal))
            }
            "HYPERBOLA" => {
                if a.len() < 4 {
                    return None;
                }
                let fid = a[1].as_ref_id()?;
                let f = self.frame(fid)?;
                let r1 = a[2].as_double()?;
                let r2 = a[3].as_double()?;
                if !(r1 > 0.0 && r2 > 0.0) {
                    return None;
                }
                Some(Curve::Hyperbola(f, r1, r2))
            }
            "POLYLINE" => {
                if a.len() < 2 {
                    return None;
                }
                let mut pts: Vec<V3> = Vec::new();
                for pid in a[1].refs() {
                    if let Some(p) = self.point(pid)
                        && pts.last().is_none_or(|&last| last != p)
                    {
                        pts.push(p);
                    }
                }
                if pts.len() < 2 {
                    return None;
                }
                let c = Analytic::polyline(pts, None, 3).ok()?;
                Some(Curve::Nurbs(c))
            }
            "TRIMMED_CURVE" => {
                if a.len() < 5 {
                    return None;
                }
                let bid = a[1].as_ref_id()?;
                let basis = self.curve(bid, depth + 1)?;
                let mut t1: Option<f64> = None;
                let mut t2: Option<f64> = None;
                let mut p1: Option<V3> = None;
                let mut p2: Option<V3> = None;
                if let Some(l1) = a[2].as_list() {
                    for x in l1 {
                        if let Some(pid) = x.as_ref_id() {
                            p1 = self.point(pid);
                        } else if let Some(d) = x.as_double() {
                            t1 = Some(d);
                        }
                    }
                }
                if let Some(l2) = a[3].as_list() {
                    for x in l2 {
                        if let Some(pid) = x.as_ref_id() {
                            p2 = self.point(pid);
                        } else if let Some(d) = x.as_double() {
                            t2 = Some(d);
                        }
                    }
                }
                if a.len() >= 6 && a[5].as_name() == Some("CARTESIAN") && p1.is_some() && p2.is_some()
                {
                    t1 = None;
                    t2 = None;
                }
                Some(Curve::Trimmed {
                    basis,
                    t1,
                    p1,
                    t2,
                    p2,
                    sense: a[4].as_bool().unwrap_or(true),
                })
            }
            "SURFACE_CURVE" | "SEAM_CURVE" | "INTERSECTION_CURVE" | "BOUNDED_SURFACE_CURVE" => {
                if a.len() < 2 {
                    return None;
                }
                let cid = a[1].as_ref_id()?;
                self.curve(cid, depth + 1).map(|rc| (*rc).clone())
            }
            "COMPOSITE_CURVE"
            | "COMPOSITE_CURVE_ON_SURFACE"
            | "BOUNDARY_CURVE"
            | "OUTER_BOUNDARY_CURVE" => {
                if a.len() < 2 {
                    return None;
                }
                let mut segs: Vec<(Rc<Curve>, bool)> = Vec::new();
                for sid in a[1].refs() {
                    let sr = self.file.record(sid)?;
                    let sa = sr.args("COMPOSITE_CURVE_SEGMENT")?;
                    if sa.len() < 3 {
                        return None;
                    }
                    let same_sense = sa[1].as_bool().unwrap_or(true);
                    let cid = sa[2].as_ref_id()?;
                    let c = self.curve(cid, depth + 1)?;
                    segs.push((c, same_sense));
                }
                if segs.is_empty() {
                    None
                } else {
                    Some(Curve::Composite(segs))
                }
            }
            _ => {
                self.model.skip(format!("STEP {name} used as a curve"));
                None
            }
        }
    }

    fn expand(mults: &StepValue, knots: &StepValue) -> Vec<f64> {
        let m: Vec<i64> = mults
            .as_list()
            .map(|l| l.iter().filter_map(StepValue::as_int).collect())
            .unwrap_or_default();
        let k = knots.doubles();
        let mut out: Vec<f64> = Vec::new();
        for i in 0..m.len().min(k.len()) {
            let count = m[i].clamp(0, 64) as usize;
            out.resize(out.len() + count, k[i]);
        }
        out
    }

    /// Knots of the B-spline subtypes that do not list them.
    fn implied_knots(kind: &str, n: usize, p_i64: i64) -> Result<Vec<f64>, CadError> {
        if p_i64 < 1 || p_i64 > (Bspline::MAX_DEGREE as i64) || (n as i64) <= p_i64 {
            return Err(CadError::InvalidGeometry(format!(
                "{n} control points for degree {p_i64}"
            )));
        }
        let p = p_i64 as usize;
        match kind {
            "UNIFORM" => Ok((0..(n + p + 1))
                .map(|idx| (idx as isize - p as isize) as f64)
                .collect()),
            "BEZIER" => {
                if !(n - 1).is_multiple_of(p) {
                    return Err(CadError::InvalidGeometry(format!(
                        "piecewise Bezier with {n} control points for degree {p}"
                    )));
                }
                let segments = (n - 1) / p;
                let mut k = vec![0.0; p + 1];
                if segments > 1 {
                    for s in 1..segments {
                        k.resize(k.len() + p, s as f64);
                    }
                }
                k.resize(k.len() + p + 1, segments as f64);
                Ok(k)
            }
            _ => {
                // Quasi-uniform, and the fallback for a spline of unspecified kind.
                Ok(Bspline::clamped_uniform_knots(n, p, 0.0, (n - p) as f64))
            }
        }
    }

    fn spline_kind(r: &StepRecord, suffix: &str) -> &'static str {
        for k in ["BEZIER", "QUASI_UNIFORM", "UNIFORM"] {
            if r.has(&format!("{k}_{suffix}")) {
                return k;
            }
        }
        ""
    }

    fn checked_degree(deg: i64, what: &str) -> Result<usize, CadError> {
        if deg < 1 {
            return Err(CadError::InvalidGeometry(format!(
                "{what}: degree {deg} < 1"
            )));
        }
        if deg > (Bspline::MAX_DEGREE as i64) {
            return Err(CadError::InvalidGeometry(format!(
                "{what}: degree {deg} > {}",
                Bspline::MAX_DEGREE
            )));
        }
        Ok(deg as usize)
    }

    fn spline_curve(&mut self, r: &StepRecord) -> Result<NurbsCurve, CadError> {
        let core: &[StepValue];
        let mut knot_args: Option<&[StepValue]> = None;
        let mut weights: Option<Vec<f64>> = None;
        if r.parts.len() == 1 {
            let a = &r.parts[0].1;
            if a.len() < 6 {
                return Err(CadError::Malformed(
                    "B-spline curve with too few parameters".to_string(),
                ));
            }
            core = &a[1..6];
            if r.name() == "B_SPLINE_CURVE_WITH_KNOTS" && a.len() >= 8 {
                knot_args = Some(&a[6..8]);
            }
            if r.name() == "RATIONAL_B_SPLINE_CURVE" && a.len() >= 7 {
                weights = Some(a[6].doubles());
            }
        } else {
            let a = r.args("B_SPLINE_CURVE").ok_or_else(|| {
                CadError::Malformed("B-spline curve with too few parameters".to_string())
            })?;
            if a.len() < 5 {
                return Err(CadError::Malformed(
                    "B-spline curve with too few parameters".to_string(),
                ));
            }
            core = &a[0..5];
            if let Some(k) = r.args("B_SPLINE_CURVE_WITH_KNOTS")
                && k.len() >= 2
            {
                knot_args = Some(&k[0..2]);
            }
            if let Some(w) = r.args("RATIONAL_B_SPLINE_CURVE")
                && let Some(l) = w.first()
            {
                weights = Some(l.doubles());
            }
        }
        let deg_i64 = core[0]
            .as_int()
            .ok_or_else(|| CadError::Malformed("B-spline curve without a degree".to_string()))?;
        let pids = core[1].refs();
        let mut ctrl: Vec<V3> = Vec::with_capacity(pids.len());
        for pid in pids {
            let p = self.point(pid).ok_or_else(|| {
                CadError::Malformed(format!("B-spline curve control point #{pid} is missing"))
            })?;
            ctrl.push(p);
        }
        let knots = if let Some(k) = knot_args {
            Self::expand(&k[0], &k[1])
        } else {
            Self::implied_knots(Self::spline_kind(r, "CURVE"), ctrl.len(), deg_i64)?
        };
        let degree = Self::checked_degree(deg_i64, "curve")?;
        NurbsCurve::new(degree, knots, ctrl, weights, 3)
    }

    /// `None` when rounding collapses the reversed knot vector (a domain far narrower than its offset).
    fn reversed_curve(c: &NurbsCurve) -> Option<NurbsCurve> {
        let (lo, hi) = c.domain();
        let knots: Vec<f64> = c.knots.iter().rev().map(|&k| lo + hi - k).collect();
        let ctrl: Vec<V3> = c.ctrl.iter().rev().copied().collect();
        let weights: Vec<f64> = c.weights.iter().rev().copied().collect();
        NurbsCurve::new(c.degree, knots, ctrl, Some(weights), c.dim).ok()
    }

    /// Point of an unbounded or spline curve at the file's parameter value.
    fn evaluate(&self, c: &Curve, t: f64) -> Option<V3> {
        match c {
            Curve::Line { origin, dir } => Some(*origin + *dir * t),
            Curve::Ellipse(f, a, b) => {
                let th = t * self.angle;
                Some(f.origin + f.x * (a * th.cos()) + f.y * (b * th.sin()))
            }
            Curve::Parabola(f, focal) => {
                Some(f.origin + f.x * (focal * t * t) + f.y * (2.0 * focal * t))
            }
            Curve::Hyperbola(f, a, b) => {
                Some(f.origin + f.x * (a * t.cosh()) + f.y * (b * t.sinh()))
            }
            Curve::Nurbs(n) => Some(n.evaluate(t)),
            Curve::Trimmed { .. } | Curve::Composite(_) => None,
        }
    }

    /// Parameter of the point of `c` on `[lo, hi]` closest to `p`, and the distance left.
    fn closest_parameter(c: &NurbsCurve, lo: f64, hi: f64, p: V3) -> (f64, f64) {
        let br = c.breaks(Some(lo), Some(hi));
        let sub = 8usize.max(4 * c.degree);
        let mut t = lo;
        let mut best = f64::INFINITY;
        for k in 1..br.len() {
            for j in 0..=sub {
                let s = br[k - 1] + (br[k] - br[k - 1]) * (j as f64) / (sub as f64);
                let d = length_sq(c.evaluate(s) - p);
                if d < best {
                    best = d;
                    t = s;
                }
            }
        }
        for _ in 0..40 {
            let (q, d1) = c.evaluate_d1(t, true);
            let h = dot(d1, d1);
            if !(h > 0.0) {
                break;
            }
            let mut step = -dot(q - p, d1) / h;
            let mut moved = false;
            for _ in 0..8 {
                let tn = (t + step).clamp(lo, hi);
                let d = length_sq(c.evaluate(tn) - p);
                if d <= best {
                    moved = tn != t;
                    step = tn - t;
                    t = tn;
                    best = d;
                    break;
                }
                step *= 0.5;
            }
            if !moved || step.abs() <= 1e-14 * (hi - lo) {
                break;
            }
        }
        (t, best.sqrt())
    }

    /// The stretch of a spline between the points `a` and `b`, for an edge that runs with the
    /// parameter (`same_sense`) or against it. A closed curve is cut at the points wherever they
    /// lie, which can take two pieces.
    fn span_spline(
        c: &NurbsCurve,
        lo: f64,
        hi: f64,
        a: Option<V3>,
        b: Option<V3>,
        same_sense: bool,
    ) -> Vec<Piece> {
        if !(hi > lo) {
            return Vec::new();
        }
        let (Some(a), Some(b)) = (a, b) else {
            return vec![if same_sense {
                Piece {
                    curve: c.clone(),
                    t0: lo,
                    t1: hi,
                }
            } else {
                Piece {
                    curve: c.clone(),
                    t0: hi,
                    t1: lo,
                }
            }];
        };
        let p_lo = c.evaluate(lo);
        let p_hi = c.evaluate(hi);
        let mut size = 0.0f64;
        for &q in &c.ctrl {
            size = size.max(length(q - c.ctrl[0]));
        }
        let near = 1e-7 * size;
        let closed = length(p_lo - p_hi) <= near;
        let (ta0, da) = Self::closest_parameter(c, lo, hi, a);
        let (tb0, db) = Self::closest_parameter(c, lo, hi, b);
        let mut ta = ta0;
        let mut tb = tb0;
        let snap = 1e-9 * (hi - lo);
        let a_lo = ta - lo <= snap || length(p_lo - a) <= da + near;
        let a_hi = hi - ta <= snap || length(p_hi - a) <= da + near;
        let b_lo = tb - lo <= snap || length(p_lo - b) <= db + near;
        let b_hi = hi - tb <= snap || length(p_hi - b) <= db + near;
        let mut out: Vec<Piece> = Vec::new();
        let mut add = |t0: f64, t1: f64| {
            if (t1 - t0).abs() > snap {
                out.push(Piece {
                    curve: c.clone(),
                    t0,
                    t1,
                });
            }
        };
        if same_sense {
            if a_lo || (closed && a_hi) {
                ta = lo;
            }
            if b_hi || (closed && b_lo) {
                tb = hi;
            }
            if tb > ta + snap || !closed {
                add(ta, tb);
            } else {
                add(ta, hi);
                add(lo, tb);
            }
        } else {
            if a_hi || (closed && a_lo) {
                ta = hi;
            }
            if b_lo || (closed && b_hi) {
                tb = lo;
            }
            if ta > tb + snap || !closed {
                add(ta, tb);
            } else {
                add(ta, lo);
                add(hi, tb);
            }
        }
        out
    }

    /// Rational quadratic through `point(u0)` and `point(u1)` of a parabola or one hyperbola branch.
    fn conic_segment(
        point: impl Fn(f64) -> V3,
        tangent: impl Fn(f64) -> V3,
        u0: f64,
        u1: f64,
        hyperbola: bool,
    ) -> Option<NurbsCurve> {
        let p0 = point(u0);
        let p2 = point(u1);
        let t0 = tangent(u0);
        let t2 = tangent(u1);
        // The end tangents meet at the middle control point.
        let n = cross(t0, t2);
        let nn = dot(n, n);
        if !(nn > 0.0) {
            return None;
        }
        let p1 = p0 + t0 * (dot(cross(p2 - p0, t2), n) / nn);
        let mut w = 1.0;
        if hyperbola {
            // The curve point where the tangent is parallel to the chord fixes the weight.
            let mid = (p0 + p2) * 0.5;
            let den = length(p1 - mid);
            if !(den > 0.0) {
                return None;
            }
            let ratio = length(point(0.5 * (u0 + u1)) - mid) / den;
            if !(ratio > 0.0 && ratio < 1.0) {
                return None;
            }
            w = ratio / (1.0 - ratio);
        }
        NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![p0, p1, p2],
            Some(vec![1.0, w, 1.0]),
            3,
        )
        .ok()
    }

    /// The stretch of `c` that an edge covers from `a` to `b`, as pieces in travel order.
    /// `same_sense`: the edge runs in the direction of the curve's parameter.
    fn span(&mut self, c: &Curve, a: Option<V3>, b: Option<V3>, same_sense: bool) -> Vec<Piece> {
        if self.span_budget <= 0 {
            if self.span_budget == 0 {
                self.model.skip(format!(
                    "STEP curve with more than {} pieces",
                    Self::SPAN_BUDGET_PER_EDGE
                ));
            }
            self.span_budget = -1;
            return Vec::new();
        }
        self.span_budget -= 1;

        match c {
            Curve::Line { origin, dir } => {
                let (Some(a), Some(b)) = (a, b) else {
                    return Vec::new();
                };
                let l2 = dot(*dir, *dir);
                if !(l2 > 0.0) {
                    return Vec::new();
                }
                let pa = *origin + *dir * (dot(a - *origin, *dir) / l2);
                let pb = *origin + *dir * (dot(b - *origin, *dir) / l2);
                if pa == pb {
                    return Vec::new();
                }
                let Ok(segment) = Analytic::line(pa, pb, 3) else {
                    return Vec::new();
                };
                vec![Piece {
                    curve: segment,
                    t0: 0.0,
                    t1: 1.0,
                }]
            }
            Curve::Ellipse(f, ra, rb) => {
                let at = |p: V3| -> f64 {
                    let l = f.local(p);
                    (l.y / *rb).atan2(l.x / *ra)
                };
                let mut lo = 0.0;
                let mut sweep = 2.0 * PI;
                if let (Some(a), Some(b)) = (a, b) {
                    let ta = at(a);
                    let tb = at(b);
                    lo = if same_sense { ta } else { tb };
                    sweep = (if same_sense { tb } else { ta }) - lo;
                    sweep -= 2.0 * PI * (sweep / (2.0 * PI)).floor();
                    // The same point twice is the whole curve, starting there.
                    if sweep < 1e-9 || sweep > 2.0 * PI - 1e-9 {
                        sweep = 2.0 * PI;
                    }
                } else if let Some(p) = a.or(b) {
                    lo = at(p);
                }
                let hi = lo + sweep;
                let Ok(arc) = Analytic::conic_arc(f.origin, f.x * *ra, f.y * *rb, lo, hi, 3) else {
                    return Vec::new();
                };
                vec![if same_sense {
                    Piece {
                        curve: arc,
                        t0: lo,
                        t1: hi,
                    }
                } else {
                    Piece {
                        curve: arc,
                        t0: hi,
                        t1: lo,
                    }
                }]
            }
            Curve::Parabola(f, focal) => {
                let (Some(a), Some(b)) = (a, b) else {
                    return Vec::new();
                };
                let ua = f.local(a).y / (2.0 * *focal);
                let ub = f.local(b).y / (2.0 * *focal);
                if ua == ub {
                    return Vec::new();
                }
                let Some(seg) = Self::conic_segment(
                    |u| f.origin + f.x * (*focal * u * u) + f.y * (2.0 * *focal * u),
                    |u| f.x * (2.0 * *focal * u) + f.y * (2.0 * *focal),
                    ua.min(ub),
                    ua.max(ub),
                    false,
                ) else {
                    return Vec::new();
                };
                vec![if ua < ub {
                    Piece {
                        curve: seg,
                        t0: 0.0,
                        t1: 1.0,
                    }
                } else {
                    Piece {
                        curve: seg,
                        t0: 1.0,
                        t1: 0.0,
                    }
                }]
            }
            Curve::Hyperbola(f, ra, rb) => {
                let (Some(a), Some(b)) = (a, b) else {
                    return Vec::new();
                };
                let ua = (f.local(a).y / *rb).asinh();
                let ub = (f.local(b).y / *rb).asinh();
                if ua == ub {
                    return Vec::new();
                }
                let Some(seg) = Self::conic_segment(
                    |u| f.origin + f.x * (*ra * u.cosh()) + f.y * (*rb * u.sinh()),
                    |u| f.x * (*ra * u.sinh()) + f.y * (*rb * u.cosh()),
                    ua.min(ub),
                    ua.max(ub),
                    true,
                ) else {
                    return Vec::new();
                };
                vec![if ua < ub {
                    Piece {
                        curve: seg,
                        t0: 0.0,
                        t1: 1.0,
                    }
                } else {
                    Piece {
                        curve: seg,
                        t0: 1.0,
                        t1: 0.0,
                    }
                }]
            }
            Curve::Nurbs(n) => {
                let (lo, hi) = n.domain();
                Self::span_spline(n, lo, hi, a, b, same_sense)
            }
            Curve::Trimmed {
                basis,
                t1,
                p1,
                t2,
                p2,
                sense,
            } => {
                let q1 = t1.and_then(|t| self.evaluate(basis, t)).or(*p1);
                let q2 = t2.and_then(|t| self.evaluate(basis, t)).or(*p2);
                let own = self.span(basis, q1, q2, *sense);
                if own.len() == 1 && a.is_some() && b.is_some() {
                    let pc = &own[0];
                    let forward = pc.t0 <= pc.t1;
                    return Self::span_spline(
                        &pc.curve,
                        pc.t0.min(pc.t1),
                        pc.t0.max(pc.t1),
                        a,
                        b,
                        same_sense == forward,
                    );
                }
                if same_sense {
                    own
                } else {
                    own.into_iter()
                        .rev()
                        .map(|pc| Piece {
                            curve: pc.curve,
                            t0: pc.t1,
                            t1: pc.t0,
                        })
                        .collect()
                }
            }
            Curve::Composite(segments) => {
                let mut out: Vec<Piece> = Vec::new();
                for (seg_curve, seg_same_sense) in segments {
                    out.extend(self.span(seg_curve, None, None, *seg_same_sense));
                }
                if same_sense {
                    out
                } else {
                    out.into_iter()
                        .rev()
                        .map(|pc| Piece {
                            curve: pc.curve,
                            t0: pc.t1,
                            t1: pc.t0,
                        })
                        .collect()
                }
            }
        }
    }

    fn samples(pieces: &[Piece]) -> Vec<V3> {
        let mut out: Vec<V3> = Vec::with_capacity(pieces.len() * 17);
        for pc in pieces {
            for k in 0..=16 {
                out.push(pc.curve.evaluate(pc.t0 + (pc.t1 - pc.t0) * (k as f64) / 16.0));
            }
        }
        out
    }

    // MARK: Surfaces

    fn spline_surface(&mut self, r: &StepRecord) -> Result<NurbsSurface, CadError> {
        let core: &[StepValue];
        let mut knot_args: Option<&[StepValue]> = None;
        let mut weight_rows: Option<&[StepValue]> = None;
        if r.parts.len() == 1 {
            let a = &r.parts[0].1;
            if a.len() < 8 {
                return Err(CadError::Malformed(
                    "B-spline surface with too few parameters".to_string(),
                ));
            }
            core = &a[1..8];
            if r.name() == "B_SPLINE_SURFACE_WITH_KNOTS" && a.len() >= 12 {
                knot_args = Some(&a[8..12]);
            }
            if r.name() == "RATIONAL_B_SPLINE_SURFACE" && a.len() >= 9 {
                weight_rows = a[8].as_list();
            }
        } else {
            let a = r.args("B_SPLINE_SURFACE").ok_or_else(|| {
                CadError::Malformed("B-spline surface with too few parameters".to_string())
            })?;
            if a.len() < 7 {
                return Err(CadError::Malformed(
                    "B-spline surface with too few parameters".to_string(),
                ));
            }
            core = &a[0..7];
            if let Some(k) = r.args("B_SPLINE_SURFACE_WITH_KNOTS")
                && k.len() >= 4
            {
                knot_args = Some(&k[0..4]);
            }
            if let Some(w) = r.args("RATIONAL_B_SPLINE_SURFACE")
                && let Some(l) = w.first().and_then(StepValue::as_list)
            {
                weight_rows = Some(l);
            }
        }
        let (Some(p_i64), Some(q_i64), Some(rows)) =
            (core[0].as_int(), core[1].as_int(), core[2].as_list())
        else {
            return Err(CadError::Malformed(
                "B-spline surface without degrees or control points".to_string(),
            ));
        };
        if rows.is_empty() {
            return Err(CadError::Malformed(
                "B-spline surface without degrees or control points".to_string(),
            ));
        }
        // Every row is counted before room is set aside for the net: the first row's length times
        // the number of rows is only a size once the rows are known to be that long.
        let row_ids: Vec<Vec<i64>> = rows.iter().map(StepValue::refs).collect();
        let nu = row_ids.len();
        let nv = row_ids[0].len();
        if nv == 0 || !row_ids.iter().all(|row| row.len() == nv) {
            return Err(CadError::Malformed(
                "B-spline surface control net is not rectangular".to_string(),
            ));
        }
        let total = nu.checked_mul(nv).ok_or_else(|| {
            CadError::Malformed("B-spline surface control net size overflow".to_string())
        })?;
        let mut ctrl: Vec<V3> = Vec::with_capacity(total);
        for ids in &row_ids {
            for &pid in ids {
                let pt = self.point(pid).ok_or_else(|| {
                    CadError::Malformed(format!(
                        "B-spline surface control point #{pid} is missing"
                    ))
                })?;
                ctrl.push(pt);
            }
        }
        let mut weights: Option<Vec<f64>> = None;
        if let Some(wr) = weight_rows {
            let flat: Vec<f64> = wr.iter().flat_map(StepValue::doubles).collect();
            if wr.len() != nu || flat.len() != total {
                return Err(CadError::Malformed(
                    "B-spline surface weight net does not match the control net".to_string(),
                ));
            }
            weights = Some(flat);
        }
        let (ku, kv) = if let Some(k) = knot_args {
            (Self::expand(&k[0], &k[2]), Self::expand(&k[1], &k[3]))
        } else {
            let kind = Self::spline_kind(r, "SURFACE");
            (
                Self::implied_knots(kind, nu, p_i64)?,
                Self::implied_knots(kind, nv, q_i64)?,
            )
        };
        let p = Self::checked_degree(p_i64, "surface u")?;
        let q = Self::checked_degree(q_i64, "surface v")?;
        NurbsSurface::new(p, q, ku, kv, nu, nv, ctrl, weights, false, false)
    }

    fn padded(lo: f64, hi: f64, floor: f64) -> (f64, f64) {
        let pad = (0.05 * (hi - lo)).max(floor);
        (lo - pad, hi + pad)
    }

    /// The swept curve of a revolved or extruded surface as one spline in its own direction.
    /// `line_range` bounds an infinite line by the face it has to cover.
    fn profile(
        &mut self,
        id: i64,
        line_range: impl FnOnce(V3, V3) -> Option<(f64, f64)>,
    ) -> Option<NurbsCurve> {
        let c = self.curve(id, 0)?;
        if let Curve::Line { origin, dir } = *c {
            let (t0, t1) = line_range(origin, dir)?;
            if !(t1 > t0) {
                return None;
            }
            return Analytic::line(origin + dir * t0, origin + dir * t1, 3).ok();
        }
        // A trimmed stretch is taken as its whole basis curve: the face's own boundary trims it.
        self.span_budget = Self::SPAN_BUDGET_PER_EDGE;
        let pieces = self.span(&c, None, None, true);
        if pieces.len() != 1 {
            self.model
                .skip("STEP swept surface with a composite or unbounded profile");
            return None;
        }
        if pieces[0].t0 <= pieces[0].t1 {
            Some(pieces[0].curve.clone())
        } else {
            Self::reversed_curve(&pieces[0].curve)
        }
    }

    /// `boundary`: model-space samples of the face boundary, to size unbounded surfaces.
    fn surface(&mut self, id: i64, boundary: &[V3], depth: usize) -> Option<NurbsSurface> {
        if let Some(s) = self.surface_cache.get(&id) {
            return Some(s.clone());
        }
        if depth >= 8 {
            return None;
        }
        let r = self.file.record(id)?;
        let mut what = r.name().to_string();
        let res: Result<Option<NurbsSurface>, CadError> = (|| {
            if r.has("B_SPLINE_SURFACE") || Self::is_spline_surface_name(r.name()) {
                what = "B-spline surface".to_string();
                let mut s = self.spline_surface(&r)?;
                s.detect_closure(1e-7);
                self.surface_cache.insert(id, s.clone());
                return Ok(Some(s));
            }
            if r.parts.len() != 1 {
                self.model.skip("STEP complex surface entity");
                return Ok(None);
            }
            let (ref name, ref a) = r.parts[0];
            match name.as_str() {
                "PLANE" => {
                    let Some(fid) = a.get(1).and_then(StepValue::as_ref_id) else {
                        return Ok(None);
                    };
                    let Some(f) = self.frame(fid) else {
                        return Ok(None);
                    };
                    Ok(Some(Analytic::bounded_plane(f, boundary, 0.05)?))
                }
                "CYLINDRICAL_SURFACE" => {
                    let Some(fid) = a.get(1).and_then(StepValue::as_ref_id) else {
                        return Ok(None);
                    };
                    let Some(f) = self.frame(fid) else {
                        return Ok(None);
                    };
                    let Some(rad) = a.get(2).and_then(StepValue::as_double) else {
                        return Ok(None);
                    };
                    Ok(Some(Analytic::bounded_cylinder(f, rad, boundary, 0.05)?))
                }
                "CONICAL_SURFACE" => {
                    let Some(fid) = a.get(1).and_then(StepValue::as_ref_id) else {
                        return Ok(None);
                    };
                    let Some(f) = self.frame(fid) else {
                        return Ok(None);
                    };
                    let (Some(rad), Some(semi)) = (
                        a.get(2).and_then(StepValue::as_double),
                        a.get(3).and_then(StepValue::as_double),
                    ) else {
                        return Ok(None);
                    };
                    Ok(Some(Analytic::bounded_cone(
                        f,
                        rad,
                        semi * self.angle,
                        boundary,
                        0.05,
                    )?))
                }
                "SPHERICAL_SURFACE" => {
                    let Some(fid) = a.get(1).and_then(StepValue::as_ref_id) else {
                        return Ok(None);
                    };
                    let Some(f) = self.frame(fid) else {
                        return Ok(None);
                    };
                    let Some(rad) = a.get(2).and_then(StepValue::as_double) else {
                        return Ok(None);
                    };
                    let s = Analytic::sphere(f, rad)?;
                    self.surface_cache.insert(id, s.clone());
                    Ok(Some(s))
                }
                "TOROIDAL_SURFACE" => {
                    let Some(fid) = a.get(1).and_then(StepValue::as_ref_id) else {
                        return Ok(None);
                    };
                    let Some(f) = self.frame(fid) else {
                        return Ok(None);
                    };
                    let (Some(major), Some(minor)) = (
                        a.get(2).and_then(StepValue::as_double),
                        a.get(3).and_then(StepValue::as_double),
                    ) else {
                        return Ok(None);
                    };
                    let s = Analytic::torus(f, major, minor)?;
                    self.surface_cache.insert(id, s.clone());
                    Ok(Some(s))
                }
                "SURFACE_OF_REVOLUTION" => {
                    if a.len() < 3 {
                        return Ok(None);
                    }
                    let (Some(cid), Some(aid)) = (a[1].as_ref_id(), a[2].as_ref_id()) else {
                        return Ok(None);
                    };
                    let Some(axis) = self.frame(aid) else {
                        return Ok(None);
                    };
                    let Some(pc) = self.profile(cid, |o, d| {
                        // The line in its meridian half-plane, (height, radius); a face point may
                        // sit on either side of the axis.
                        let ho = dot(o - axis.origin, axis.z);
                        let radial = o - axis.origin - axis.z * ho;
                        let dh = dot(d, axis.z);
                        let d_radial = d - axis.z * dh;
                        let er = if length(radial) > 1e-12 * length(o - axis.origin).max(1e-300) {
                            normalize(radial)
                        } else {
                            normalize(d_radial)
                        };
                        let ro = dot(radial, er);
                        let dr = dot(d_radial, er);
                        let l2 = dh * dh + dr * dr;
                        if !(l2 > 0.0) || boundary.is_empty() {
                            return None;
                        }
                        let mut lo = f64::INFINITY;
                        let mut hi = f64::NEG_INFINITY;
                        for &p in boundary {
                            let h = dot(p - axis.origin, axis.z);
                            let rr = length(p - axis.origin - axis.z * h);
                            let mut best_t = 0.0;
                            let mut best_d = f64::INFINITY;
                            for side in [rr, -rr] {
                                let t = ((h - ho) * dh + (side - ro) * dr) / l2;
                                let eh = ho + t * dh - h;
                                let er2 = ro + t * dr - side;
                                let d2 = eh * eh + er2 * er2;
                                if d2 < best_d {
                                    best_d = d2;
                                    best_t = t;
                                }
                            }
                            lo = lo.min(best_t);
                            hi = hi.max(best_t);
                        }
                        Some(Self::padded(
                            lo,
                            hi,
                            1e-6 * lo.abs().max(hi.abs()).max(1e-300),
                        ))
                    }) else {
                        return Ok(None);
                    };
                    let mut s = Analytic::revolved(&pc, axis.origin, axis.z, 0.0, 2.0 * PI)?;
                    s.detect_closure(1e-7);
                    if !s.closed_u {
                        s.closed_u = true;
                    }
                    Ok(Some(s))
                }
                "SURFACE_OF_LINEAR_EXTRUSION" => {
                    if a.len() < 3 || boundary.is_empty() {
                        return Ok(None);
                    }
                    let (Some(cid), Some(vid)) = (a[1].as_ref_id(), a[2].as_ref_id()) else {
                        return Ok(None);
                    };
                    let Some(dir) = self.vector(vid) else {
                        return Ok(None);
                    };
                    let Some(pc) = self.profile(cid, |o, d| {
                        // Least-squares line parameter of each face point, the sweep taken out.
                        let dd = dot(d, d);
                        let dv = dot(d, dir);
                        let vv = dot(dir, dir);
                        let det = dd * vv - dv * dv;
                        if !(det > 1e-14 * dd * vv) {
                            return None;
                        }
                        let mut lo = f64::INFINITY;
                        let mut hi = f64::NEG_INFINITY;
                        for &p in boundary {
                            let t = (dot(p - o, d) * vv - dot(p - o, dir) * dv) / det;
                            lo = lo.min(t);
                            hi = hi.max(t);
                        }
                        Some(Self::padded(
                            lo,
                            hi,
                            1e-6 * lo.abs().max(hi.abs()).max(1e-300),
                        ))
                    }) else {
                        return Ok(None);
                    };
                    let len = length(dir);
                    let unit = dir / len;
                    let mut p_lo = f64::INFINITY;
                    let mut p_hi = f64::NEG_INFINITY;
                    let mut c_lo = f64::INFINITY;
                    let mut c_hi = f64::NEG_INFINITY;
                    for &p in boundary {
                        p_lo = p_lo.min(dot(p, unit));
                        p_hi = p_hi.max(dot(p, unit));
                    }
                    for &q in &pc.ctrl {
                        c_lo = c_lo.min(dot(q, unit));
                        c_hi = c_hi.max(dot(q, unit));
                    }
                    let range = Self::padded(
                        (p_lo - c_hi) / len,
                        (p_hi - c_lo) / len,
                        1e-6 * (p_lo - c_hi).abs().max((p_hi - c_lo).abs()).max(1e-300) / len,
                    );
                    let mut s = Analytic::extruded(&pc, dir, range)?;
                    s.detect_closure(1e-7);
                    Ok(Some(s))
                }
                "RECTANGULAR_TRIMMED_SURFACE" => {
                    let Some(bid) = a.get(1).and_then(StepValue::as_ref_id) else {
                        return Ok(None);
                    };
                    Ok(self.surface(bid, boundary, depth + 1))
                }
                _ => {
                    self.model.skip(format!("STEP {name}"));
                    Ok(None)
                }
            }
        })();

        match res {
            Ok(opt) => opt,
            Err(err) => {
                self.model.skip(format!("STEP {what} ({err})"));
                None
            }
        }
    }

    // MARK: Topology

    fn edge(&mut self, id: i64) -> Option<StepEdgeGeometry> {
        if let Some(e) = self.edge_cache.get(&id) {
            return Some(e.clone());
        }
        let r = self.file.record(id)?;
        let a = r.args("EDGE_CURVE")?;
        if a.len() < 5 {
            return None;
        }
        let gid = a[3].as_ref_id()?;
        let start_id = a[1].as_ref_id();
        let end_id = a[2].as_ref_id();
        let same_sense = a[4].as_bool().unwrap_or(true);
        let start = start_id.and_then(|vid| self.vertex(vid));
        let end = match end_id {
            Some(vid) if start_id == Some(vid) => start,
            Some(vid) => self.vertex(vid),
            None => None,
        };
        let c = self.curve(gid, 0)?;
        self.span_budget = Self::SPAN_BUDGET_PER_EDGE;
        let pieces = self.span(&c, start, end, same_sense);
        let g = StepEdgeGeometry { pieces, start, end };
        self.edge_cache.insert(id, g.clone());
        Some(g)
    }

    /// `reversed`: the shell uses the face against its own orientation.
    fn face(&mut self, id: i64, reversed: bool, oriented: bool, depth: usize) -> Option<CadFace> {
        let r = self.file.record(id)?;
        if r.parts.len() != 1 {
            return None;
        }
        let (ref r_name, ref a) = r.parts[0];
        if r_name == "ORIENTED_FACE" {
            // A wrapper that (directly or not) wraps itself would otherwise never end.
            if depth >= Self::MAX_WRAPPER_DEPTH || a.len() < 4 {
                return None;
            }
            let inner = a[2].as_ref_id()?;
            let orient = a[3].as_bool().unwrap_or(true);
            return self.face(inner, reversed != !orient, oriented, depth + 1);
        }
        if (r_name != "ADVANCED_FACE" && r_name != "FACE_SURFACE") || a.len() < 4 {
            return None;
        }
        let sid = a[2].as_ref_id()?;
        let same = a[3].as_bool().unwrap_or(true);
        let face_name = a[0].as_str().unwrap_or("").to_string();
        let bound_ids = a[1].refs();

        let mut loops: Vec<Vec<CadEdge>> = Vec::new();
        let mut boundary: Vec<V3> = Vec::new();
        for bid in bound_ids {
            let Some(b) = self.file.record(bid) else {
                continue;
            };
            if b.parts.len() != 1 || b.parts[0].1.len() < 3 {
                continue;
            }
            let Some(lid) = b.parts[0].1[1].as_ref_id() else {
                continue;
            };
            let bound_orient = b.parts[0].1[2].as_bool().unwrap_or(true);
            let Some(l) = self.file.record(lid) else {
                continue;
            };
            if l.parts.len() != 1 {
                continue;
            }
            let (ref l_name, ref la) = l.parts[0];
            let mut es: Vec<CadEdge> = Vec::new();
            match l_name.as_str() {
                "EDGE_LOOP" => {
                    let oids = if la.len() >= 2 {
                        la[1].refs()
                    } else {
                        Vec::new()
                    };
                    for oid in oids {
                        let Some(or_rec) = self.file.record(oid) else {
                            self.model.skip("STEP edge without usable geometry");
                            continue;
                        };
                        let Some(oa) = or_rec.args("ORIENTED_EDGE") else {
                            self.model.skip("STEP edge without usable geometry");
                            continue;
                        };
                        if oa.len() < 5 {
                            self.model.skip("STEP edge without usable geometry");
                            continue;
                        }
                        let Some(eid) = oa[3].as_ref_id() else {
                            self.model.skip("STEP edge without usable geometry");
                            continue;
                        };
                        let along = oa[4].as_bool().unwrap_or(true);
                        let Some(g) = self.edge(eid) else {
                            self.model.skip("STEP edge without usable geometry");
                            continue;
                        };
                        let mut used: Vec<CadEdge> = g
                            .pieces
                            .iter()
                            .map(|pc| {
                                let mut ce = CadEdge::new(EdgeGeometry::XyzCurve(pc.curve.clone()));
                                ce.t0 = Some(pc.t0);
                                ce.t1 = Some(pc.t1);
                                ce.reversed = !along;
                                ce.edge_key = Some(eid);
                                ce
                            })
                            .collect();
                        if used.is_empty() {
                            continue;
                        }
                        used[0].start_vertex = g.start;
                        if let Some(last) = used.last_mut() {
                            last.end_vertex = g.end;
                        }
                        if !along {
                            used.reverse();
                        }
                        es.extend(used);
                        boundary.extend(Self::samples(&g.pieces));
                    }
                }
                "POLY_LOOP" => {
                    let pids = if la.len() >= 2 {
                        la[1].refs()
                    } else {
                        Vec::new()
                    };
                    let mut pts: Vec<V3> = Vec::new();
                    for pid in pids {
                        if let Some(p) = self.point(pid)
                            && pts.last().is_none_or(|&last| last != p)
                        {
                            pts.push(p);
                        }
                    }
                    if pts.len() >= 3 {
                        boundary.extend_from_slice(&pts);
                        if pts[pts.len() - 1] != pts[0] {
                            let first = pts[0];
                            pts.push(first);
                        }
                        es.push(CadEdge::new(EdgeGeometry::XyzPoints(pts)));
                    }
                }
                "VERTEX_LOOP" => {
                    // A single point (an apex, or the mark on an otherwise unbounded sphere): no boundary.
                }
                _ => {
                    self.model.skip(format!("STEP {l_name} as a face bound"));
                }
            }
            if !bound_orient {
                es.reverse();
                for e in &mut es {
                    e.reversed = !e.reversed;
                }
            }
            if !es.is_empty() {
                loops.push(es);
            }
        }

        let s = self.surface(sid, &boundary, 0)?;
        let mut f = CadFace::new(s);
        f.loops = loops;
        f.flip = same == reversed;
        f.name = face_name;
        f.oriented = oriented;
        f.source_id = id;
        // The loops run counter-clockwise about the face normal, which is the surface normal or its opposite.
        f.trim_side = if same {
            TrimSide::LeftInUv
        } else {
            TrimSide::RightInUv
        };
        f.layer = self.layer_of.get(&id).copied().unwrap_or(-1);
        Some(f)
    }

    fn shell(&mut self, id: i64, reversed: bool, in_solid: bool, depth: usize) -> Vec<CadFace> {
        let Some(r) = self.file.record(id) else {
            return Vec::new();
        };
        if r.parts.len() != 1 {
            return Vec::new();
        }
        let (ref r_name, ref a) = r.parts[0];
        match r_name.as_str() {
            "ORIENTED_CLOSED_SHELL" | "ORIENTED_OPEN_SHELL" => {
                if depth >= Self::MAX_WRAPPER_DEPTH || a.len() < 4 {
                    return Vec::new();
                }
                let Some(inner) = a[2].as_ref_id() else {
                    return Vec::new();
                };
                let orient = a[3].as_bool().unwrap_or(true);
                self.shell(inner, reversed != !orient, in_solid, depth + 1)
            }
            "CLOSED_SHELL" | "OPEN_SHELL" => {
                if a.len() < 2 {
                    return Vec::new();
                }
                let fids = a[1].refs();
                let is_closed = r_name == "CLOSED_SHELL";
                let shell_layer = self.layer_of.get(&id).copied().unwrap_or(-1);
                let mut out: Vec<CadFace> = Vec::new();
                for fid in fids {
                    // Only the closed shell of a solid promises normals that point out of the material.
                    let Some(mut f) = self.face(fid, reversed, in_solid && is_closed, 0) else {
                        continue;
                    };
                    if f.layer < 0 {
                        f.layer = shell_layer;
                    }
                    out.push(f);
                }
                out
            }
            _ => Vec::new(),
        }
    }

    /// Faces of one representation item in its own coordinates; `None` when it is not geometry.
    fn faces_of_item(&mut self, id: i64) -> Option<Vec<CadFace>> {
        if let Some(c) = self.item_cache.get(&id) {
            return Some(c.clone());
        }
        let r = self.file.record(id)?;
        if r.parts.len() != 1 {
            return None;
        }
        let (ref r_name, ref a) = r.parts[0];
        let own = a.first().and_then(StepValue::as_str).unwrap_or("").to_string();
        let mut out: Vec<CadFace> = Vec::new();
        match r_name.as_str() {
            "MANIFOLD_SOLID_BREP" | "FACETED_BREP" => {
                if a.len() < 2 {
                    return None;
                }
                let sid = a[1].as_ref_id()?;
                out = self.shell(sid, false, true, 0);
            }
            "BREP_WITH_VOIDS" => {
                if a.len() < 3 {
                    return None;
                }
                let sid = a[1].as_ref_id()?;
                let vids = a[2].refs();
                out = self.shell(sid, false, true, 0);
                // Void shells are listed oriented, so their normals already leave the material.
                for vid in vids {
                    out.extend(self.shell(vid, false, true, 0));
                }
            }
            "SHELL_BASED_SURFACE_MODEL" => {
                if a.len() < 2 {
                    return None;
                }
                for sid in a[1].refs() {
                    out.extend(self.shell(sid, false, false, 0));
                }
            }
            "CLOSED_SHELL" | "OPEN_SHELL" | "ORIENTED_CLOSED_SHELL" => {
                out = self.shell(id, false, false, 0);
            }
            "ADVANCED_FACE" | "FACE_SURFACE" => {
                if let Some(f) = self.face(id, false, false, 0) {
                    out.push(f);
                }
            }
            "GEOMETRIC_SET" | "GEOMETRIC_CURVE_SET" => {
                if a.len() < 2 {
                    return None;
                }
                for eid in a[1].refs() {
                    let Some(e) = self.file.record(eid) else {
                        continue;
                    };
                    // Only surfaces that are bounded by themselves can stand alone.
                    if e.has("B_SPLINE_SURFACE")
                        || Self::is_spline_surface_name(e.name())
                        || e.name() == "SPHERICAL_SURFACE"
                        || e.name() == "TOROIDAL_SURFACE"
                    {
                        if let Some(s) = self.surface(eid, &[], 0) {
                            let mut f = CadFace::new(s);
                            f.source_id = eid;
                            out.push(f);
                        }
                    } else if e.name().ends_with("SURFACE") {
                        self.model
                            .skip(format!("STEP {} in a geometric set", e.name()));
                    }
                }
            }
            _ => return None,
        }

        let item_layer = self.layer_of.get(&id).copied().unwrap_or(-1);
        for f in &mut out {
            if f.layer < 0 {
                f.layer = item_layer;
            }
            if f.name.is_empty() {
                f.name.clone_from(&own);
            }
        }
        self.item_cache.insert(id, out.clone());
        Some(out)
    }

    fn emit(&mut self, id: i64, transform: Affine, product: &str) {
        let Some(local) = self.faces_of_item(id) else {
            return;
        };
        self.emitted.insert(id);
        if local.is_empty() {
            return;
        }
        let body = if Self::is_body_type(self.file.type_of(id)) {
            let b = self.next_body;
            self.next_body += 1;
            b
        } else {
            -1
        };
        for f in local {
            let mut g = f.transformed(transform);
            g.body = body;
            if g.name.is_empty() || g.name == "NONE" {
                g.name = product.to_string();
            }
            self.model.add_face(g);
        }
    }

    // MARK: Structure

    fn find(parent_of: &HashMap<i64, i64>, mut x: i64) -> i64 {
        while let Some(&p) = parent_of.get(&x) {
            if p == x {
                break;
            }
            x = p;
        }
        x
    }

    fn scaled_frame(
        &mut self,
        frame_id: i64,
        rep: i64,
        reps: &HashMap<i64, Representation>,
        file_length: f64,
    ) -> Option<Affine> {
        let mut f = self.frame(frame_id)?;
        let rep_len = reps
            .get(&rep)
            .and_then(|r| r.length)
            .unwrap_or(file_length);
        f.origin = f.origin * (rep_len / file_length);
        Some(f.affine())
    }

    fn place(&mut self, g: i64, transform: Affine, depth: usize, ctx: &mut PlaceContext<'_>) {
        if depth >= 64 || ctx.visiting.contains(&g) {
            return;
        }
        if ctx.placements >= Self::MAX_PLACEMENTS || self.model.is_full() {
            self.model.skip(format!(
                "STEP component placement beyond the limit of {} placements or {} faces",
                Self::MAX_PLACEMENTS,
                CadModel::MAX_FACES
            ));
            return;
        }
        ctx.placements += 1;
        ctx.visiting.insert(g);
        let product = ctx.product_of_rep.get(&g).map_or("", String::as_str);
        let mut seen: HashSet<i64> = HashSet::new();
        if let Some(group_reps) = ctx.groups.get(&g) {
            for &rep in group_reps {
                let rep_info = ctx.reps.get(&rep);
                self.angle = rep_info
                    .and_then(|r| r.angle)
                    .or(ctx.default_angle)
                    .unwrap_or(1.0);
                let k = rep_info
                    .and_then(|r| r.length)
                    .unwrap_or(ctx.file_length)
                    / ctx.file_length;
                let t = if k == 1.0 {
                    transform
                } else {
                    transform.composed(Affine::scale(k))
                };
                if let Some(items) = rep_info.map(|r| &r.items) {
                    for &item in items {
                        if seen.insert(item) {
                            self.emit(item, t, product);
                        }
                    }
                }
            }
        }
        if let Some(child_placements) = ctx.children.get(&g) {
            for p in child_placements {
                let to = self.scaled_frame(p.parent_frame, p.parent_rep, ctx.reps, ctx.file_length);
                let from =
                    self.scaled_frame(p.child_frame, p.child_rep, ctx.reps, ctx.file_length);
                let (Some(to), Some(from)) = (to, from) else {
                    self.model.warn(
                        "a STEP component placement could not be read; the component was left out",
                    );
                    continue;
                };
                let Some(back) = from.inverse() else {
                    self.model.warn(
                        "a STEP component placement could not be read; the component was left out",
                    );
                    continue;
                };
                let next_group = Self::find(ctx.parent_of, p.child);
                self.place(
                    next_group,
                    transform.composed(to).composed(back),
                    depth + 1,
                    ctx,
                );
            }
        }
        ctx.visiting.remove(&g);
    }

    fn build(&mut self) {
        // Layers.
        let layer_ids = self.file.ids_of("PRESENTATION_LAYER_ASSIGNMENT").to_vec();
        for id in layer_ids {
            let Some(rec) = self.file.record(id) else {
                continue;
            };
            let Some((_, a)) = rec.parts.first() else {
                continue;
            };
            if a.len() < 3 {
                continue;
            }
            let layer_name = a[0].as_str().unwrap_or("").to_string();
            let refs = a[2].refs();
            self.model.layers.push(layer_name);
            let layer_idx = (self.model.layers.len() - 1) as i32;
            for item in refs {
                let mut target = item;
                if self.file.type_of(item).ends_with("STYLED_ITEM")
                    && let Some(srec) = self.file.record(item)
                    && let Some((_, sa)) = srec.parts.first()
                    && sa.len() >= 3
                    && let Some(t) = sa[2].as_ref_id()
                {
                    target = t;
                }
                self.layer_of.insert(target, layer_idx);
            }
        }

        // Representations and their units.
        let mut reps: HashMap<i64, Representation> = HashMap::new();
        let mut rep_order: Vec<i64> = Vec::new();
        let mut context_units: HashMap<i64, (Option<f64>, Option<f64>)> = HashMap::new();

        let mut add_rep = |this: &mut Self, id: i64, a: &[StepValue]| {
            if a.len() < 3 || reps.contains_key(&id) {
                return;
            }
            let mut u = (None, None);
            if let Some(cid) = a[2].as_ref_id() {
                if let Some(&known) = context_units.get(&cid) {
                    u = known;
                } else {
                    u = this.units_of_context(cid);
                    context_units.insert(cid, u);
                }
            }
            reps.insert(
                id,
                Representation {
                    items: a[1].refs(),
                    length: u.0,
                    angle: u.1,
                },
            );
            rep_order.push(id);
        };

        let shape_rep_types: Vec<String> = self
            .file
            .types()
            .iter()
            .filter(|t| t.as_str() == "SHAPE_REPRESENTATION" || t.ends_with("_SHAPE_REPRESENTATION"))
            .cloned()
            .collect();
        for t in shape_rep_types {
            let ids = self.file.ids_of(&t).to_vec();
            for id in ids {
                if let Some(rec) = self.file.record(id)
                    && let Some((_, a)) = rec.parts.first()
                {
                    add_rep(self, id, a);
                }
            }
        }

        let mut relations: Vec<(i64, i64, i64, Option<i64>)> = Vec::new();
        let complex_ids = self.file.complex_ids().to_vec();
        for id in complex_ids {
            let Some(r) = self.file.record(id) else {
                continue;
            };
            if let Some(a) = r.args("REPRESENTATION")
                && r.parts
                    .iter()
                    .any(|(name, _)| name.ends_with("SHAPE_REPRESENTATION"))
            {
                add_rep(self, id, a);
            }
            if let Some(a) = r.args("REPRESENTATION_RELATIONSHIP")
                && a.len() >= 4
                && let (Some(r1), Some(r2)) = (a[2].as_ref_id(), a[3].as_ref_id())
            {
                let op = r
                    .args("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")
                    .and_then(|ta| ta.first())
                    .and_then(StepValue::as_ref_id);
                relations.push((id, r1, r2, op));
            }
        }

        for t in [
            "SHAPE_REPRESENTATION_RELATIONSHIP",
            "REPRESENTATION_RELATIONSHIP",
            "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION",
        ] {
            let ids = self.file.ids_of(t).to_vec();
            for id in ids {
                let Some(rec) = self.file.record(id) else {
                    continue;
                };
                let Some((_, a)) = rec.parts.first() else {
                    continue;
                };
                if a.len() < 4 {
                    continue;
                }
                let (Some(r1), Some(r2)) = (a[2].as_ref_id(), a[3].as_ref_id()) else {
                    continue;
                };
                let op = if a.len() >= 5 { a[4].as_ref_id() } else { None };
                relations.push((id, r1, r2, op));
            }
        }

        // Representations related without a transformation describe the same shape in the same frame.
        let mut parent_of: HashMap<i64, i64> = HashMap::new();
        for &(_, rep1, rep2, op) in &relations {
            if op.is_none() {
                let a = Self::find(&parent_of, rep1);
                let b = Self::find(&parent_of, rep2);
                if a != b {
                    parent_of.insert(a.max(b), a.min(b));
                }
            }
        }

        // Which side of a placement is the component: the assembly structure says, when it is there.
        let mut rep_of_definition: HashMap<i64, i64> = HashMap::new();
        let mut product_of_rep: HashMap<i64, String> = HashMap::new();
        let sdr_ids = self.file.ids_of("SHAPE_DEFINITION_REPRESENTATION").to_vec();
        for id in sdr_ids {
            let Some(rec) = self.file.record(id) else {
                continue;
            };
            let Some((_, a)) = rec.parts.first() else {
                continue;
            };
            if a.len() < 2 {
                continue;
            }
            let (Some(pds), Some(rep)) = (a[0].as_ref_id(), a[1].as_ref_id()) else {
                continue;
            };
            let Some(pds_rec) = self.file.record(pds) else {
                continue;
            };
            let Some((_, pa)) = pds_rec.parts.first() else {
                continue;
            };
            if pa.len() < 3 {
                continue;
            }
            let Some(def) = pa[2].as_ref_id() else {
                continue;
            };
            rep_of_definition.insert(def, rep);

            // PRODUCT_DEFINITION -> formation -> product name.
            if let Some(def_rec) = self.file.record(def)
                && let Some(da) = def_rec.args("PRODUCT_DEFINITION")
                && da.len() >= 3
                && let Some(fid) = da[2].as_ref_id()
                && let Some(f_rec) = self.file.record(fid)
                && let Some((_, fa)) = f_rec.parts.first()
                && fa.len() >= 3
                && let Some(pid) = fa[2].as_ref_id()
                && let Some(prod_rec) = self.file.record(pid)
                && let Some(pr) = prod_rec.args("PRODUCT")
                && pr.len() >= 2
            {
                let name = pr[1].as_str().unwrap_or("");
                let chosen = if name.is_empty() {
                    pr[0].as_str().unwrap_or("").to_string()
                } else {
                    name.to_string()
                };
                product_of_rep.insert(Self::find(&parent_of, rep), chosen);
            }
        }

        let mut child_of_relation: HashMap<i64, i64> = HashMap::new();
        let cdsr_ids = self
            .file
            .ids_of("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")
            .to_vec();
        for id in cdsr_ids {
            let Some(rec) = self.file.record(id) else {
                continue;
            };
            let Some((_, a)) = rec.parts.first() else {
                continue;
            };
            if a.len() < 2 {
                continue;
            }
            let (Some(rel), Some(pds)) = (a[0].as_ref_id(), a[1].as_ref_id()) else {
                continue;
            };
            let Some(pds_rec) = self.file.record(pds) else {
                continue;
            };
            let Some((_, pa)) = pds_rec.parts.first() else {
                continue;
            };
            if pa.len() < 3 {
                continue;
            }
            let Some(nauo) = pa[2].as_ref_id() else {
                continue;
            };
            let Some(nauo_rec) = self.file.record(nauo) else {
                continue;
            };
            let Some(na) = nauo_rec.args("NEXT_ASSEMBLY_USAGE_OCCURRENCE") else {
                continue;
            };
            if na.len() < 5 {
                continue;
            }
            let Some(related) = na[4].as_ref_id() else {
                continue;
            };
            let Some(&rep) = rep_of_definition.get(&related) else {
                continue;
            };
            child_of_relation.insert(rel, Self::find(&parent_of, rep));
        }

        let mut children: HashMap<i64, Vec<Placement>> = HashMap::new();
        let mut is_child: HashSet<i64> = HashSet::new();
        let mut link = |parent: i64, p: Placement| {
            let g = Self::find(&parent_of, parent);
            let c = Self::find(&parent_of, p.child);
            if g != c {
                children.entry(g).or_default().push(p);
                is_child.insert(c);
            }
        };

        for &(rel_id, rep1, rep2, op_opt) in &relations {
            let Some(op) = op_opt else {
                continue;
            };
            let idt = self.file.record(op).and_then(|op_rec| {
                let oa = op_rec.args("ITEM_DEFINED_TRANSFORMATION")?;
                if oa.len() < 4 {
                    return None;
                }
                Some((oa[2].as_ref_id()?, oa[3].as_ref_id()?))
            });
            let Some((i1, i2)) = idt else {
                let op_type = self.file.type_of(op).to_string();
                self.model.skip(format!("STEP {op_type} placement"));
                continue;
            };
            // By default the first representation is the component and the second the assembly.
            let g1 = Self::find(&parent_of, rep1);
            let g2 = Self::find(&parent_of, rep2);
            if child_of_relation.get(&rel_id) == Some(&g2) && g1 != g2 {
                link(
                    rep1,
                    Placement {
                        child: rep2,
                        parent_frame: i1,
                        child_frame: i2,
                        parent_rep: rep1,
                        child_rep: rep2,
                    },
                );
            } else {
                link(
                    rep2,
                    Placement {
                        child: rep1,
                        parent_frame: i2,
                        child_frame: i1,
                        parent_rep: rep2,
                        child_rep: rep1,
                    },
                );
            }
        }

        for &rep in &rep_order {
            let items = reps
                .get(&rep)
                .map(|r| r.items.clone())
                .unwrap_or_default();
            for item in items {
                if self.file.type_of(item) != "MAPPED_ITEM" {
                    continue;
                }
                let Some(item_rec) = self.file.record(item) else {
                    continue;
                };
                let Some((_, a)) = item_rec.parts.first() else {
                    continue;
                };
                if a.len() < 3 {
                    continue;
                }
                let (Some(map), Some(target)) = (a[1].as_ref_id(), a[2].as_ref_id()) else {
                    continue;
                };
                let Some(map_rec) = self.file.record(map) else {
                    continue;
                };
                let Some(ma) = map_rec.args("REPRESENTATION_MAP") else {
                    continue;
                };
                if ma.len() < 2 {
                    continue;
                }
                let (Some(origin), Some(mapped)) = (ma[0].as_ref_id(), ma[1].as_ref_id()) else {
                    continue;
                };
                link(
                    rep,
                    Placement {
                        child: mapped,
                        parent_frame: target,
                        child_frame: origin,
                        parent_rep: rep,
                        child_rep: mapped,
                    },
                );
            }
        }

        let mut groups: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut group_order: Vec<i64> = Vec::new();
        for &rep in &rep_order {
            let g = Self::find(&parent_of, rep);
            if !groups.contains_key(&g) {
                group_order.push(g);
            }
            groups.entry(g).or_default().push(rep);
        }

        // The file's unit is the unit of the first top-level shape.
        let mut roots: Vec<i64> = group_order
            .iter()
            .copied()
            .filter(|g| !is_child.contains(g))
            .collect();
        if roots.is_empty() {
            roots.clone_from(&group_order);
        }
        let mut root_length: Option<f64> = None;
        let mut default_angle: Option<f64> = None;
        for &g in roots.iter().chain(group_order.iter()) {
            if let Some(group_reps) = groups.get(&g) {
                for &rep in group_reps {
                    if root_length.is_none() {
                        root_length = reps.get(&rep).and_then(|r| r.length);
                    }
                    if default_angle.is_none() {
                        default_angle = reps.get(&rep).and_then(|r| r.angle);
                    }
                }
            }
        }
        if root_length.is_none() {
            self.model
                .warn("the STEP file names no length unit; assuming millimetres");
        }
        let file_length = root_length.unwrap_or(1e-3);
        self.model.unit_scale = file_length;
        self.model.unit_name = "unit".to_string();
        for (name, size) in [
            ("mm", 1e-3),
            ("cm", 1e-2),
            ("m", 1.0),
            ("in", 0.0254),
            ("ft", 0.3048),
            ("um", 1e-6),
            ("km", 1e3),
        ] {
            if (file_length - size).abs() <= 1e-9 * size {
                self.model.unit_name = name.to_string();
            }
        }

        {
            let mut ctx = PlaceContext {
                reps: &reps,
                groups: &groups,
                children: &children,
                product_of_rep: &product_of_rep,
                parent_of: &parent_of,
                file_length,
                default_angle,
                visiting: HashSet::new(),
                placements: 0,
            };
            for &g in &roots {
                self.place(g, Affine::IDENTITY, 0, &mut ctx);
            }
        }

        // Geometry that no shape representation lists, in file coordinates.
        self.angle = default_angle.unwrap_or(1.0);
        let mut nested: HashSet<i64> = HashSet::new();
        for t in ["MANIFOLD_SOLID_BREP", "FACETED_BREP", "BREP_WITH_VOIDS"] {
            let ids = self.file.ids_of(t).to_vec();
            for id in ids {
                let Some(rec) = self.file.record(id) else {
                    continue;
                };
                let Some((_, a)) = rec.parts.first() else {
                    continue;
                };
                if a.len() < 2 {
                    continue;
                }
                if let Some(s) = a[1].as_ref_id() {
                    nested.insert(s);
                }
                if a.len() >= 3 {
                    nested.extend(a[2].refs());
                }
            }
        }
        {
            let ids = self.file.ids_of("SHELL_BASED_SURFACE_MODEL").to_vec();
            for id in ids {
                if let Some(rec) = self.file.record(id)
                    && let Some((_, a)) = rec.parts.first()
                    && a.len() >= 2
                {
                    nested.extend(a[1].refs());
                }
            }
        }
        for t in ["ORIENTED_CLOSED_SHELL", "ORIENTED_OPEN_SHELL", "ORIENTED_FACE"] {
            let ids = self.file.ids_of(t).to_vec();
            for id in ids {
                if let Some(rec) = self.file.record(id)
                    && let Some((_, a)) = rec.parts.first()
                    && a.len() >= 3
                    && let Some(s) = a[2].as_ref_id()
                {
                    nested.insert(s);
                }
            }
        }
        for t in ["CLOSED_SHELL", "OPEN_SHELL"] {
            let ids = self.file.ids_of(t).to_vec();
            for id in ids {
                if let Some(rec) = self.file.record(id)
                    && let Some((_, a)) = rec.parts.first()
                    && a.len() >= 2
                {
                    nested.extend(a[1].refs());
                }
            }
        }

        let mut strays = 0usize;
        for t in [
            "MANIFOLD_SOLID_BREP",
            "FACETED_BREP",
            "BREP_WITH_VOIDS",
            "SHELL_BASED_SURFACE_MODEL",
            "CLOSED_SHELL",
            "OPEN_SHELL",
            "ADVANCED_FACE",
            "FACE_SURFACE",
        ] {
            let ids = self.file.ids_of(t).to_vec();
            for id in ids {
                if !self.emitted.contains(&id) && !nested.contains(&id) {
                    let before = self.model.faces.len();
                    self.emit(id, Affine::IDENTITY, "");
                    if self.model.faces.len() > before {
                        strays += 1;
                    }
                }
            }
        }
        if strays > 0 && !group_order.is_empty() {
            self.model.warn(format!(
                "{strays} STEP shape(s) outside any shape representation were read in file coordinates"
            ));
        }

        let tess_types: Vec<(String, usize)> = self
            .file
            .types()
            .iter()
            .filter(|t| t.starts_with("TESSELLATED_") || t.contains("TRIANGULATED_"))
            .map(|t| (t.clone(), self.file.ids_of(t).len()))
            .collect();
        for (t, count) in tess_types {
            for _ in 0..count {
                self.model
                    .skip(format!("STEP {t} (tessellated geometry)"));
            }
        }
        if self.model.faces.is_empty() {
            self.model.warn("no surfaces found in the STEP file");
        }
    }
}

//! Rhino 3DM reader (openNURBS archive versions 2 to 8).
//!
//! Reads breps (surfaces and polysurfaces), untrimmed surfaces, extrusions, meshes, and block
//! instances from the object table, with their names, layers, and the model unit. Like the STEP
//! reader, trim loops are built from the 3D edge curves, so an edge shared by two faces samples to
//! the same points on both. Hidden objects and objects on hidden layers are left out.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::analytic::Analytic;
use crate::math::{Affine, Frame, V3, cross, length, normalize};
use crate::model::{
    CadEdge, CadFace, CadFormat, CadMesh, CadModel, EdgeGeometry, Triangle, TrimSide,
};
use crate::nurbs::{Bspline, CadError, NurbsCurve, NurbsSurface};
use crate::rhino_3dm_archive::{Header, Rhino3dmArchive, Rhino3dmCode, Rhino3dmUuid};

const MAGIC: &[u8] = b"3D Geometry File Format ";

pub fn read(data: &[u8]) -> Result<CadModel, CadError> {
    if data.len() < 32 || &data[..MAGIC.len()] != MAGIC {
        return Err(CadError::Malformed("not a 3DM file".to_string()));
    }
    let raw_version = String::from_utf8_lossy(&data[MAGIC.len()..32]);
    let text = raw_version.trim_matches(|c: char| c.is_whitespace() && c != '\n' && c != '\r');
    let version = text
        .parse::<i64>()
        .map_err(|_| CadError::Malformed(format!("3DM: unreadable version '{text}'")))?;
    if version < 2 {
        return Err(CadError::UnsupportedFormat(
            "3DM version 1 files (Rhino 1): re-save from a later Rhino".to_string(),
        ));
    }

    let mut a = Rhino3dmArchive::new(data, 32, version);
    let mut scene = Scene::default();
    if let Err(err) = read_tables(&mut a, &mut scene) {
        // Keep what was read from a truncated or damaged file, if anything.
        if scene.items.is_empty() {
            return Err(err);
        }
        scene.damage = Some(err.to_string());
    }
    Ok(scene.model())
}

// MARK: Tables

fn read_tables(a: &mut Rhino3dmArchive<'_>, scene: &mut Scene) -> Result<(), CadError> {
    while a.remaining() >= 8 {
        let done = a.chunk(|a, h| {
            match h.code {
                Rhino3dmCode::END_OF_FILE => return Ok(true),
                Rhino3dmCode::PROPERTIES_TABLE => {
                    records(a, |a, h| {
                        if h.code == Rhino3dmCode::OPEN_NURBS_VERSION {
                            if let Ok(v) = u32::try_from(h.value)
                                && v > 0
                            {
                                a.writer = v;
                            }
                        }
                        Ok(())
                    })?;
                }
                Rhino3dmCode::SETTINGS_TABLE => {
                    records(a, |a, h| {
                        if h.code == Rhino3dmCode::UNITS_AND_TOLERANCES {
                            scene.unit = units(a)?;
                        }
                        Ok(())
                    })?;
                }
                Rhino3dmCode::LAYER_TABLE => {
                    records(a, |a, h| {
                        if h.code != Rhino3dmCode::LAYER_RECORD {
                            return Ok(());
                        }
                        if let Ok(l) = a.object(layer) {
                            scene.layers.insert(l.index, l);
                        }
                        Ok(())
                    })?;
                }
                Rhino3dmCode::INSTANCE_DEFINITION_TABLE => {
                    records(a, |a, h| {
                        if h.code != Rhino3dmCode::INSTANCE_DEFINITION_RECORD {
                            return Ok(());
                        }
                        if let Ok((id, members)) = a.object(instance_definition) {
                            scene.definitions.insert(id, members);
                        }
                        Ok(())
                    })?;
                }
                Rhino3dmCode::OBJECT_TABLE => {
                    records(a, |a, h| {
                        if h.code != Rhino3dmCode::OBJECT_RECORD {
                            return Ok(());
                        }
                        let item = object_record(a)?;
                        scene.add(item);
                        Ok(())
                    })?;
                }
                _ => {}
            }
            Ok(false)
        })?;
        if done {
            break;
        }
    }
    Ok(())
}

fn records(
    a: &mut Rhino3dmArchive<'_>,
    mut body: impl FnMut(&mut Rhino3dmArchive<'_>, Header) -> Result<(), CadError>,
) -> Result<(), CadError> {
    while a.remaining() >= 8 {
        let done = a.chunk(|a, h| {
            if h.code == Rhino3dmCode::END_OF_TABLE {
                return Ok(true);
            }
            body(a, h)?;
            Ok(false)
        })?;
        if done {
            break;
        }
    }
    Ok(())
}

fn units(a: &mut Rhino3dmArchive<'_>) -> Result<(f64, String), CadError> {
    let v = a.i32()?;
    if !(100..200).contains(&v) {
        return Ok((1e-3, "mm".to_string()));
    }
    let system = a.i32()?;
    a.skip(24)?;
    let mut custom = 1.0;
    let mut custom_name = String::new();
    if v >= 101 {
        a.skip(8)?;
    }
    if v >= 102 {
        custom = a.f64()?;
        custom_name = a.string()?;
    }
    let (scale, name) = match system {
        1 => (1e-6, "um".to_string()),
        2 => (1e-3, "mm".to_string()),
        3 => (1e-2, "cm".to_string()),
        4 => (1.0, "m".to_string()),
        5 => (1e3, "km".to_string()),
        6 => (2.54e-8, "uin".to_string()),
        7 => (2.54e-5, "mil".to_string()),
        8 => (0.0254, "in".to_string()),
        9 => (0.3048, "ft".to_string()),
        10 => (1609.344, "mi".to_string()),
        11 => (
            if custom > 0.0 && custom.is_finite() {
                custom
            } else {
                1.0
            },
            if custom_name.is_empty() {
                "custom".to_string()
            } else {
                custom_name
            },
        ),
        12 => (1e-10, "angstrom".to_string()),
        13 => (1e-9, "nm".to_string()),
        14 => (0.1, "dm".to_string()),
        15 => (10.0, "dam".to_string()),
        16 => (100.0, "hm".to_string()),
        17 => (1e6, "Mm".to_string()),
        18 => (1e9, "Gm".to_string()),
        19 => (0.9144, "yd".to_string()),
        20 => (0.0254 / 72.0, "pt".to_string()),
        21 => (0.0254 / 6.0, "pica".to_string()),
        22 => (1852.0, "nmi".to_string()),
        23 => (1.4959787e11, "au".to_string()),
        24 => (9.4607304725808e15, "ly".to_string()),
        25 => (3.08567758e16, "pc".to_string()),
        _ => (1.0, "unitless".to_string()),
    };
    Ok((scale, name))
}

struct Layer {
    index: i32,
    name: String,
    visible: bool,
}

fn layer(a: &mut Rhino3dmArchive<'_>, id: Rhino3dmUuid) -> Result<Layer, CadError> {
    if id != Class::LAYER {
        return Err(CadError::Malformed(
            "3DM: layer record holds another class".to_string(),
        ));
    }
    let (major, minor) = a.class_version()?;
    if major != 1 {
        return Err(CadError::UnsupportedFormat(format!(
            "3DM layer version {major}"
        )));
    }
    let mode = a.i32()?;
    let index = a.i32()?;
    // IGES level, material, obsolete, colour, obsolete line style.
    a.skip(4 + 4 + 4 + 4 + 2 + 2 + 8 + 8)?;
    let name = a.string()?;
    let mut visible = mode != 1;
    if minor >= 1 {
        visible = a.bool()?;
    }
    Ok(Layer {
        index,
        name,
        visible,
    })
}

fn instance_definition(
    a: &mut Rhino3dmArchive<'_>,
    id: Rhino3dmUuid,
) -> Result<(Rhino3dmUuid, Vec<Rhino3dmUuid>), CadError> {
    if id != Class::INSTANCE_DEFINITION {
        return Err(CadError::Malformed(
            "3DM: block record holds another class".to_string(),
        ));
    }
    let mut legacy = a.version <= 50 || (a.version == 60 && a.writer <= 2_348_834_153);
    if !legacy && a.version == 60 {
        let mut peek = *a;
        legacy = peek.header()?.code != Rhino3dmCode::ANONYMOUS;
    }
    if legacy {
        let (major, _) = a.class_version()?;
        if major != 1 {
            return Err(CadError::UnsupportedFormat(format!(
                "3DM block version {major}"
            )));
        }
        let def_id = a.uuid()?;
        let members = a.uuid_array()?;
        return Ok((def_id, members));
    }
    a.versioned_chunk(Rhino3dmCode::ANONYMOUS, |a, major, _| {
        if major != 1 {
            return Err(CadError::UnsupportedFormat(format!(
                "3DM block version {major}"
            )));
        }
        let mut def_id = Rhino3dmUuid::NIL;
        a.versioned_chunk(Rhino3dmCode::MODEL_ATTRIBUTES, |a, major, _| {
            if major != 1 {
                return Err(CadError::UnsupportedFormat(format!(
                    "3DM component attributes version {major}"
                )));
            }
            if a.u8()? == 1 {
                a.skip(12)?; // model serial numbers
            }
            if a.u8()? == 1 {
                def_id = a.uuid()?;
            }
            Ok(())
        })?;
        a.skip(4)?; // update type
        a.skip_chunk()?; // unit system
        let _ = a.string()?;
        let _ = a.string()?;
        let _ = a.string()?;
        a.skip(48)?;
        let members = if a.bool()? {
            a.uuid_array()?
        } else {
            Vec::new()
        };
        Ok((def_id, members))
    })
}

// MARK: Object records

struct Item {
    object: Object,
    id: Rhino3dmUuid,
    name: String,
    layer: i32,
    /// 0 normal, 1 hidden, 2 locked, 3 member of a block definition.
    mode: i32,
    visible: bool,
}

impl Item {
    fn new(object: Object) -> Self {
        Self {
            object,
            id: Rhino3dmUuid::NIL,
            name: String::new(),
            layer: -1,
            mode: 0,
            visible: true,
        }
    }
}

fn object_record(a: &mut Rhino3dmArchive<'_>) -> Result<Item, CadError> {
    let obj_type = a.chunk(|_, h| {
        if h.code != Rhino3dmCode::OBJECT_TYPE {
            return Err(CadError::Malformed(
                "3DM: object record has no type".to_string(),
            ));
        }
        Ok(h.value)
    })?;
    // Surfaces, breps, meshes, SubDs and extrusions: worth a warning when they cannot be read.
    let is_shape = (obj_type & 0x4004_0038) != 0;
    let mut obj = match a.object(object) {
        Ok(o) => o,
        Err(e) => {
            if is_shape {
                Object::Unreadable(e.to_string())
            } else {
                Object::Other
            }
        }
    };
    if matches!(obj, Object::UnknownClass) && !is_shape {
        obj = Object::Other;
    }
    let mut item = Item::new(obj);
    while a.remaining() >= 8 {
        let done = a.chunk(|a, h| {
            if h.code == Rhino3dmCode::OBJECT_END {
                return Ok(true);
            }
            if h.code == Rhino3dmCode::OBJECT_ATTRIBUTES {
                let _ = attributes(a, &mut item);
            }
            Ok(false)
        })?;
        if done {
            break;
        }
    }
    Ok(item)
}

fn attributes(a: &mut Rhino3dmArchive<'_>, item: &mut Item) -> Result<(), CadError> {
    let (major, minor) = a.class_version()?;
    // openNURBS's own test: archives from early in Rhino 5's development carry version 5, not 50.
    if a.version >= 5 && a.writer_at_least(200_712_190) {
        if major != 2 {
            return Err(CadError::UnsupportedFormat(format!(
                "3DM attributes version {major}"
            )));
        }
        item.id = a.uuid()?;
        item.layer = a.i32()?;
        let mut field = a.u8()?;
        while field != 0 {
            match field {
                1 => item.name = a.string()?,
                2 => {
                    let _ = a.string()?;
                }
                3 | 4 | 6 | 7 | 10 => a.skip(4)?,
                5 => a.skip_chunk()?,
                8 => a.skip(8)?,
                9 => a.skip(1)?,
                11 => item.visible = a.bool()?,
                12 => item.mode = i32::from(a.u8()?),
                _ => return Ok(()),
            }
            field = a.u8()?;
        }
        return Ok(());
    }
    if major != 1 {
        return Err(CadError::UnsupportedFormat(format!(
            "3DM attributes version {major}"
        )));
    }
    item.id = a.uuid()?;
    item.layer = a.i32()?;
    // Material, colour, obsolete line style, wire density.
    a.skip(4 + 4 + 2 + 2 + 8 + 8 + 4)?;
    item.mode = i32::from(a.u8()?);
    a.skip(3)?;
    item.name = a.string()?;
    let _ = a.string()?;
    item.visible = item.mode != 1;
    if minor >= 1 {
        let _ = a.int_array()?;
        if minor >= 2 {
            item.visible = a.bool()?;
        }
    }
    Ok(())
}

// MARK: Geometry classes

struct Class;

impl Class {
    const LAYER: Rhino3dmUuid = Rhino3dmUuid::parse("95809813-E985-11d3-BFE5-0010830122F0");
    const INSTANCE_DEFINITION: Rhino3dmUuid =
        Rhino3dmUuid::parse("26F8BFF6-2618-417f-A158-153D64A94989");
    const INSTANCE_REF: Rhino3dmUuid =
        Rhino3dmUuid::parse("F9CFB638-B9D4-4340-87E3-C56E7865D96A");
    const BREP: Rhino3dmUuid = Rhino3dmUuid::parse("60B5DBC5-E660-11d3-BFE4-0010830122F0");
    const MESH: Rhino3dmUuid = Rhino3dmUuid::parse("4ED7D4E4-E947-11d3-BFE5-0010830122F0");
    const SUB_D: Rhino3dmUuid = Rhino3dmUuid::parse("F09BA4D9-455B-42C3-BA3B-E6CCACEF853B");
    const EXTRUSION: Rhino3dmUuid =
        Rhino3dmUuid::parse("36F53175-72B8-4d47-BF1F-B4E6FC24F4B9");
    const NURBS_SURFACE: Rhino3dmUuid =
        Rhino3dmUuid::parse("4ED7D4DE-E947-11d3-BFE5-0010830122F0");
    const PLANE_SURFACE: Rhino3dmUuid =
        Rhino3dmUuid::parse("4ED7D4DF-E947-11d3-BFE5-0010830122F0");
    const REV_SURFACE: Rhino3dmUuid =
        Rhino3dmUuid::parse("A16220D3-163B-11d4-8000-0010830122F0");
    const SUM_SURFACE: Rhino3dmUuid =
        Rhino3dmUuid::parse("C4CD5359-446D-4690-9FF5-29059732472B");
    const NURBS_CURVE: Rhino3dmUuid =
        Rhino3dmUuid::parse("4ED7D4DD-E947-11d3-BFE5-0010830122F0");
    const LINE_CURVE: Rhino3dmUuid =
        Rhino3dmUuid::parse("4ED7D4DB-E947-11d3-BFE5-0010830122F0");
    const ARC_CURVE: Rhino3dmUuid =
        Rhino3dmUuid::parse("CF33BE2A-09B4-11d4-BFFB-0010830122F0");
    const POLYLINE_CURVE: Rhino3dmUuid =
        Rhino3dmUuid::parse("4ED7D4E6-E947-11d3-BFE5-0010830122F0");
    const POLY_CURVE: Rhino3dmUuid =
        Rhino3dmUuid::parse("4ED7D4E0-E947-11d3-BFE5-0010830122F0");

    const ALIAS_BREP_1: Rhino3dmUuid =
        Rhino3dmUuid::parse("F06FC243-A32A-4608-9DD8-A7D2C4CE2A36");
    const ALIAS_BREP_2: Rhino3dmUuid =
        Rhino3dmUuid::parse("0705FDEF-3E2A-11d4-800E-0010830122F0");
    const ALIAS_BREP_3: Rhino3dmUuid =
        Rhino3dmUuid::parse("2D4CFEDB-3E2A-11d4-800E-0010830122F0");
    const ALIAS_NURBS_CURVE_1: Rhino3dmUuid =
        Rhino3dmUuid::parse("5EAF1119-0B51-11d4-BFFE-0010830122F0");
    const ALIAS_NURBS_CURVE_2: Rhino3dmUuid =
        Rhino3dmUuid::parse("76A709D5-1550-11d4-8000-0010830122F0");
    const ALIAS_NURBS_SURFACE_1: Rhino3dmUuid =
        Rhino3dmUuid::parse("4760C817-0BE3-11d4-BFFE-0010830122F0");
    const ALIAS_NURBS_SURFACE_2: Rhino3dmUuid =
        Rhino3dmUuid::parse("FA4FD4B5-1613-11d4-8000-0010830122F0");
    const ALIAS_POLY_CURVE: Rhino3dmUuid =
        Rhino3dmUuid::parse("EF638317-154B-11d4-8000-0010830122F0");
    const ALIAS_REV_SURFACE: Rhino3dmUuid =
        Rhino3dmUuid::parse("0A8401B6-4D34-4b99-8615-1B4E723DC4E5");
    const ALIAS_SUM_SURFACE: Rhino3dmUuid =
        Rhino3dmUuid::parse("665F6331-2A66-4cce-81D0-B5EEBD9B5417");

    /// Rhino itself writes its own subclasses of the openNURBS geometry classes (and older
    /// files use retired ids); all of them store the base class's data.
    #[inline]
    fn resolve(id: Rhino3dmUuid) -> Rhino3dmUuid {
        match id {
            Self::ALIAS_BREP_1 | Self::ALIAS_BREP_2 | Self::ALIAS_BREP_3 => Self::BREP,
            Self::ALIAS_NURBS_CURVE_1 | Self::ALIAS_NURBS_CURVE_2 => Self::NURBS_CURVE,
            Self::ALIAS_NURBS_SURFACE_1 | Self::ALIAS_NURBS_SURFACE_2 => Self::NURBS_SURFACE,
            Self::ALIAS_POLY_CURVE => Self::POLY_CURVE,
            Self::ALIAS_REV_SURFACE => Self::REV_SURFACE,
            Self::ALIAS_SUM_SURFACE => Self::SUM_SURFACE,
            other => other,
        }
    }
}

enum Object {
    Brep(Brep),
    Surface(NurbsSurface),
    Extrusion(Extrusion),
    Mesh(Vec<Triangle>),
    Instance(Rhino3dmUuid, Affine),
    UnknownClass,
    Unreadable(String),
    /// Curves, points, annotations, and the like: nothing to mesh.
    Other,
}

fn object(a: &mut Rhino3dmArchive<'_>, raw_id: Rhino3dmUuid) -> Result<Object, CadError> {
    let id = Class::resolve(raw_id);
    match id {
        Class::BREP => Ok(Object::Brep(brep(a)?)),
        Class::MESH => Ok(Object::Mesh(mesh(a)?)),
        Class::EXTRUSION => Ok(Object::Extrusion(extrusion(a)?)),
        Class::NURBS_SURFACE | Class::PLANE_SURFACE | Class::REV_SURFACE | Class::SUM_SURFACE => {
            Ok(Object::Surface(surface(a, id)?))
        }
        Class::SUB_D => Ok(Object::Unreadable(
            "SubD objects are not supported".to_string(),
        )),
        Class::INSTANCE_REF => {
            let (major, _) = a.class_version()?;
            if major != 1 {
                return Err(CadError::UnsupportedFormat(format!(
                    "3DM block instance version {major}"
                )));
            }
            let definition = a.uuid()?;
            let m = a.doubles(16)?;
            let placement = Affine::new(
                V3::new(m[0], m[1], m[2]),
                V3::new(m[4], m[5], m[6]),
                V3::new(m[8], m[9], m[10]),
                V3::new(m[3], m[7], m[11]),
            );
            if !placement.is_within(Bspline::MAX_MAGNITUDE) {
                return Err(CadError::InvalidGeometry(
                    "3DM: block instance with a transform that is not finite".to_string(),
                ));
            }
            Ok(Object::Instance(definition, placement))
        }
        _ => Ok(Object::UnknownClass),
    }
}

// MARK: Curves

/// A curve in its own parameterization. Arcs stay analytic until a sub-range is asked for,
/// because the file's arc parameter is the angle, which a rational B-spline does not keep.
#[derive(Clone)]
enum Curve {
    Nurbs(NurbsCurve),
    Arc {
        center: V3,
        x: V3,
        y: V3,
        angle: (f64, f64),
        domain: (f64, f64),
        dim: usize,
    },
    Poly(Vec<Curve>, Vec<f64>),
}

impl Curve {
    fn domain(&self) -> (f64, f64) {
        match self {
            Self::Nurbs(c) => c.domain(),
            Self::Arc { domain, .. } => *domain,
            Self::Poly(_, t) => (t[0], t[t.len() - 1]),
        }
    }

    /// B-spline pieces covering `[t0, t1]` in order, each with the part of its own domain to use.
    fn pieces(&self, t0: f64, t1: f64) -> Result<Vec<(NurbsCurve, f64, f64)>, CadError> {
        match self {
            Self::Nurbs(c) => {
                let d = c.domain();
                let lo = if d.0 > t0 { d.0 } else { t0 };
                let hi = if d.1 < t1 { d.1 } else { t1 };
                Ok(vec![(c.clone(), lo, hi)])
            }
            Self::Arc {
                center,
                x,
                y,
                angle,
                domain: d,
                dim,
            } => {
                let at = |t: f64| -> f64 { angle.0 + (angle.1 - angle.0) * (t - d.0) / (d.1 - d.0) };
                let lo = if d.0 > t0 { d.0 } else { t0 };
                let hi = if d.1 < t1 { d.1 } else { t1 };
                let a0 = at(lo);
                let a1 = at(hi);
                if !(a1 > a0) {
                    return Err(CadError::InvalidGeometry(
                        "3DM arc with an empty range".to_string(),
                    ));
                }
                Ok(vec![(
                    Analytic::conic_arc(*center, *x, *y, a0, a1, *dim)?,
                    a0,
                    a1,
                )])
            }
            Self::Poly(segments, t) => {
                let mut out: Vec<(NurbsCurve, f64, f64)> = Vec::new();
                let last = t[t.len() - 1];
                let eps = 1e-12 * t[0].abs().max(last.abs()).max(last - t[0]);
                for (i, s) in segments.iter().enumerate() {
                    let lo = if t[i] > t0 { t[i] } else { t0 };
                    let hi = if t[i + 1] < t1 { t[i + 1] } else { t1 };
                    if !(hi - lo > eps && t[i + 1] > t[i]) {
                        continue;
                    }
                    let d = s.domain();
                    let own =
                        |v: f64| -> f64 { d.0 + (d.1 - d.0) * (v - t[i]) / (t[i + 1] - t[i]) };
                    let sub_lo = if lo <= t[i] { d.0 } else { own(lo) };
                    let sub_hi = if hi >= t[i + 1] { d.1 } else { own(hi) };
                    out.extend(s.pieces(sub_lo, sub_hi)?);
                }
                if out.is_empty() {
                    return Err(CadError::InvalidGeometry(
                        "3DM polycurve range is empty".to_string(),
                    ));
                }
                Ok(out)
            }
        }
    }

    /// The whole curve as one B-spline (parameterization not preserved).
    fn single(&self) -> Result<NurbsCurve, CadError> {
        let d = self.domain();
        let mut parts: Vec<NurbsCurve> = self.pieces(d.0, d.1)?.into_iter().map(|p| p.0).collect();
        if parts.len() == 1 {
            Ok(parts.pop().unwrap())
        } else {
            join(&parts)
        }
    }
}

/// Joins end-to-end curves into one, raising Bezier and polyline pieces to the highest degree.
fn join(parts: &[NurbsCurve]) -> Result<NurbsCurve, CadError> {
    let p = parts.iter().map(|c| c.degree).max().unwrap();
    let mut beziers: Vec<(Vec<V3>, Vec<f64>, Vec<f64>)> = Vec::new();
    for c in parts {
        let n = c.count();
        let clamped = c.knots[0] == c.knots[c.degree] && c.knots[n] == c.knots[n + c.degree];
        if c.degree == p && clamped {
            beziers.push((c.ctrl.clone(), c.weights.clone(), c.knots.clone()));
        } else if c.degree == 1 && !c.is_rational {
            for i in 0..(n - 1) {
                let ctrl: Vec<V3> = (0..=p)
                    .map(|k| c.ctrl[i] + (c.ctrl[i + 1] - c.ctrl[i]) * ((k as f64) / (p as f64)))
                    .collect();
                let mut knots = vec![0.0; p + 1];
                knots.resize(2 * (p + 1), 1.0);
                beziers.push((ctrl, vec![1.0; p + 1], knots));
            }
        } else if n == c.degree + 1 && clamped {
            let mut h: Vec<(V3, f64)> = (0..n)
                .map(|i| (c.ctrl[i] * c.weights[i], c.weights[i]))
                .collect();
            for q in c.degree..p {
                let mut up = Vec::with_capacity(q + 2);
                for i in 0..=(q + 1) {
                    let f = (i as f64) / ((q + 1) as f64);
                    let prev = if i > 0 { h[i - 1] } else { (V3::ZERO, 0.0) };
                    let cur = if i <= q { h[i] } else { (V3::ZERO, 0.0) };
                    up.push((
                        prev.0 * f + cur.0 * (1.0 - f),
                        prev.1 * f + cur.1 * (1.0 - f),
                    ));
                }
                h = up;
            }
            let ctrl: Vec<V3> = h.iter().map(|&(pt, w)| pt / w).collect();
            let weights: Vec<f64> = h.iter().map(|&(_, w)| w).collect();
            let mut knots = vec![0.0; p + 1];
            knots.resize(2 * (p + 1), 1.0);
            beziers.push((ctrl, weights, knots));
        } else {
            return Err(CadError::UnsupportedFormat(
                "3DM polycurve profile mixing multi-span curves of different degrees".to_string(),
            ));
        }
    }
    let mut ctrl = beziers[0].0.clone();
    let mut weights = beziers[0].1.clone();
    let mut knots = vec![0.0; p + 1];
    let mut offset = 0.0;
    for (k, b) in beziers.iter().enumerate() {
        let n = b.0.len();
        let (lo, hi) = (b.2[p], b.2[n]);
        if k > 0 {
            let scale = weights[weights.len() - 1] / b.1[0];
            ctrl.extend_from_slice(&b.0[1..]);
            weights.extend(b.1[1..].iter().map(|&w| w * scale));
        }
        if n > p + 1 {
            knots.extend(b.2[(p + 1)..n].iter().map(|&kv| offset + (kv - lo) / (hi - lo)));
        }
        offset += 1.0;
        let mult = if k + 1 == beziers.len() { p + 1 } else { p };
        knots.resize(knots.len() + mult, offset);
    }
    NurbsCurve::new(p, knots, ctrl, Some(weights), parts[0].dim)
}

/// openNURBS drops the first and last knot of the usual clamped vector; neither affects the curve.
fn full_knots(k: Vec<f64>) -> Result<Vec<f64>, CadError> {
    let (&first, &last) = match (k.first(), k.last()) {
        (Some(f), Some(l)) => (f, l),
        _ => return Err(CadError::Malformed("3DM: spline without knots".to_string())),
    };
    let mut out = Vec::with_capacity(k.len() + 2);
    out.push(first);
    out.extend_from_slice(&k);
    out.push(last);
    Ok(out)
}

fn control_points(
    a: &mut Rhino3dmArchive<'_>,
    count: usize,
    dim: i32,
    rational: bool,
) -> Result<(Vec<V3>, Vec<f64>), CadError> {
    if dim < 1 {
        return Err(CadError::Malformed(
            "3DM: control net does not fit its chunk".to_string(),
        ));
    }
    let dim_u = dim as usize;
    let stride_bytes = dim_u
        .checked_add(usize::from(rational))
        .and_then(|s| s.checked_mul(8))
        .ok_or_else(|| CadError::Malformed("3DM: control net does not fit its chunk".to_string()))?;
    if count > a.remaining() / stride_bytes {
        return Err(CadError::Malformed(
            "3DM: control net does not fit its chunk".to_string(),
        ));
    }
    let mut ctrl = vec![V3::ZERO; count];
    let mut weights = vec![1.0; count];
    for i in 0..count {
        let mut p = V3::ZERO;
        for k in 0..dim_u {
            let x = a.f64()?;
            match k {
                0 => p.x = x,
                1 => p.y = x,
                2 => p.z = x,
                _ => {}
            }
        }
        if rational {
            let w = a.f64()?;
            if !(w > 0.0) {
                return Err(CadError::InvalidGeometry(
                    "3DM: non-positive spline weight".to_string(),
                ));
            }
            p = p / w;
            weights[i] = w;
        }
        ctrl[i] = p;
    }
    Ok((ctrl, weights))
}

fn plane(a: &mut Rhino3dmArchive<'_>) -> Result<(V3, V3, V3, V3), CadError> {
    let origin = a.point()?;
    let x = a.point()?;
    let y = a.point()?;
    let z = a.point()?;
    a.skip(32)?; // plane equation
    Ok((origin, x, y, z))
}

fn curve_object(a: &mut Rhino3dmArchive<'_>) -> Result<Curve, CadError> {
    a.object(curve)
}

fn curve(a: &mut Rhino3dmArchive<'_>, raw_id: Rhino3dmUuid) -> Result<Curve, CadError> {
    let id = Class::resolve(raw_id);
    let (major, _) = a.class_version()?;
    if major != 1 {
        return Err(CadError::UnsupportedFormat(format!(
            "3DM curve version {major}"
        )));
    }
    match id {
        Class::NURBS_CURVE => {
            let dim = a.i32()?;
            let rational = a.i32()? != 0;
            let order = a.i32()?;
            let count = a.i32()?;
            a.skip(8 + 48)?;
            let knots = full_knots(a.double_array()?)?;
            if order < 2 || count < order || a.i32()? != count {
                return Err(CadError::Malformed(
                    "3DM: inconsistent curve header".to_string(),
                ));
            }
            let (ctrl, weights) = control_points(a, count as usize, dim, rational)?;
            Ok(Curve::Nurbs(NurbsCurve::new(
                (order - 1) as usize,
                knots,
                ctrl,
                Some(weights),
                (dim as usize).min(3),
            )?))
        }
        Class::LINE_CURVE => {
            let from = a.point()?;
            let to = a.point()?;
            let t = a.interval()?;
            let dim = a.i32()?;
            Ok(Curve::Nurbs(NurbsCurve::new(
                1,
                vec![t.0, t.0, t.1, t.1],
                vec![from, to],
                None,
                if dim == 2 { 2 } else { 3 },
            )?))
        }
        Class::ARC_CURVE => {
            let frame = plane(a)?;
            let radius = a.f64()?;
            a.skip(72)?;
            let angle = a.interval()?;
            let t = a.interval()?;
            let dim = a.i32()?;
            if !(radius > 0.0 && angle.1 > angle.0 && t.1 > t.0) {
                return Err(CadError::InvalidGeometry("3DM: degenerate arc".to_string()));
            }
            Ok(Curve::Arc {
                center: frame.0,
                x: frame.1 * radius,
                y: frame.2 * radius,
                angle,
                domain: t,
                dim: if dim == 2 { 2 } else { 3 },
            })
        }
        Class::POLYLINE_CURVE => {
            let n = a.count(24)?;
            let mut points = Vec::with_capacity(n);
            for _ in 0..n {
                points.push(a.point()?);
            }
            let t = a.double_array()?;
            let dim = a.i32()?;
            Ok(Curve::Nurbs(Analytic::polyline(
                points,
                Some(t),
                if dim == 2 { 2 } else { 3 },
            )?))
        }
        Class::POLY_CURVE => {
            let n = a.i32()?;
            a.skip(8 + 48)?;
            let t = a.double_array()?;
            if n < 1 || t.len() != (n as usize).saturating_add(1) {
                return Err(CadError::Malformed(
                    "3DM: inconsistent polycurve".to_string(),
                ));
            }
            let mut segments = Vec::with_capacity(n as usize);
            for _ in 0..n {
                segments.push(curve_object(a)?);
            }
            Ok(Curve::Poly(segments, t))
        }
        _ => Err(CadError::UnsupportedFormat("3DM curve class".to_string())),
    }
}

// MARK: Surfaces

fn transposed(s: &NurbsSurface) -> Result<NurbsSurface, CadError> {
    let mut ctrl = Vec::with_capacity(s.nu * s.nv);
    let mut weights = Vec::with_capacity(s.nu * s.nv);
    for j in 0..s.nv {
        for i in 0..s.nu {
            ctrl.push(s.ctrl[i * s.nv + j]);
            weights.push(s.weights[i * s.nv + j]);
        }
    }
    NurbsSurface::new(
        s.deg_v,
        s.deg_u,
        s.knots_v.clone(),
        s.knots_u.clone(),
        s.nv,
        s.nu,
        ctrl,
        Some(weights),
        s.closed_v,
        s.closed_u,
    )
}

/// Every surface keeps openNURBS's `(u, v)` order and directions, so a face's reversal flag and
/// "material to the left of the trim" mean the same here as in the file.
fn surface(a: &mut Rhino3dmArchive<'_>, raw_id: Rhino3dmUuid) -> Result<NurbsSurface, CadError> {
    let id = Class::resolve(raw_id);
    let (major, minor) = a.class_version()?;
    match id {
        Class::NURBS_SURFACE => {
            if major != 1 {
                return Err(CadError::UnsupportedFormat(format!(
                    "3DM surface version {major}"
                )));
            }
            let dim = a.i32()?;
            let rational = a.i32()? != 0;
            let order_u = a.i32()?;
            let order_v = a.i32()?;
            let nu = a.i32()?;
            let nv = a.i32()?;
            a.skip(8 + 48)?;
            let knots_u = full_knots(a.double_array()?)?;
            let knots_v = full_knots(a.double_array()?)?;
            if order_u < 2
                || order_v < 2
                || nu < order_u
                || nv < order_v
                || (nu as usize) > a.remaining()
                || (nv as usize) > a.remaining()
            {
                return Err(CadError::Malformed(
                    "3DM: inconsistent surface header".to_string(),
                ));
            }
            let nu_u = nu as usize;
            let nv_u = nv as usize;
            let total = nu_u.checked_mul(nv_u).ok_or_else(|| {
                CadError::Malformed("3DM: inconsistent surface header".to_string())
            })?;
            let reported = a.i32()?;
            if reported < 0 || (reported as usize) != total {
                return Err(CadError::Malformed(
                    "3DM: inconsistent surface header".to_string(),
                ));
            }
            let (ctrl, weights) = control_points(a, total, dim, rational)?;
            let mut s = NurbsSurface::new(
                (order_u - 1) as usize,
                (order_v - 1) as usize,
                knots_u,
                knots_v,
                nu_u,
                nv_u,
                ctrl,
                Some(weights),
                false,
                false,
            )?;
            s.detect_closure(1e-7);
            Ok(s)
        }
        Class::PLANE_SURFACE => {
            if major != 1 {
                return Err(CadError::UnsupportedFormat(format!(
                    "3DM plane version {major}"
                )));
            }
            let frame = plane(a)?;
            let du = a.interval()?;
            let dv = a.interval()?;
            let mut eu = du;
            let mut ev = dv;
            if minor >= 1 {
                eu = a.interval()?;
                ev = a.interval()?;
            }
            if !(du.1 > du.0
                && dv.1 > dv.0
                && eu.1 > eu.0
                && ev.1 > ev.0
                && [eu.0, eu.1, ev.0, ev.1].iter().all(|x| x.abs() < 1e100))
            {
                return Err(CadError::InvalidGeometry(
                    "3DM: plane with an empty or unbounded extent".to_string(),
                ));
            }
            let at = |x: f64, y: f64| -> V3 { frame.0 + frame.1 * x + frame.2 * y };
            NurbsSurface::new(
                1,
                1,
                vec![du.0, du.0, du.1, du.1],
                vec![dv.0, dv.0, dv.1, dv.1],
                2,
                2,
                vec![at(eu.0, ev.0), at(eu.0, ev.1), at(eu.1, ev.0), at(eu.1, ev.1)],
                None,
                false,
                false,
            )
        }
        Class::REV_SURFACE => {
            if major != 1 && major != 2 {
                return Err(CadError::UnsupportedFormat(format!(
                    "3DM revolve version {major}"
                )));
            }
            let from = a.point()?;
            let to = a.point()?;
            let angle = a.interval()?;
            // Version 2 stores the domain of the angular parameter apart from the angle itself.
            let domain = if major == 2 { a.interval()? } else { angle };
            a.skip(48)?;
            let is_transposed = a.i32()? != 0;
            if a.u8()? == 0 {
                return Err(CadError::InvalidGeometry(
                    "3DM: surface of revolution without a profile".to_string(),
                ));
            }
            let profile = curve_object(a)?.single()?;
            if !(angle.1 > angle.0 && length(to - from) > 0.0) {
                return Err(CadError::InvalidGeometry(
                    "3DM: degenerate surface of revolution".to_string(),
                ));
            }
            let mut s = Analytic::revolved(&profile, from, to - from, angle.0, angle.1)?;
            if domain.0.is_finite()
                && domain.1.is_finite()
                && domain.1 > domain.0
                && (domain.0 != angle.0 || domain.1 != angle.1)
            {
                // Same surface, with the parameter the file's trimming curves are written in.
                let k = (domain.1 - domain.0) / (angle.1 - angle.0);
                let knots_u = s
                    .knots_u
                    .iter()
                    .map(|&kv| domain.0 + (kv - angle.0) * k)
                    .collect();
                s = NurbsSurface::new(
                    s.deg_u,
                    s.deg_v,
                    knots_u,
                    s.knots_v,
                    s.nu,
                    s.nv,
                    s.ctrl,
                    Some(s.weights),
                    s.closed_u,
                    s.closed_v,
                )?;
            }
            if is_transposed {
                transposed(&s)
            } else {
                Ok(s)
            }
        }
        Class::SUM_SURFACE => {
            if major != 1 {
                return Err(CadError::UnsupportedFormat(format!(
                    "3DM sum surface version {major}"
                )));
            }
            let base = a.point()?;
            a.skip(48)?;
            let c0 = curve_object(a)?.single()?;
            let c1 = curve_object(a)?.single()?;
            let mut s = Analytic::sum(&c0, &c1, V3::ZERO - base)?;
            s.detect_closure(1e-7);
            Ok(s)
        }
        _ => Err(CadError::UnsupportedFormat("3DM surface class".to_string())),
    }
}

// MARK: Breps

struct BrepEdge {
    curve: i32,
    reversed: bool,
    range: (f64, f64),
    vertices: (i32, i32),
}

struct BrepTrim {
    curve: i32,
    range: (f64, f64),
    edge: i32,
    reversed_3d: bool,
    trim_type: i32,
    curve_reversed: bool,
}

struct BrepLoop {
    trims: Vec<i32>,
    loop_type: i32,
}

struct BrepFace {
    loops: Vec<i32>,
    surface: i32,
    reversed: bool,
}

#[derive(Default)]
struct Brep {
    curves_2d: Vec<Option<Curve>>,
    curves_3d: Vec<Option<Curve>>,
    surfaces: Vec<Option<NurbsSurface>>,
    problems: Vec<String>,
    vertices: Vec<V3>,
    edges: Vec<BrepEdge>,
    trims: Vec<BrepTrim>,
    loops: Vec<BrepLoop>,
    faces: Vec<BrepFace>,
    /// 1: closed with outward normals, 2: closed with inward normals, otherwise not stated.
    solid: i32,
}

/// Polymorphic array: each slot is a flag and, when set, an object. A slot that cannot be
/// converted becomes `None` (with the reason noted) so the faces that do not need it still load.
fn object_array<T>(
    a: &mut Rhino3dmArchive<'_>,
    problems: &mut Vec<String>,
    mut read_fn: impl FnMut(&mut Rhino3dmArchive<'_>, Rhino3dmUuid) -> Result<T, CadError>,
) -> Result<Vec<Option<T>>, CadError> {
    let mut notes = Vec::new();
    let out = a.array_chunk(4, |a, n, _| {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if a.i32()? != 1 {
                out.push(None);
                continue;
            }
            match a.object(&mut read_fn) {
                Ok(v) => out.push(Some(v)),
                Err(e) => {
                    notes.push(e.to_string());
                    out.push(None);
                }
            }
        }
        Ok(out)
    })?;
    problems.extend(notes);
    Ok(out)
}

fn brep(a: &mut Rhino3dmArchive<'_>) -> Result<Brep, CadError> {
    let (major, minor) = a.class_version()?;
    if major != 3 {
        return Err(CadError::UnsupportedFormat(format!(
            "3DM brep version {major} (Rhino 1 trimmed surface)"
        )));
    }
    let mut b = Brep::default();
    b.curves_2d = object_array(a, &mut b.problems, curve)?;
    b.curves_3d = object_array(a, &mut b.problems, curve)?;
    b.surfaces = object_array(a, &mut b.problems, surface)?;
    b.vertices = a.array_chunk(40, |a, n, _| {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            a.skip(4)?;
            let p = a.point()?;
            let _ = a.int_array()?;
            a.skip(8)?;
            out.push(p);
        }
        Ok(out)
    })?;
    let modern = a.version >= 3 && a.writer_at_least(200_206_180);
    b.edges = a.array_chunk(48, |a, n, _| {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            a.skip(4)?;
            let curve = a.i32()?;
            let reversed = a.i32()? != 0;
            let range = a.interval()?;
            let v0 = a.i32()?;
            let v1 = a.i32()?;
            let _ = a.int_array()?;
            a.skip(8)?;
            if modern {
                a.skip(16)?;
            }
            out.push(BrepEdge {
                curve,
                reversed,
                range,
                vertices: (v0, v1),
            });
        }
        Ok(out)
    })?;
    b.trims = a.array_chunk(132, |a, n, _| {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            a.skip(4)?;
            let curve = a.i32()?;
            let range = a.interval()?;
            let edge = a.i32()?;
            a.skip(8)?;
            let reversed_3d = a.i32()? != 0;
            let trim_type = a.i32()?;
            a.skip(4 + 4 + 16)?; // iso, loop, tolerances
            let mut curve_reversed = false;
            if modern {
                a.skip(16)?;
                curve_reversed = a.u8()? == 1;
                a.skip(7 + 24)?;
            } else {
                a.skip(48)?;
            }
            a.skip(16)?;
            out.push(BrepTrim {
                curve,
                range,
                edge,
                reversed_3d,
                trim_type,
                curve_reversed,
            });
        }
        Ok(out)
    })?;
    b.loops = a.array_chunk(16, |a, n, _| {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            a.skip(4)?;
            let trims = a.int_array()?;
            let loop_type = a.i32()?;
            a.skip(4)?;
            out.push(BrepLoop { trims, loop_type });
        }
        Ok(out)
    })?;
    b.faces = a.array_chunk(20, |a, n, _| {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            a.skip(4)?;
            let loops = a.int_array()?;
            let surface = a.i32()?;
            let reversed = a.i32()? != 0;
            a.skip(4)?;
            out.push(BrepFace {
                loops,
                surface,
                reversed,
            });
        }
        Ok(out)
    })?;
    a.skip(48)?;
    if minor >= 1 {
        a.skip_chunk()?; // render meshes
        a.skip_chunk()?; // analysis meshes
    }
    if minor >= 2 && a.writer_at_least(20_021_002) {
        let s = a.i32()?;
        b.solid = if s == 1 || s == 2 { s } else { 0 };
    }
    Ok(b)
}

// MARK: Extrusions

struct Extrusion {
    profile: Curve,
    from: V3,
    to: V3,
    t: (f64, f64),
    up: V3,
    miter: (Option<V3>, Option<V3>),
    is_transposed: bool,
    profile_count: i32,
    cap: (Option<bool>, Option<bool>),
}

fn extrusion(a: &mut Rhino3dmArchive<'_>) -> Result<Extrusion, CadError> {
    a.versioned_chunk(Rhino3dmCode::ANONYMOUS, |a, major, minor| {
        if major != 1 {
            return Err(CadError::UnsupportedFormat(format!(
                "3DM extrusion version {major}"
            )));
        }
        let profile = curve_object(a)?;
        let from = a.point()?;
        let to = a.point()?;
        let t = a.interval()?;
        let up = a.point()?;
        let have_0 = a.bool()?;
        let have_1 = a.bool()?;
        let n_0 = a.point()?;
        let n_1 = a.point()?;
        a.skip(16)?;
        let is_transposed = a.bool()?;
        let mut e = Extrusion {
            profile,
            from,
            to,
            t,
            up,
            miter: (have_0.then_some(n_0), have_1.then_some(n_1)),
            is_transposed,
            profile_count: 1,
            cap: (None, None),
        };
        if minor >= 1 {
            e.profile_count = a.i32()?;
        }
        if minor >= 2 {
            let cap_0 = a.bool()?;
            let cap_1 = a.bool()?;
            e.cap = (Some(cap_0), Some(cap_1));
        }
        Ok(e)
    })
}

// MARK: Meshes

fn mesh(a: &mut Rhino3dmArchive<'_>) -> Result<Vec<Triangle>, CadError> {
    let (major, minor) = a.class_version()?;
    if major != 1 && major != 3 {
        return Err(CadError::UnsupportedFormat(format!(
            "3DM mesh version {major}"
        )));
    }
    let vertex_count = a.i32()?;
    let face_count = a.i32()?;
    // Texture and surface domains, scale, boxes, closed flag.
    a.skip(64 + 16 + 24 + 24 + 16 + 4)?;
    if a.u8()? != 0 {
        a.skip_chunk()?; // meshing parameters
    }
    for _ in 0..4 {
        // curvature statistics
        if a.u8()? != 0 {
            a.skip_chunk()?;
        }
    }
    let width = a.i32()?;
    if vertex_count < 0
        || face_count < 0
        || !matches!(width, 1 | 2 | 4)
        || (face_count as usize) > a.remaining() / (4 * width as usize)
    {
        return Err(CadError::Malformed(
            "3DM: inconsistent mesh header".to_string(),
        ));
    }
    let vertex_count_u = vertex_count as usize;
    let face_count_u = face_count as usize;
    if face_count_u > CadModel::MAX_MESH_TRIANGLES
        || vertex_count_u > CadModel::MAX_MESH_TRIANGLES.saturating_mul(4)
    {
        return Err(CadError::InvalidGeometry(format!(
            "3DM: mesh exceeds triangle/vertex safety cap (faces={face_count_u}, vertices={vertex_count_u})"
        )));
    }
    if face_count_u == 0 {
        return Ok(Vec::new());
    }
    let mut quads = Vec::with_capacity(face_count_u);
    for _ in 0..face_count_u {
        let q = match width {
            1 => (
                i32::from(a.u8()?),
                i32::from(a.u8()?),
                i32::from(a.u8()?),
                i32::from(a.u8()?),
            ),
            2 => (
                i32::from(a.u16()?),
                i32::from(a.u16()?),
                i32::from(a.u16()?),
                i32::from(a.u16()?),
            ),
            _ => (a.i32()?, a.i32()?, a.i32()?, a.i32()?),
        };
        quads.push(q);
    }
    let mut points = Vec::new();
    if major == 1 {
        let n = a.count(12)?;
        if n != vertex_count_u {
            return Err(CadError::Malformed(
                "3DM: mesh vertex count mismatch".to_string(),
            ));
        }
        points.reserve(n);
        for _ in 0..n {
            let x = f64::from(a.f32()?);
            let y = f64::from(a.f32()?);
            let z = f64::from(a.f32()?);
            points.push(V3::new(x, y, z));
        }
    } else if vertex_count_u > 0 {
        let expected_raw = vertex_count_u
            .checked_mul(12)
            .ok_or_else(|| CadError::Malformed("3DM: mesh vertex byte size overflow".to_string()))?;
        let raw = a
            .compressed_buffer_bounded(true, expected_raw)?
            .unwrap_or_default();
        if raw.len() != expected_raw {
            return Err(CadError::Malformed(format!(
                "3DM: mesh vertex buffer length {} != expected {expected_raw}",
                raw.len()
            )));
        }
        points = raw
            .chunks_exact(12)
            .map(|c| {
                let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let y = f32::from_le_bytes([c[4], c[5], c[6], c[7]]);
                let z = f32::from_le_bytes([c[8], c[9], c[10], c[11]]);
                V3::new(f64::from(x), f64::from(y), f64::from(z))
            })
            .collect();
        // Newer files also carry the vertices in double precision, after the per-vertex extras.
        if let Ok(Some(exact)) = double_vertices(a, minor, vertex_count_u) {
            if exact.len() == points.len() {
                points = exact;
            }
        }
    }
    if points.len() != vertex_count_u {
        return Err(CadError::Malformed(
            "3DM: mesh vertex buffer has the wrong size".to_string(),
        ));
    }
    let out_cap = face_count_u
        .saturating_mul(2)
        .min(CadModel::MAX_MESH_TRIANGLES);
    let mut out = Vec::with_capacity(out_cap);
    for (q0, q1, q2, q3) in quads {
        if ![q0, q1, q2, q3]
            .into_iter()
            .all(|idx| idx >= 0 && (idx as usize) < vertex_count_u)
        {
            return Err(CadError::Malformed(
                "3DM: mesh face index out of range".to_string(),
            ));
        }
        let (i0, i1, i2, i3) = (q0 as usize, q1 as usize, q2 as usize, q3 as usize);
        out.push(Triangle::new(points[i0], points[i1], points[i2]));
        if i3 != i2 {
            out.push(Triangle::new(points[i0], points[i2], points[i3]));
        }
    }
    Ok(out)
}

fn double_vertices(
    a: &mut Rhino3dmArchive<'_>,
    minor: u8,
    vertex_count: usize,
) -> Result<Option<Vec<V3>>, CadError> {
    if minor < 7 {
        return Ok(None);
    }
    for _ in 0..4 {
        // normals, texture coordinates, curvatures, colours
        let _ = a.compressed_buffer(false)?;
    }
    a.skip(4 + 16)?; // packed-texture flag, mapping id
    let _ = a.compressed_buffer(false)?; // surface parameters
    if a.writer_at_least(200_606_010) {
        a.skip_chunk()?; // mapping tag
    }
    a.skip(3)?;
    if a.bool()? {
        a.skip_chunk()?; // n-gons
    }
    if !a.bool()? {
        return Ok(None);
    }
    a.versioned_chunk(Rhino3dmCode::ANONYMOUS, |a, major, _| {
        if major != 1 || (a.u32()? as usize) != vertex_count {
            return Ok(None);
        }
        let expected_raw = vertex_count
            .checked_mul(24)
            .ok_or_else(|| CadError::Malformed("3DM: double vertex byte size overflow".to_string()))?;
        let Some(raw) = a.compressed_buffer_bounded(true, expected_raw)? else {
            return Ok(None);
        };
        if raw.len() != expected_raw {
            return Ok(None);
        }
        let pts = raw
            .chunks_exact(24)
            .map(|c| {
                let x = f64::from_le_bytes(c[0..8].try_into().unwrap());
                let y = f64::from_le_bytes(c[8..16].try_into().unwrap());
                let z = f64::from_le_bytes(c[16..24].try_into().unwrap());
                V3::new(x, y, z)
            })
            .collect();
        Ok(Some(pts))
    })
}

// MARK: Model assembly

struct Scene {
    unit: (f64, String),
    layers: BTreeMap<i32, Layer>,
    definitions: HashMap<Rhino3dmUuid, Vec<Rhino3dmUuid>>,
    items: Vec<Item>,
    by_id: HashMap<Rhino3dmUuid, usize>,
    damage: Option<String>,
    mesh_triangles: usize,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            unit: (1e-3, "mm".to_string()),
            layers: BTreeMap::new(),
            definitions: HashMap::new(),
            items: Vec::new(),
            by_id: HashMap::new(),
            damage: None,
            mesh_triangles: 0,
        }
    }
}

impl Scene {
    fn add(&mut self, mut item: Item) {
        if matches!(item.object, Object::Other) {
            return;
        }
        // Every object is held until the model is put together, so the ceiling on mesh
        // triangles has to apply here: compressed vertex buffers expand a thousandfold.
        if let Object::Mesh(ref triangles) = item.object {
            // A mesh that is turned away does not count against the ones that follow it.
            if triangles.len() > CadModel::MAX_MESH_TRIANGLES - self.mesh_triangles {
                item.object = Object::Unreadable(format!(
                    "mesh beyond the limit of {} triangles",
                    CadModel::MAX_MESH_TRIANGLES
                ));
            } else {
                self.mesh_triangles += triangles.len();
            }
        }
        self.by_id.insert(item.id, self.items.len());
        self.items.push(item);
    }

    fn model(&self) -> CadModel {
        let mut m = CadModel::new(CadFormat::Rhino3dm);
        m.unit_scale = self.unit.0;
        m.unit_name = self.unit.1.clone();
        let mut layer_slot = HashMap::with_capacity(self.layers.len());
        for (slot, (&idx, layer)) in self.layers.iter().enumerate() {
            m.layers.push(layer.name.clone());
            layer_slot.insert(idx, slot as i32);
        }
        let mut emitter = Emitter {
            model: m,
            layer_slot,
            bodies: 0,
            open: HashSet::new(),
            instances: 0,
            mesh_triangles: 0,
        };
        let mut hidden = 0usize;
        for (index, item) in self.items.iter().enumerate() {
            if item.mode == 3 {
                continue;
            }
            if item.mode == 1
                || !item.visible
                || self.layers.get(&item.layer).is_some_and(|l| !l.visible)
            {
                hidden += 1;
                continue;
            }
            self.emit(index, Affine::IDENTITY, 0, &mut emitter);
        }
        let mut m = emitter.model;
        if hidden > 0 {
            let suffix = if hidden == 1 { "" } else { "s" };
            m.warn(format!(
                "{hidden} hidden object{suffix} (or on hidden layers) left out"
            ));
        }
        if let Some(ref d) = self.damage {
            m.warn(format!(
                "file is damaged or truncated; kept what was read before: {d}"
            ));
        }
        m
    }

    fn emit(&self, index: usize, transform: Affine, depth: usize, e: &mut Emitter) {
        let item = &self.items[index];
        let layer = e.layer_slot.get(&item.layer).copied().unwrap_or(-1);
        match &item.object {
            Object::Brep(b) => e.add_brep(b, &item.name, layer, index, transform),
            Object::Surface(s) => {
                let mut face = CadFace::new(s.clone());
                face.name = item.name.clone();
                face.layer = layer;
                face.body = -1;
                face.source_id = index as i64;
                e.model.add_face(face.transformed(transform));
            }
            Object::Extrusion(x) => e.add_extrusion(x, &item.name, layer, index, transform),
            Object::Mesh(triangles) => {
                // Checked before the copy is made: an instanced mesh is copied once per instance.
                if e.mesh_triangles.saturating_add(triangles.len()) > CadModel::MAX_MESH_TRIANGLES {
                    e.model.skip(format!(
                        "mesh beyond the limit of {} triangles",
                        CadModel::MAX_MESH_TRIANGLES
                    ));
                    return;
                }
                e.mesh_triangles += triangles.len();
                let mirrored = transform.determinant() < 0.0;
                let moved = if transform.is_identity() {
                    triangles.clone()
                } else {
                    triangles
                        .iter()
                        .map(|t| {
                            let q = Triangle::new(
                                transform.point(t.a),
                                transform.point(t.b),
                                transform.point(t.c),
                            );
                            if mirrored { q.flipped() } else { q }
                        })
                        .collect()
                };
                let mut mesh = CadMesh::new(moved);
                mesh.name = item.name.clone();
                mesh.layer = layer;
                mesh.body = e.next_body();
                e.model.add_mesh(mesh);
            }
            Object::Instance(definition, placement) => {
                let Some(members) = self.definitions.get(definition).filter(|m| !m.is_empty())
                else {
                    e.model.skip(
                        "3DM block instance without a readable definition (linked file?)",
                    );
                    return;
                };
                if depth >= 32 || e.open.contains(definition) {
                    e.model
                        .skip("3DM block instance inside its own definition");
                    return;
                }
                // Blocks form a graph: one used twice at every level doubles the instances per
                // level, so the nesting limit alone bounds nothing.
                if e.instances >= Emitter::MAX_INSTANCES || e.model.is_full() {
                    e.model.skip(format!(
                        "3DM block instance beyond the limit of {} instances or {} faces",
                        Emitter::MAX_INSTANCES,
                        CadModel::MAX_FACES
                    ));
                    return;
                }
                e.instances += 1;
                e.open.insert(*definition);
                let combined = transform.composed(*placement);
                for member in members {
                    if let Some(&k) = self.by_id.get(member) {
                        self.emit(k, combined, depth + 1, e);
                    }
                }
                e.open.remove(definition);
            }
            Object::Unreadable(why) => e.model.skip(format!("3DM object: {why}")),
            Object::UnknownClass => e.model.skip("3DM object of an unsupported class"),
            Object::Other => {}
        }
    }
}

struct Emitter {
    model: CadModel,
    layer_slot: HashMap<i32, i32>,
    bodies: i32,
    /// Block definitions being expanded.
    open: HashSet<Rhino3dmUuid>,
    instances: usize,
    mesh_triangles: usize,
}

impl Emitter {
    const MAX_INSTANCES: usize = 200_000;

    fn next_body(&mut self) -> i32 {
        let b = self.bodies;
        self.bodies += 1;
        b
    }

    fn add_brep(
        &mut self,
        b: &Brep,
        name: &str,
        layer: i32,
        index: usize,
        transform: Affine,
    ) {
        let body = self.next_body();
        for f in &b.faces {
            match Self::build_brep_face(b, f, name, layer, body, index, transform) {
                Ok(face) => self.model.add_face(face),
                Err(err) => self.model.skip(format!("3DM face: {err}")),
            }
        }
    }

    fn build_brep_face(
        b: &Brep,
        f: &BrepFace,
        name: &str,
        layer: i32,
        body: i32,
        index: usize,
        transform: Affine,
    ) -> Result<CadFace, CadError> {
        let surface = if f.surface >= 0 && (f.surface as usize) < b.surfaces.len() {
            b.surfaces[f.surface as usize].as_ref()
        } else {
            None
        }
        .ok_or_else(|| {
            CadError::UnsupportedFormat(
                b.problems
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "3DM face without a surface".to_string()),
            )
        })?;

        let mut loops: Vec<Vec<CadEdge>> = Vec::new();
        for &li in &f.loops {
            if li < 0 || (li as usize) >= b.loops.len() {
                return Err(CadError::Malformed(
                    "3DM: loop index out of range".to_string(),
                ));
            }
            let lp = &b.loops[li as usize];
            // Slits and curve-on-surface / point-on-surface loops bound no area.
            if lp.loop_type >= 3 {
                continue;
            }
            let mut edges: Vec<CadEdge> = Vec::new();
            for &ti in &lp.trims {
                if ti < 0 || (ti as usize) >= b.trims.len() {
                    return Err(CadError::Malformed(
                        "3DM: trim index out of range".to_string(),
                    ));
                }
                edges.extend(Self::trim_edges(b, &b.trims[ti as usize])?);
            }
            if !edges.is_empty() {
                loops.push(edges);
            }
        }

        let mut face = CadFace::new(surface.clone());
        face.loops = loops;
        face.flip = f.reversed != (b.solid == 2);
        face.trim_side = TrimSide::LeftInUv;
        face.name = name.to_string();
        face.layer = layer;
        face.body = body;
        face.oriented = b.solid != 0;
        face.source_id = index as i64;
        Ok(face.transformed(transform))
    }

    /// The boundary pieces one trim contributes, in loop order. Trims with an edge use its 3D
    /// curve; singular trims (a surface side collapsed to a point) contribute nothing.
    fn trim_edges(b: &Brep, t: &BrepTrim) -> Result<Vec<CadEdge>, CadError> {
        if t.trim_type == 4 {
            return Ok(Vec::new());
        }
        if t.edge >= 0 && (t.edge as usize) < b.edges.len() {
            let e = &b.edges[t.edge as usize];
            let c = if e.curve >= 0 && (e.curve as usize) < b.curves_3d.len() {
                b.curves_3d[e.curve as usize].as_ref()
            } else {
                None
            }
            .ok_or_else(|| {
                CadError::UnsupportedFormat(
                    b.problems
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "3DM edge without a curve".to_string()),
                )
            })?;
            let vertex = |i: i32| -> Option<V3> {
                if i >= 0 && (i as usize) < b.vertices.len() {
                    Some(b.vertices[i as usize])
                } else {
                    None
                }
            };
            let ends = if e.reversed {
                (vertex(e.vertices.1), vertex(e.vertices.0))
            } else {
                (vertex(e.vertices.0), vertex(e.vertices.1))
            };
            let backwards = e.reversed != t.reversed_3d;
            let mut out: Vec<CadEdge> = c
                .pieces(e.range.0, e.range.1)?
                .into_iter()
                .map(|(crv, p1, p2)| CadEdge {
                    geometry: EdgeGeometry::XyzCurve(crv),
                    t0: Some(p1),
                    t1: Some(p2),
                    reversed: backwards,
                    edge_key: Some(i64::from(t.edge)),
                    start_vertex: None,
                    end_vertex: None,
                })
                .collect();
            out[0].start_vertex = ends.0;
            let last = out.len() - 1;
            out[last].end_vertex = ends.1;
            if backwards {
                out.reverse();
            }
            return Ok(out);
        }

        let c = if t.curve >= 0 && (t.curve as usize) < b.curves_2d.len() {
            b.curves_2d[t.curve as usize].as_ref()
        } else {
            None
        }
        .ok_or_else(|| {
            CadError::UnsupportedFormat(
                b.problems
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "3DM trim without a curve".to_string()),
            )
        })?;
        let mut out: Vec<CadEdge> = c
            .pieces(t.range.0, t.range.1)?
            .into_iter()
            .map(|(crv, p1, p2)| CadEdge {
                geometry: EdgeGeometry::UvCurve(crv),
                t0: Some(p1),
                t1: Some(p2),
                reversed: t.curve_reversed,
                edge_key: None,
                start_vertex: None,
                end_vertex: None,
            })
            .collect();
        if t.curve_reversed {
            out.reverse();
        }
        Ok(out)
    }

    fn add_extrusion(
        &mut self,
        x: &Extrusion,
        name: &str,
        layer: i32,
        index: usize,
        transform: Affine,
    ) {
        let body = self.next_body();
        if let Err(err) = self.build_extrusion(x, name, layer, body, index, transform) {
            self.model.skip(format!("3DM extrusion: {err}"));
        }
    }

    fn build_extrusion(
        &mut self,
        x: &Extrusion,
        name: &str,
        layer: i32,
        body: i32,
        index: usize,
        transform: Affine,
    ) -> Result<(), CadError> {
        let axis = x.to - x.from;
        if !(length(axis) > 0.0
            && length(x.up) > 0.0
            && x.t.0.is_finite()
            && x.t.1.is_finite()
            && x.t.0 != x.t.1)
        {
            return Err(CadError::InvalidGeometry(
                "3DM: degenerate extrusion path".to_string(),
            ));
        }
        let tangent = normalize(axis);
        let up = normalize(x.up);
        // An up direction along the path leaves the profile plane undefined.
        if !(length(cross(up, tangent)) > 1e-9) {
            return Err(CadError::InvalidGeometry(
                "3DM: extrusion whose up direction runs along its path".to_string(),
            ));
        }
        let side = normalize(cross(up, tangent));

        // Map from the profile's xy-plane to one end of the path, mitred when the end has a normal.
        let placement = |t: f64, normal: Option<V3>| -> Affine {
            let m = Affine::from_columns(side, up, tangent, x.from + axis * t);
            let Some(n) = normal else {
                return m;
            };
            if !(n.z > 1.0 / 64.0 && (length(n) - 1.0).abs() < 1e-6) {
                return m;
            }
            let sine = (n.x * n.x + n.y * n.y).sqrt();
            if !(sine > 0.0) {
                return m;
            }
            let k = V3::new(-n.y, n.x, 0.0) / sine;
            let c = 1.0 - 1.0 / n.z;
            let scale = Affine::new(
                V3::new(1.0 - c * k.y * k.y, c * k.x * k.y, 0.0),
                V3::new(c * k.x * k.y, 1.0 - c * k.x * k.x, 0.0),
                V3::new(0.0, 0.0, 1.0),
                V3::ZERO,
            );
            // Rodrigues rotation by the mitre angle about `k`.
            let r0 = V3::new(1.0, 0.0, 0.0) * n.z
                + V3::new(0.0, -k.z, k.y) * sine
                + k * (k.x * (1.0 - n.z));
            let r1 = V3::new(0.0, 1.0, 0.0) * n.z
                + V3::new(k.z, 0.0, -k.x) * sine
                + k * (k.y * (1.0 - n.z));
            let r2 = V3::new(0.0, 0.0, 1.0) * n.z
                + V3::new(-k.y, k.x, 0.0) * sine
                + k * (k.z * (1.0 - n.z));
            let rot = Affine::new(r0, r1, r2, V3::ZERO);
            m.composed(rot).composed(scale)
        };

        let ends = (placement(x.t.0, x.miter.0), placement(x.t.1, x.miter.1));
        let lifted = |c: &NurbsCurve, m: Affine| -> Result<NurbsCurve, CadError> {
            NurbsCurve::new(
                c.degree,
                c.knots.clone(),
                c.ctrl.iter().map(|&p| m.point(p)).collect(),
                Some(c.weights.clone()),
                3,
            )
        };

        let profiles: &[Curve] = match (&x.profile, x.profile_count >= 2) {
            (Curve::Poly(segments, _), true) => segments.as_slice(),
            _ => std::slice::from_ref(&x.profile),
        };

        let mut caps: (Vec<Vec<CadEdge>>, Vec<Vec<CadEdge>>) = (Vec::new(), Vec::new());
        let mut cap_points: (Vec<V3>, Vec<V3>) = (Vec::new(), Vec::new());
        let mut all_closed = true;

        for profile in profiles {
            let d = profile.domain();
            let parts = profile.pieces(d.0, d.1)?;
            let mut loop_0: Vec<CadEdge> = Vec::new();
            let mut loop_1: Vec<CadEdge> = Vec::new();
            for (c, t0, t1) in &parts {
                let c0 = lifted(c, ends.0)?;
                let c1 = lifted(c, ends.1)?;
                let mut s = Analytic::ruled(&c0, &c1)?;
                s.detect_closure(1e-7);
                if x.is_transposed {
                    s = transposed(&s)?;
                }
                let mut wall = CadFace::new(s);
                wall.name = name.to_string();
                wall.layer = layer;
                wall.body = body;
                wall.source_id = index as i64;
                self.model.add_face(wall.transformed(transform));

                cap_points.0.extend_from_slice(&c0.ctrl);
                cap_points.1.extend_from_slice(&c1.ctrl);

                let mut e0 = CadEdge::new(EdgeGeometry::XyzCurve(c0));
                e0.t0 = Some(*t0);
                e0.t1 = Some(*t1);
                loop_0.push(e0);

                let mut e1 = CadEdge::new(EdgeGeometry::XyzCurve(c1));
                e1.t0 = Some(*t0);
                e1.t1 = Some(*t1);
                loop_1.push(e1);
            }
            let start = parts[0].0.evaluate(parts[0].1);
            let last_part = &parts[parts.len() - 1];
            let end = last_part.0.evaluate(last_part.2);
            let mut size = 0.0f64;
            for (crv, _, _) in &parts {
                for &pt in &crv.ctrl {
                    size = size.max(length(pt - start));
                }
            }
            if length(end - start) > 1e-9 * size.max(1e-300) {
                all_closed = false;
            }
            caps.0.push(loop_0);
            caps.1.push(loop_1);
        }

        if !all_closed {
            return Ok(());
        }
        for (k, wanted) in [x.cap.0.unwrap_or(true), x.cap.1.unwrap_or(true)]
            .into_iter()
            .enumerate()
        {
            if !wanted {
                continue;
            }
            let m = if k == 0 { ends.0 } else { ends.1 };
            let ex = m.vector(V3::new(1.0, 0.0, 0.0));
            let ey = m.vector(V3::new(0.0, 1.0, 0.0));
            let frame = Frame::from_axis(m.point(V3::ZERO), cross(ex, ey), Some(ex));
            let boundary = if k == 0 { &cap_points.0 } else { &cap_points.1 };
            let s = Analytic::bounded_plane(frame, boundary, 0.05)?;
            let mut face = CadFace::new(s);
            face.loops = if k == 0 {
                std::mem::take(&mut caps.0)
            } else {
                std::mem::take(&mut caps.1)
            };
            face.name = name.to_string();
            face.layer = layer;
            face.body = body;
            face.source_id = index as i64;
            self.model.add_face(face.transformed(transform));
        }
        Ok(())
    }
}

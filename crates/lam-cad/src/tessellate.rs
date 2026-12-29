//! Parallel trimmed NURBS B-Rep tessellation, duplicate-face removal, and shell healing
//! (`TessellationOptions`, `CadTessellation`, `Tessellator`).

use std::collections::HashMap;
use std::ops::Range;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::ear_clip::EarClip;
use crate::healing::Healing;
use crate::math::{Bounds3, V2, V3, cross, dot, length, length_sq};
use crate::model::{CadFace, CadModel, Triangle};
use crate::predicates::Predicates;
use crate::refine_mesh::RefineMesh;
use crate::surface_sampling::SurfaceSampling;
use crate::trim::{TrimBuilder, TrimRing};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct TessellationOptions {
    /// Largest allowed distance between the mesh and the surfaces, in the units of the output
    /// (metres with `to_metres`, otherwise file units). `<= 0`: use `relative_tolerance` times the
    /// model's bounding-box diagonal.
    pub tolerance: f64,
    pub relative_tolerance: f64,
    /// Longest allowed triangle edge, in the units of the output (`<= 0`: no limit).
    pub max_edge: f64,
    /// The tolerance is loosened (with a warning) when the mesh would exceed this.
    pub max_triangles: usize,
    /// Give faces a consistent orientation when the file does not provide one.
    pub heal: bool,
    /// Reverse every triangle.
    pub flip_all: bool,
    /// Add the mirror image across the plane `y = 0` (half-hull files).
    pub mirror_y: bool,
    /// Scale the output from file units to metres.
    pub to_metres: bool,
    pub parallel: bool,
}

impl Default for TessellationOptions {
    fn default() -> Self {
        Self {
            tolerance: 0.0,
            relative_tolerance: 5e-4,
            max_edge: 0.0,
            max_triangles: 4_000_000,
            heal: true,
            flip_all: false,
            mirror_y: false,
            to_metres: false,
            parallel: true,
        }
    }
}

impl TessellationOptions {
    pub fn new() -> Self {
        Self::default()
    }

    /// The absolute tolerance and edge limit in file units, which is what the surfaces are in.
    pub(crate) fn in_file_units(&self, model: &CadModel) -> (f64, f64) {
        let unit = if self.to_metres && model.unit_scale > 0.0 {
            model.unit_scale
        } else {
            1.0
        };
        let diag = model.control_bounds().diagonal();
        let tol = if self.tolerance > 0.0 {
            self.tolerance / unit
        } else {
            self.relative_tolerance * diag.max(1e-300)
        };
        let max_edge = if self.max_edge > 0.0 {
            self.max_edge / unit
        } else {
            0.0
        };
        (tol, max_edge)
    }
}

/// Triangle mesh of a whole `CadModel`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CadTessellation {
    pub triangles: Vec<Triangle>,
    /// Per triangle: index into `CadModel::faces`, or `faces.len() + i` for pass-through mesh `i`.
    pub face_index: Vec<i32>,
    /// Triangles of each face, then of each pass-through mesh: `triangles[face_ranges[f]]`. The
    /// ranges are contiguous and cover every triangle; with `mirror_y` a face's range holds its
    /// own triangles followed by their mirror images.
    pub face_ranges: Vec<Range<usize>>,
    /// Faces whose triangles were reversed to make the model consistently oriented.
    pub reversed_faces: Vec<usize>,
    pub bounds: Bounds3,
    pub area: f64,
    /// Volume enclosed if the mesh is closed and oriented outwards (divergence theorem).
    pub signed_volume: f64,
    /// Chord tolerance that was actually used, in output units.
    pub tolerance: f64,
    /// Worst distance between a trim-curve sample and its surface, in output units.
    pub max_trim_gap: f64,
    /// Fraction of the faces' boundary length that meets another face (`1.0` for a closed solid).
    pub sewn_fraction: f64,
    pub warnings: Vec<String>,
}

impl CadTessellation {
    pub fn new() -> Self {
        Self::default()
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FaceMesh {
    pub triangles: Vec<Triangle>,
    pub gap: f64,
    pub notes: Vec<String>,
}

#[inline]
fn clamped_i64(x: f64, lo: i64, hi: i64) -> i64 {
    if !(x > lo as f64) {
        return lo;
    }
    if x >= hi as f64 {
        return hi;
    }
    x as i64
}

fn parallel_map<T, F>(nf: usize, parallel: bool, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    if !parallel || nf <= 1 {
        return (0..nf).map(&f).collect();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(nf);
    if workers <= 1 {
        return (0..nf).map(&f).collect();
    }
    let chunk_size = nf.div_ceil(workers);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let f_ref = &f;
        let mut start = 0usize;
        while start < nf {
            let end = (start + chunk_size).min(nf);
            handles.push(s.spawn(move || (start..end).map(f_ref).collect::<Vec<T>>()));
            start = end;
        }
        let mut out = Vec::with_capacity(nf);
        for h in handles {
            out.extend(h.join().expect("tessellation worker panicked"));
        }
        out
    })
}

pub struct Tessellator;

impl Tessellator {
    pub fn tessellate(model: &CadModel, options: &TessellationOptions) -> CadTessellation {
        let mut out = CadTessellation::new();
        let diag = model.control_bounds().diagonal();
        let (mut tol, mut max_edge) = options.in_file_units(model);
        let nf = model.faces.len();

        // Finer than the mesh can show: the output is single precision, and the triangle limit
        // rules out edges this short. Left as asked, the sizing below would saturate and the
        // limit could not rein it in.
        let finest_tolerance = 1e-7 * diag.max(1e-300);
        if !(tol >= finest_tolerance) {
            tol = finest_tolerance;
            out.warnings.push(
                "tolerance raised to 1e-7 of the model's size, the resolution of the output"
                    .to_string(),
            );
        }
        let shortest_edge = diag.max(1e-300) / (TrimBuilder::MAX_SAMPLES as f64);
        if max_edge > 0.0 && max_edge < shortest_edge {
            max_edge = shortest_edge;
            out.warnings.push(format!(
                "edge limit raised to 1/{} of the model's size",
                TrimBuilder::MAX_SAMPLES
            ));
        }

        // Size every surface; loosen the tolerance if the mesh would be too large.
        let mut samplings: Vec<SurfaceSampling> = Vec::new();
        let attempts = 8usize;
        for attempt in 0..attempts {
            let t = tol;
            let me = max_edge;
            samplings = parallel_map(nf, options.parallel, |i| {
                SurfaceSampling::new(&model.faces[i].surface, t, me)
            });
            let estimate: f64 = samplings.iter().map(|s| 2.0 * s.cell_count()).sum();
            if estimate <= (options.max_triangles as f64) || attempt == attempts - 1 {
                break;
            }
            // The count goes with 1 / tol where curvature sets the size and with 1 / max_edge^2
            // where the edge limit does, so both give way.
            let grow = 1.25 * estimate / (options.max_triangles.max(1) as f64);
            tol *= grow;
            max_edge *= grow.sqrt();
            if attempt == 0 {
                out.warnings.push(format!(
                    "tolerance loosened to stay under {} triangles",
                    options.max_triangles
                ));
            }
        }

        // Geometry far out of scale (a control point a billion model sizes away) keeps every span
        // at its division limit whatever the tolerance, so loosening it never gets there. The
        // limit itself then gives way.
        let mut division_limit = SurfaceSampling::DEFAULT_MAX_DIVISIONS;
        while division_limit > 1
            && samplings.iter().map(|s| 2.0 * s.cell_count()).sum::<f64>()
                > (options.max_triangles as f64)
        {
            division_limit /= 2;
            let t = tol;
            let me = max_edge;
            let limit = division_limit;
            samplings = parallel_map(nf, options.parallel, |i| {
                SurfaceSampling::with_max_divisions(&model.faces[i].surface, t, me, limit)
            });
        }
        let max_edge_used = max_edge;
        let tol_used = tol;
        let per_face_budget = options.max_triangles.max(20_000);

        let mut meshes = parallel_map(nf, options.parallel, |i| {
            Self::tessellate_face(
                &model.faces[i],
                &samplings[i],
                tol_used,
                max_edge_used,
                per_face_budget,
            )
        });

        for (i, m) in meshes.iter().enumerate() {
            out.max_trim_gap = out.max_trim_gap.max(m.gap);
            for note in &m.notes {
                let label = if model.faces[i].name.is_empty() {
                    format!("face {}", model.faces[i].source_id)
                } else {
                    format!("face {} ({})", model.faces[i].source_id, model.faces[i].name)
                };
                let text = format!("{label}: {note}");
                if out.warnings.len() < 64 {
                    out.warnings.push(text);
                }
            }
        }
        let gap_limit = (10.0 * tol_used).max(1e-4 * diag);
        if out.max_trim_gap > gap_limit {
            out.warnings.push(format!(
                "some trim curves lie up to {} file units off their surface",
                out.max_trim_gap
            ));
        }

        // The same face twice (exports that keep both a surface and its copy) would double the
        // area and the enclosed volume.
        {
            struct Sig {
                area: f64,
                centroid: V3,
                box_bounds: Bounds3,
            }

            let mut sigs: Vec<Sig> = Vec::with_capacity(nf);
            for m in &meshes {
                let mut g = Sig {
                    area: 0.0,
                    centroid: V3::ZERO,
                    box_bounds: Bounds3::new(),
                };
                for t in &m.triangles {
                    let a = length(t.area_vector());
                    g.area += a;
                    g.centroid += (t.a + t.b + t.c) * (a / 3.0);
                    g.box_bounds.add(t.a);
                    g.box_bounds.add(t.b);
                    g.box_bounds.add(t.c);
                }
                if g.area > 0.0 {
                    g.centroid = g.centroid / g.area;
                }
                sigs.push(g);
            }

            let near = 2.0 * tol_used;
            let mut dropped: Vec<String> = Vec::new();
            // Candidates come from a grid over the centroids, so a model of many faces (which
            // block instances can produce from a short file) is not compared pair by pair.
            #[derive(Clone, Copy, PartialEq, Eq, Hash)]
            struct Cell {
                x: i64,
                y: i64,
                z: i64,
            }

            let size = near.max(1e-300);
            let cell_of = |p: V3| -> Cell {
                let idx =
                    |v: f64| -> i64 { clamped_i64((v / size).floor(), -(1_i64 << 62), 1_i64 << 62) };
                Cell {
                    x: idx(p.x),
                    y: idx(p.y),
                    z: idx(p.z),
                }
            };
            let mut grid: HashMap<Cell, Vec<usize>> = HashMap::new();
            for j in 0..nf {
                if !(sigs[j].area > 0.0) {
                    continue;
                }
                let b = &sigs[j];
                let home = cell_of(b.centroid);
                let mut duplicate_of: Option<usize> = None;
                for dx in -1_i64..=1 {
                    for dy in -1_i64..=1 {
                        for dz in -1_i64..=1 {
                            let neighbor = Cell {
                                x: home.x.wrapping_add(dx),
                                y: home.y.wrapping_add(dy),
                                z: home.z.wrapping_add(dz),
                            };
                            if let Some(bucket) = grid.get(&neighbor) {
                                for &i in bucket {
                                    let a = &sigs[i];
                                    if (a.area - b.area).abs() <= 1e-5 * a.area
                                        && length(a.centroid - b.centroid) <= near
                                        && length(a.box_bounds.lo - b.box_bounds.lo) <= near
                                        && length(a.box_bounds.hi - b.box_bounds.hi) <= near
                                    {
                                        duplicate_of =
                                            Some(duplicate_of.map_or(i, |prev| prev.min(i)));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(i) = duplicate_of {
                    meshes[j].triangles.clear();
                    dropped.push(format!(
                        "{} (same as {})",
                        model.faces[j].source_id, model.faces[i].source_id
                    ));
                } else if grid.get(&home).map_or(0, Vec::len) < 64 {
                    // Dozens of distinct faces within one tolerance of each other are not worth
                    // telling apart, and without the limit a pile of them is compared pair by pair.
                    grid.entry(home).or_default().push(j);
                }
            }
            if !dropped.is_empty() {
                let preview: Vec<&str> = dropped.iter().take(6).map(String::as_str).collect();
                out.warnings.push(format!(
                    "dropped {} duplicate face(s): {}",
                    dropped.len(),
                    preview.join(", ")
                ));
            }
        }

        if options.heal {
            let healed = Healing::orient(
                &mut meshes,
                &model.faces,
                tol_used,
                diag.max(1e-300),
                options.mirror_y,
            );
            out.reversed_faces = healed.reversed;
            out.sewn_fraction = healed.sewn_fraction;
            out.warnings.extend(healed.notes);
        }

        // One contiguous run of triangles per face, then per pass-through mesh, so `face_ranges`
        // and `face_index` describe the same partition whatever the options.
        let scale = if options.to_metres && model.unit_scale != 1.0 {
            model.unit_scale
        } else {
            1.0
        };
        let mirrored = |p: V3| -> V3 { V3::new(p.x, -p.y, p.z) };
        let total: usize = meshes.iter().map(|m| m.triangles.len()).sum::<usize>()
            + model
                .meshes
                .iter()
                .map(|m| m.triangles.len())
                .sum::<usize>();
        out.triangles
            .reserve(if options.mirror_y { 2 * total } else { total });

        let mut append_tris = |source: &[Triangle], index: usize| {
            let start = out.triangles.len();
            for t0 in source {
                let t = if options.flip_all { t0.flipped() } else { *t0 };
                out.triangles
                    .push(Triangle::new(t.a * scale, t.b * scale, t.c * scale));
            }
            if options.mirror_y {
                let end_orig = out.triangles.len();
                for k in start..end_orig {
                    let t = out.triangles[k];
                    out.triangles
                        .push(Triangle::new(mirrored(t.a), mirrored(t.c), mirrored(t.b)));
                }
            }
            let end = out.triangles.len();
            let clamped_idx = index.min(i32::MAX as usize) as i32;
            out.face_index
                .resize(out.face_index.len() + (end - start), clamped_idx);
            out.face_ranges.push(start..end);
        };

        for (i, m) in meshes.iter().enumerate() {
            append_tris(&m.triangles, i);
        }
        for (i, m) in model.meshes.iter().enumerate() {
            append_tris(&m.triangles, nf + i);
        }
        out.tolerance = tol_used * scale;
        out.max_trim_gap *= scale;

        // The volume is that of the cones from the origin to each triangle. It is summed about a
        // point of the mesh and moved back to the origin through the total area vector, which is
        // zero for a closed mesh. A small body far from the origin then no longer cancels to
        // noise, and an open mesh still reports the value about the origin.
        let mut area = 0.0f64;
        let mut vol = 0.0f64;
        let mut area_vector = V3::ZERO;
        let mut bb = Bounds3::new();
        let ref_pt = out.triangles.first().map_or(V3::ZERO, |t| t.a);
        for t in &out.triangles {
            let n = t.area_vector();
            area += length(n);
            area_vector += n;
            vol += dot(t.a - ref_pt, cross(t.b - ref_pt, t.c - ref_pt));
            bb.add(t.a);
            bb.add(t.b);
            bb.add(t.c);
        }
        out.area = area;
        out.signed_volume = vol / 6.0 + dot(ref_pt, area_vector) / 3.0;
        out.bounds = bb;
        out.warnings.extend(model.warnings.iter().cloned());
        out
    }

    /// Diagnostic: the boundary polygons of one face in its surface's parameter plane.
    pub fn trim_polygons(
        model: &CadModel,
        face: usize,
        options: &TessellationOptions,
    ) -> (bool, Vec<Vec<V2>>, Vec<String>) {
        let (tol, max_edge) = options.in_file_units(model);
        let f = &model.faces[face];
        let sp = SurfaceSampling::new(&f.surface, tol, max_edge);
        let mut builder = TrimBuilder::new(f, &sp, tol, max_edge);
        let trim = builder.build();
        let mut notes = trim.notes;
        notes.push(format!(
            "domain u {}..{} v {}..{} closed {},{} poles {},{},{},{} gap {} divisions u {:?} v {:?}",
            sp.u0,
            sp.u1,
            sp.v0,
            sp.v1,
            f.surface.closed_u,
            f.surface.closed_v,
            sp.pole_u0,
            sp.pole_u1,
            sp.pole_v0,
            sp.pole_v1,
            trim.max_gap,
            sp.u_div,
            sp.v_div
        ));
        let rings = trim.rings.into_iter().map(|r| r.uv).collect();
        (trim.natural, rings, notes)
    }

    pub(crate) fn tessellate_face(
        face: &CadFace,
        sp: &SurfaceSampling,
        tol: f64,
        max_edge: f64,
        vertex_budget: usize,
    ) -> FaceMesh {
        let mut builder = TrimBuilder::new(face, sp, tol, max_edge);
        let trim = builder.build();
        let mut mesh = FaceMesh {
            triangles: Vec::new(),
            gap: trim.max_gap,
            notes: trim.notes,
        };
        if trim.natural {
            mesh.triangles = Self::structured(sp, face.flip);
            return mesh;
        }

        let s = &sp.surface;
        let rings = trim.rings;
        let depth = TrimBuilder::nesting_depth(&rings);
        let areas: Vec<f64> = rings.iter().map(|r| r.area().abs()).collect();
        let min_edge = V2::new(1e-9 * sp.period_u(), 1e-9 * sp.period_v());
        let degenerate = 1e-30 * sp.scale * sp.scale * sp.scale * sp.scale;

        for outer in 0..rings.len() {
            if depth[outer] % 2 != 0 {
                continue;
            }
            // Holes: the rings nested exactly one level inside this one.
            let mut holes: Vec<usize> = Vec::new();
            for h in 0..rings.len() {
                if depth[h] == depth[outer] + 1 && areas[h] < areas[outer] {
                    let h_uv = &rings[h].uv;
                    if Predicates::contains(&rings[outer].uv, h_uv[0])
                        || Predicates::contains(&rings[outer].uv, h_uv[h_uv.len() / 2])
                    {
                        // With several outer rings at this depth, a hole belongs to the smallest one around it.
                        let tighter = (0..rings.len()).any(|o| {
                            o != outer
                                && depth[o] == depth[outer]
                                && areas[o] < areas[outer]
                                && areas[o] > areas[h]
                                && Predicates::contains(&rings[o].uv, h_uv[0])
                        });
                        if !tighter {
                            holes.push(h);
                        }
                    }
                }
            }

            let mut points: Vec<V2> = Vec::new();
            let mut xyz: Vec<V3> = Vec::new();
            let add_ring = |r: &TrimRing, points: &mut Vec<V2>, xyz: &mut Vec<V3>| -> Vec<usize> {
                let base = points.len();
                points.extend_from_slice(&r.uv);
                xyz.extend_from_slice(&r.xyz);
                (base..points.len()).collect()
            };
            let outer_idx = add_ring(&rings[outer], &mut points, &mut xyz);
            let hole_idx: Vec<Vec<usize>> = holes
                .iter()
                .map(|&h| add_ring(&rings[h], &mut points, &mut xyz))
                .collect();

            let (tris, complete) = EarClip::triangulate(&points, &outer_idx, &hole_idx);
            if !complete {
                mesh.notes.push(
                    "the trim boundary crosses itself; part of the face may be missing".to_string(),
                );
            }
            if tris.is_empty() {
                continue;
            }

            let mut rm = RefineMesh::new(points, tris);
            let spacing = |p: V2| sp.spacing(p);
            rm.legalize_all(&spacing);
            if !rm.refine(1.5, 0.2, vertex_budget, min_edge, &spacing) {
                mesh.notes.push(
                    "triangle budget reached; this face is coarser than the tolerance asks for"
                        .to_string(),
                );
            }

            // Interior vertices sit on the surface; boundary vertices keep the edge samples so
            // that neighbouring faces meet exactly.
            let extend_xyz = |xyz: &mut Vec<V3>, uv: &[V2]| {
                if uv.len() > xyz.len() {
                    xyz.reserve(uv.len() - xyz.len());
                    for p in &uv[xyz.len()..] {
                        xyz.push(s.evaluate(p.x, p.y));
                    }
                }
            };
            extend_xyz(&mut xyz, &rm.uv);

            // Check the result against the surface itself and split where the sizing was optimistic:
            // at the middle of every triangle and of each of its sides, which is where a flat
            // triangle is furthest from a curved surface.
            for _ in 0..6 {
                let splits = rm.refine_where(
                    vertex_budget,
                    min_edge,
                    &spacing,
                    |ia, ib, ic, centre, ua, ub, uc| {
                        let a = xyz[ia];
                        let b = xyz[ib];
                        let c = xyz[ic];
                        let n = cross(b - a, c - a);
                        let n2 = dot(n, n);
                        if n2 <= degenerate {
                            return false;
                        }
                        let limit = tol * n2.sqrt();
                        if dot(s.evaluate(centre.x, centre.y) - a, n).abs() > limit {
                            return true;
                        }
                        for m in [(ua + ub) * 0.5, (ub + uc) * 0.5, (uc + ua) * 0.5] {
                            if dot(s.evaluate(m.x, m.y) - a, n).abs() > limit {
                                return true;
                            }
                        }
                        false
                    },
                );
                extend_xyz(&mut xyz, &rm.uv);
                if splits == 0 {
                    break;
                }
            }

            let t = &rm.tri;
            mesh.triangles.reserve(t.len() / 3);
            for tri_idx in t.chunks_exact(3) {
                let a = xyz[tri_idx[0] as usize];
                let b = xyz[tri_idx[1] as usize];
                let c = xyz[tri_idx[2] as usize];
                if length_sq(cross(b - a, c - a)) <= degenerate {
                    continue;
                }
                mesh.triangles.push(if face.flip {
                    Triangle::new(a, c, b)
                } else {
                    Triangle::new(a, b, c)
                });
            }
        }
        mesh
    }

    /// Regular grid over the whole parameter domain.
    pub(crate) fn structured(sp: &SurfaceSampling, flip: bool) -> Vec<Triangle> {
        let s = &sp.surface;
        let us = sp.u_lines();
        let vs = sp.v_lines();
        let nu = us.len();
        let nv = vs.len();
        let mut p = vec![V3::ZERO; nu * nv];
        for i in 0..nu {
            for j in 0..nv {
                p[i * nv + j] = s.evaluate(us[i], vs[j]);
            }
        }
        // Make seams and poles exact so the mesh closes on itself.
        if s.closed_u {
            for j in 0..nv {
                p[(nu - 1) * nv + j] = p[j];
            }
        }
        if s.closed_v {
            for i in 0..nu {
                p[i * nv + nv - 1] = p[i * nv];
            }
        }
        if sp.pole_v0 {
            let p0 = p[0];
            for i in 1..nu {
                p[i * nv] = p0;
            }
        }
        if sp.pole_v1 {
            let p_pole = p[nv - 1];
            for i in 1..nu {
                p[i * nv + nv - 1] = p_pole;
            }
        }
        if sp.pole_u0 {
            let p0 = p[0];
            for item in p.iter_mut().take(nv).skip(1) {
                *item = p0;
            }
        }
        if sp.pole_u1 {
            let p_pole = p[(nu - 1) * nv];
            for j in 1..nv {
                p[(nu - 1) * nv + j] = p_pole;
            }
        }
        let mut out = Vec::with_capacity(2 * (nu - 1) * (nv - 1));
        let mut emit = |a: V3, b: V3, c: V3| {
            if a == b || b == c || a == c {
                return;
            }
            out.push(if flip {
                Triangle::new(a, c, b)
            } else {
                Triangle::new(a, b, c)
            });
        };
        for i in 0..(nu - 1) {
            for j in 0..(nv - 1) {
                let p00 = p[i * nv + j];
                let p10 = p[(i + 1) * nv + j];
                let p11 = p[(i + 1) * nv + j + 1];
                let p01 = p[i * nv + j + 1];
                if length_sq(p00 - p11) <= length_sq(p10 - p01) {
                    emit(p00, p10, p11);
                    emit(p00, p11, p01);
                } else {
                    emit(p00, p10, p01);
                    emit(p10, p11, p01);
                }
            }
        }
        out
    }
}

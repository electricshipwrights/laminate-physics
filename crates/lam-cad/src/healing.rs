//! Boundary sewing and consistent outward shell orientation healing (`Healing`).
//!
//! Files that list loose surfaces (most IGES hulls) say nothing reliable about which way each
//! one faces. Two faces that meet along an edge are consistent when they run along it in opposite
//! directions, so the free boundaries of the face meshes are matched in space and orientation
//! is propagated across them; closed groups are then turned outwards.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use crate::math::{V3, clamped_int, clamped_usize, cross, dot, length, length_sq, normalize};
use crate::model::{CadFace, Triangle};
use crate::tessellate::FaceMesh;

#[derive(Clone, Debug, Default)]
pub(crate) struct HealResult {
    pub reversed: Vec<usize>,
    pub sewn_fraction: f64,
    pub notes: Vec<String>,
}

#[derive(Clone, Copy)]
struct Probe {
    p: V3,
    dir: V3,
    /// Direction from the edge into its face, in the face's plane. Unlike `dir` it does not
    /// depend on which way the face is oriented.
    inward: V3,
    weight: f64,
    face: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    x: i32,
    y: i32,
    z: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PointKey {
    x: u64,
    y: u64,
    z: u64,
}

impl PointKey {
    #[inline]
    fn new(p: V3) -> Self {
        // +0 and -0 are the same point.
        Self {
            x: (if p.x == 0.0 { 0.0 } else { p.x }).to_bits(),
            y: (if p.y == 0.0 { 0.0 } else { p.y }).to_bits(),
            z: (if p.z == 0.0 { 0.0 } else { p.z }).to_bits(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct EdgeKey {
    a: PointKey,
    b: PointKey,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Pair {
    a: i32,
    b: i32,
}

#[derive(Clone, Copy)]
struct ContactItem {
    strength: f64,
    order: usize,
    weight: f64,
    from: usize,
    to: usize,
}

/// Contacts between faces waiting to be followed: a binary heap ordered by strength, then by
/// the order they were added in.
#[derive(Default)]
struct ContactHeap {
    items: Vec<ContactItem>,
    added: usize,
}

impl ContactHeap {
    #[inline]
    fn before(&self, a: usize, b: usize) -> bool {
        let ia = &self.items[a];
        let ib = &self.items[b];
        ia.strength > ib.strength || (ia.strength == ib.strength && ia.order < ib.order)
    }

    fn push(&mut self, weight: f64, from: usize, to: usize) {
        self.items.push(ContactItem {
            strength: weight.abs(),
            order: self.added,
            weight,
            from,
            to,
        });
        self.added += 1;
        let mut i = self.items.len() - 1;
        while i > 0 && self.before(i, (i - 1) / 2) {
            let parent = (i - 1) / 2;
            self.items.swap(i, parent);
            i = parent;
        }
    }

    fn pop(&mut self) -> Option<(f64, usize, usize)> {
        if self.items.is_empty() {
            return None;
        }
        let top = self.items.swap_remove(0);
        let mut i = 0usize;
        loop {
            let mut best = i;
            for child in [2 * i + 1, 2 * i + 2] {
                if child < self.items.len() && self.before(child, best) {
                    best = child;
                }
            }
            if best == i {
                break;
            }
            self.items.swap(i, best);
            i = best;
        }
        Some((top.weight, top.from, top.to))
    }
}

pub struct Healing;

impl Healing {
    /// The most probe points placed along free boundaries, and the most looked at in one grid cell.
    pub const MAX_PROBES: usize = 1 << 21;
    pub const MAX_CELL_PROBES: usize = 64;

    /// Directed edges of `tris` that no other triangle of the same face runs back along, each
    /// with the unit normal of its triangle.
    pub fn free_edges_with_normals(tris: &[Triangle]) -> Vec<(V3, V3, V3)> {
        let mut count: HashMap<EdgeKey, i32> = HashMap::with_capacity(tris.len() * 3);
        for t in tris {
            let ka = PointKey::new(t.a);
            let kb = PointKey::new(t.b);
            let kc = PointKey::new(t.c);
            *count.entry(EdgeKey { a: ka, b: kb }).or_insert(0) += 1;
            *count.entry(EdgeKey { a: kb, b: kc }).or_insert(0) += 1;
            *count.entry(EdgeKey { a: kc, b: ka }).or_insert(0) += 1;
        }
        let mut out: Vec<(V3, V3, V3)> = Vec::new();
        for t in tris {
            let mut n: Option<V3> = None;
            for (p, q) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                let back = count
                    .get(&EdgeKey {
                        a: PointKey::new(q),
                        b: PointKey::new(p),
                    })
                    .copied()
                    .unwrap_or(0);
                if back == 0 {
                    let normal =
                        *n.get_or_insert_with(|| normalize(cross(t.b - t.a, t.c - t.a)));
                    out.push((p, q, normal));
                }
            }
        }
        out
    }

    /// Directed edges of `tris` that no other triangle of the same face runs back along.
    pub fn free_edges(tris: &[Triangle]) -> Vec<(V3, V3)> {
        let mut count: HashMap<EdgeKey, i32> = HashMap::with_capacity(tris.len() * 3);
        for t in tris {
            let ka = PointKey::new(t.a);
            let kb = PointKey::new(t.b);
            let kc = PointKey::new(t.c);
            *count.entry(EdgeKey { a: ka, b: kb }).or_insert(0) += 1;
            *count.entry(EdgeKey { a: kb, b: kc }).or_insert(0) += 1;
            *count.entry(EdgeKey { a: kc, b: ka }).or_insert(0) += 1;
        }
        let mut out: Vec<(V3, V3)> = Vec::new();
        for t in tris {
            for (p, q) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                let back = count
                    .get(&EdgeKey {
                        a: PointKey::new(q),
                        b: PointKey::new(p),
                    })
                    .copied()
                    .unwrap_or(0);
                if back == 0 {
                    out.push((p, q));
                }
            }
        }
        out
    }

    /// Sews free boundaries across `meshes` and turns closed/open groups consistently outwards.
    /// `mirror_y`: the model is one half of a shape that is symmetric about `y = 0`.
    pub(crate) fn orient(
        meshes: &mut [FaceMesh],
        faces: &[CadFace],
        tol: f64,
        scale: f64,
        mirror_y: bool,
    ) -> HealResult {
        let mut result = HealResult::default();
        let nf = meshes.len();
        if nf == 0 {
            return result;
        }

        // Probe points along every free boundary, a search radius apart.
        let radius = (4.0 * tol).max(1e-6 * scale);
        let free: Vec<Vec<(V3, V3, V3)>> = (0..nf)
            .map(|f| Self::free_edges_with_normals(&meshes[f].triangles))
            .collect();

        // A boundary can be out of all proportion to the model (a damaged file whose trimming
        // curve runs off to a point billions of model sizes away). No sound edge is longer than
        // the model, so one that is gets the probes of an edge that long and no more; and if
        // the probes still number more than `MAX_PROBES`, they are spaced further apart.
        let mut wanted = 0.0f64;
        let mut lo = V3::splat(f64::INFINITY);
        let mut hi = V3::splat(f64::NEG_INFINITY);
        for edges in &free {
            for &(p, q, _) in edges {
                wanted += ((length(q - p).min(scale) / radius).ceil()).max(1.0);
                lo = lo.min(p.min(q));
                hi = hi.max(p.max(q));
            }
        }
        let spacing = radius * (wanted / (Self::MAX_PROBES as f64)).max(1.0);
        let mut probes: Vec<Probe> = Vec::new();
        let mut boundary_length = vec![0.0f64; nf];
        for (f, edges) in free.iter().enumerate() {
            for &(p, q, normal) in edges {
                let d = q - p;
                let len = length(d);
                if !(len > 0.0) || !len.is_finite() {
                    continue;
                }
                boundary_length[f] += len;
                let n = clamped_usize((len.min(scale) / spacing).ceil(), 1, Self::MAX_PROBES);
                let dir = d / len;
                let inward = cross(normal, dir);
                for k in 0..n {
                    probes.push(Probe {
                        p: p + d * (((k as f64) + 0.5) / (n as f64)),
                        dir,
                        inward,
                        weight: len / (n as f64),
                        face: f as i32,
                    });
                }
            }
        }

        // Cells are counted from the corner of the boundaries' bounding box and are never smaller
        // than its size / 2^30, so no two distant probes share a cell because an index ran out.
        let extent = if probes.is_empty() {
            0.0
        } else {
            (hi.x - lo.x).max((hi.y - lo.y).max(hi.z - lo.z))
        };
        let cell_size = radius.max(extent / ((1_u64 << 30) as f64));
        let key_of = |p: V3| -> Key {
            let cell =
                |v: f64| -> i32 { clamped_int((v / cell_size).floor(), 0, 1 << 30) as i32 };
            Key {
                x: cell(p.x - lo.x),
                y: cell(p.y - lo.y),
                z: cell(p.z - lo.z),
            }
        };
        let mut grid: HashMap<Key, Vec<i32>> = HashMap::new();
        for (i, pr) in probes.iter().enumerate() {
            grid.entry(key_of(pr.p)).or_default().push(i as i32);
        }

        // For each probe, the nearest probe of another face within the radius votes.
        let mut votes: BTreeMap<Pair, f64> = BTreeMap::new(); // > 0: the two faces agree as they are
        let mut matched = vec![0.0f64; nf];
        for (self_idx, pr) in probes.iter().enumerate() {
            let k = key_of(pr.p);
            let mut best: Option<usize> = None;
            let mut best_d = radius * radius;
            for dx in -1_i32..=1 {
                for dy in -1_i32..=1 {
                    for dz in -1_i32..=1 {
                        let neighbor_key = Key {
                            x: k.x.wrapping_add(dx),
                            y: k.y.wrapping_add(dy),
                            z: k.z.wrapping_add(dz),
                        };
                        let Some(cell) = grid.get(&neighbor_key) else {
                            continue;
                        };
                        // A crowded cell means boundaries much shorter than the radius, where
                        // matching says little; looking at only some of them keeps the work linear.
                        for &j32 in cell.iter().take(Self::MAX_CELL_PROBES) {
                            let j = j32 as usize;
                            if j == self_idx {
                                continue;
                            }
                            let o = &probes[j];
                            // A face can meet itself along a seam: that closes it, but says
                            // nothing about its orientation.
                            if o.face == pr.face && dot(o.dir, pr.dir) > -0.5 {
                                continue;
                            }
                            let d = length_sq(o.p - pr.p);
                            if d < best_d
                                || (d == best_d
                                    && best.is_some_and(|b| probes[b].face == pr.face))
                            {
                                best_d = d;
                                best = Some(j);
                            }
                        }
                    }
                }
            }
            let Some(best_idx) = best else {
                continue;
            };
            let other = &probes[best_idx];
            let c = dot(pr.dir, other.dir);
            matched[pr.face as usize] += pr.weight;
            if c.abs() < 0.5 || other.face == pr.face {
                continue;
            }
            // Two faces that leave the edge on the same side overlap there, or merely continue
            // each other's outer boundary past a shared corner: neither relates their orientations.
            if dot(pr.inward, other.inward) > 0.9 {
                continue;
            }
            let pair = if pr.face < other.face {
                Pair {
                    a: pr.face,
                    b: other.face,
                }
            } else {
                Pair {
                    a: other.face,
                    b: pr.face,
                }
            };
            // Opposite directions along the shared edge: consistent.
            *votes.entry(pair).or_insert(0.0) += if c < 0.0 { pr.weight } else { -pr.weight };
        }
        let total_boundary: f64 = boundary_length.iter().sum();
        result.sewn_fraction = if total_boundary > 0.0 {
            matched.iter().sum::<f64>() / total_boundary
        } else {
            1.0
        };

        let mut adjacency: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nf];
        for (&pair, &w) in &votes {
            if w != 0.0 {
                adjacency[pair.a as usize].push((pair.b as usize, w));
                adjacency[pair.b as usize].push((pair.a as usize, w));
            }
        }

        let face_area: Vec<f64> = (0..nf)
            .map(|f| {
                meshes[f]
                    .triangles
                    .iter()
                    .map(|t| length(t.area_vector()))
                    .sum()
            })
            .collect();

        // Grow each connected group from its largest face, strongest contacts first.
        let mut flip = vec![false; nf];
        let mut group = vec![-1_isize; nf];
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut seeds: Vec<usize> = (0..nf).collect();
        seeds.sort_by(|&a, &b| {
            face_area[b]
                .partial_cmp(&face_area[a])
                .unwrap_or(Ordering::Equal)
        });
        for seed in seeds {
            if group[seed] >= 0 {
                continue;
            }
            let g = groups.len() as isize;
            let mut members = vec![seed];
            group[seed] = g;
            // Strongest contact first, and among equals the one found first.
            let mut frontier = ContactHeap::default();
            for &(next, w) in &adjacency[seed] {
                frontier.push(w, seed, next);
            }
            while let Some((w, from, to)) = frontier.pop() {
                if group[to] >= 0 {
                    continue;
                }
                group[to] = g;
                flip[to] = if w > 0.0 { flip[from] } else { !flip[from] };
                members.push(to);
                for &(next, wn) in &adjacency[to] {
                    if group[next] < 0 {
                        frontier.push(wn, to, next);
                    }
                }
            }
            groups.push(members);
        }

        let mut conflicts: Vec<(usize, usize, f64)> = Vec::new();
        for (&pair, &w) in &votes {
            if w != 0.0 {
                let agree = flip[pair.a as usize] == flip[pair.b as usize];
                if agree != (w > 0.0) {
                    conflicts.push((pair.a as usize, pair.b as usize, w.abs()));
                }
            }
        }
        if !conflicts.is_empty() {
            conflicts.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(Ordering::Equal));
            let shown: Vec<String> = conflicts
                .iter()
                .take(4)
                .map(|&(a, b, _)| format!("{}/{}", faces[a].source_id, faces[b].source_id))
                .collect();
            result.notes.push(format!(
                "{} face contacts could not be oriented consistently (faces {}); the surface may overlap itself there",
                conflicts.len(),
                shown.join(", ")
            ));
        }

        // Reference point for "outwards" on open shells: the middle of the whole model.
        let mut model_centroid = V3::ZERO;
        let mut model_area = 0.0f64;
        for m in meshes.iter() {
            for t in &m.triangles {
                let a = length(t.area_vector());
                model_centroid += (t.a + t.b + t.c) * (a / 3.0);
                model_area += a;
            }
        }
        if model_area > 0.0 {
            model_centroid = model_centroid / model_area;
        }
        if mirror_y {
            model_centroid.y = 0.0;
        }

        for members in groups {
            let trusted: Vec<usize> = members
                .iter()
                .copied()
                .filter(|&f| faces[f].oriented)
                .collect();
            let reverse_group = if !trusted.is_empty() {
                // The file vouches for some faces: follow the (area-weighted) majority of them.
                let mut keep = 0.0f64;
                let mut turn = 0.0f64;
                for f in trusted {
                    if flip[f] {
                        turn += face_area[f];
                    } else {
                        keep += face_area[f];
                    }
                }
                turn > keep
            } else {
                let mut open = 0.0f64;
                let mut total = 0.0f64;
                for &f in &members {
                    open += boundary_length[f] - matched[f].min(boundary_length[f]);
                    total += boundary_length[f];
                }
                let closed = total == 0.0 || open <= 0.02 * total;
                if closed {
                    // About a point of the group, not the origin: a small body far away would
                    // otherwise lose its sign to cancellation.
                    let mut vol = 0.0f64;
                    let mut ref_pt = V3::ZERO;
                    for &f in &members {
                        if let Some(first) = meshes[f].triangles.first() {
                            ref_pt = first.a;
                            break;
                        }
                    }
                    for &f in &members {
                        let sign = if flip[f] { -1.0 } else { 1.0 };
                        for t in &meshes[f].triangles {
                            vol += sign * dot(t.a - ref_pt, cross(t.b - ref_pt, t.c - ref_pt));
                        }
                    }
                    vol < 0.0
                } else {
                    // An open shell (a hull without deck or centre plane) encloses nothing, but it
                    // still wraps around the middle of the model: outwards is away from there.
                    let centroid = model_centroid;
                    let area: f64 = members.iter().map(|&f| face_area[f]).sum();
                    let mut vol = 0.0f64;
                    for &f in &members {
                        let sign = if flip[f] { -1.0 } else { 1.0 };
                        for t in &meshes[f].triangles {
                            vol +=
                                sign * dot(t.a - centroid, cross(t.b - centroid, t.c - centroid));
                        }
                    }
                    if vol.abs() / 6.0 > 1e-4 * area * area.sqrt() {
                        vol < 0.0
                    } else {
                        // Flat sheets have no such side: disturb the file as little as possible.
                        let mut keep = 0.0f64;
                        let mut turn = 0.0f64;
                        for &f in &members {
                            if flip[f] {
                                turn += face_area[f];
                            } else {
                                keep += face_area[f];
                            }
                        }
                        turn > keep
                    }
                }
            };
            for f in members {
                if flip[f] != reverse_group {
                    result.reversed.push(f);
                    for t in &mut meshes[f].triangles {
                        *t = t.flipped();
                    }
                }
            }
        }
        result.reversed.sort_unstable();
        result
    }
}

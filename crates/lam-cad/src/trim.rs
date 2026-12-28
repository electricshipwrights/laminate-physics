//! Trimmed B-Rep face boundary extraction, periodic seam unwrapping, and pole bridging (`TrimBuilder`).

use std::cmp::Ordering;

use crate::math::{V2, V3, clamped_int, clamped_usize, dot, length};
use crate::model::{CadEdge, CadFace, EdgeGeometry, TrimSide};
use crate::nurbs::NurbsSurface;
use crate::predicates::Predicates;
use crate::surface_sampling::SurfaceSampling;

/// A closed boundary polygon of a trimmed face: parameters (possibly unwrapped past a periodic
/// seam) and the model-space point of every vertex.
#[derive(Clone, Debug, Default)]
pub(crate) struct TrimRing {
    pub uv: Vec<V2>,
    pub xyz: Vec<V3>,
}

impl TrimRing {
    #[inline]
    pub fn area(&self) -> f64 {
        Predicates::signed_area(&self.uv)
    }

    pub fn shift(&mut self, d: V2) {
        for p in &mut self.uv {
            *p += d;
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct TrimResult {
    /// The face covers the whole natural domain of its surface; `rings` is empty.
    pub natural: bool,
    pub rings: Vec<TrimRing>,
    /// Worst distance from a boundary sample to the surface.
    pub max_gap: f64,
    pub notes: Vec<String>,
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    uv: V2,
    xyz: V3,
    /// Distance from `xyz` to the surface point at `uv`.
    gap: f64,
    /// The parameter is undetermined here (the surface is singular): filled in from a neighbour.
    free_u: bool,
    free_v: bool,
}

impl Sample {
    fn new(uv: V2, xyz: V3) -> Self {
        Self {
            uv,
            xyz,
            gap: 0.0,
            free_u: false,
            free_v: false,
        }
    }
}

/// One trim loop followed through the parameter plane without wrapping.
#[derive(Clone, Debug, Default)]
struct LoopPath {
    uv: Vec<V2>,
    xyz: Vec<V3>,
    /// Net number of periods travelled along `u` / `v`; a closed loop has `(0, 0)`.
    wind_u: i32,
    wind_v: i32,
}

#[derive(Clone, Copy, Debug)]
struct PoleJoin {
    /// `path[run_start..=run_end]` walks along the collapsed edge; `run_end` is the first sample past it.
    run_start: usize,
    run_end: usize,
    u: bool,
    v: bool,
}

/// Turns the trim loops of one face into closed polygons in the surface's parameter plane.
pub(crate) struct TrimBuilder<'a> {
    face: &'a CadFace,
    sp: &'a SurfaceSampling,
    tol: f64,
    max_edge: f64,
    notes: Vec<String>,
    max_gap: f64,
    samples_left: isize,
    searches_left: isize,
}

impl<'a> TrimBuilder<'a> {
    /// The most points one edge is sampled at, beyond those at its curve's own knots, and the
    /// most for all edges of a face together: the trim polygon is triangulated by ear clipping,
    /// which takes time with the square of its size when the polygon is a tangle.
    pub const MAX_SAMPLES: usize = 1 << 13;
    pub const MAX_FACE_SAMPLES: isize = 1 << 15;
    /// The most off-surface points of one face that are searched for from every seed.
    pub const MAX_SEARCHES: isize = 1 << 12;

    pub fn new(face: &'a CadFace, sampling: &'a SurfaceSampling, tol: f64, max_edge: f64) -> Self {
        Self {
            face,
            sp: sampling,
            tol,
            max_edge,
            notes: Vec::new(),
            max_gap: 0.0,
            samples_left: Self::MAX_FACE_SAMPLES,
            searches_left: Self::MAX_SEARCHES,
        }
    }

    #[inline]
    fn s(&self) -> &'a NurbsSurface {
        &self.sp.surface
    }

    #[inline]
    fn edge_limit(&self) -> usize {
        (self.samples_left.max(0) as usize).min(Self::MAX_SAMPLES)
    }

    /// Samples `f` over the spans in `breaks` so that chords stay within `tol` of the curve and are
    /// no longer than `max_edge`. The result depends only on the curve, so two faces that share an
    /// edge get identical points.
    pub fn sample_curve<F>(
        breaks: &[f64],
        degree: usize,
        tol: f64,
        max_edge: f64,
        limit: usize,
        f: F,
    ) -> (Vec<f64>, Vec<V3>)
    where
        F: Fn(f64) -> V3,
    {
        if breaks.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut ts: Vec<f64> = Vec::new();
        let mut ps: Vec<V3> = Vec::new();
        // Each piece is halved until it is within tolerance, but only so often that the whole
        // curve stays within `limit`: a curve out of all proportion to the tolerance (a control
        // point a billion model sizes away) would otherwise be cut 65,536 times a piece.
        let pieces = if degree <= 1 { 1 } else { degree.min(4) };
        let base_spans = pieces * (breaks.len() - 1).max(1);
        let mut max_depth = 0usize;
        while max_depth < 16 && (base_spans << (max_depth + 1)) <= limit {
            max_depth += 1;
        }

        fn chord_distance(p: V3, a: V3, b: V3) -> f64 {
            let ab = b - a;
            let l2 = dot(ab, ab);
            if l2 <= 0.0 {
                return length(p - a);
            }
            let t = (dot(p - a, ab) / l2).clamp(0.0, 1.0);
            length(p - (a + ab * t))
        }

        #[allow(clippy::too_many_arguments)]
        fn refine_seg<F: Fn(f64) -> V3>(
            ta: f64,
            pa: V3,
            tb: f64,
            pb: V3,
            depth: usize,
            max_depth: usize,
            tol: f64,
            max_edge: f64,
            f: &F,
            ts: &mut Vec<f64>,
            ps: &mut Vec<V3>,
        ) {
            let tm = 0.5 * (ta + tb);
            let pm = f(tm);
            let too_long = max_edge > 0.0 && length(pb - pa) > max_edge;
            if depth < max_depth && (too_long || chord_distance(pm, pa, pb) > tol) {
                refine_seg(ta, pa, tm, pm, depth + 1, max_depth, tol, max_edge, f, ts, ps);
                ts.push(tm);
                ps.push(pm);
                refine_seg(tm, pm, tb, pb, depth + 1, max_depth, tol, max_edge, f, ts, ps);
            }
        }

        let mut ta = breaks[0];
        let mut pa = f(ta);
        ts.push(ta);
        ps.push(pa);
        for i in 1..breaks.len() {
            let t0 = breaks[i - 1];
            let t1 = breaks[i];
            for k in 1..=pieces {
                let tb = if k == pieces {
                    t1
                } else {
                    t0 + (t1 - t0) * (k as f64) / (pieces as f64)
                };
                let pb = f(tb);
                refine_seg(
                    ta, pa, tb, pb, 0, max_depth, tol, max_edge, &f, &mut ts, &mut ps,
                );
                ts.push(tb);
                ps.push(pb);
                ta = tb;
                pa = pb;
            }
        }
        (ts, ps)
    }

    #[inline]
    fn pole_tolerance(&self) -> f64 {
        (1e-7 * self.sp.scale).max(1e-3 * self.tol)
    }

    fn located(&mut self, p: V3, hint: Option<V2>) -> Sample {
        // A point that is not on the surface costs a search from every seed. Trim curves of real
        // files run a little off their surface often enough, but a face whose curves are nowhere
        // near it (a damaged file) would pay that for every sample; past `MAX_SEARCHES` such
        // points, the rest are followed from the previous sample alone.
        let (uv, dist) = self.sp.invert(p, hint, self.searches_left > 0);
        if dist > 1e-7 * self.sp.scale {
            self.searches_left -= 1;
        }
        let mut out = Sample {
            uv,
            xyz: p,
            gap: dist,
            free_u: false,
            free_v: false,
        };
        let nv = self.sp.lat_v.len();
        let eps = self.pole_tolerance();
        if self.sp.pole_v0 && length(p - self.sp.lat[0]) <= eps {
            out.uv.y = self.sp.v0;
            out.free_u = true;
        } else if self.sp.pole_v1 && length(p - self.sp.lat[nv - 1]) <= eps {
            out.uv.y = self.sp.v1;
            out.free_u = true;
        }
        if self.sp.pole_u0 && length(p - self.sp.lat[0]) <= eps {
            out.uv.x = self.sp.u0;
            out.free_v = true;
        } else if self.sp.pole_u1 && length(p - self.sp.lat[self.sp.lat.len() - nv]) <= eps {
            out.uv.x = self.sp.u1;
            out.free_v = true;
        }
        out
    }

    fn locate_all(&mut self, ps: &[V3], incoming: Option<V2>) -> Vec<Sample> {
        let mut hint = incoming;
        let mut found = Vec::with_capacity(ps.len());
        for &p in ps {
            let smp = self.located(p, hint);
            hint = if smp.free_u || smp.free_v {
                hint
            } else {
                Some(smp.uv)
            };
            found.push(smp);
        }
        found
    }

    /// Samples one edge in loop order. `incoming` is where the previous edge ended in the
    /// parameter plane, which is where this one should start.
    fn sample_edge(&mut self, e: &CadEdge, incoming: Option<V2>) -> Vec<Sample> {
        let mut backwards = e.reversed;
        let low_first = e.t0.unwrap_or(f64::NEG_INFINITY) <= e.t1.unwrap_or(f64::INFINITY);
        let snap = (100.0 * self.tol).max(1e-4 * self.sp.scale);

        // Ends go onto the file's vertices (unless the vertex is clearly somewhere else).
        let snap_ends = |ps: &mut [V3]| {
            if ps.is_empty() {
                return;
            }
            let first_v = if low_first {
                e.start_vertex
            } else {
                e.end_vertex
            };
            let last_v = if low_first {
                e.end_vertex
            } else {
                e.start_vertex
            };
            if let Some(v) = first_v
                && length(ps[0] - v) <= snap
            {
                ps[0] = v;
            }
            let last_idx = ps.len() - 1;
            if let Some(v) = last_v
                && length(ps[last_idx] - v) <= snap
            {
                ps[last_idx] = v;
            }
        };

        let surf = self.s();
        let limit = self.edge_limit();
        match &e.geometry {
            EdgeGeometry::UvCurve(c) => {
                let (lo, hi) = c.domain();
                let ta = e.t0.unwrap_or(lo);
                let tb = e.t1.unwrap_or(hi);
                if ta > tb {
                    backwards = !backwards;
                }
                let (ts, ps) = Self::sample_curve(
                    &c.breaks(Some(ta), Some(tb)),
                    c.degree.max(2),
                    self.tol,
                    self.max_edge,
                    limit,
                    |t| {
                        let q = c.evaluate(t);
                        surf.evaluate(q.x, q.y)
                    },
                );
                self.samples_left -= ts.len() as isize;
                let mut out = Vec::with_capacity(ts.len());
                for (t, p) in ts.into_iter().zip(ps) {
                    let q = c.evaluate(t);
                    out.push(Sample::new(V2::new(q.x, q.y), p));
                }
                if backwards {
                    out.reverse();
                }
                out
            }
            EdgeGeometry::XyzCurve(c) => {
                let (lo, hi) = c.domain();
                let ta = e.t0.unwrap_or(lo);
                let tb = e.t1.unwrap_or(hi);
                if ta > tb {
                    backwards = !backwards;
                }
                let (mut ts, mut ps) = Self::sample_curve(
                    &c.breaks(Some(ta), Some(tb)),
                    c.degree,
                    self.tol,
                    self.max_edge,
                    limit,
                    |t| c.evaluate(t),
                );
                self.samples_left -= ts.len() as isize;
                snap_ends(&mut ps);
                if backwards {
                    ts.reverse();
                    ps.reverse();
                }
                let located = self.locate_all(&ps, incoming);
                self.follow_in_parameter_space(&located, &ts, &|t| c.evaluate(t))
            }
            EdgeGeometry::UvPoints(pts) => {
                let mut out: Vec<Sample> = pts
                    .iter()
                    .map(|&q| Sample::new(q, surf.evaluate(q.x, q.y)))
                    .collect();
                if backwards {
                    out.reverse();
                }
                out
            }
            EdgeGeometry::XyzPoints(pts) => {
                let mut ps = pts.clone();
                snap_ends(&mut ps);
                if backwards {
                    ps.reverse();
                }
                let located = self.locate_all(&ps, incoming);
                let ts: Vec<f64> = (0..ps.len()).map(|i| i as f64).collect();
                self.follow_in_parameter_space(&located, &ts, &|t| {
                    let i = clamped_int(t, 0, (ps.len() as isize) - 2) as usize;
                    ps[i] + (ps[i + 1] - ps[i]) * (t - (i as f64))
                })
            }
        }
    }

    /// Adds samples where the edge's image in the parameter plane bends away from the polygon
    /// through the existing samples.
    fn follow_in_parameter_space(
        &mut self,
        samples: &[Sample],
        ts: &[f64],
        curve: &dyn Fn(f64) -> V3,
    ) -> Vec<Sample> {
        if samples.len() < 2 || samples.len() != ts.len() {
            return samples.to_vec();
        }
        let mut out: Vec<Sample> = Vec::with_capacity(samples.len());
        out.push(samples[0]);
        // Corners that need this are few. A curve that lies nowhere near the surface has an image
        // that jumps about between any two samples, and would be refined everywhere.
        let mut extra = (256 + samples.len()) as isize;
        for i in 1..samples.len() {
            self.refine_in_parameter_space(
                samples[i - 1],
                ts[i - 1],
                samples[i],
                ts[i],
                0,
                &mut extra,
                curve,
                &mut out,
            );
            out.push(samples[i]);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_in_parameter_space(
        &mut self,
        a: Sample,
        ta: f64,
        b: Sample,
        tb: f64,
        depth: usize,
        extra: &mut isize,
        curve: &dyn Fn(f64) -> V3,
        out: &mut Vec<Sample>,
    ) {
        if depth >= 6 || *extra <= 0 || a.free_u || a.free_v || b.free_u || b.free_v {
            return;
        }
        *extra -= 1;
        let tm = 0.5 * (ta + tb);
        let mut mid = self.located(curve(tm), Some(a.uv));
        if mid.free_u || mid.free_v {
            return;
        }
        let s = self.s();
        let tu = self.sp.period_u();
        let tv = self.sp.period_v();
        let mut q = b.uv;
        if s.closed_u {
            q.x = Self::near(q.x, a.uv.x, tu);
            mid.uv.x = Self::near(mid.uv.x, a.uv.x, tu);
        }
        if s.closed_v {
            q.y = Self::near(q.y, a.uv.y, tv);
            mid.uv.y = Self::near(mid.uv.y, a.uv.y, tv);
        }
        // Distance of the mid sample from the chord, in grid cells.
        let h = self.sp.spacing(mid.uv);
        let d = V2::new((q.x - a.uv.x) / h.x, (q.y - a.uv.y) / h.y);
        let m = V2::new((mid.uv.x - a.uv.x) / h.x, (mid.uv.y - a.uv.y) / h.y);
        let l2 = d.x * d.x + d.y * d.y;
        if l2 <= 1e-24 {
            return;
        }
        let along = ((m.x * d.x + m.y * d.y) / l2).clamp(0.0, 1.0);
        let off = V2::new(m.x - along * d.x, m.y - along * d.y);
        let dist2 = off.x * off.x + off.y * off.y;
        if dist2 <= 0.01 * l2 {
            return;
        }
        let mut wrapped = mid;
        (wrapped.uv.x, wrapped.uv.y) = s.wrap(mid.uv.x, mid.uv.y);
        self.refine_in_parameter_space(a, ta, wrapped, tm, depth + 1, extra, curve, out);
        out.push(wrapped);
        self.refine_in_parameter_space(wrapped, tm, b, tb, depth + 1, extra, curve, out);
    }

    /// Shift of `x` by whole periods that brings it closest to `ref_val`.
    #[inline]
    fn near(x: f64, ref_val: f64, period: f64) -> f64 {
        x - ((x - ref_val) / period).round() * period
    }

    fn build_loop(&mut self, edges: &[CadEdge]) -> Option<LoopPath> {
        let mut segs: Vec<Vec<Sample>> = Vec::new();
        let mut hint: Option<V2> = None;
        for e in edges {
            let smp = self.sample_edge(e, hint);
            if smp.len() >= 2 {
                let tail = smp[smp.len() - 1];
                hint = if tail.free_u || tail.free_v {
                    None
                } else {
                    Some(tail.uv)
                };
                segs.push(smp);
            }
        }
        if segs.is_empty() {
            return None;
        }
        // The first edge started without knowing where the loop comes from: if its first sample
        // landed badly, try again from the end of the last edge.
        if let Some(from) = hint
            && edges.len() > 1
            && !edges[0].is_parameter_space()
            && segs[0][0].gap > 1e-7 * self.sp.scale
        {
            let again = self.located(segs[0][0].xyz, Some(from));
            if again.gap < 0.5 * segs[0][0].gap {
                segs[0][0] = again;
            }
        }
        for seg in &segs {
            for smp in seg {
                self.max_gap = self.max_gap.max(smp.gap);
            }
        }

        // Files do not always get edge directions right: turn an edge around when its far end is
        // clearly the one that continues the chain.
        let pole_tol = self.pole_tolerance();
        if segs.len() >= 2 {
            let dist = |a: V3, b: V3| -> f64 { length(a - b) };
            let (via_end, via_start) = {
                let f = &segs[0];
                let g = &segs[1];
                let ve = dist(f[f.len() - 1].xyz, g[0].xyz)
                    .min(dist(f[f.len() - 1].xyz, g[g.len() - 1].xyz));
                let vs = dist(f[0].xyz, g[0].xyz).min(dist(f[0].xyz, g[g.len() - 1].xyz));
                (ve, vs)
            };
            if via_start < 0.5 * via_end && via_end > pole_tol {
                segs[0].reverse();
            }
            for k in 1..segs.len() {
                let tail = segs[k - 1][segs[k - 1].len() - 1].xyz;
                let to_start = dist(tail, segs[k][0].xyz);
                let to_end = dist(tail, segs[k][segs[k].len() - 1].xyz);
                if to_end < 0.5 * to_start && to_start > pole_tol {
                    segs[k].reverse();
                }
            }
        }

        // Singular samples take their free parameter from the neighbour on the same edge. An edge
        // that sits entirely on a pole carries no information and is dropped.
        let mut kept: Vec<Vec<Sample>> = Vec::new();
        let mut jump_u: Vec<bool> = Vec::new();
        let mut jump_v: Vec<bool> = Vec::new();
        let mut pending_u = false;
        let mut pending_v = false;
        for mut seg in segs {
            let all_u = seg.iter().all(|s| s.free_u);
            let all_v = seg.iter().all(|s| s.free_v);
            if all_u || all_v {
                pending_u = pending_u || all_u;
                pending_v = pending_v || all_v;
                continue;
            }
            let n = seg.len();
            let head_u = seg[0].free_u;
            let tail_u = seg[n - 1].free_u;
            let head_v = seg[0].free_v;
            let tail_v = seg[n - 1].free_v;
            for i in 1..n {
                if seg[i].free_u && !seg[i - 1].free_u {
                    seg[i].uv.x = seg[i - 1].uv.x;
                    seg[i].free_u = false;
                }
                if seg[i].free_v && !seg[i - 1].free_v {
                    seg[i].uv.y = seg[i - 1].uv.y;
                    seg[i].free_v = false;
                }
            }
            for i in (0..(n - 1)).rev() {
                if seg[i].free_u && !seg[i + 1].free_u {
                    seg[i].uv.x = seg[i + 1].uv.x;
                    seg[i].free_u = false;
                }
                if seg[i].free_v && !seg[i + 1].free_v {
                    seg[i].uv.y = seg[i + 1].uv.y;
                    seg[i].free_v = false;
                }
            }
            kept.push(seg);
            jump_u.push(pending_u || head_u);
            jump_v.push(pending_v || head_v);
            pending_u = tail_u;
            pending_v = tail_v;
        }
        if kept.is_empty() {
            return None;
        }
        // Whatever is pending after the last edge belongs to the join back to the first one.
        jump_u[0] = jump_u[0] || pending_u;
        jump_v[0] = jump_v[0] || pending_v;

        let s = self.s();
        // Start right after a pole crossing when there is one: the walk then never has to guess
        // how the loop closes.
        if let Some(k) =
            (0..kept.len()).find(|&k| (jump_u[k] && s.closed_u) || (jump_v[k] && s.closed_v))
            && k > 0
        {
            kept.rotate_left(k);
            jump_u.rotate_left(k);
            jump_v.rotate_left(k);
        }

        let tu = self.sp.period_u();
        let tv = self.sp.period_v();
        // Edge ends that meet within the file's own rounding are one vertex.
        let join_tol = 1e-7 * self.sp.scale;
        let mut path = LoopPath::default();
        let mut joins: Vec<PoleJoin> = Vec::new();
        for (k, seg) in kept.iter().enumerate() {
            for (i, smp) in seg.iter().enumerate() {
                let mut q = smp.uv;
                if let Some(&last) = path.uv.last() {
                    if s.closed_u {
                        q.x = Self::near(q.x, last.x, tu);
                    }
                    if s.closed_v {
                        q.y = Self::near(q.y, last.y, tv);
                    }
                    if i == 0 {
                        let pole = jump_u[k] || jump_v[k];
                        if !pole && length(smp.xyz - path.xyz[path.xyz.len() - 1]) <= join_tol {
                            continue;
                        }
                        if pole {
                            let start = path.uv.len();
                            self.append_pole_run(&mut path, q, smp.xyz);
                            let open_u = jump_u[k] && s.closed_u;
                            let open_v = jump_v[k] && s.closed_v;
                            if open_u || open_v {
                                joins.push(PoleJoin {
                                    run_start: start,
                                    run_end: path.uv.len() - 1,
                                    u: open_u,
                                    v: open_v,
                                });
                            }
                            continue;
                        }
                    }
                }
                path.uv.push(q);
                path.xyz.push(smp.xyz);
            }
        }
        if path.uv.len() < 2 {
            return None;
        }

        let closes_over_pole = jump_u[0] || jump_v[0];
        if !joins.is_empty() {
            self.settle_pole_joins(&mut path, &joins);
        }

        let first = path.uv[0];
        let last = path.uv[path.uv.len() - 1];
        if closes_over_pole {
            // The loop returns along the collapsed edge; nothing winds.
            let first_xyz = path.xyz[0];
            self.append_pole_run(&mut path, first, first_xyz);
            path.uv.pop();
            path.xyz.pop();
        } else {
            if s.closed_u {
                path.wind_u = clamped_int(((last.x - first.x) / tu).round(), -4096, 4096) as i32;
            }
            if s.closed_v {
                path.wind_v = clamped_int(((last.y - first.y) / tv).round(), -4096, 4096) as i32;
            }
            // The last sample repeats the first (shifted by the winding).
            let repeats =
                length(path.xyz[path.xyz.len() - 1] - path.xyz[0]) <= join_tol.max(1e-6 * self.sp.scale);
            if (repeats || path.wind_u != 0 || path.wind_v != 0) && path.uv.len() > 2 {
                path.uv.pop();
                path.xyz.pop();
            }
        }
        Some(path)
    }

    /// Appends `q`, walking there in steps of the local grid spacing. Used along collapsed (pole)
    /// edges, where every parameter value is the same point, so the triangulation gets vertices
    /// to fan from.
    fn append_pole_run(&self, path: &mut LoopPath, q: V2, xyz: V3) {
        let from = path.uv[path.uv.len() - 1];
        let from_xyz = path.xyz[path.xyz.len() - 1];
        let d = q - from;
        let h = self.sp.spacing((from + q) * 0.5);
        let n = clamped_usize(((d.x.abs() / h.x).max(d.y.abs() / h.y)).ceil(), 1, 4096);
        let collapsed = length(from_xyz - xyz) <= self.pole_tolerance();
        let s = self.s();
        if n > 1 {
            for k in 1..n {
                let p = from + d * ((k as f64) / (n as f64));
                path.uv.push(p);
                path.xyz
                    .push(if collapsed { xyz } else { s.evaluate(p.x, p.y) });
            }
        }
        path.uv.push(q);
        path.xyz.push(xyz);
    }

    /// A loop through two poles of a periodic surface bounds two different regions; choose the
    /// period of the part after each internal pole crossing so the face is on the declared side.
    fn settle_pole_joins(&self, path: &mut LoopPath, joins: &[PoleJoin]) {
        if joins.len() > 2 {
            return;
        }
        let tu = self.sp.period_u();
        let tv = self.sp.period_v();
        let want = match self.face.trim_side {
            TrimSide::LeftInUv => 1.0,
            TrimSide::RightInUv => -1.0,
            TrimSide::Unknown => 0.0,
        };

        let assemble = |shifts: &[i32], runs: bool| -> LoopPath {
            let mut out = LoopPath::default();
            let mut offset = V2::ZERO;
            let mut start = 0usize;
            for (j, join) in joins.iter().enumerate() {
                for i in start..join.run_start {
                    out.uv.push(path.uv[i] + offset);
                    out.xyz.push(path.xyz[i]);
                }
                offset += V2::new(
                    if join.u { (shifts[j] as f64) * tu } else { 0.0 },
                    if join.v { (shifts[j] as f64) * tv } else { 0.0 },
                );
                let target = path.uv[join.run_end] + offset;
                if runs && !out.uv.is_empty() {
                    self.append_pole_run(&mut out, target, path.xyz[join.run_end]);
                } else {
                    out.uv.push(target);
                    out.xyz.push(path.xyz[join.run_end]);
                }
                start = join.run_end + 1;
            }
            for i in start..path.uv.len() {
                out.uv.push(path.uv[i] + offset);
                out.xyz.push(path.xyz[i]);
            }
            out
        };

        // Unshifted first, so ties keep the continuation the samples suggest.
        let options: Vec<Vec<i32>> = if joins.len() == 1 {
            vec![vec![0], vec![-1], vec![1]]
        } else {
            let mut v = Vec::with_capacity(9);
            for a in [0, -1, 1] {
                for b in [0, -1, 1] {
                    v.push(vec![a, b]);
                }
            }
            v
        };
        let mut best: Option<Vec<i32>> = None;
        let mut best_area = f64::INFINITY;
        for shifts in options {
            let uv = assemble(&shifts, false).uv;
            if uv.is_empty() {
                continue;
            }
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            for p in &uv {
                x_min = x_min.min(p.x);
                x_max = x_max.max(p.x);
                y_min = y_min.min(p.y);
                y_max = y_max.max(p.y);
            }
            if x_max - x_min > tu * (1.0 + 1e-6) || y_max - y_min > tv * (1.0 + 1e-6) {
                continue;
            }
            let a = Predicates::signed_area(&uv);
            if a.abs() <= 1e-10 * tu * tv {
                continue;
            }
            if want != 0.0 && a * want < 0.0 {
                continue;
            }
            if a.abs() < best_area * (1.0 - 1e-9) {
                best_area = a.abs();
                best = Some(shifts);
            }
        }
        let Some(chosen) = best else {
            return;
        };
        if !chosen.iter().any(|&s| s != 0) {
            return;
        }
        let fixed = assemble(&chosen, true);
        path.uv = fixed.uv;
        path.xyz = fixed.xyz;
    }

    pub fn build(&mut self) -> TrimResult {
        let mut result = self.assemble();
        result.max_gap = self.max_gap;
        result.notes = self.notes.clone();
        result
    }

    fn assemble(&mut self) -> TrimResult {
        let mut result = TrimResult::default();
        let tu = self.sp.period_u();
        let tv = self.sp.period_v();
        let domain_area = tu * tv;
        let mut closed: Vec<TrimRing> = Vec::new();
        let mut wind_u: Vec<LoopPath> = Vec::new();
        let mut wind_v: Vec<LoopPath> = Vec::new();
        let mut dropped = 0usize;
        let face = self.face;
        for edges in &face.loops {
            let Some(path) = self.build_loop(edges) else {
                dropped += 1;
                continue;
            };
            if (path.wind_u != 0 && path.wind_v != 0)
                || path.wind_u.abs() > 1
                || path.wind_v.abs() > 1
            {
                self.notes.push(
                    "a trim loop winds more than once around a closed surface; ignored".to_string(),
                );
                continue;
            }
            if path.wind_u != 0 {
                wind_u.push(path);
            } else if path.wind_v != 0 {
                wind_v.push(path);
            } else {
                let mut ring = TrimRing {
                    uv: path.uv,
                    xyz: path.xyz,
                };
                Self::cure_corners(&mut ring);
                if ring.uv.len() < 3 || ring.area().abs() <= 1e-10 * domain_area {
                    dropped += 1;
                } else {
                    closed.push(ring);
                }
            }
        }

        let s = self.s();
        if !wind_u.is_empty() && !wind_v.is_empty() {
            self.notes.push(
                "trim loops wind around both directions of a closed surface; using the natural bounds"
                    .to_string(),
            );
            result.natural = true;
            return result;
        }
        if closed.is_empty() && wind_u.is_empty() && wind_v.is_empty() {
            // No loops, or only collapsed ones (the seam of a full sphere): the whole surface.
            if dropped > 0 && !s.closed_u && !s.closed_v {
                self.notes.push(
                    "the trim loops of a face enclose no area; using the surface's natural bounds"
                        .to_string(),
                );
            }
            result.natural = true;
            return result;
        }
        self.align_periods(&mut closed);

        let mut need_natural_outer = face.natural_outer;
        if !need_natural_outer
            && face.trim_side != TrimSide::Unknown
            && wind_u.is_empty()
            && wind_v.is_empty()
            && (s.closed_u || s.closed_v)
        {
            // An outermost loop with the face on its outside means the surface's own boundary
            // (or its periodicity) closes the region.
            let want = if face.trim_side == TrimSide::LeftInUv {
                1.0
            } else {
                -1.0
            };
            for (i, depth) in Self::nesting_depth(&closed).into_iter().enumerate() {
                if depth == 0 && closed[i].area() * want < 0.0 {
                    need_natural_outer = true;
                }
            }
        }

        if !wind_u.is_empty() || (need_natural_outer && s.closed_u) {
            result.rings = self.bands(0, &wind_u, &closed);
        } else if !wind_v.is_empty() || (need_natural_outer && s.closed_v) {
            result.rings = self.bands(1, &wind_v, &closed);
        } else if need_natural_outer {
            let mut rings = Vec::with_capacity(1 + closed.len());
            rings.push(self.natural_rectangle());
            rings.extend(closed);
            result.rings = rings;
        } else {
            result.rings = closed;
        }
        if result.rings.is_empty() {
            result.natural = true;
        }
        result
    }

    /// Removes the small bow-ties where two boundary edges, one edge apart, overshoot each other
    /// (edge curves that do not end exactly where the next one starts).
    pub fn cure_corners(ring: &mut TrimRing) {
        let mut i = 0usize;
        let mut guard_count = 0usize;
        while ring.uv.len() > 4 && i < ring.uv.len() && guard_count < 4 * ring.uv.len() {
            let n = ring.uv.len();
            let a = ring.uv[i];
            let b = ring.uv[(i + 1) % n];
            let c = ring.uv[(i + 2) % n];
            let d = ring.uv[(i + 3) % n];
            let o1 = Predicates::orient(a, b, c);
            let o2 = Predicates::orient(a, b, d);
            let o3 = Predicates::orient(c, d, a);
            let o4 = Predicates::orient(c, d, b);
            if ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
                && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0))
            {
                // a-b crosses c-d: the short edge b-c is the overshoot; drop one of its ends.
                let k = (i + 2) % n;
                ring.uv.remove(k);
                ring.xyz.remove(k);
                i = i.saturating_sub(2);
                guard_count += 1;
                continue;
            }
            i += 1;
        }
    }

    /// Moves every ring by whole periods next to the largest one.
    fn align_periods(&self, rings: &mut [TrimRing]) {
        let s = self.s();
        if rings.len() <= 1 || (!s.closed_u && !s.closed_v) {
            return;
        }
        let centre = |r: &TrimRing| -> V2 {
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            let mut y_min = f64::INFINITY;
            let mut y_max = f64::NEG_INFINITY;
            for p in &r.uv {
                x_min = x_min.min(p.x);
                x_max = x_max.max(p.x);
                y_min = y_min.min(p.y);
                y_max = y_max.max(p.y);
            }
            V2::new(0.5 * (x_min + x_max), 0.5 * (y_min + y_max))
        };
        let mut ref_idx = 0usize;
        let mut ref_area = rings[0].area().abs();
        for (i, r) in rings.iter().enumerate().skip(1) {
            let a = r.area().abs();
            if a > ref_area {
                ref_area = a;
                ref_idx = i;
            }
        }
        let c0 = centre(&rings[ref_idx]);
        let tu = self.sp.period_u();
        let tv = self.sp.period_v();
        for (i, r) in rings.iter_mut().enumerate() {
            if i == ref_idx {
                continue;
            }
            let c = centre(r);
            let mut d = V2::ZERO;
            if s.closed_u {
                d.x = Self::near(c.x, c0.x, tu) - c.x;
            }
            if s.closed_v {
                d.y = Self::near(c.y, c0.y, tv) - c.y;
            }
            if d.x != 0.0 || d.y != 0.0 {
                r.shift(d);
            }
        }
    }

    /// The surface's own boundary as a ring, with a vertex on every grid line.
    fn natural_rectangle(&self) -> TrimRing {
        let mut ring = TrimRing::default();
        let us = self.sp.u_lines();
        let vs = self.sp.v_lines();
        for &u in &us[..us.len() - 1] {
            ring.uv.push(V2::new(u, self.sp.v0));
        }
        for &v in &vs[..vs.len() - 1] {
            ring.uv.push(V2::new(self.sp.u1, v));
        }
        for &u in us[1..].iter().rev() {
            ring.uv.push(V2::new(u, self.sp.v1));
        }
        for &v in vs[1..].iter().rev() {
            ring.uv.push(V2::new(self.sp.u0, v));
        }
        let s = self.s();
        ring.xyz = ring.uv.iter().map(|p| s.evaluate(p.x, p.y)).collect();
        ring
    }

    /// Even-odd nesting depth of each ring among the others.
    pub fn nesting_depth(rings: &[TrimRing]) -> Vec<usize> {
        let areas: Vec<f64> = rings.iter().map(|r| r.area().abs()).collect();
        (0..rings.len())
            .map(|i| {
                let mut depth = 0usize;
                let n = rings[i].uv.len();
                if n == 0 {
                    return 0;
                }
                for j in 0..rings.len() {
                    if j != i && areas[j] > areas[i] {
                        // Majority of three probes, in case one sits on the other ring.
                        let mut votes = 0usize;
                        for k in [0, n / 3, (2 * n) / 3] {
                            if Predicates::contains(&rings[j].uv, rings[i].uv[k]) {
                                votes += 1;
                            }
                        }
                        if votes >= 2 {
                            depth += 1;
                        }
                    }
                }
                depth
            })
            .collect()
    }

    /// Builds the regions of a surface that is periodic along `axis` (0: `u`, 1: `v`) from loops
    /// that wind once around it, the surface's own two boundaries across it, and closed loops.
    ///
    /// Each region is bounded below and above by a winding loop or a natural boundary; it is cut
    /// open along a seam so it becomes an ordinary polygon in the unwrapped parameter plane.
    fn bands(&mut self, axis: usize, windings: &[LoopPath], closed_in: &[TrimRing]) -> Vec<TrimRing> {
        // Work in (a, b) coordinates: `a` runs around the period, `b` across it.
        let tr = |p: V2| -> V2 { if axis == 0 { p } else { V2::new(p.y, p.x) } };
        let sp = self.sp;
        let surf = self.s();
        let a0 = if axis == 0 { sp.u0 } else { sp.v0 };
        let period = if axis == 0 {
            sp.period_u()
        } else {
            sp.period_v()
        };
        let b0 = if axis == 0 { sp.v0 } else { sp.u0 };
        let b1 = if axis == 0 { sp.v1 } else { sp.u1 };
        let pole_low = if axis == 0 { sp.pole_v0 } else { sp.pole_u0 };
        let pole_high = if axis == 0 { sp.pole_v1 } else { sp.pole_u1 };
        let a_lines = if axis == 0 {
            sp.u_lines()
        } else {
            sp.v_lines()
        };
        let side = if axis == 0 {
            self.face.trim_side
        } else {
            self.face.trim_side.transposed()
        };
        let point = |ab: V2| -> V3 {
            let q = tr(ab);
            surf.evaluate(q.x, q.y)
        };
        let metric = |p: V2, q: V2| -> f64 {
            let h = tr(sp.spacing(tr((p + q) * 0.5)));
            let d = q - p;
            ((d.x / h.x) * (d.x / h.x) + (d.y / h.y) * (d.y / h.y)).sqrt()
        };

        struct Winding {
            ab: Vec<V2>,
            xyz: Vec<V3>,
            material_above: Option<bool>,
            mean: f64,
        }

        let mut winds: Vec<Winding> = Vec::with_capacity(windings.len());
        for w in windings {
            let mut ab: Vec<V2> = w.uv.iter().copied().map(tr).collect();
            let mut xyz = w.xyz.clone();
            let forward = (if axis == 0 { w.wind_u } else { w.wind_v }) > 0;
            if !forward {
                ab.reverse();
                xyz.reverse();
            }
            let above = if side != TrimSide::Unknown {
                Some((side == TrimSide::LeftInUv) == forward)
            } else {
                None
            };
            let mean: f64 = ab.iter().map(|p| p.y).sum::<f64>() / (ab.len() as f64);
            winds.push(Winding {
                ab,
                xyz,
                material_above: above,
                mean,
            });
        }
        winds.sort_by(|a, b| a.mean.partial_cmp(&b.mean).unwrap_or(Ordering::Equal));

        let base_inside = if winds.is_empty() {
            true
        } else if let Some(above) = winds[0].material_above {
            !above
        } else if winds.len() % 2 == 0 {
            false
        } else if pole_low != pole_high {
            pole_low
        } else {
            self.notes.push(
                "the file does not say which side of a loop around a closed surface is the face; kept the smaller side"
                    .to_string(),
            );
            (winds[0].mean - b0) < (b1 - winds[winds.len() - 1].mean)
        };

        // Cut where no closed loop is in the way.
        let mut closed: Vec<TrimRing> = closed_in
            .iter()
            .map(|r| TrimRing {
                uv: r.uv.iter().copied().map(tr).collect(),
                xyz: r.xyz.clone(),
            })
            .collect();
        let mut cut = a0;
        if !closed.is_empty() {
            let mut spans: Vec<(f64, f64)> = closed
                .iter()
                .map(|r| {
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for p in &r.uv {
                        lo = lo.min(p.x);
                        hi = hi.max(p.x);
                    }
                    let base = lo - ((lo - a0) / period).floor() * period;
                    (base, base + (hi - lo))
                })
                .collect();
            spans.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal));
            let mut best_gap = f64::NEG_INFINITY;
            let mut reach = spans[0].1;
            for &(s0, s1) in &spans[1..] {
                if s0 - reach > best_gap {
                    best_gap = s0 - reach;
                    cut = 0.5 * (s0 + reach);
                }
                reach = reach.max(s1);
            }
            let wrap_gap = spans[0].0 + period - reach;
            if wrap_gap > best_gap {
                best_gap = wrap_gap;
                cut = 0.5 * (spans[0].0 + period + reach);
            }
            if best_gap <= 0.0 {
                self.notes.push(
                    "inner trim loops cover the whole period of a closed surface; some may be lost"
                        .to_string(),
                );
            }
        }

        #[derive(Clone, Copy)]
        enum Boundary {
            Natural(f64),
            Loop(usize),
        }

        let mut seq: Vec<Boundary> = if base_inside {
            vec![Boundary::Natural(b0)]
        } else {
            Vec::new()
        };
        seq.extend((0..winds.len()).map(Boundary::Loop));
        if seq.len() % 2 == 1 {
            seq.push(Boundary::Natural(b1));
        }

        // The boundary from a start near `at` once around the period (both ends included).
        let run = |bd: Boundary, at: f64| -> (Vec<V2>, Vec<V3>) {
            match bd {
                Boundary::Natural(b) => {
                    let mut xs: Vec<f64> = vec![at];
                    for &l in &a_lines[..a_lines.len() - 1] {
                        let x = l - ((l - at) / period).floor() * period;
                        if x > at + 1e-9 * period && x < at + period * (1.0 - 1e-9) {
                            xs.push(x);
                        }
                    }
                    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
                    xs.push(at + period);
                    let ab: Vec<V2> = xs.iter().map(|&x| V2::new(x, b)).collect();
                    let mut xyz: Vec<V3> = ab[..ab.len() - 1].iter().map(|&p| point(p)).collect();
                    let first_xyz = xyz[0];
                    xyz.push(first_xyz);
                    (ab, xyz)
                }
                Boundary::Loop(i) => {
                    let w = &winds[i];
                    let n = w.ab.len();
                    let mut first = 0usize;
                    let mut best_d = f64::INFINITY;
                    for k in 0..n {
                        let d = (Self::near(w.ab[k].x, at, period) - at).abs();
                        if d < best_d {
                            best_d = d;
                            first = k;
                        }
                    }
                    let shift = Self::near(w.ab[first].x, at, period) - w.ab[first].x;
                    let mut ab = Vec::with_capacity(n + 1);
                    let mut xyz = Vec::with_capacity(n + 1);
                    for k in 0..=n {
                        let idx = (first + k) % n;
                        let lap = if first + k >= n { period } else { 0.0 };
                        ab.push(V2::new(w.ab[idx].x + shift + lap, w.ab[idx].y));
                        xyz.push(w.xyz[idx]);
                    }
                    (ab, xyz)
                }
            }
        };

        let mut rings: Vec<TrimRing> = Vec::new();
        let mut pair = 0usize;
        while pair + 1 < seq.len() {
            let (low_ab, low_xyz) = run(seq[pair], cut);
            let (high_ab, high_xyz) = run(seq[pair + 1], low_ab[0].x);
            pair += 2;
            // Seam from the start of the upper boundary down to the start of the lower one.
            let top = high_ab[0];
            let bottom = low_ab[0];
            let steps = clamped_usize(metric(top, bottom).ceil(), 1, 4096);
            let mut seam_ab: Vec<V2> = Vec::new();
            let mut seam_xyz: Vec<V3> = Vec::new();
            if steps > 1 {
                for k in 1..steps {
                    let q = top + (bottom - top) * ((k as f64) / (steps as f64));
                    seam_ab.push(q);
                    seam_xyz.push(point(q));
                }
            }
            let mut ring = TrimRing {
                uv: low_ab,
                xyz: low_xyz,
            };
            for k in (0..seam_ab.len()).rev() {
                ring.uv.push(seam_ab[k] + V2::new(period, 0.0));
                ring.xyz.push(seam_xyz[k]);
            }
            ring.uv.extend(high_ab.into_iter().rev());
            ring.xyz.extend(high_xyz.into_iter().rev());
            ring.uv.extend(seam_ab);
            ring.xyz.extend(seam_xyz);
            rings.push(ring);
        }

        // Closed loops go into the window the bands were cut to.
        for r in &mut closed {
            let mut x_min = f64::INFINITY;
            let mut x_max = f64::NEG_INFINITY;
            for p in &r.uv {
                x_min = x_min.min(p.x);
                x_max = x_max.max(p.x);
            }
            let mid = 0.5 * (x_min + x_max);
            let d = Self::near(mid, cut + 0.5 * period, period) - mid;
            if d != 0.0 {
                r.shift(V2::new(d, 0.0));
            }
        }
        rings.extend(closed);
        rings
            .into_iter()
            .map(|r| TrimRing {
                uv: r.uv.into_iter().map(tr).collect(),
                xyz: r.xyz,
            })
            .collect()
    }
}

//! Planar triangle mesh with adjacency, refined in place by edge bisection and
//! anisotropic Delaunay flips (`RefineMesh`).
//!
//! Edges with a single triangle are the trim boundary: they are never split or flipped, so the
//! boundary samples shared with neighbouring faces survive untouched.

use std::collections::{HashMap, HashSet};

use crate::math::V2;
use crate::predicates::Predicates;

pub(crate) struct RefineMesh {
    pub uv: Vec<V2>,
    /// Three vertex indices per triangle, counter-clockwise.
    pub tri: Vec<i32>,
    /// `nbr[3 * t + k]`: triangle across the edge `(tri[3 * t + k], tri[3 * t + (k + 1) % 3])`, or `-1`.
    nbr: Vec<i32>,
    /// Number of vertices that came from the boundary polygon (indices below this are fixed).
    #[allow(dead_code)]
    pub boundary_vertex_count: usize,
}

impl RefineMesh {
    pub fn new(points: Vec<V2>, triangles: Vec<i32>) -> Self {
        let boundary_vertex_count = points.len();
        let mut nbr = vec![-1_i32; triangles.len()];
        let mut open: HashMap<u64, i32> = HashMap::with_capacity(triangles.len());
        let mut crowded: HashSet<u64> = HashSet::new();
        for e in 0..triangles.len() {
            let t = e / 3;
            let k = e % 3;
            let a = triangles[e];
            let b = triangles[3 * t + (k + 1) % 3];
            let ua = a as u32 as u64;
            let ub = b as u32 as u64;
            let key = if a < b {
                (ua << 32) | ub
            } else {
                (ub << 32) | ua
            };
            if crowded.contains(&key) {
                continue;
            }
            if let Some(&other_i32) = open.get(&key) {
                let other = other_i32 as usize;
                if nbr[other] >= 0 {
                    // A third triangle on one edge: the input overlaps itself here, leave it unlinked.
                    crowded.insert(key);
                    continue;
                }
                // Only link triangles that traverse the shared edge in opposite directions.
                let ot = other / 3;
                let ok = other % 3;
                if triangles[other] == b && triangles[3 * ot + (ok + 1) % 3] == a {
                    nbr[e] = ot as i32;
                    nbr[other] = t as i32;
                }
            } else {
                open.insert(key, e as i32);
            }
        }
        Self {
            uv: points,
            tri: triangles,
            nbr,
            boundary_vertex_count,
        }
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.tri.len() / 3
    }

    #[inline]
    fn slot_of(&self, target: i32, t: usize) -> usize {
        if self.nbr[3 * t] == target {
            0
        } else if self.nbr[3 * t + 1] == target {
            1
        } else {
            2
        }
    }

    #[inline]
    fn slot_starting_at(&self, v: i32, t: usize) -> usize {
        if self.tri[3 * t] == v {
            0
        } else if self.tri[3 * t + 1] == v {
            1
        } else {
            2
        }
    }

    /// Metric edge length: parameter differences measured in units of the local target spacing.
    #[inline]
    fn metric_length<S: Fn(V2) -> V2 + ?Sized>(a: V2, b: V2, spacing: &S) -> f64 {
        let d = b - a;
        let h0 = spacing(a + d * 0.5);
        let h1 = spacing(a + d * 0.25);
        let h2 = spacing(a + d * 0.75);
        let hx = h0.x.min(h1.x).min(h2.x);
        let hy = h0.y.min(h1.y).min(h2.y);
        let x = d.x / hx;
        let y = d.y / hy;
        (x * x + y * y).sqrt()
    }

    /// Flips the edge in slot `k` of `t` when that makes the pair Delaunay in the local metric.
    /// Returns the neighbour that was changed, or `None`.
    fn legalize<S: Fn(V2) -> V2 + ?Sized>(
        &mut self,
        t: usize,
        k: usize,
        spacing: &S,
    ) -> Option<usize> {
        let n_i32 = self.nbr[3 * t + k];
        if n_i32 < 0 {
            return None;
        }
        let n = n_i32 as usize;
        let i0 = k;
        let i1 = (k + 1) % 3;
        let i2 = (k + 2) % 3;
        let a = self.tri[3 * t + i0];
        let b = self.tri[3 * t + i1];
        let c = self.tri[3 * t + i2];
        let j0 = self.slot_starting_at(b, n);
        let j1 = (j0 + 1) % 3;
        let j2 = (j0 + 2) % 3;
        if self.tri[3 * n + j1] != a {
            return None;
        }
        let d = self.tri[3 * n + j2];
        let pa = self.uv[a as usize];
        let pb = self.uv[b as usize];
        let pc = self.uv[c as usize];
        let pd = self.uv[d as usize];
        // The quadrilateral must be strictly convex for the flipped pair to be valid.
        if Predicates::orient(pa, pd, pc) <= 0.0 || Predicates::orient(pd, pb, pc) <= 0.0 {
            return None;
        }
        let h = spacing((pa + pb + pc + pd) * 0.25);
        let sx = 1.0 / h.x;
        let sy = 1.0 / h.y;
        let qa = V2::new((pa.x - pd.x) * sx, (pa.y - pd.y) * sy);
        let qb = V2::new((pb.x - pd.x) * sx, (pb.y - pd.y) * sy);
        let qc = V2::new((pc.x - pd.x) * sx, (pc.y - pd.y) * sy);
        let a2 = qa.x * qa.x + qa.y * qa.y;
        let b2 = qb.x * qb.x + qb.y * qb.y;
        let c2 = qc.x * qc.x + qc.y * qc.y;
        let det = Predicates::in_circle(qa, qb, qc, V2::ZERO);
        if !(det > 1e-9 * (a2 * b2 + b2 * c2 + c2 * a2)) {
            return None;
        }

        let n_bc = self.nbr[3 * t + i1];
        let n_ad = self.nbr[3 * n + j1];
        self.tri[3 * t + i1] = d;
        self.nbr[3 * t + i0] = n_ad;
        self.nbr[3 * t + i1] = n as i32;
        self.tri[3 * n + j1] = c;
        self.nbr[3 * n + j0] = n_bc;
        self.nbr[3 * n + j1] = t as i32;
        if n_ad >= 0 {
            let nad = n_ad as usize;
            let s_idx = self.slot_of(n as i32, nad);
            self.nbr[3 * nad + s_idx] = t as i32;
        }
        if n_bc >= 0 {
            let nbc = n_bc as usize;
            let s_idx = self.slot_of(t as i32, nbc);
            self.nbr[3 * nbc + s_idx] = n as i32;
        }
        Some(n)
    }

    fn legalize_stack<S: Fn(V2) -> V2 + ?Sized>(
        &mut self,
        stack: &mut Vec<(i32, u8)>,
        budget: &mut usize,
        spacing: &S,
    ) {
        while *budget > 0 {
            let Some((t, k)) = stack.pop() else {
                break;
            };
            let ti = t as usize;
            let ki = k as usize;
            let Some(n) = self.legalize(ti, ki, spacing) else {
                continue;
            };
            *budget -= 1;
            // The four outer edges of the flipped pair.
            stack.push((t, ki as u8));
            stack.push((t, ((ki + 2) % 3) as u8));
            let jn = self.slot_of(t, n);
            stack.push((n as i32, ((jn + 1) % 3) as u8));
            stack.push((n as i32, ((jn + 2) % 3) as u8));
        }
    }

    /// Makes the triangulation constrained-Delaunay in the metric given by `spacing`.
    pub fn legalize_all<S: Fn(V2) -> V2>(&mut self, spacing: &S) {
        let tc = self.triangle_count();
        let mut stack: Vec<(i32, u8)> = Vec::with_capacity(self.tri.len());
        for t in 0..tc {
            for k in 0..3 {
                if self.nbr[3 * t + k] > (t as i32) {
                    stack.push((t as i32, k as u8));
                }
            }
        }
        let mut budget = 40 * tc + 1000;
        self.legalize_stack(&mut stack, &mut budget, spacing);
    }

    /// Splits the interior edge in slot `k` of `t` at its midpoint.
    /// Returns the four triangles around the new vertex, or `None` for a boundary edge.
    fn split(&mut self, t: usize, k: usize) -> Option<(usize, usize, usize, usize)> {
        let n_i32 = self.nbr[3 * t + k];
        if n_i32 < 0 {
            return None;
        }
        let n = n_i32 as usize;
        let i0 = k;
        let i1 = (k + 1) % 3;
        let i2 = (k + 2) % 3;
        let a = self.tri[3 * t + i0];
        let b = self.tri[3 * t + i1];
        let c = self.tri[3 * t + i2];
        let j0 = self.slot_starting_at(b, n);
        let j1 = (j0 + 1) % 3;
        let j2 = (j0 + 2) % 3;
        if self.tri[3 * n + j1] != a {
            return None;
        }
        let d = self.tri[3 * n + j2];
        let m = self.uv.len() as i32;
        let mid_uv = (self.uv[a as usize] + self.uv[b as usize]) * 0.5;
        self.uv.push(mid_uv);
        let t2 = self.triangle_count();
        let n2 = t2 + 1;
        let n_bc = self.nbr[3 * t + i1];
        let n_ad = self.nbr[3 * n + j1];
        // t: (a, m, c); t2: (m, b, c); n: (b, m, d); n2: (m, a, d)
        self.tri[3 * t + i1] = m;
        self.nbr[3 * t + i0] = n2 as i32;
        self.nbr[3 * t + i1] = t2 as i32;
        self.tri[3 * n + j1] = m;
        self.nbr[3 * n + j0] = t2 as i32;
        self.nbr[3 * n + j1] = n2 as i32;
        self.tri.extend_from_slice(&[m, b, c]);
        self.nbr.extend_from_slice(&[n as i32, n_bc, t as i32]);
        self.tri.extend_from_slice(&[m, a, d]);
        self.nbr.extend_from_slice(&[t as i32, n_ad, n as i32]);
        if n_bc >= 0 {
            let nbc = n_bc as usize;
            let s_idx = self.slot_of(t as i32, nbc);
            self.nbr[3 * nbc + s_idx] = t2 as i32;
        }
        if n_ad >= 0 {
            let nad = n_ad as usize;
            let s_idx = self.slot_of(n as i32, nad);
            self.nbr[3 * nad + s_idx] = n2 as i32;
        }
        Some((t, t2, n, n2))
    }

    fn split_and_legalize<S: Fn(V2) -> V2 + ?Sized>(
        &mut self,
        t: usize,
        k: usize,
        spacing: &S,
        work: &mut Vec<i32>,
    ) -> bool {
        let i2 = (k + 2) % 3;
        let Some((t0, t2, n, n2)) = self.split(t, k) else {
            return false;
        };
        let jn = self.slot_of(n2 as i32, n); // slot (m, d) of n; its (d, b) edge follows
        let mut stack: Vec<(i32, u8)> = vec![
            (t0 as i32, i2 as u8),
            (t2 as i32, 1),
            (n as i32, ((jn + 1) % 3) as u8),
            (n2 as i32, 1),
        ];
        let mut budget = 64usize;
        self.legalize_stack(&mut stack, &mut budget, spacing);
        work.extend_from_slice(&[t0 as i32, t2 as i32, n as i32, n2 as i32]);
        true
    }

    /// Triangle area in units of the local target cell.
    #[inline]
    fn metric_area<S: Fn(V2) -> V2 + ?Sized>(&self, t: usize, spacing: &S) -> f64 {
        let a = self.uv[self.tri[3 * t] as usize];
        let b = self.uv[self.tri[3 * t + 1] as usize];
        let c = self.uv[self.tri[3 * t + 2] as usize];
        let h = spacing((a + b + c) / 3.0);
        0.5 * ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / (h.x * h.y)
    }

    /// Bisects interior edges longer than `max_length` in the `spacing` metric.
    ///
    /// Boundary edges cannot be split, so a triangle that sits on a long one always keeps a long
    /// edge; such slivers are left alone once they are thinner than `min_area` cells, which is what
    /// makes the refinement terminate.
    /// Returns `false` if the vertex budget ran out first.
    pub fn refine<S: Fn(V2) -> V2>(
        &mut self,
        max_length: f64,
        min_area: f64,
        max_vertices: usize,
        min_edge: V2,
        spacing: &S,
    ) -> bool {
        let mut work: Vec<i32> = (0..(self.triangle_count() as i32)).rev().collect();
        while let Some(t32) = work.pop() {
            let t = t32 as usize;
            if self.uv.len() >= max_vertices {
                return false;
            }
            if self.metric_area(t, spacing) <= min_area {
                continue;
            }
            let mut best: Option<usize> = None;
            let mut best_len = max_length;
            for k in 0..3 {
                let nb = self.nbr[3 * t + k];
                if nb < 0 {
                    continue;
                }
                if self.metric_area(nb as usize, spacing) <= min_area {
                    continue;
                }
                let a = self.uv[self.tri[3 * t + k] as usize];
                let b = self.uv[self.tri[3 * t + (k + 1) % 3] as usize];
                if (b.x - a.x).abs() <= min_edge.x && (b.y - a.y).abs() <= min_edge.y {
                    continue;
                }
                let len = Self::metric_length(a, b, spacing);
                if len > best_len {
                    best_len = len;
                    best = Some(k);
                }
            }
            if let Some(best_k) = best {
                self.split_and_legalize(t, best_k, spacing, &mut work);
            }
        }
        true
    }

    /// Bisects the longest interior edge of every triangle for which `needs_split` is true; one pass.
    /// `needs_split` gets the triangle's three vertex indices, its parameter-space centroid,
    /// and its three vertex `(u, v)` coordinates.
    /// Returns the number of splits.
    pub fn refine_where<S, P>(
        &mut self,
        max_vertices: usize,
        min_edge: V2,
        spacing: &S,
        mut needs_split: P,
    ) -> usize
    where
        S: Fn(V2) -> V2,
        P: FnMut(usize, usize, usize, V2, V2, V2, V2) -> bool,
    {
        let mut splits = 0usize;
        let mut work: Vec<i32> = Vec::new();
        let n0 = self.triangle_count();
        let v0 = self.uv.len();
        for t in 0..n0 {
            if self.uv.len() >= max_vertices {
                break;
            }
            let ia = self.tri[3 * t] as usize;
            let ib = self.tri[3 * t + 1] as usize;
            let ic = self.tri[3 * t + 2] as usize;
            // Triangles already touched in this pass have vertices the caller has not seen yet.
            if ia >= v0 || ib >= v0 || ic >= v0 {
                continue;
            }
            let ua = self.uv[ia];
            let ub = self.uv[ib];
            let uc = self.uv[ic];
            if !needs_split(ia, ib, ic, (ua + ub + uc) / 3.0, ua, ub, uc) {
                continue;
            }
            let mut best: Option<usize> = None;
            let mut best_len = 0.0f64;
            for k in 0..3 {
                if self.nbr[3 * t + k] < 0 {
                    continue;
                }
                let p = self.uv[self.tri[3 * t + k] as usize];
                let q = self.uv[self.tri[3 * t + (k + 1) % 3] as usize];
                if (q.x - p.x).abs() <= min_edge.x && (q.y - p.y).abs() <= min_edge.y {
                    continue;
                }
                let len = Self::metric_length(p, q, spacing);
                if len > best_len {
                    best_len = len;
                    best = Some(k);
                }
            }
            if let Some(best_k) = best
                && self.split_and_legalize(t, best_k, spacing, &mut work)
            {
                splits += 1;
            }
        }
        splits
    }
}

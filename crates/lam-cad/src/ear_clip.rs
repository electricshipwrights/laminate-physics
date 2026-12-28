//! Ear-clipping triangulation of a polygon with holes in the parameter plane (`EarClip`).
//!
//! The structure follows the well-known "earcut" scheme (hole bridging, ear slicing, local repair,
//! polygon splitting), with two differences that matter for CAD boundaries: orientation tests are
//! exact, and collinear boundary vertices are kept, so the triangulation uses every boundary
//! sample and neighbouring faces that share an edge stay conforming.

use std::cmp::Ordering;

use crate::math::V2;
use crate::predicates::Predicates;

pub struct EarClip<'a> {
    pts: &'a [V2],
    vert: Vec<i32>,
    prev: Vec<i32>,
    next: Vec<i32>,
    /// Nodes taken out of their ring. They keep their links, which go stale as the ring changes.
    removed: Vec<bool>,
    triangles: Vec<i32>,
    /// `false` when part of the polygon could not be triangulated (degenerate or self-crossing input).
    complete: bool,
    total_area: f64,
}

impl<'a> EarClip<'a> {
    /// Triangulates an outer ring and optional holes (either winding direction) into
    /// counter-clockwise triangles as index triples into `points`.
    pub fn triangulate(
        points: &'a [V2],
        outer: &[usize],
        holes: &[Vec<usize>],
    ) -> (Vec<i32>, bool) {
        let mut ec = Self::new(points);
        let Some(mut start) = ec.make_ring(outer, true) else {
            return (Vec::new(), false);
        };
        let outer_pts: Vec<V2> = outer.iter().map(|&i| points[i]).collect();
        ec.total_area = Predicates::signed_area(&outer_pts).abs();
        if !holes.is_empty() {
            let mut queue: Vec<i32> = Vec::new();
            for h in holes {
                if let Some(r) = ec.make_ring(h, false) {
                    queue.push(ec.leftmost(r));
                }
            }
            queue.sort_by(|&a, &b| {
                let pa = ec.p(a);
                let pb = ec.p(b);
                if pa.x != pb.x {
                    pa.x.partial_cmp(&pb.x).unwrap_or(Ordering::Equal)
                } else if pa.y != pb.y {
                    pa.y.partial_cmp(&pb.y).unwrap_or(Ordering::Equal)
                } else {
                    Ordering::Equal
                }
            });
            for h in queue {
                start = ec.eliminate_hole(h, start);
            }
        }
        ec.clip(start, 0);
        (ec.triangles, ec.complete)
    }

    fn new(points: &'a [V2]) -> Self {
        Self {
            pts: points,
            vert: Vec::new(),
            prev: Vec::new(),
            next: Vec::new(),
            removed: Vec::new(),
            triangles: Vec::new(),
            complete: true,
            total_area: 0.0,
        }
    }

    #[inline]
    fn p(&self, n: i32) -> V2 {
        self.pts[self.vert[n as usize] as usize]
    }

    #[inline]
    fn nx(&self, n: i32) -> i32 {
        self.next[n as usize]
    }

    #[inline]
    fn pv(&self, n: i32) -> i32 {
        self.prev[n as usize]
    }

    #[inline]
    fn same(&self, a: i32, b: i32) -> bool {
        self.p(a) == self.p(b)
    }

    #[inline]
    fn turn(&self, a: i32, b: i32, c: i32) -> f64 {
        Predicates::orient(self.p(a), self.p(b), self.p(c))
    }

    fn new_node(&mut self, v: i32) -> i32 {
        self.vert.push(v);
        self.prev.push(-1);
        self.next.push(-1);
        self.removed.push(false);
        (self.vert.len() - 1) as i32
    }

    fn remove(&mut self, n: i32) {
        let p = self.pv(n);
        let x = self.nx(n);
        self.next[p as usize] = x;
        self.prev[x as usize] = p;
        self.removed[n as usize] = true;
    }

    /// Builds a circular list for `ring` in the requested direction, dropping repeated points.
    fn make_ring(&mut self, ring: &[usize], counter_clockwise: bool) -> Option<i32> {
        let mut idx: Vec<usize> = Vec::with_capacity(ring.len());
        for &i in ring {
            if idx.last().is_none_or(|&last| self.pts[last] != self.pts[i]) {
                idx.push(i);
            }
        }
        while idx.len() > 1 && self.pts[idx[0]] == self.pts[idx[idx.len() - 1]] {
            idx.pop();
        }
        if idx.len() < 3 {
            return None;
        }
        let ring_pts: Vec<V2> = idx.iter().map(|&i| self.pts[i]).collect();
        let area = Predicates::signed_area(&ring_pts);
        if area == 0.0 {
            return None;
        }
        if (area > 0.0) != counter_clockwise {
            idx.reverse();
        }
        let first = self.vert.len();
        for &i in &idx {
            self.new_node(i as i32);
        }
        let n = idx.len();
        for k in 0..n {
            self.next[first + k] = (first + (k + 1) % n) as i32;
            self.prev[first + k] = (first + (k + n - 1) % n) as i32;
        }
        Some(first as i32)
    }

    fn leftmost(&self, start: i32) -> i32 {
        let mut best = start;
        let mut n = self.nx(start);
        while n != start {
            let a = self.p(n);
            let b = self.p(best);
            if a.x < b.x || (a.x == b.x && a.y < b.y) {
                best = n;
            }
            n = self.nx(n);
        }
        best
    }

    fn eliminate_hole(&mut self, hole: i32, outer: i32) -> i32 {
        let Some(bridge) = self.find_hole_bridge(hole, outer) else {
            self.complete = false;
            return outer;
        };
        let bridge_reverse = self.split_polygon(bridge, hole);
        let nx_br = self.nx(bridge_reverse);
        let kept = self.drop_repeats(bridge_reverse, nx_br);
        // A pass that removes anything goes all the way round, and where the hole touches the
        // outer ring it takes `bridge` with it. Starting another pass from a removed node would
        // write its stale links back into the ring.
        if self.removed[bridge as usize] {
            return kept;
        }
        let nx_b = self.nx(bridge);
        self.drop_repeats(bridge, nx_b)
    }

    /// Outer-ring vertex visible from the hole's leftmost vertex (ray cast towards `-x`).
    fn find_hole_bridge(&self, hole: i32, outer: i32) -> Option<i32> {
        let h = self.p(hole);
        let mut qx = f64::NEG_INFINITY;
        let mut m: i32 = -1;
        let mut n = outer;
        if self.same(hole, n) {
            return Some(n);
        }
        loop {
            let nx_n = self.nx(n);
            let a = self.p(n);
            let b = self.p(nx_n);
            if h == b {
                return Some(nx_n);
            }
            if h.y <= a.y && h.y >= b.y && b.y != a.y {
                let x = a.x + (h.y - a.y) * (b.x - a.x) / (b.y - a.y);
                if x <= h.x && x > qx {
                    qx = x;
                    m = if a.x < b.x { n } else { nx_n };
                    if x == h.x {
                        return Some(m);
                    }
                }
            }
            n = nx_n;
            if n == outer {
                break;
            }
        }
        if m < 0 {
            return None;
        }

        // Any reflex vertex inside the triangle (hole point, ray hit, candidate) hides the
        // candidate: take the one that makes the smallest angle with the ray instead.
        let stop = m;
        let mp = self.p(m);
        let mut tan_min = f64::INFINITY;
        n = m;
        loop {
            let q = self.p(n);
            if h.x >= q.x && q.x >= mp.x && h.x != q.x {
                let t0 = V2::new(if h.y < mp.y { h.x } else { qx }, h.y);
                let t2 = V2::new(if h.y < mp.y { qx } else { h.x }, h.y);
                if Self::in_triangle_loose(t0, mp, t2, q) {
                    let tan_cur = (h.y - q.y).abs() / (h.x - q.x);
                    let pm_x = self.p(m).x;
                    let better = tan_cur < tan_min
                        || (tan_cur == tan_min
                            && (q.x > pm_x || (q.x == pm_x && self.sector_contains_sector(m, n))));
                    if better && self.locally_inside(n, hole) {
                        m = n;
                        tan_min = tan_cur;
                    }
                }
            }
            n = self.nx(n);
            if n == stop {
                break;
            }
        }
        Some(m)
    }

    fn sector_contains_sector(&self, m: i32, q: i32) -> bool {
        self.turn(self.pv(m), m, self.pv(q)) > 0.0 && self.turn(self.nx(q), m, self.nx(m)) > 0.0
    }

    /// Joins two rings (or splits one) along the diagonal `a - b`, duplicating both end nodes.
    fn split_polygon(&mut self, a: i32, b: i32) -> i32 {
        let va = self.vert[a as usize];
        let vb = self.vert[b as usize];
        let a2 = self.new_node(va);
        let b2 = self.new_node(vb);
        let an = self.nx(a);
        let bp = self.pv(b);
        self.next[a as usize] = b;
        self.prev[b as usize] = a;
        self.next[a2 as usize] = an;
        self.prev[an as usize] = a2;
        self.next[b2 as usize] = a2;
        self.prev[a2 as usize] = b2;
        self.next[bp as usize] = b2;
        self.prev[b2 as usize] = bp;
        b2
    }

    fn clip(&mut self, start_node: i32, start_pass: i32) {
        let mut work: Vec<(i32, i32)> = vec![(start_node, start_pass)];
        while let Some((first, pass)) = work.pop() {
            let mut ear = first;
            let mut stop = ear;
            while self.pv(ear) != self.nx(ear) {
                let a = self.pv(ear);
                let c = self.nx(ear);
                if self.is_ear(ear) {
                    self.triangles.push(self.vert[a as usize]);
                    self.triangles.push(self.vert[ear as usize]);
                    self.triangles.push(self.vert[c as usize]);
                    self.remove(ear);
                    // Skipping the next vertex gives fewer sliver triangles.
                    let next_c = self.nx(c);
                    ear = next_c;
                    stop = next_c;
                    continue;
                }
                ear = c;
                if ear == stop {
                    // A full lap without an ear: the remaining ring is degenerate or not simple.
                    if pass == 0 {
                        let d = self.drop_repeats(ear, ear);
                        work.push((d, 1));
                    } else if pass == 1 {
                        let dc = self.drop_collinear(ear);
                        let cured = self.cure_local_intersections(dc);
                        work.push((cured, 2));
                    } else if !self.ring_is_flat(ear) {
                        if let Some((r0, r1)) = self.split_ring(ear) {
                            let d0 = self.drop_collinear(r0);
                            let d1 = self.drop_collinear(r1);
                            work.push((d0, 0));
                            work.push((d1, 0));
                        } else if self.ring_area(ear).abs() > 1e-7 * self.total_area {
                            // Slivers left over from boundary edges that overshoot each other by a
                            // rounding error are not worth reporting; anything larger is.
                            self.complete = false;
                        }
                    }
                    break;
                }
            }
        }
    }

    fn is_ear(&self, ear: i32) -> bool {
        let a = self.p(self.pv(ear));
        let b = self.p(ear);
        let c = self.p(self.nx(ear));
        if Predicates::orient(a, b, c) <= 0.0 {
            return false;
        }
        let x0 = a.x.min(b.x).min(c.x);
        let x1 = a.x.max(b.x).max(c.x);
        let y0 = a.y.min(b.y).min(c.y);
        let y1 = a.y.max(b.y).max(c.y);
        let mut n = self.nx(self.nx(ear));
        let stop = self.pv(ear);
        while n != stop {
            let q = self.p(n);
            if q.x >= x0 && q.x <= x1 && q.y >= y0 && q.y <= y1 && q != a && q != b && q != c {
                // Only reflex (or straight) vertices can block an ear.
                if Predicates::orient(a, b, q) >= 0.0
                    && Predicates::orient(b, c, q) >= 0.0
                    && Predicates::orient(c, a, q) >= 0.0
                    && self.turn(self.pv(n), n, self.nx(n)) <= 0.0
                {
                    return false;
                }
            }
            n = self.nx(n);
        }
        true
    }

    fn in_triangle_loose(a: V2, b: V2, c: V2, q: V2) -> bool {
        (c.x - q.x) * (a.y - q.y) >= (a.x - q.x) * (c.y - q.y)
            && (a.x - q.x) * (b.y - q.y) >= (b.x - q.x) * (a.y - q.y)
            && (b.x - q.x) * (c.y - q.y) >= (c.x - q.x) * (b.y - q.y)
    }

    /// Removes repeated points and zero-width spikes, keeping collinear vertices.
    fn drop_repeats(&mut self, start: i32, end_in: i32) -> i32 {
        let mut end = end_in;
        let mut n = start;
        loop {
            let mut again = false;
            let nx_n = self.nx(n);
            let pv_n = self.pv(n);
            if self.same(n, nx_n)
                || (pv_n != nx_n && self.same(pv_n, nx_n) && self.nx(nx_n) != n)
            {
                self.remove(n);
                n = pv_n;
                end = n;
                if n == self.nx(n) {
                    break;
                }
                again = true;
            } else {
                n = nx_n;
            }
            if !again && n == end {
                break;
            }
        }
        end
    }

    /// Removes repeated and collinear points (the repair path: boundary vertices may be lost).
    fn drop_collinear(&mut self, start: i32) -> i32 {
        let mut end = start;
        let mut n = start;
        loop {
            let mut again = false;
            let nx_n = self.nx(n);
            let pv_n = self.pv(n);
            if self.same(n, nx_n) || self.turn(pv_n, n, nx_n) == 0.0 {
                self.remove(n);
                n = pv_n;
                end = n;
                if n == self.nx(n) {
                    break;
                }
                again = true;
            } else {
                n = nx_n;
            }
            if !again && n == end {
                break;
            }
        }
        end
    }

    fn ring_area(&self, start: i32) -> f64 {
        let mut ring: Vec<V2> = Vec::new();
        let mut n = start;
        loop {
            ring.push(self.p(n));
            n = self.nx(n);
            if n == start {
                break;
            }
        }
        Predicates::signed_area(&ring)
    }

    fn ring_is_flat(&self, start: i32) -> bool {
        let mut n = start;
        loop {
            if self.turn(self.pv(n), n, self.nx(n)) != 0.0 {
                return false;
            }
            n = self.nx(n);
            if n == start {
                break;
            }
        }
        true
    }

    /// Cuts off the two-edge overlaps where consecutive boundary segments cross each other.
    fn cure_local_intersections(&mut self, start_in: i32) -> i32 {
        let mut start = start_in;
        let mut n = start;
        loop {
            let a = self.pv(n);
            let nx_n = self.nx(n);
            let b = self.nx(nx_n);
            if a != b
                && !self.same(a, b)
                && self.intersects(a, n, nx_n, b)
                && self.locally_inside(a, b)
                && self.locally_inside(b, a)
            {
                self.triangles.push(self.vert[a as usize]);
                self.triangles.push(self.vert[n as usize]);
                self.triangles.push(self.vert[b as usize]);
                self.remove(n);
                self.remove(nx_n);
                n = b;
                start = b;
            }
            n = self.nx(n);
            if n == start {
                break;
            }
        }
        self.drop_collinear(n)
    }

    /// Finds a valid diagonal and splits the ring in two along it.
    fn split_ring(&mut self, start: i32) -> Option<(i32, i32)> {
        let mut a = start;
        loop {
            let mut b = self.nx(self.nx(a));
            let pv_a = self.pv(a);
            while b != pv_a {
                if self.vert[a as usize] != self.vert[b as usize] && self.is_valid_diagonal(a, b) {
                    let c = self.split_polygon(a, b);
                    return Some((a, c));
                }
                b = self.nx(b);
            }
            a = self.nx(a);
            if a == start {
                break;
            }
        }
        None
    }

    fn is_valid_diagonal(&self, a: i32, b: i32) -> bool {
        let vb = self.vert[b as usize];
        if self.vert[self.nx(a) as usize] == vb || self.vert[self.pv(a) as usize] == vb {
            return false;
        }
        if self.intersects_ring(a, b) {
            return false;
        }
        let visible = self.locally_inside(a, b)
            && self.locally_inside(b, a)
            && self.middle_inside(a, b)
            && (self.turn(self.pv(a), a, self.pv(b)) != 0.0
                || self.turn(a, self.pv(b), b) != 0.0);
        let zero_length = self.same(a, b)
            && self.turn(self.pv(a), a, self.nx(a)) < 0.0
            && self.turn(self.pv(b), b, self.nx(b)) < 0.0;
        visible || zero_length
    }

    fn locally_inside(&self, a: i32, b: i32) -> bool {
        let pv_a = self.pv(a);
        let nx_a = self.nx(a);
        if self.turn(pv_a, a, nx_a) > 0.0 {
            self.turn(a, b, nx_a) <= 0.0 && self.turn(a, pv_a, b) <= 0.0
        } else {
            self.turn(a, b, pv_a) > 0.0 || self.turn(a, nx_a, b) > 0.0
        }
    }

    fn middle_inside(&self, a: i32, b: i32) -> bool {
        let m = (self.p(a) + self.p(b)) * 0.5;
        let mut inside = false;
        let mut n = a;
        loop {
            let nx_n = self.nx(n);
            let q = self.p(n);
            let r = self.p(nx_n);
            if (q.y > m.y) != (r.y > m.y)
                && r.y != q.y
                && m.x < (r.x - q.x) * (m.y - q.y) / (r.y - q.y) + q.x
            {
                inside = !inside;
            }
            n = nx_n;
            if n == a {
                break;
            }
        }
        inside
    }

    fn intersects_ring(&self, a: i32, b: i32) -> bool {
        let va = self.vert[a as usize];
        let vb = self.vert[b as usize];
        let mut n = a;
        loop {
            let m = self.nx(n);
            let vn = self.vert[n as usize];
            let vm = self.vert[m as usize];
            if vn != va && vm != va && vn != vb && vm != vb && self.intersects(n, m, a, b) {
                return true;
            }
            n = m;
            if n == a {
                break;
            }
        }
        false
    }

    fn intersects(&self, p1: i32, q1: i32, p2: i32, q2: i32) -> bool {
        let sgn = |x: f64| -> i32 {
            if x > 0.0 {
                1
            } else if x < 0.0 {
                -1
            } else {
                0
            }
        };
        let on_segment = |a: i32, b: i32, c: i32| -> bool {
            let pa = self.p(a);
            let pb = self.p(b);
            let pc = self.p(c);
            pb.x <= pa.x.max(pc.x)
                && pb.x >= pa.x.min(pc.x)
                && pb.y <= pa.y.max(pc.y)
                && pb.y >= pa.y.min(pc.y)
        };
        let o1 = sgn(self.turn(p1, q1, p2));
        let o2 = sgn(self.turn(p1, q1, q2));
        let o3 = sgn(self.turn(p2, q2, p1));
        let o4 = sgn(self.turn(p2, q2, q1));
        if o1 != o2 && o3 != o4 {
            return true;
        }
        if o1 == 0 && on_segment(p1, p2, q1) {
            return true;
        }
        if o2 == 0 && on_segment(p1, q2, q1) {
            return true;
        }
        if o3 == 0 && on_segment(p2, p1, q2) {
            return true;
        }
        if o4 == 0 && on_segment(p2, q1, q2) {
            return true;
        }
        false
    }
}

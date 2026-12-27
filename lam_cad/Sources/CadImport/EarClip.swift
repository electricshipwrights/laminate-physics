import Foundation

/// Ear-clipping triangulation of a polygon with holes in the parameter plane.
///
/// The structure follows the well-known "earcut" scheme (hole bridging, ear slicing, local repair,
/// polygon splitting), with two differences that matter for CAD boundaries: orientation tests are
/// exact, and collinear boundary vertices are kept, so the triangulation uses every boundary
/// sample and neighbouring faces that share an edge stay conforming.
struct EarClip {
    private let pts: [V2]
    private var vert: [Int32] = []
    private var prev: [Int32] = []
    private var next: [Int32] = []
    /// Nodes taken out of their ring. They keep their links, which go stale as the ring changes.
    private var removed: [Bool] = []
    private(set) var triangles: [Int32] = []
    /// `false` when part of the polygon could not be triangulated (degenerate or self-crossing input).
    private(set) var complete = true
    private var totalArea = 0.0

    /// - Parameters:
    ///   - points: vertex coordinates.
    ///   - outer: indices of the outer ring (either direction).
    ///   - holes: index rings of the holes (either direction).
    /// - Returns: counter-clockwise triangles as index triples into `points`.
    static func triangulate(points: [V2], outer: [Int], holes: [[Int]]) -> (triangles: [Int32], complete: Bool) {
        var ec = EarClip(points)
        guard var start = ec.makeRing(outer, counterClockwise: true) else { return ([], false) }
        ec.totalArea = abs(Predicates.signedArea(outer.map { points[$0] }))
        if !holes.isEmpty {
            var queue: [Int32] = []
            for h in holes {
                if let r = ec.makeRing(h, counterClockwise: false) { queue.append(ec.leftmost(r)) }
            }
            queue.sort { a, b in
                let pa = ec.p(a), pb = ec.p(b)
                return pa.x != pb.x ? pa.x < pb.x : pa.y < pb.y
            }
            for h in queue { start = ec.eliminateHole(h, start) }
        }
        ec.clip(start, pass: 0)
        return (ec.triangles, ec.complete)
    }

    private init(_ points: [V2]) {
        pts = points
    }

    @inline(__always) private func p(_ n: Int32) -> V2 { pts[Int(vert[Int(n)])] }
    @inline(__always) private func nx(_ n: Int32) -> Int32 { next[Int(n)] }
    @inline(__always) private func pv(_ n: Int32) -> Int32 { prev[Int(n)] }
    @inline(__always) private func same(_ a: Int32, _ b: Int32) -> Bool { p(a) == p(b) }
    @inline(__always) private func turn(_ a: Int32, _ b: Int32, _ c: Int32) -> Double {
        Predicates.orient(p(a), p(b), p(c))
    }

    private mutating func newNode(_ v: Int32) -> Int32 {
        vert.append(v)
        prev.append(-1)
        next.append(-1)
        removed.append(false)
        return Int32(vert.count - 1)
    }

    private mutating func remove(_ n: Int32) {
        next[Int(pv(n))] = nx(n)
        prev[Int(nx(n))] = pv(n)
        removed[Int(n)] = true
    }

    /// Builds a circular list for `ring` in the requested direction, dropping repeated points.
    private mutating func makeRing(_ ring: [Int], counterClockwise: Bool) -> Int32? {
        var idx: [Int] = []
        idx.reserveCapacity(ring.count)
        for i in ring where idx.isEmpty || pts[idx[idx.count - 1]] != pts[i] { idx.append(i) }
        while idx.count > 1 && pts[idx[0]] == pts[idx[idx.count - 1]] { idx.removeLast() }
        guard idx.count >= 3 else { return nil }
        let area = Predicates.signedArea(idx.map { pts[$0] })
        if area == 0 { return nil }
        if (area > 0) != counterClockwise { idx.reverse() }
        let first = Int32(vert.count)
        for i in idx { _ = newNode(Int32(i)) }
        let n = Int32(idx.count)
        for k in 0..<n {
            next[Int(first + k)] = first + (k + 1) % n
            prev[Int(first + k)] = first + (k + n - 1) % n
        }
        return first
    }

    private func leftmost(_ start: Int32) -> Int32 {
        var best = start
        var n = nx(start)
        while n != start {
            let a = p(n), b = p(best)
            if a.x < b.x || (a.x == b.x && a.y < b.y) { best = n }
            n = nx(n)
        }
        return best
    }

    // MARK: Hole bridging

    private mutating func eliminateHole(_ hole: Int32, _ outer: Int32) -> Int32 {
        guard let bridge = findHoleBridge(hole, outer) else {
            complete = false
            return outer
        }
        let bridgeReverse = splitPolygon(bridge, hole)
        let kept = dropRepeats(bridgeReverse, nx(bridgeReverse))
        // A pass that removes anything goes all the way round, and where the hole touches the
        // outer ring it takes `bridge` with it. Starting another pass from a removed node would
        // write its stale links back into the ring.
        if removed[Int(bridge)] { return kept }
        return dropRepeats(bridge, nx(bridge))
    }

    /// Outer-ring vertex visible from the hole's leftmost vertex (ray cast towards `-x`).
    private func findHoleBridge(_ hole: Int32, _ outer: Int32) -> Int32? {
        let h = p(hole)
        var qx = -Double.infinity
        var m: Int32 = -1
        var n = outer
        if same(hole, n) { return n }
        repeat {
            let a = p(n), b = p(nx(n))
            if h == b { return nx(n) }
            if h.y <= a.y && h.y >= b.y && b.y != a.y {
                let x = a.x + (h.y - a.y) * (b.x - a.x) / (b.y - a.y)
                if x <= h.x && x > qx {
                    qx = x
                    m = a.x < b.x ? n : nx(n)
                    if x == h.x { return m }
                }
            }
            n = nx(n)
        } while n != outer
        if m < 0 { return nil }

        // Any reflex vertex inside the triangle (hole point, ray hit, candidate) hides the
        // candidate: take the one that makes the smallest angle with the ray instead.
        let stop = m
        let mp = p(m)
        var tanMin = Double.infinity
        n = m
        repeat {
            let q = p(n)
            if h.x >= q.x && q.x >= mp.x && h.x != q.x {
                let t0 = V2(h.y < mp.y ? h.x : qx, h.y)
                let t2 = V2(h.y < mp.y ? qx : h.x, h.y)
                if EarClip.inTriangleLoose(t0, mp, t2, q) {
                    let tanCur = abs(h.y - q.y) / (h.x - q.x)
                    let better = tanCur < tanMin
                        || (tanCur == tanMin && (q.x > p(m).x || (q.x == p(m).x && sectorContainsSector(m, n))))
                    if better && locallyInside(n, hole) {
                        m = n
                        tanMin = tanCur
                    }
                }
            }
            n = nx(n)
        } while n != stop
        return m
    }

    private func sectorContainsSector(_ m: Int32, _ q: Int32) -> Bool {
        turn(pv(m), m, pv(q)) > 0 && turn(nx(q), m, nx(m)) > 0
    }

    /// Joins two rings (or splits one) along the diagonal `a - b`, duplicating both end nodes.
    private mutating func splitPolygon(_ a: Int32, _ b: Int32) -> Int32 {
        let a2 = newNode(vert[Int(a)])
        let b2 = newNode(vert[Int(b)])
        let an = nx(a)
        let bp = pv(b)
        next[Int(a)] = b
        prev[Int(b)] = a
        next[Int(a2)] = an
        prev[Int(an)] = a2
        next[Int(b2)] = a2
        prev[Int(a2)] = b2
        next[Int(bp)] = b2
        prev[Int(b2)] = bp
        return b2
    }

    // MARK: Ear slicing

    private mutating func clip(_ startNode: Int32, pass startPass: Int) {
        var work: [(Int32, Int)] = [(startNode, startPass)]
        while let (first, pass) = work.popLast() {
            var ear = first
            var stop = ear
            while pv(ear) != nx(ear) {
                let a = pv(ear)
                let c = nx(ear)
                if isEar(ear) {
                    triangles.append(vert[Int(a)])
                    triangles.append(vert[Int(ear)])
                    triangles.append(vert[Int(c)])
                    remove(ear)
                    // Skipping the next vertex gives fewer sliver triangles.
                    ear = nx(c)
                    stop = nx(c)
                    continue
                }
                ear = c
                if ear == stop {
                    // A full lap without an ear: the remaining ring is degenerate or not simple.
                    if pass == 0 {
                        work.append((dropRepeats(ear, ear), 1))
                    } else if pass == 1 {
                        let cured = cureLocalIntersections(dropCollinear(ear))
                        work.append((cured, 2))
                    } else if !ringIsFlat(ear) {
                        if let (r0, r1) = splitRing(ear) {
                            work.append((dropCollinear(r0), 0))
                            work.append((dropCollinear(r1), 0))
                        } else if abs(ringArea(ear)) > 1e-7 * totalArea {
                            // Slivers left over from boundary edges that overshoot each other by a
                            // rounding error are not worth reporting; anything larger is.
                            complete = false
                        }
                    }
                    break
                }
            }
        }
    }

    private func isEar(_ ear: Int32) -> Bool {
        let a = p(pv(ear)), b = p(ear), c = p(nx(ear))
        if Predicates.orient(a, b, c) <= 0 { return false }
        let x0 = min(a.x, b.x, c.x), x1 = max(a.x, b.x, c.x)
        let y0 = min(a.y, b.y, c.y), y1 = max(a.y, b.y, c.y)
        var n = nx(nx(ear))
        let stop = pv(ear)
        while n != stop {
            let q = p(n)
            if q.x >= x0 && q.x <= x1 && q.y >= y0 && q.y <= y1 && q != a && q != b && q != c {
                // Only reflex (or straight) vertices can block an ear.
                if Predicates.orient(a, b, q) >= 0 && Predicates.orient(b, c, q) >= 0 && Predicates.orient(c, a, q) >= 0
                    && turn(pv(n), n, nx(n)) <= 0
                {
                    return false
                }
            }
            n = nx(n)
        }
        return true
    }

    private static func inTriangleLoose(_ a: V2, _ b: V2, _ c: V2, _ q: V2) -> Bool {
        (c.x - q.x) * (a.y - q.y) >= (a.x - q.x) * (c.y - q.y)
            && (a.x - q.x) * (b.y - q.y) >= (b.x - q.x) * (a.y - q.y)
            && (b.x - q.x) * (c.y - q.y) >= (c.x - q.x) * (b.y - q.y)
    }

    /// Removes repeated points and zero-width spikes, keeping collinear vertices.
    private mutating func dropRepeats(_ start: Int32, _ endIn: Int32) -> Int32 {
        var end = endIn
        var n = start
        var again: Bool
        repeat {
            again = false
            if same(n, nx(n)) || (pv(n) != nx(n) && same(pv(n), nx(n)) && nx(nx(n)) != n) {
                remove(n)
                n = pv(n)
                end = n
                if n == nx(n) { break }
                again = true
            } else {
                n = nx(n)
            }
        } while again || n != end
        return end
    }

    /// Removes repeated and collinear points (the repair path: boundary vertices may be lost).
    private mutating func dropCollinear(_ start: Int32) -> Int32 {
        var end = start
        var n = start
        var again: Bool
        repeat {
            again = false
            if same(n, nx(n)) || turn(pv(n), n, nx(n)) == 0 {
                remove(n)
                n = pv(n)
                end = n
                if n == nx(n) { break }
                again = true
            } else {
                n = nx(n)
            }
        } while again || n != end
        return end
    }

    private func ringArea(_ start: Int32) -> Double {
        var ring: [V2] = []
        var n = start
        repeat {
            ring.append(p(n))
            n = nx(n)
        } while n != start
        return Predicates.signedArea(ring)
    }

    private func ringIsFlat(_ start: Int32) -> Bool {
        var n = start
        repeat {
            if turn(pv(n), n, nx(n)) != 0 { return false }
            n = nx(n)
        } while n != start
        return true
    }

    /// Cuts off the two-edge overlaps where consecutive boundary segments cross each other.
    private mutating func cureLocalIntersections(_ startIn: Int32) -> Int32 {
        var start = startIn
        var n = start
        repeat {
            let a = pv(n)
            let b = nx(nx(n))
            if a != b && !same(a, b) && intersects(a, n, nx(n), b) && locallyInside(a, b) && locallyInside(b, a) {
                triangles.append(vert[Int(a)])
                triangles.append(vert[Int(n)])
                triangles.append(vert[Int(b)])
                let n1 = nx(n)
                remove(n)
                remove(n1)
                n = b
                start = b
            }
            n = nx(n)
        } while n != start
        return dropCollinear(n)
    }

    /// Finds a valid diagonal and splits the ring in two along it.
    private mutating func splitRing(_ start: Int32) -> (Int32, Int32)? {
        var a = start
        repeat {
            var b = nx(nx(a))
            while b != pv(a) {
                if vert[Int(a)] != vert[Int(b)] && isValidDiagonal(a, b) {
                    let c = splitPolygon(a, b)
                    return (a, c)
                }
                b = nx(b)
            }
            a = nx(a)
        } while a != start
        return nil
    }

    private func isValidDiagonal(_ a: Int32, _ b: Int32) -> Bool {
        if vert[Int(nx(a))] == vert[Int(b)] || vert[Int(pv(a))] == vert[Int(b)] { return false }
        if intersectsRing(a, b) { return false }
        let visible = locallyInside(a, b) && locallyInside(b, a) && middleInside(a, b)
            && (turn(pv(a), a, pv(b)) != 0 || turn(a, pv(b), b) != 0)
        let zeroLength = same(a, b) && turn(pv(a), a, nx(a)) < 0 && turn(pv(b), b, nx(b)) < 0
        return visible || zeroLength
    }

    private func locallyInside(_ a: Int32, _ b: Int32) -> Bool {
        turn(pv(a), a, nx(a)) > 0
            ? turn(a, b, nx(a)) <= 0 && turn(a, pv(a), b) <= 0
            : turn(a, b, pv(a)) > 0 || turn(a, nx(a), b) > 0
    }

    private func middleInside(_ a: Int32, _ b: Int32) -> Bool {
        let m = (p(a) + p(b)) * 0.5
        var inside = false
        var n = a
        repeat {
            let q = p(n), r = p(nx(n))
            if (q.y > m.y) != (r.y > m.y) && r.y != q.y && m.x < (r.x - q.x) * (m.y - q.y) / (r.y - q.y) + q.x {
                inside.toggle()
            }
            n = nx(n)
        } while n != a
        return inside
    }

    private func intersectsRing(_ a: Int32, _ b: Int32) -> Bool {
        var n = a
        repeat {
            let m = nx(n)
            if vert[Int(n)] != vert[Int(a)] && vert[Int(m)] != vert[Int(a)] && vert[Int(n)] != vert[Int(b)]
                && vert[Int(m)] != vert[Int(b)] && intersects(n, m, a, b)
            {
                return true
            }
            n = m
        } while n != a
        return false
    }

    private func intersects(_ p1: Int32, _ q1: Int32, _ p2: Int32, _ q2: Int32) -> Bool {
        func sgn(_ x: Double) -> Int { x > 0 ? 1 : (x < 0 ? -1 : 0) }
        func onSegment(_ a: Int32, _ b: Int32, _ c: Int32) -> Bool {
            let pa = p(a), pb = p(b), pc = p(c)
            return pb.x <= max(pa.x, pc.x) && pb.x >= min(pa.x, pc.x) && pb.y <= max(pa.y, pc.y) && pb.y >= min(pa.y, pc.y)
        }
        let o1 = sgn(turn(p1, q1, p2))
        let o2 = sgn(turn(p1, q1, q2))
        let o3 = sgn(turn(p2, q2, p1))
        let o4 = sgn(turn(p2, q2, q1))
        if o1 != o2 && o3 != o4 { return true }
        if o1 == 0 && onSegment(p1, p2, q1) { return true }
        if o2 == 0 && onSegment(p1, q2, q1) { return true }
        if o3 == 0 && onSegment(p2, p1, q2) { return true }
        if o4 == 0 && onSegment(p2, q1, q2) { return true }
        return false
    }
}

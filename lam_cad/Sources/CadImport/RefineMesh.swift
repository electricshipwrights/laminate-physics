import Foundation

/// Planar triangle mesh with adjacency, refined in place by edge bisection and Delaunay flips.
///
/// Edges with a single triangle are the trim boundary: they are never split or flipped, so the
/// boundary samples shared with neighbouring faces survive untouched.
struct RefineMesh {
    private(set) var uv: [V2]
    /// Three vertex indices per triangle, counter-clockwise.
    private(set) var tri: [Int32]
    /// `nbr[3 t + k]`: triangle across the edge `(tri[3 t + k], tri[3 t + (k + 1) % 3])`, or `-1`.
    private var nbr: [Int32]
    /// Number of vertices that came from the boundary polygon (indices below this are fixed).
    let boundaryVertexCount: Int

    var triangleCount: Int { tri.count / 3 }

    init(points: [V2], triangles: [Int32]) {
        uv = points
        tri = triangles
        boundaryVertexCount = points.count
        nbr = [Int32](repeating: -1, count: triangles.count)
        var open: [UInt64: Int32] = [:]
        var crowded: Set<UInt64> = []
        open.reserveCapacity(triangles.count)
        for e in 0..<triangles.count {
            let t = e / 3, k = e % 3
            let a = triangles[e], b = triangles[3 * t + (k + 1) % 3]
            let key = a < b ? (UInt64(a) << 32 | UInt64(b)) : (UInt64(b) << 32 | UInt64(a))
            if crowded.contains(key) { continue }
            if let other = open[key] {
                if nbr[Int(other)] >= 0 {
                    // A third triangle on one edge: the input overlaps itself here, leave it unlinked.
                    crowded.insert(key)
                    continue
                }
                // Only link triangles that traverse the shared edge in opposite directions.
                let ot = Int(other) / 3, ok = Int(other) % 3
                if triangles[Int(other)] == b && triangles[3 * ot + (ok + 1) % 3] == a {
                    nbr[e] = Int32(ot)
                    nbr[Int(other)] = Int32(t)
                }
            } else {
                open[key] = Int32(e)
            }
        }
    }

    @inline(__always) private func slot(of target: Int32, in t: Int) -> Int {
        if nbr[3 * t] == target { return 0 }
        if nbr[3 * t + 1] == target { return 1 }
        return 2
    }

    @inline(__always) private func slot(startingAt v: Int32, in t: Int) -> Int {
        if tri[3 * t] == v { return 0 }
        if tri[3 * t + 1] == v { return 1 }
        return 2
    }

    /// Metric edge length: parameter differences measured in units of the local target spacing.
    @inline(__always)
    private func metricLength(_ a: V2, _ b: V2, _ spacing: (V2) -> V2) -> Double {
        let d = b - a
        var h = spacing(a + d * 0.5)
        let h1 = spacing(a + d * 0.25)
        let h2 = spacing(a + d * 0.75)
        h = V2(min(h.x, h1.x, h2.x), min(h.y, h1.y, h2.y))
        let x = d.x / h.x, y = d.y / h.y
        return (x * x + y * y).squareRoot()
    }

    /// Flips the edge in slot `k` of `t` when that makes the pair Delaunay in the local metric.
    /// Returns the neighbour that was changed, or `-1`.
    private mutating func legalize(_ t: Int, _ k: Int, _ spacing: (V2) -> V2) -> Int {
        let n = Int(nbr[3 * t + k])
        if n < 0 { return -1 }
        let i0 = k, i1 = (k + 1) % 3, i2 = (k + 2) % 3
        let a = tri[3 * t + i0], b = tri[3 * t + i1], c = tri[3 * t + i2]
        let j0 = slot(startingAt: b, in: n)
        let j1 = (j0 + 1) % 3, j2 = (j0 + 2) % 3
        if tri[3 * n + j1] != a { return -1 }
        let d = tri[3 * n + j2]
        let pa = uv[Int(a)], pb = uv[Int(b)], pc = uv[Int(c)], pd = uv[Int(d)]
        // The quadrilateral must be strictly convex for the flipped pair to be valid.
        if Predicates.orient(pa, pd, pc) <= 0 || Predicates.orient(pd, pb, pc) <= 0 { return -1 }
        let h = spacing((pa + pb + pc + pd) * 0.25)
        let s = V2(1 / h.x, 1 / h.y)
        let qa = (pa - pd) * s, qb = (pb - pd) * s, qc = (pc - pd) * s
        let a2 = qa.x * qa.x + qa.y * qa.y
        let b2 = qb.x * qb.x + qb.y * qb.y
        let c2 = qc.x * qc.x + qc.y * qc.y
        let det = qa.x * (qb.y * c2 - b2 * qc.y) - qa.y * (qb.x * c2 - b2 * qc.x) + a2 * (qb.x * qc.y - qb.y * qc.x)
        if !(det > 1e-9 * (a2 * b2 + b2 * c2 + c2 * a2)) { return -1 }

        let nBC = nbr[3 * t + i1]
        let nAD = nbr[3 * n + j1]
        tri[3 * t + i1] = d
        nbr[3 * t + i0] = nAD
        nbr[3 * t + i1] = Int32(n)
        tri[3 * n + j1] = c
        nbr[3 * n + j0] = nBC
        nbr[3 * n + j1] = Int32(t)
        if nAD >= 0 { nbr[3 * Int(nAD) + slot(of: Int32(n), in: Int(nAD))] = Int32(t) }
        if nBC >= 0 { nbr[3 * Int(nBC) + slot(of: Int32(t), in: Int(nBC))] = Int32(n) }
        return n
    }

    private mutating func legalize(stack: inout [(Int32, Int8)], budget: inout Int, _ spacing: (V2) -> V2) {
        while let (t, k) = stack.popLast(), budget > 0 {
            let ti = Int(t), ki = Int(k)
            let n = legalize(ti, ki, spacing)
            if n < 0 { continue }
            budget -= 1
            // The four outer edges of the flipped pair.
            stack.append((t, Int8(ki)))
            stack.append((t, Int8((ki + 2) % 3)))
            let jn = slot(of: t, in: n)
            stack.append((Int32(n), Int8((jn + 1) % 3)))
            stack.append((Int32(n), Int8((jn + 2) % 3)))
        }
    }

    /// Makes the triangulation constrained-Delaunay in the metric given by `spacing`.
    mutating func legalizeAll(_ spacing: (V2) -> V2) {
        var stack: [(Int32, Int8)] = []
        stack.reserveCapacity(tri.count)
        for t in 0..<triangleCount {
            for k in 0..<3 where nbr[3 * t + k] > Int32(t) { stack.append((Int32(t), Int8(k))) }
        }
        var budget = 40 * triangleCount + 1000
        legalize(stack: &stack, budget: &budget, spacing)
    }

    /// Splits the interior edge in slot `k` of `t` at its midpoint.
    /// Returns the four triangles around the new vertex, or `nil` for a boundary edge.
    private mutating func split(_ t: Int, _ k: Int) -> (Int, Int, Int, Int)? {
        let n = Int(nbr[3 * t + k])
        if n < 0 { return nil }
        let i0 = k, i1 = (k + 1) % 3, i2 = (k + 2) % 3
        let a = tri[3 * t + i0], b = tri[3 * t + i1], c = tri[3 * t + i2]
        let j0 = slot(startingAt: b, in: n)
        let j1 = (j0 + 1) % 3, j2 = (j0 + 2) % 3
        if tri[3 * n + j1] != a { return nil }
        let d = tri[3 * n + j2]
        let m = Int32(uv.count)
        uv.append((uv[Int(a)] + uv[Int(b)]) * 0.5)
        let t2 = triangleCount
        let n2 = t2 + 1
        let nBC = nbr[3 * t + i1]
        let nAD = nbr[3 * n + j1]
        // t: (a, m, c); t2: (m, b, c); n: (b, m, d); n2: (m, a, d)
        tri[3 * t + i1] = m
        nbr[3 * t + i0] = Int32(n2)
        nbr[3 * t + i1] = Int32(t2)
        tri[3 * n + j1] = m
        nbr[3 * n + j0] = Int32(t2)
        nbr[3 * n + j1] = Int32(n2)
        tri.append(contentsOf: [m, b, c])
        nbr.append(contentsOf: [Int32(n), nBC, Int32(t)])
        tri.append(contentsOf: [m, a, d])
        nbr.append(contentsOf: [Int32(t), nAD, Int32(n)])
        if nBC >= 0 { nbr[3 * Int(nBC) + slot(of: Int32(t), in: Int(nBC))] = Int32(t2) }
        if nAD >= 0 { nbr[3 * Int(nAD) + slot(of: Int32(n), in: Int(nAD))] = Int32(n2) }
        return (t, t2, n, n2)
    }

    private mutating func splitAndLegalize(_ t: Int, _ k: Int, _ spacing: (V2) -> V2, work: inout [Int32]) -> Bool {
        let i2 = (k + 2) % 3
        guard let (t0, t2, n, n2) = split(t, k) else { return false }
        let jn = slot(of: Int32(n2), in: n)  // slot (m, d) of n; its (d, b) edge follows
        var stack: [(Int32, Int8)] = [
            (Int32(t0), Int8(i2)), (Int32(t2), 1), (Int32(n), Int8((jn + 1) % 3)), (Int32(n2), 1),
        ]
        var budget = 64
        legalize(stack: &stack, budget: &budget, spacing)
        work.append(contentsOf: [Int32(t0), Int32(t2), Int32(n), Int32(n2)])
        return true
    }

    /// Triangle area in units of the local target cell.
    @inline(__always)
    private func metricArea(_ t: Int, _ spacing: (V2) -> V2) -> Double {
        let a = uv[Int(tri[3 * t])], b = uv[Int(tri[3 * t + 1])], c = uv[Int(tri[3 * t + 2])]
        let h = spacing((a + b + c) / 3)
        return 0.5 * ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / (h.x * h.y)
    }

    /// Bisects interior edges longer than `maxLength` in the `spacing` metric.
    ///
    /// Boundary edges cannot be split, so a triangle that sits on a long one always keeps a long
    /// edge; such slivers are left alone once they are thinner than `minArea` cells, which is what
    /// makes the refinement terminate.
    /// - Returns: `false` if the vertex budget ran out first.
    @discardableResult
    mutating func refine(maxLength: Double, minArea: Double = 0.2, maxVertices: Int, minEdge: V2, _ spacing: (V2) -> V2) -> Bool {
        var work = (0..<Int32(triangleCount)).reversed().map { $0 }
        while let t32 = work.popLast() {
            let t = Int(t32)
            if uv.count >= maxVertices { return false }
            if metricArea(t, spacing) <= minArea { continue }
            var best = -1
            var bestLen = maxLength
            for k in 0..<3 where nbr[3 * t + k] >= 0 {
                if metricArea(Int(nbr[3 * t + k]), spacing) <= minArea { continue }
                let a = uv[Int(tri[3 * t + k])], b = uv[Int(tri[3 * t + (k + 1) % 3])]
                if abs(b.x - a.x) <= minEdge.x && abs(b.y - a.y) <= minEdge.y { continue }
                let len = metricLength(a, b, spacing)
                if len > bestLen {
                    bestLen = len
                    best = k
                }
            }
            if best >= 0 { _ = splitAndLegalize(t, best, spacing, work: &work) }
        }
        return true
    }

    /// Bisects the longest interior edge of every triangle for which `needsSplit` is true; one pass.
    /// `needsSplit` gets the triangle's three vertex indices and its parameter-space centroid.
    /// - Returns: the number of splits.
    mutating func refineWhere(maxVertices: Int, minEdge: V2, _ spacing: (V2) -> V2, _ needsSplit: (Int, Int, Int, V2) -> Bool) -> Int {
        var splits = 0
        var work: [Int32] = []
        let n0 = triangleCount
        let v0 = uv.count
        for t in 0..<n0 {
            if uv.count >= maxVertices { break }
            let ia = Int(tri[3 * t]), ib = Int(tri[3 * t + 1]), ic = Int(tri[3 * t + 2])
            // Triangles already touched in this pass have vertices the caller has not seen yet.
            if ia >= v0 || ib >= v0 || ic >= v0 { continue }
            if !needsSplit(ia, ib, ic, (uv[ia] + uv[ib] + uv[ic]) / 3) { continue }
            var best = -1
            var bestLen = 0.0
            for k in 0..<3 where nbr[3 * t + k] >= 0 {
                let p = uv[Int(tri[3 * t + k])], q = uv[Int(tri[3 * t + (k + 1) % 3])]
                if abs(q.x - p.x) <= minEdge.x && abs(q.y - p.y) <= minEdge.y { continue }
                let len = metricLength(p, q, spacing)
                if len > bestLen {
                    bestLen = len
                    best = k
                }
            }
            if best >= 0, splitAndLegalize(t, best, spacing, work: &work) { splits += 1 }
        }
        return splits
    }
}

import Foundation

/// A closed boundary polygon of a trimmed face: parameters (possibly unwrapped past a periodic
/// seam) and the model-space point of every vertex.
struct TrimRing {
    var uv: [V2] = []
    var xyz: [V3] = []

    var area: Double { Predicates.signedArea(uv) }

    mutating func shift(_ d: V2) {
        for i in uv.indices { uv[i] += d }
    }
}

struct TrimResult {
    /// The face covers the whole natural domain of its surface; `rings` is empty.
    var natural = false
    var rings: [TrimRing] = []
    /// Worst distance from a boundary sample to the surface.
    var maxGap = 0.0
    var notes: [String] = []
}

/// Turns the trim loops of one face into closed polygons in the surface's parameter plane.
struct TrimBuilder {
    let face: CadFace
    let sp: SurfaceSampling
    let tol: Double
    let maxEdge: Double
    private var notes: [String] = []
    private var maxGap = 0.0

    private var s: NurbsSurface { sp.surface }

    init(face: CadFace, sampling: SurfaceSampling, tol: Double, maxEdge: Double) {
        self.face = face
        sp = sampling
        self.tol = tol
        self.maxEdge = maxEdge
    }

    /// The most points one edge is sampled at, beyond those at its curve's own knots, and the
    /// most for all edges of a face together: the trim polygon is triangulated by ear clipping,
    /// which takes time with the square of its size when the polygon is a tangle.
    static let maxSamples = 1 << 13
    static let maxFaceSamples = 1 << 15
    private var samplesLeft = TrimBuilder.maxFaceSamples
    private var edgeLimit: Int { min(TrimBuilder.maxSamples, max(samplesLeft, 0)) }
    /// The most off-surface points of one face that are searched for from every seed.
    static let maxSearches = 1 << 12
    private var searchesLeft = TrimBuilder.maxSearches

    private struct Sample {
        var uv: V2
        var xyz: V3
        /// Distance from `xyz` to the surface point at `uv`.
        var gap = 0.0
        /// The parameter is undetermined here (the surface is singular): filled in from a neighbour.
        var freeU = false
        var freeV = false
    }

    /// One trim loop followed through the parameter plane without wrapping.
    private struct LoopPath {
        var uv: [V2] = []
        var xyz: [V3] = []
        /// Net number of periods travelled along `u` / `v`; a closed loop has `(0, 0)`.
        var windU = 0
        var windV = 0
    }

    // MARK: Curve sampling

    /// Samples `f` over the spans in `breaks` so that chords stay within `tol` of the curve and are
    /// no longer than `maxEdge`. The result depends only on the curve, so two faces that share an
    /// edge get identical points.
    static func sampleCurve(
        breaks: [Double], degree: Int, tol: Double, maxEdge: Double, limit: Int = TrimBuilder.maxSamples, _ f: (Double) -> V3
    ) -> ([Double], [V3]) {
        var ts: [Double] = []
        var ps: [V3] = []
        // Each piece is halved until it is within tolerance, but only so often that the whole
        // curve stays within `limit`: a curve out of all proportion to the tolerance (a control
        // point a billion model sizes away) would otherwise be cut 65,536 times a piece.
        let pieces = degree <= 1 ? 1 : min(degree, 4)
        var maxDepth = 0
        while maxDepth < 16, (pieces * max(breaks.count - 1, 1)) << (maxDepth + 1) <= limit { maxDepth += 1 }
        func chordDistance(_ p: V3, _ a: V3, _ b: V3) -> Double {
            let ab = b - a
            let l2 = dot(ab, ab)
            if l2 <= 0 { return length(p - a) }
            let t = min(max(dot(p - a, ab) / l2, 0), 1)
            return length(p - (a + ab * t))
        }
        func refine(_ ta: Double, _ pa: V3, _ tb: Double, _ pb: V3, _ depth: Int) {
            let tm = 0.5 * (ta + tb)
            let pm = f(tm)
            let tooLong = maxEdge > 0 && length(pb - pa) > maxEdge
            if depth < maxDepth && (tooLong || chordDistance(pm, pa, pb) > tol) {
                refine(ta, pa, tm, pm, depth + 1)
                ts.append(tm)
                ps.append(pm)
                refine(tm, pm, tb, pb, depth + 1)
            }
        }
        var ta = breaks[0]
        var pa = f(ta)
        ts.append(ta)
        ps.append(pa)
        for i in 1..<breaks.count {
            let t0 = breaks[i - 1], t1 = breaks[i]
            for k in 1...pieces {
                let tb = k == pieces ? t1 : t0 + (t1 - t0) * Double(k) / Double(pieces)
                let pb = f(tb)
                refine(ta, pa, tb, pb, 0)
                ts.append(tb)
                ps.append(pb)
                ta = tb
                pa = pb
            }
        }
        return (ts, ps)
    }

    private var poleTolerance: Double { max(1e-7 * sp.scale, 1e-3 * tol) }

    private mutating func located(_ p: V3, hint: V2?) -> Sample {
        // A point that is not on the surface costs a search from every seed. Trim curves of real
        // files run a little off their surface often enough, but a face whose curves are nowhere
        // near it (a damaged file) would pay that for every sample; past `maxSearches` such
        // points, the rest are followed from the previous sample alone.
        let (uv, dist) = sp.invert(p, hint: hint, searching: searchesLeft > 0)
        if dist > 1e-7 * sp.scale { searchesLeft -= 1 }
        var out = Sample(uv: uv, xyz: p, gap: dist)
        let nv = sp.latV.count
        let eps = poleTolerance
        if sp.poleV0 && length(p - sp.lat[0]) <= eps {
            out.uv.y = sp.v0
            out.freeU = true
        } else if sp.poleV1 && length(p - sp.lat[nv - 1]) <= eps {
            out.uv.y = sp.v1
            out.freeU = true
        }
        if sp.poleU0 && length(p - sp.lat[0]) <= eps {
            out.uv.x = sp.u0
            out.freeV = true
        } else if sp.poleU1 && length(p - sp.lat[sp.lat.count - nv]) <= eps {
            out.uv.x = sp.u1
            out.freeV = true
        }
        return out
    }

    /// Samples one edge in loop order. `incoming` is where the previous edge ended in the
    /// parameter plane, which is where this one should start.
    private mutating func sampleEdge(_ e: CadEdge, hint incoming: V2?) -> [Sample] {
        var out: [Sample] = []
        var backwards = e.reversed
        let lowFirst = (e.t0 ?? -Double.infinity) <= (e.t1 ?? Double.infinity)
        // Ends go onto the file's vertices (unless the vertex is clearly somewhere else).
        func snapEnds(_ ps: inout [V3]) {
            guard !ps.isEmpty else { return }
            let snap = max(100 * tol, 1e-4 * sp.scale)
            if let v = lowFirst ? e.startVertex : e.endVertex, length(ps[0] - v) <= snap { ps[0] = v }
            if let v = lowFirst ? e.endVertex : e.startVertex, length(ps[ps.count - 1] - v) <= snap { ps[ps.count - 1] = v }
        }
        func locateAll(_ ps: [V3]) -> [Sample] {
            var hint = incoming
            var found: [Sample] = []
            found.reserveCapacity(ps.count)
            for p in ps {
                let smp = located(p, hint: hint)
                hint = (smp.freeU || smp.freeV) ? hint : smp.uv
                found.append(smp)
            }
            return found
        }
        switch e.geometry {
        case .uvCurve(let c):
            let (lo, hi) = c.domain
            let ta = e.t0 ?? lo, tb = e.t1 ?? hi
            if ta > tb { backwards.toggle() }
            let surf = s
            let (ts, ps) = TrimBuilder.sampleCurve(breaks: c.breaks(ta, tb), degree: max(c.degree, 2), tol: tol, maxEdge: maxEdge, limit: edgeLimit) { t in
                let q = c.evaluate(t)
                return surf.evaluate(q.x, q.y)
            }
            samplesLeft -= ts.count
            for (t, p) in zip(ts, ps) {
                let q = c.evaluate(t)
                out.append(Sample(uv: V2(q.x, q.y), xyz: p))
            }
            if backwards { out.reverse() }
        case .xyzCurve(let c):
            let (lo, hi) = c.domain
            let ta = e.t0 ?? lo, tb = e.t1 ?? hi
            if ta > tb { backwards.toggle() }
            var (ts, ps) = TrimBuilder.sampleCurve(breaks: c.breaks(ta, tb), degree: c.degree, tol: tol, maxEdge: maxEdge, limit: edgeLimit) { c.evaluate($0) }
            samplesLeft -= ts.count
            snapEnds(&ps)
            if backwards {
                ts.reverse()
                ps.reverse()
            }
            out = followInParameterSpace(locateAll(ps), ts) { c.evaluate($0) }
        case .uvPoints(let pts):
            for q in pts { out.append(Sample(uv: q, xyz: s.evaluate(q.x, q.y))) }
            if backwards { out.reverse() }
        case .xyzPoints(let pts):
            var ps = pts
            snapEnds(&ps)
            if backwards { ps.reverse() }
            let pv = ps
            out = followInParameterSpace(locateAll(ps), ps.indices.map { Double($0) }) { t in
                let i = clampedInt(t, 0, pv.count - 2)
                return pv[i] + (pv[i + 1] - pv[i]) * (t - Double(i))
            }
        }
        return out
    }

    /// Adds samples where the edge's image in the parameter plane bends away from the polygon
    /// through the existing samples.
    ///
    /// Samples are placed by what the curve does in space, which is what neighbouring faces can
    /// agree on. A curve that is straight in space can still be strongly curved in a surface's
    /// parameters (near a singular corner, say), and a polygon that cuts such a corner would cross
    /// the other trim edges. Extra samples lie on the same curve, so they open no gap.
    private mutating func followInParameterSpace(_ samples: [Sample], _ ts: [Double], _ curve: (Double) -> V3) -> [Sample] {
        guard samples.count >= 2, samples.count == ts.count else { return samples }
        let tu = sp.periodU, tv = sp.periodV
        var out: [Sample] = [samples[0]]
        // Corners that need this are few. A curve that lies nowhere near the surface has an image
        // that jumps about between any two samples, and would be refined everywhere.
        var extra = 256 + samples.count
        func refine(_ a: Sample, _ ta: Double, _ b: Sample, _ tb: Double, _ depth: Int) {
            if depth >= 6 || extra <= 0 || a.freeU || a.freeV || b.freeU || b.freeV { return }
            extra -= 1
            let tm = 0.5 * (ta + tb)
            var mid = located(curve(tm), hint: a.uv)
            if mid.freeU || mid.freeV { return }
            var q = b.uv
            if s.closedU {
                q.x = TrimBuilder.near(q.x, a.uv.x, tu)
                mid.uv.x = TrimBuilder.near(mid.uv.x, a.uv.x, tu)
            }
            if s.closedV {
                q.y = TrimBuilder.near(q.y, a.uv.y, tv)
                mid.uv.y = TrimBuilder.near(mid.uv.y, a.uv.y, tv)
            }
            // Distance of the mid sample from the chord, in grid cells.
            let h = sp.spacing(mid.uv)
            let d = V2((q.x - a.uv.x) / h.x, (q.y - a.uv.y) / h.y)
            let m = V2((mid.uv.x - a.uv.x) / h.x, (mid.uv.y - a.uv.y) / h.y)
            let l2 = d.x * d.x + d.y * d.y
            if l2 <= 1e-24 { return }
            let along = min(max((m.x * d.x + m.y * d.y) / l2, 0), 1)
            let off = V2(m.x - along * d.x, m.y - along * d.y)
            let dist2 = off.x * off.x + off.y * off.y
            if dist2 <= 0.01 * l2 { return }
            var wrapped = mid
            (wrapped.uv.x, wrapped.uv.y) = s.wrap(mid.uv.x, mid.uv.y)
            refine(a, ta, wrapped, tm, depth + 1)
            out.append(wrapped)
            refine(wrapped, tm, b, tb, depth + 1)
        }
        for i in 1..<samples.count {
            refine(samples[i - 1], ts[i - 1], samples[i], ts[i], 0)
            out.append(samples[i])
        }
        return out
    }

    // MARK: Loops

    /// Shift of `x` by whole periods that brings it closest to `ref`.
    @inline(__always)
    private static func near(_ x: Double, _ ref: Double, _ period: Double) -> Double {
        x - ((x - ref) / period).rounded() * period
    }

    private mutating func buildLoop(_ edges: [CadEdge]) -> LoopPath? {
        var segs: [[Sample]] = []
        var hint: V2? = nil
        for e in edges {
            let smp = sampleEdge(e, hint: hint)
            if smp.count >= 2 {
                segs.append(smp)
                let tail = smp[smp.count - 1]
                hint = (tail.freeU || tail.freeV) ? nil : tail.uv
            }
        }
        if segs.isEmpty { return nil }
        // The first edge started without knowing where the loop comes from: if its first sample
        // landed badly, try again from the end of the last edge.
        if let from = hint, edges.count > 1, !edges[0].isParameterSpace, segs[0][0].gap > 1e-7 * sp.scale {
            let again = located(segs[0][0].xyz, hint: from)
            if again.gap < 0.5 * segs[0][0].gap { segs[0][0] = again }
        }
        for seg in segs {
            for smp in seg { maxGap = max(maxGap, smp.gap) }
        }

        // Files do not always get edge directions right: turn an edge around when its far end is
        // clearly the one that continues the chain.
        if segs.count >= 2 {
            func d(_ a: V3, _ b: V3) -> Double { length(a - b) }
            let f = segs[0], g = segs[1]
            let viaEnd = min(d(f[f.count - 1].xyz, g[0].xyz), d(f[f.count - 1].xyz, g[g.count - 1].xyz))
            let viaStart = min(d(f[0].xyz, g[0].xyz), d(f[0].xyz, g[g.count - 1].xyz))
            if viaStart < 0.5 * viaEnd && viaEnd > poleTolerance { segs[0].reverse() }
            for k in 1..<segs.count {
                let tail = segs[k - 1][segs[k - 1].count - 1].xyz
                let toStart = d(tail, segs[k][0].xyz), toEnd = d(tail, segs[k][segs[k].count - 1].xyz)
                if toEnd < 0.5 * toStart && toStart > poleTolerance { segs[k].reverse() }
            }
        }

        // Singular samples take their free parameter from the neighbour on the same edge. An edge
        // that sits entirely on a pole carries no information and is dropped.
        var kept: [[Sample]] = []
        var jumpU: [Bool] = []  // the join *before* kept[k] crosses a pole where `u` is free
        var jumpV: [Bool] = []
        var pendingU = false, pendingV = false
        for var seg in segs {
            let allU = seg.allSatisfy { $0.freeU }, allV = seg.allSatisfy { $0.freeV }
            if allU || allV {
                pendingU = pendingU || allU
                pendingV = pendingV || allV
                continue
            }
            let n = seg.count
            let headU = seg[0].freeU, tailU = seg[n - 1].freeU
            let headV = seg[0].freeV, tailV = seg[n - 1].freeV
            for i in 1..<n {
                if seg[i].freeU && !seg[i - 1].freeU { seg[i].uv.x = seg[i - 1].uv.x; seg[i].freeU = false }
                if seg[i].freeV && !seg[i - 1].freeV { seg[i].uv.y = seg[i - 1].uv.y; seg[i].freeV = false }
            }
            for i in stride(from: n - 2, through: 0, by: -1) {
                if seg[i].freeU && !seg[i + 1].freeU { seg[i].uv.x = seg[i + 1].uv.x; seg[i].freeU = false }
                if seg[i].freeV && !seg[i + 1].freeV { seg[i].uv.y = seg[i + 1].uv.y; seg[i].freeV = false }
            }
            kept.append(seg)
            jumpU.append(pendingU || headU)
            jumpV.append(pendingV || headV)
            pendingU = tailU
            pendingV = tailV
        }
        if kept.isEmpty { return nil }
        // Whatever is pending after the last edge belongs to the join back to the first one.
        jumpU[0] = jumpU[0] || pendingU
        jumpV[0] = jumpV[0] || pendingV

        // Start right after a pole crossing when there is one: the walk then never has to guess
        // how the loop closes.
        if let k = (0..<kept.count).first(where: { (jumpU[$0] && s.closedU) || (jumpV[$0] && s.closedV) }), k > 0 {
            kept = Array(kept[k...] + kept[..<k])
            jumpU = Array(jumpU[k...] + jumpU[..<k])
            jumpV = Array(jumpV[k...] + jumpV[..<k])
        }

        let tu = sp.periodU, tv = sp.periodV
        // Edge ends that meet within the file's own rounding are one vertex.
        let joinTol = 1e-7 * sp.scale
        var path = LoopPath()
        var joins: [PoleJoin] = []  // internal pole crossings whose period is open
        for (k, seg) in kept.enumerated() {
            for (i, smp) in seg.enumerated() {
                var q = smp.uv
                if let last = path.uv.last {
                    if s.closedU { q.x = TrimBuilder.near(q.x, last.x, tu) }
                    if s.closedV { q.y = TrimBuilder.near(q.y, last.y, tv) }
                    if i == 0 {
                        let pole = jumpU[k] || jumpV[k]
                        if !pole && length(smp.xyz - path.xyz[path.xyz.count - 1]) <= joinTol { continue }
                        if pole {
                            let start = path.uv.count
                            appendPoleRun(&path, to: q, xyz: smp.xyz)
                            let openU = jumpU[k] && s.closedU, openV = jumpV[k] && s.closedV
                            if openU || openV {
                                joins.append(PoleJoin(runStart: start, runEnd: path.uv.count - 1, u: openU, v: openV))
                            }
                            continue
                        }
                    }
                }
                path.uv.append(q)
                path.xyz.append(smp.xyz)
            }
        }
        guard path.uv.count >= 2 else { return nil }

        let closesOverPole = jumpU[0] || jumpV[0]
        if !joins.isEmpty { settlePoleJoins(&path, joins) }

        let first = path.uv[0], last = path.uv[path.uv.count - 1]
        if closesOverPole {
            // The loop returns along the collapsed edge; nothing winds.
            appendPoleRun(&path, to: first, xyz: path.xyz[0])
            path.uv.removeLast()
            path.xyz.removeLast()
        } else {
            if s.closedU { path.windU = clampedInt(((last.x - first.x) / tu).rounded(), -4096, 4096) }
            if s.closedV { path.windV = clampedInt(((last.y - first.y) / tv).rounded(), -4096, 4096) }
            // The last sample repeats the first (shifted by the winding).
            let repeats = length(path.xyz[path.xyz.count - 1] - path.xyz[0]) <= max(joinTol, 1e-6 * sp.scale)
            if (repeats || path.windU != 0 || path.windV != 0) && path.uv.count > 2 {
                path.uv.removeLast()
                path.xyz.removeLast()
            }
        }
        return path
    }

    private struct PoleJoin {
        /// `path[runStart...runEnd]` walks along the collapsed edge; `runEnd` is the first sample past it.
        var runStart: Int
        var runEnd: Int
        var u: Bool
        var v: Bool
    }

    /// Appends `to`, walking there in steps of the local grid spacing. Used along collapsed (pole)
    /// edges, where every parameter value is the same point, so the triangulation gets vertices
    /// to fan from.
    private func appendPoleRun(_ path: inout LoopPath, to q: V2, xyz: V3) {
        let from = path.uv[path.uv.count - 1]
        let fromXYZ = path.xyz[path.xyz.count - 1]
        let d = q - from
        let h = sp.spacing((from + q) * 0.5)
        let n = clampedInt(max(abs(d.x) / h.x, abs(d.y) / h.y).rounded(.up), 1, 4096)
        let collapsed = length(fromXYZ - xyz) <= poleTolerance
        if n > 1 {
            for k in 1..<n {
                let p = from + d * (Double(k) / Double(n))
                path.uv.append(p)
                path.xyz.append(collapsed ? xyz : s.evaluate(p.x, p.y))
            }
        }
        path.uv.append(q)
        path.xyz.append(xyz)
    }

    /// A loop through two poles of a periodic surface bounds two different regions; choose the
    /// period of the part after each internal pole crossing so the face is on the declared side.
    private func settlePoleJoins(_ path: inout LoopPath, _ joins: [PoleJoin]) {
        guard joins.count <= 2 else { return }
        let tu = sp.periodU, tv = sp.periodV
        let want: Double
        switch face.trimSide {
        case .leftInUV: want = 1
        case .rightInUV: want = -1
        case .unknown: want = 0
        }
        func assemble(_ shifts: [Int], runs: Bool) -> LoopPath {
            var out = LoopPath()
            var offset = V2(0, 0)
            var start = 0
            for (j, join) in joins.enumerated() {
                for i in start..<join.runStart {
                    out.uv.append(path.uv[i] + offset)
                    out.xyz.append(path.xyz[i])
                }
                offset += V2(join.u ? Double(shifts[j]) * tu : 0, join.v ? Double(shifts[j]) * tv : 0)
                let target = path.uv[join.runEnd] + offset
                if runs && !out.uv.isEmpty {
                    appendPoleRun(&out, to: target, xyz: path.xyz[join.runEnd])
                } else {
                    out.uv.append(target)
                    out.xyz.append(path.xyz[join.runEnd])
                }
                start = join.runEnd + 1
            }
            for i in start..<path.uv.count {
                out.uv.append(path.uv[i] + offset)
                out.xyz.append(path.xyz[i])
            }
            return out
        }
        // Unshifted first, so ties keep the continuation the samples suggest.
        let options = joins.count == 1 ? [[0], [-1], [1]] : [0, -1, 1].flatMap { a in [0, -1, 1].map { [a, $0] } }
        var best: [Int]? = nil
        var bestArea = Double.infinity
        for shifts in options {
            let uv = assemble(shifts, runs: false).uv
            let xs = uv.map { $0.x }, ys = uv.map { $0.y }
            if xs.max()! - xs.min()! > tu * (1 + 1e-6) || ys.max()! - ys.min()! > tv * (1 + 1e-6) { continue }
            let a = Predicates.signedArea(uv)
            if abs(a) <= 1e-10 * tu * tv { continue }
            if want != 0 && a * want < 0 { continue }
            if abs(a) < bestArea * (1 - 1e-9) {
                best = shifts
                bestArea = abs(a)
            }
        }
        guard let chosen = best, chosen.contains(where: { $0 != 0 }) else { return }
        let fixed = assemble(chosen, runs: true)
        path.uv = fixed.uv
        path.xyz = fixed.xyz
    }

    // MARK: Faces

    mutating func build() -> TrimResult {
        var result = assemble()
        result.maxGap = maxGap
        result.notes = notes
        return result
    }

    private mutating func assemble() -> TrimResult {
        var result = TrimResult()
        let tu = sp.periodU, tv = sp.periodV
        let domainArea = tu * tv
        var closed: [TrimRing] = []
        var windU: [LoopPath] = []
        var windV: [LoopPath] = []
        var dropped = 0
        for edges in face.loops {
            guard let path = buildLoop(edges) else {
                dropped += 1
                continue
            }
            if (path.windU != 0 && path.windV != 0) || abs(path.windU) > 1 || abs(path.windV) > 1 {
                notes.append("a trim loop winds more than once around a closed surface; ignored")
                continue
            }
            if path.windU != 0 {
                windU.append(path)
            } else if path.windV != 0 {
                windV.append(path)
            } else {
                var ring = TrimRing(uv: path.uv, xyz: path.xyz)
                TrimBuilder.cureCorners(&ring)
                if ring.uv.count < 3 || abs(ring.area) <= 1e-10 * domainArea {
                    dropped += 1
                } else {
                    closed.append(ring)
                }
            }
        }
        if !windU.isEmpty && !windV.isEmpty {
            notes.append("trim loops wind around both directions of a closed surface; using the natural bounds")
            result.natural = true
            return result
        }
        if closed.isEmpty && windU.isEmpty && windV.isEmpty {
            // No loops, or only collapsed ones (the seam of a full sphere): the whole surface.
            if dropped > 0 && !s.closedU && !s.closedV {
                notes.append("the trim loops of a face enclose no area; using the surface's natural bounds")
            }
            result.natural = true
            return result
        }
        alignPeriods(&closed)

        var needNaturalOuter = face.naturalOuter
        if !needNaturalOuter && face.trimSide != .unknown && windU.isEmpty && windV.isEmpty && (s.closedU || s.closedV) {
            // An outermost loop with the face on its outside means the surface's own boundary
            // (or its periodicity) closes the region.
            let want: Double = face.trimSide == .leftInUV ? 1 : -1
            for (i, depth) in TrimBuilder.nestingDepth(closed.map { $0.uv }).enumerated() where depth == 0 {
                if closed[i].area * want < 0 { needNaturalOuter = true }
            }
        }

        if !windU.isEmpty || (needNaturalOuter && s.closedU) {
            result.rings = bands(axis: 0, windings: windU, closed: closed)
        } else if !windV.isEmpty || (needNaturalOuter && s.closedV) {
            result.rings = bands(axis: 1, windings: windV, closed: closed)
        } else if needNaturalOuter {
            result.rings = [naturalRectangle()] + closed
        } else {
            result.rings = closed
        }
        if result.rings.isEmpty {
            result.natural = true
        }
        return result
    }

    /// Removes the small bow-ties where two boundary edges, one edge apart, overshoot each other
    /// (edge curves that do not end exactly where the next one starts).
    static func cureCorners(_ ring: inout TrimRing) {
        var i = 0
        var guardCount = 0
        while ring.uv.count > 4 && i < ring.uv.count && guardCount < 4 * ring.uv.count {
            let n = ring.uv.count
            let a = ring.uv[i], b = ring.uv[(i + 1) % n], c = ring.uv[(i + 2) % n], d = ring.uv[(i + 3) % n]
            let o1 = Predicates.orient(a, b, c), o2 = Predicates.orient(a, b, d)
            let o3 = Predicates.orient(c, d, a), o4 = Predicates.orient(c, d, b)
            if ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0)) {
                // a-b crosses c-d: the short edge b-c is the overshoot; drop one of its ends.
                let k = (i + 2) % n
                ring.uv.remove(at: k)
                ring.xyz.remove(at: k)
                i = max(0, i - 2)
                guardCount += 1
                continue
            }
            i += 1
        }
    }

    /// Moves every ring by whole periods next to the largest one.
    private func alignPeriods(_ rings: inout [TrimRing]) {
        guard rings.count > 1, s.closedU || s.closedV else { return }
        func centre(_ r: TrimRing) -> V2 {
            let xs = r.uv.map { $0.x }, ys = r.uv.map { $0.y }
            return V2(0.5 * (xs.min()! + xs.max()!), 0.5 * (ys.min()! + ys.max()!))
        }
        let ref = rings.indices.max { abs(rings[$0].area) < abs(rings[$1].area) }!
        let c0 = centre(rings[ref])
        for i in rings.indices where i != ref {
            let c = centre(rings[i])
            var d = V2(0, 0)
            if s.closedU { d.x = TrimBuilder.near(c.x, c0.x, sp.periodU) - c.x }
            if s.closedV { d.y = TrimBuilder.near(c.y, c0.y, sp.periodV) - c.y }
            if d.x != 0 || d.y != 0 { rings[i].shift(d) }
        }
    }

    /// The surface's own boundary as a ring, with a vertex on every grid line.
    private func naturalRectangle() -> TrimRing {
        var ring = TrimRing()
        let us = sp.uLines, vs = sp.vLines
        for u in us.dropLast() { ring.uv.append(V2(u, sp.v0)) }
        for v in vs.dropLast() { ring.uv.append(V2(sp.u1, v)) }
        for u in us.reversed().dropLast() { ring.uv.append(V2(u, sp.v1)) }
        for v in vs.reversed().dropLast() { ring.uv.append(V2(sp.u0, v)) }
        ring.xyz = ring.uv.map { s.evaluate($0.x, $0.y) }
        return ring
    }

    /// Even-odd nesting depth of each ring among the others.
    static func nestingDepth(_ rings: [[V2]]) -> [Int] {
        let areas = rings.map { abs(Predicates.signedArea($0)) }
        return rings.indices.map { i in
            var depth = 0
            for j in rings.indices where j != i && areas[j] > areas[i] {
                // Majority of three probes, in case one sits on the other ring.
                let n = rings[i].count
                var votes = 0
                for k in [0, n / 3, (2 * n) / 3] where Predicates.contains(rings[j], rings[i][k]) { votes += 1 }
                if votes >= 2 { depth += 1 }
            }
            return depth
        }
    }

    // MARK: Periodic surfaces

    /// Builds the regions of a surface that is periodic along `axis` (0: `u`, 1: `v`) from loops
    /// that wind once around it, the surface's own two boundaries across it, and closed loops.
    ///
    /// Each region is bounded below and above by a winding loop or a natural boundary; it is cut
    /// open along a seam so it becomes an ordinary polygon in the unwrapped parameter plane.
    private mutating func bands(axis: Int, windings: [LoopPath], closed closedIn: [TrimRing]) -> [TrimRing] {
        // Work in (a, b) coordinates: `a` runs around the period, `b` across it.
        func tr(_ p: V2) -> V2 { axis == 0 ? p : V2(p.y, p.x) }
        let a0 = axis == 0 ? sp.u0 : sp.v0
        let period = axis == 0 ? sp.periodU : sp.periodV
        let b0 = axis == 0 ? sp.v0 : sp.u0
        let b1 = axis == 0 ? sp.v1 : sp.u1
        let poleLow = axis == 0 ? sp.poleV0 : sp.poleU0
        let poleHigh = axis == 0 ? sp.poleV1 : sp.poleU1
        let aLines = axis == 0 ? sp.uLines : sp.vLines
        let side = axis == 0 ? face.trimSide : face.trimSide.transposed
        let surf = s
        func point(_ ab: V2) -> V3 {
            let q = tr(ab)
            return surf.evaluate(q.x, q.y)
        }
        func metric(_ p: V2, _ q: V2) -> Double {
            let h = tr(sp.spacing(tr((p + q) * 0.5)))
            let d = q - p
            return ((d.x / h.x) * (d.x / h.x) + (d.y / h.y) * (d.y / h.y)).squareRoot()
        }

        struct Winding {
            var ab: [V2]
            var xyz: [V3]
            var materialAbove: Bool?
            var mean: Double
        }
        var winds: [Winding] = []
        for w in windings {
            var ab = w.uv.map(tr)
            var xyz = w.xyz
            let forward = (axis == 0 ? w.windU : w.windV) > 0
            if !forward {
                ab.reverse()
                xyz.reverse()
            }
            var above: Bool? = nil
            if side != .unknown { above = (side == .leftInUV) == forward }
            let mean = ab.reduce(0) { $0 + $1.y } / Double(ab.count)
            winds.append(Winding(ab: ab, xyz: xyz, materialAbove: above, mean: mean))
        }
        winds.sort { $0.mean < $1.mean }

        var baseInside: Bool
        if winds.isEmpty {
            baseInside = true
        } else if let above = winds[0].materialAbove {
            baseInside = !above
        } else if winds.count % 2 == 0 {
            baseInside = false
        } else if poleLow != poleHigh {
            baseInside = poleLow
        } else {
            baseInside = (winds[0].mean - b0) < (b1 - winds[winds.count - 1].mean)
            notes.append("the file does not say which side of a loop around a closed surface is the face; kept the smaller side")
        }

        // Cut where no closed loop is in the way.
        var closed = closedIn.map { r -> TrimRing in
            var t = r
            t.uv = r.uv.map(tr)
            return t
        }
        var cut = a0
        if !closed.isEmpty {
            var spans: [(Double, Double)] = closed.map { r in
                let xs = r.uv.map { $0.x }
                let lo = xs.min()!, hi = xs.max()!
                let base = lo - ((lo - a0) / period).rounded(.down) * period
                return (base, base + (hi - lo))
            }
            spans.sort { $0.0 < $1.0 }
            var bestGap = -Double.infinity
            var reach = spans[0].1
            for k in 1..<spans.count {
                if spans[k].0 - reach > bestGap {
                    bestGap = spans[k].0 - reach
                    cut = 0.5 * (spans[k].0 + reach)
                }
                reach = max(reach, spans[k].1)
            }
            let wrapGap = spans[0].0 + period - reach
            if wrapGap > bestGap {
                bestGap = wrapGap
                cut = 0.5 * (spans[0].0 + period + reach)
            }
            if bestGap <= 0 { notes.append("inner trim loops cover the whole period of a closed surface; some may be lost") }
        }

        enum Boundary {
            case natural(Double)
            case loop(Int)
        }
        var seq: [Boundary] = baseInside ? [.natural(b0)] : []
        seq.append(contentsOf: winds.indices.map { .loop($0) })
        if seq.count % 2 == 1 { seq.append(.natural(b1)) }

        /// The boundary from a start near `at` once around the period (both ends included).
        func run(_ bd: Boundary, near at: Double) -> ([V2], [V3]) {
            switch bd {
            case .natural(let b):
                var xs: [Double] = [at]
                for l in aLines.dropLast() {
                    let x = l - ((l - at) / period).rounded(.down) * period
                    if x > at + 1e-9 * period && x < at + period * (1 - 1e-9) { xs.append(x) }
                }
                xs.sort()
                xs.append(at + period)
                let ab = xs.map { V2($0, b) }
                var xyz = ab.dropLast().map(point)
                xyz.append(xyz[0])
                return (ab, xyz)
            case .loop(let i):
                let w = winds[i]
                let n = w.ab.count
                var first = 0
                var bestD = Double.infinity
                for k in 0..<n {
                    let d = abs(TrimBuilder.near(w.ab[k].x, at, period) - at)
                    if d < bestD {
                        bestD = d
                        first = k
                    }
                }
                let shift = TrimBuilder.near(w.ab[first].x, at, period) - w.ab[first].x
                var ab: [V2] = []
                var xyz: [V3] = []
                for k in 0...n {
                    let idx = (first + k) % n
                    let lap = (first + k) >= n ? period : 0
                    ab.append(V2(w.ab[idx].x + shift + lap, w.ab[idx].y))
                    xyz.append(w.xyz[idx])
                }
                return (ab, xyz)
            }
        }

        var rings: [TrimRing] = []
        var pair = 0
        while pair + 1 < seq.count {
            let (lowAB, lowXYZ) = run(seq[pair], near: cut)
            let (highAB, highXYZ) = run(seq[pair + 1], near: lowAB[0].x)
            pair += 2
            // Seam from the start of the upper boundary down to the start of the lower one.
            let top = highAB[0], bottom = lowAB[0]
            let steps = clampedInt(metric(top, bottom).rounded(.up), 1, 4096)
            var seamAB: [V2] = []
            var seamXYZ: [V3] = []
            if steps > 1 {
                for k in 1..<steps {
                    let q = top + (bottom - top) * (Double(k) / Double(steps))
                    seamAB.append(q)
                    seamXYZ.append(point(q))
                }
            }
            var ring = TrimRing()
            ring.uv = Array(lowAB)
            ring.xyz = Array(lowXYZ)
            for k in seamAB.indices.reversed() {
                ring.uv.append(seamAB[k] + V2(period, 0))
                ring.xyz.append(seamXYZ[k])
            }
            ring.uv.append(contentsOf: highAB.reversed())
            ring.xyz.append(contentsOf: highXYZ.reversed())
            ring.uv.append(contentsOf: seamAB)
            ring.xyz.append(contentsOf: seamXYZ)
            rings.append(ring)
        }

        // Closed loops go into the window the bands were cut to.
        for i in closed.indices {
            let xs = closed[i].uv.map { $0.x }
            let mid = 0.5 * (xs.min()! + xs.max()!)
            let d = TrimBuilder.near(mid, cut + 0.5 * period, period) - mid
            if d != 0 { closed[i].shift(V2(d, 0)) }
        }
        rings.append(contentsOf: closed)
        return rings.map { r in
            var t = r
            t.uv = r.uv.map(tr)
            return t
        }
    }
}

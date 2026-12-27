import Foundation

/// Gives the faces of a model one consistent orientation.
///
/// Files that list loose surfaces (most IGES hulls) say nothing reliable about which way each
/// one faces. Two faces that meet along an edge are consistent when they run along it in opposite
/// directions, so the free boundaries of the face meshes are matched in space and orientation
/// is propagated across them; closed groups are then turned outwards.
enum Healing {
    struct Result {
        var reversed: [Int] = []
        var sewnFraction = 0.0
        var notes: [String] = []
    }

    private struct Probe {
        var p: V3
        var dir: V3
        /// Direction from the edge into its face, in the face's plane. Unlike `dir` it does not
        /// depend on which way the face is oriented.
        var inward: V3
        var weight: Double
        var face: Int32
    }

    private struct Key: Hashable {
        var x: Int32
        var y: Int32
        var z: Int32
    }

    private struct PointKey: Hashable {
        var x: UInt64
        var y: UInt64
        var z: UInt64
        init(_ p: V3) {
            // +0 and -0 are the same point.
            x = (p.x == 0 ? 0.0 : p.x).bitPattern
            y = (p.y == 0 ? 0.0 : p.y).bitPattern
            z = (p.z == 0 ? 0.0 : p.z).bitPattern
        }
    }

    private struct EdgeKey: Hashable {
        var a: PointKey
        var b: PointKey
    }

    /// Directed edges of `tris` that no other triangle of the same face runs back along, each
    /// with the unit normal of its triangle.
    static func freeEdgesWithNormals(_ tris: [Triangle]) -> [(V3, V3, V3)] {
        var count: [EdgeKey: Int32] = [:]
        count.reserveCapacity(tris.count * 3)
        for t in tris {
            let ka = PointKey(t.a), kb = PointKey(t.b), kc = PointKey(t.c)
            count[EdgeKey(a: ka, b: kb), default: 0] += 1
            count[EdgeKey(a: kb, b: kc), default: 0] += 1
            count[EdgeKey(a: kc, b: ka), default: 0] += 1
        }
        var out: [(V3, V3, V3)] = []
        for t in tris {
            var n: V3? = nil
            for (p, q) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                let back = count[EdgeKey(a: PointKey(q), b: PointKey(p))] ?? 0
                if back == 0 {
                    if n == nil { n = normalize(cross(t.b - t.a, t.c - t.a)) }
                    out.append((p, q, n!))
                }
            }
        }
        return out
    }

    /// Directed edges of `tris` that no other triangle of the same face runs back along.
    static func freeEdges(_ tris: [Triangle]) -> [(V3, V3)] {
        var count: [EdgeKey: Int32] = [:]
        count.reserveCapacity(tris.count * 3)
        for t in tris {
            let ka = PointKey(t.a), kb = PointKey(t.b), kc = PointKey(t.c)
            count[EdgeKey(a: ka, b: kb), default: 0] += 1
            count[EdgeKey(a: kb, b: kc), default: 0] += 1
            count[EdgeKey(a: kc, b: ka), default: 0] += 1
        }
        var out: [(V3, V3)] = []
        for t in tris {
            for (p, q) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                let back = count[EdgeKey(a: PointKey(q), b: PointKey(p))] ?? 0
                if back == 0 { out.append((p, q)) }
            }
        }
        return out
    }

    /// The most probe points placed along free boundaries, and the most looked at in one grid cell.
    static let maxProbes = 1 << 21
    static let maxCellProbes = 64

    /// Contacts between faces waiting to be followed: a binary heap ordered by strength, then by
    /// the order they were added in.
    private struct ContactHeap {
        private var items: [(strength: Double, order: Int, weight: Double, from: Int, to: Int)] = []
        private var added = 0

        private func before(_ a: Int, _ b: Int) -> Bool {
            items[a].strength > items[b].strength || (items[a].strength == items[b].strength && items[a].order < items[b].order)
        }

        mutating func push(weight: Double, from: Int, to: Int) {
            items.append((abs(weight), added, weight, from, to))
            added += 1
            var i = items.count - 1
            while i > 0, before(i, (i - 1) / 2) {
                items.swapAt(i, (i - 1) / 2)
                i = (i - 1) / 2
            }
        }

        mutating func pop() -> (weight: Double, from: Int, to: Int)? {
            guard let top = items.first else { return nil }
            items.swapAt(0, items.count - 1)
            items.removeLast()
            var i = 0
            while true {
                var best = i
                for child in [2 * i + 1, 2 * i + 2] where child < items.count && before(child, best) { best = child }
                if best == i { break }
                items.swapAt(i, best)
                i = best
            }
            return (top.weight, top.from, top.to)
        }
    }

    /// - Parameter mirrorY: the model is one half of a shape that is symmetric about `y = 0`.
    static func orient(_ meshes: inout [Tessellator.FaceMesh], faces: [CadFace], tol: Double, scale: Double, mirrorY: Bool) -> Result {
        var result = Result()
        let nf = meshes.count
        if nf == 0 { return result }

        // Probe points along every free boundary, a search radius apart.
        let radius = max(4 * tol, 1e-6 * scale)
        let free = (0..<nf).map { freeEdgesWithNormals(meshes[$0].triangles) }
        // A boundary can be out of all proportion to the model (a damaged file whose trimming
        // curve runs off to a point billions of model sizes away). No sound edge is longer than
        // the model, so one that is gets the probes of an edge that long and no more; and if
        // the probes still number more than `maxProbes`, they are spaced further apart.
        var wanted = 0.0
        var lo = V3(repeating: .infinity), hi = V3(repeating: -.infinity)
        for edges in free {
            for (p, q, _) in edges {
                wanted += max(1, (min(length(q - p), scale) / radius).rounded(.up))
                lo = pointwiseMin(lo, pointwiseMin(p, q))
                hi = pointwiseMax(hi, pointwiseMax(p, q))
            }
        }
        let spacing = radius * max(1, wanted / Double(maxProbes))
        var probes: [Probe] = []
        var boundaryLength = [Double](repeating: 0, count: nf)
        for f in 0..<nf {
            for (p, q, normal) in free[f] {
                let d = q - p
                let len = length(d)
                if !(len > 0) || !len.isFinite { continue }
                boundaryLength[f] += len
                let n = clampedInt((min(len, scale) / spacing).rounded(.up), 1, maxProbes)
                let dir = d / len
                let inward = cross(normal, dir)
                for k in 0..<n {
                    probes.append(
                        Probe(p: p + d * ((Double(k) + 0.5) / Double(n)), dir: dir, inward: inward, weight: len / Double(n), face: Int32(f)))
                }
            }
        }
        // Cells are counted from the corner of the boundaries' bounding box and are never smaller
        // than its size / 2^30, so no two distant probes share a cell because an index ran out.
        let extent = probes.isEmpty ? 0 : max(hi.x - lo.x, max(hi.y - lo.y, hi.z - lo.z))
        let cellSize = max(radius, extent / Double(1 << 30))
        func key(_ p: V3) -> Key {
            func cell(_ v: Double) -> Int32 { Int32(clampedInt((v / cellSize).rounded(.down), 0, 1 << 30)) }
            return Key(x: cell(p.x - lo.x), y: cell(p.y - lo.y), z: cell(p.z - lo.z))
        }
        var grid: [Key: [Int32]] = [:]
        for (i, pr) in probes.enumerated() { grid[key(pr.p), default: []].append(Int32(i)) }

        // For each probe, the nearest probe of another face within the radius votes.
        struct Pair: Hashable {
            var a: Int32
            var b: Int32
        }
        var votes: [Pair: Double] = [:]  // > 0: the two faces agree as they are
        var matched = [Double](repeating: 0, count: nf)
        for (self_, pr) in probes.enumerated() {
            let k = key(pr.p)
            var best = -1
            var bestD = radius * radius
            for dx in -1...1 {
                for dy in -1...1 {
                    for dz in -1...1 {
                        guard let cell = grid[Key(x: k.x &+ Int32(dx), y: k.y &+ Int32(dy), z: k.z &+ Int32(dz))] else { continue }
                        // A crowded cell means boundaries much shorter than the radius, where
                        // matching says little; looking at only some of them keeps the work linear.
                        for j in cell.prefix(maxCellProbes) where Int(j) != self_ {
                            let o = probes[Int(j)]
                            // A face can meet itself along a seam: that closes it, but says
                            // nothing about its orientation.
                            if o.face == pr.face && dot(o.dir, pr.dir) > -0.5 { continue }
                            let d = lengthSq(o.p - pr.p)
                            if d < bestD || (d == bestD && best >= 0 && probes[best].face == pr.face) {
                                bestD = d
                                best = Int(j)
                            }
                        }
                    }
                }
            }
            if best < 0 { continue }
            let other = probes[best]
            let c = dot(pr.dir, other.dir)
            matched[Int(pr.face)] += pr.weight
            if abs(c) < 0.5 || other.face == pr.face { continue }
            // Two faces that leave the edge on the same side overlap there, or merely continue
            // each other's outer boundary past a shared corner: neither relates their orientations.
            if dot(pr.inward, other.inward) > 0.9 { continue }
            let pair = pr.face < other.face ? Pair(a: pr.face, b: other.face) : Pair(a: other.face, b: pr.face)
            // Opposite directions along the shared edge: consistent.
            votes[pair, default: 0] += c < 0 ? pr.weight : -pr.weight
        }
        let totalBoundary = boundaryLength.reduce(0, +)
        result.sewnFraction = totalBoundary > 0 ? matched.reduce(0, +) / totalBoundary : 1

        var adjacency = [[(Int, Double)]](repeating: [], count: nf)
        for (pair, w) in votes where w != 0 {
            adjacency[Int(pair.a)].append((Int(pair.b), w))
            adjacency[Int(pair.b)].append((Int(pair.a), w))
        }

        var faceArea = [Double](repeating: 0, count: nf)
        for f in 0..<nf { faceArea[f] = meshes[f].triangles.reduce(0) { $0 + length($1.areaVector) } }

        // Grow each connected group from its largest face, strongest contacts first.
        var flip = [Bool](repeating: false, count: nf)
        var group = [Int](repeating: -1, count: nf)
        var groups: [[Int]] = []
        for seed in (0..<nf).sorted(by: { faceArea[$0] > faceArea[$1] }) where group[seed] < 0 {
            let g = groups.count
            var members = [seed]
            group[seed] = g
            // Strongest contact first, and among equals the one found first.
            var frontier = ContactHeap()
            for (next, w) in adjacency[seed] { frontier.push(weight: w, from: seed, to: next) }
            while let (w, from, to) = frontier.pop() {
                if group[to] >= 0 { continue }
                group[to] = g
                flip[to] = w > 0 ? flip[from] : !flip[from]
                members.append(to)
                for (next, wn) in adjacency[to] where group[next] < 0 { frontier.push(weight: wn, from: to, to: next) }
            }
            groups.append(members)
        }

        var conflicts: [(Int, Int, Double)] = []
        for (pair, w) in votes where w != 0 {
            let agree = flip[Int(pair.a)] == flip[Int(pair.b)]
            if agree != (w > 0) { conflicts.append((Int(pair.a), Int(pair.b), abs(w))) }
        }
        if !conflicts.isEmpty {
            conflicts.sort { $0.2 > $1.2 }
            let shown = conflicts.prefix(4).map { "\(faces[$0.0].sourceId)/\(faces[$0.1].sourceId)" }.joined(separator: ", ")
            result.notes.append("\(conflicts.count) face contacts could not be oriented consistently (faces \(shown)); the surface may overlap itself there")
        }

        // Reference point for "outwards" on open shells: the middle of the whole model.
        var modelCentroid = V3(0, 0, 0)
        var modelArea = 0.0
        for f in 0..<nf {
            for t in meshes[f].triangles {
                let a = length(t.areaVector)
                modelCentroid += (t.a + t.b + t.c) * (a / 3)
                modelArea += a
            }
        }
        if modelArea > 0 { modelCentroid /= modelArea }
        if mirrorY { modelCentroid.y = 0 }

        for members in groups {
            let trusted = members.filter { faces[$0].oriented }
            var reverseGroup = false
            if !trusted.isEmpty {
                // The file vouches for some faces: follow the (area-weighted) majority of them.
                var keep = 0.0, turn = 0.0
                for f in trusted { if flip[f] { turn += faceArea[f] } else { keep += faceArea[f] } }
                reverseGroup = turn > keep
            } else {
                var open = 0.0, total = 0.0
                for f in members {
                    open += boundaryLength[f] - min(matched[f], boundaryLength[f])
                    total += boundaryLength[f]
                }
                let closed = total == 0 || open <= 0.02 * total
                if closed {
                    // About a point of the group, not the origin: a small body far away would
                    // otherwise lose its sign to cancellation.
                    var vol = 0.0
                    var ref = V3(0, 0, 0)
                    for f in members {
                        if let first = meshes[f].triangles.first {
                            ref = first.a
                            break
                        }
                    }
                    for f in members {
                        let sign = flip[f] ? -1.0 : 1.0
                        for t in meshes[f].triangles { vol += sign * dot(t.a - ref, cross(t.b - ref, t.c - ref)) }
                    }
                    reverseGroup = vol < 0
                } else {
                    // An open shell (a hull without deck or centre plane) encloses nothing, but it
                    // still wraps around the middle of the model: outwards is away from there.
                    let centroid = modelCentroid
                    var area = 0.0
                    for f in members { area += faceArea[f] }
                    var vol = 0.0
                    for f in members {
                        let sign = flip[f] ? -1.0 : 1.0
                        for t in meshes[f].triangles { vol += sign * dot(t.a - centroid, cross(t.b - centroid, t.c - centroid)) }
                    }
                    if abs(vol) / 6 > 1e-4 * area * area.squareRoot() {
                        reverseGroup = vol < 0
                    } else {
                        // Flat sheets have no such side: disturb the file as little as possible.
                        var keep = 0.0, turn = 0.0
                        for f in members { if flip[f] { turn += faceArea[f] } else { keep += faceArea[f] } }
                        reverseGroup = turn > keep
                    }
                }
            }
            for f in members where flip[f] != reverseGroup {
                result.reversed.append(f)
                for i in meshes[f].triangles.indices { meshes[f].triangles[i] = meshes[f].triangles[i].flipped }
            }
        }
        result.reversed.sort()
        return result
    }
}

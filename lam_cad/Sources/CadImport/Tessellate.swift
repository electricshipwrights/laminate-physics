import Dispatch
import Foundation

public struct TessellationOptions: Sendable {
    /// Largest allowed distance between the mesh and the surfaces, in the units of the output
    /// (metres with `toMetres`, otherwise file units). `<= 0`: use `relativeTolerance` times the
    /// model's bounding-box diagonal.
    public var tolerance: Double = 0
    public var relativeTolerance: Double = 5e-4
    /// Longest allowed triangle edge, in the units of the output (`<= 0`: no limit).
    public var maxEdge: Double = 0
    /// The tolerance is loosened (with a warning) when the mesh would exceed this.
    public var maxTriangles: Int = 4_000_000
    /// Give faces a consistent orientation when the file does not provide one.
    public var heal = true
    /// Reverse every triangle.
    public var flipAll = false
    /// Add the mirror image across the plane `y = 0` (half-hull files).
    public var mirrorY = false
    /// Scale the output from file units to metres.
    public var toMetres = false
    public var parallel = true

    public init() {}

    /// The absolute tolerance and edge limit in file units, which is what the surfaces are in.
    func inFileUnits(_ model: CadModel) -> (tolerance: Double, maxEdge: Double) {
        let unit = toMetres && model.unitScale > 0 ? model.unitScale : 1
        let diag = model.controlBounds.diagonal
        let tol = tolerance > 0 ? tolerance / unit : relativeTolerance * max(diag, 1e-300)
        return (tol, maxEdge > 0 ? maxEdge / unit : 0)
    }
}

/// Triangle mesh of a whole `CadModel`.
public struct CadTessellation: Sendable {
    public var triangles: [Triangle] = []
    /// Per triangle: index into `CadModel.faces`, or `faces.count + i` for pass-through mesh `i`.
    public var faceIndex: [Int32] = []
    /// Triangles of each face: `triangles[faceRanges[f]]`.
    public var faceRanges: [Range<Int>] = []
    /// Faces whose triangles were reversed to make the model consistently oriented.
    public var reversedFaces: [Int] = []
    public var bounds = Bounds3()
    public var area = 0.0
    /// Volume enclosed if the mesh is closed and oriented outwards (divergence theorem).
    public var signedVolume = 0.0
    /// Chord tolerance that was actually used, in output units.
    public var tolerance = 0.0
    /// Worst distance between a trim-curve sample and its surface, in output units.
    public var maxTrimGap = 0.0
    /// Fraction of the faces' boundary length that meets another face (1 for a closed solid).
    public var sewnFraction = 0.0
    public var warnings: [String] = []

    public init() {}
}

public enum Tessellator {
    struct FaceMesh {
        var triangles: [Triangle] = []
        var gap = 0.0
        var notes: [String] = []
    }

    public static func tessellate(_ model: CadModel, options: TessellationOptions = TessellationOptions()) -> CadTessellation {
        var out = CadTessellation()
        let diag = model.controlBounds.diagonal
        let limits = options.inFileUnits(model)
        var tol = limits.tolerance
        let maxEdge = limits.maxEdge
        let nf = model.faces.count

        func forEachFace(_ body: @Sendable @escaping (Int) -> Void) {
            if options.parallel && nf > 1 {
                DispatchQueue.concurrentPerform(iterations: nf, execute: body)
            } else {
                for i in 0..<nf { body(i) }
            }
        }

        // Size every surface; loosen the tolerance if the mesh would be too large.
        var samplings: [SurfaceSampling] = []
        for attempt in 0..<5 {
            let box = Slots<SurfaceSampling>(count: nf)
            let t = tol, me = maxEdge
            forEachFace { i in box.set(i, SurfaceSampling(surface: model.faces[i].surface, tol: t, maxEdge: me)) }
            samplings = box.values()
            let estimate = samplings.reduce(0) { $0 + 2 * $1.cellCount }
            if estimate <= options.maxTriangles || attempt == 4 { break }
            let grow = 1.25 * Double(estimate) / Double(options.maxTriangles)
            tol *= grow
            if attempt == 0 {
                out.warnings.append("tolerance loosened to stay under \(options.maxTriangles) triangles")
            }
        }

        let results = Slots<FaceMesh>(count: nf)
        let tolUsed = tol
        let perFaceBudget = max(20_000, options.maxTriangles)
        let frozen = samplings
        forEachFace { i in
            results.set(i, tessellateFace(model.faces[i], sampling: frozen[i], tol: tolUsed, maxEdge: maxEdge, vertexBudget: perFaceBudget))
        }
        var meshes = results.values()

        for (i, m) in meshes.enumerated() {
            out.maxTrimGap = max(out.maxTrimGap, m.gap)
            for note in m.notes {
                let label = model.faces[i].name.isEmpty ? "face \(model.faces[i].sourceId)" : "face \(model.faces[i].sourceId) (\(model.faces[i].name))"
                let text = "\(label): \(note)"
                if out.warnings.count < 64 { out.warnings.append(text) }
            }
        }
        let gapLimit = max(10 * tolUsed, 1e-4 * diag)
        if out.maxTrimGap > gapLimit {
            out.warnings.append("some trim curves lie up to \(out.maxTrimGap) file units off their surface")
        }

        // The same face twice (exports that keep both a surface and its copy) would double the
        // area and the enclosed volume.
        do {
            struct Sig {
                var area = 0.0
                var centroid = V3(0, 0, 0)
                var box = Bounds3()
            }
            var sigs: [Sig] = []
            for m in meshes {
                var g = Sig()
                for t in m.triangles {
                    let a = length(t.areaVector)
                    g.area += a
                    g.centroid += (t.a + t.b + t.c) * (a / 3)
                    g.box.add(t.a)
                    g.box.add(t.b)
                    g.box.add(t.c)
                }
                if g.area > 0 { g.centroid /= g.area }
                sigs.append(g)
            }
            let near = 2 * tolUsed
            var dropped: [String] = []
            for j in 0..<nf where sigs[j].area > 0 {
                for i in 0..<j where sigs[i].area > 0 && !meshes[i].triangles.isEmpty {
                    let a = sigs[i], b = sigs[j]
                    if abs(a.area - b.area) <= 1e-5 * a.area && length(a.centroid - b.centroid) <= near
                        && length(a.box.lo - b.box.lo) <= near && length(a.box.hi - b.box.hi) <= near
                    {
                        meshes[j].triangles = []
                        dropped.append("\(model.faces[j].sourceId) (same as \(model.faces[i].sourceId))")
                        break
                    }
                }
            }
            if !dropped.isEmpty {
                out.warnings.append("dropped \(dropped.count) duplicate face(s): \(dropped.prefix(6).joined(separator: ", "))")
            }
        }

        if options.heal {
            let healed = Healing.orient(&meshes, faces: model.faces, tol: tolUsed, scale: max(diag, 1e-300), mirrorY: options.mirrorY)
            out.reversedFaces = healed.reversed
            out.sewnFraction = healed.sewnFraction
            out.warnings.append(contentsOf: healed.notes)
        }

        for (i, m) in meshes.enumerated() {
            let start = out.triangles.count
            out.triangles.append(contentsOf: m.triangles)
            out.faceIndex.append(contentsOf: [Int32](repeating: Int32(i), count: m.triangles.count))
            out.faceRanges.append(start..<out.triangles.count)
        }
        for (i, m) in model.meshes.enumerated() {
            out.triangles.append(contentsOf: m.triangles)
            out.faceIndex.append(contentsOf: [Int32](repeating: Int32(nf + i), count: m.triangles.count))
        }

        if options.flipAll {
            for i in out.triangles.indices { out.triangles[i] = out.triangles[i].flipped }
        }
        if options.mirrorY {
            let n = out.triangles.count
            out.triangles.reserveCapacity(2 * n)
            for i in 0..<n {
                let t = out.triangles[i]
                func m(_ p: V3) -> V3 { V3(p.x, -p.y, p.z) }
                out.triangles.append(Triangle(m(t.a), m(t.c), m(t.b)))
                out.faceIndex.append(out.faceIndex[i])
            }
        }
        var scale = 1.0
        if options.toMetres && model.unitScale != 1 {
            scale = model.unitScale
            for i in out.triangles.indices {
                out.triangles[i] = Triangle(out.triangles[i].a * scale, out.triangles[i].b * scale, out.triangles[i].c * scale)
            }
        }
        out.tolerance = tolUsed * scale
        out.maxTrimGap *= scale

        var area = 0.0, vol = 0.0
        var bb = Bounds3()
        for t in out.triangles {
            area += length(t.areaVector)
            vol += dot(t.a, cross(t.b, t.c))
            bb.add(t.a)
            bb.add(t.b)
            bb.add(t.c)
        }
        out.area = area
        out.signedVolume = vol / 6
        out.bounds = bb
        out.warnings.append(contentsOf: model.warnings)
        return out
    }

    /// Diagnostic: the boundary polygons of one face in its surface's parameter plane.
    public static func trimPolygons(_ model: CadModel, face index: Int, options: TessellationOptions = TessellationOptions()) -> (natural: Bool, rings: [[V2]], notes: [String]) {
        let (tol, maxEdge) = options.inFileUnits(model)
        let face = model.faces[index]
        let sp = SurfaceSampling(surface: face.surface, tol: tol, maxEdge: maxEdge)
        var builder = TrimBuilder(face: face, sampling: sp, tol: tol, maxEdge: maxEdge)
        let trim = builder.build()
        var notes = trim.notes
        notes.append("domain u \(sp.u0)..\(sp.u1) v \(sp.v0)..\(sp.v1) closed \(face.surface.closedU),\(face.surface.closedV) poles \(sp.poleU0),\(sp.poleU1),\(sp.poleV0),\(sp.poleV1) gap \(trim.maxGap) divisions u \(sp.uDiv) v \(sp.vDiv)")
        return (trim.natural, trim.rings.map { $0.uv }, notes)
    }

    // MARK: One face

    static func tessellateFace(_ face: CadFace, sampling sp: SurfaceSampling, tol: Double, maxEdge: Double, vertexBudget: Int) -> FaceMesh {
        var builder = TrimBuilder(face: face, sampling: sp, tol: tol, maxEdge: maxEdge)
        let trim = builder.build()
        var mesh = FaceMesh()
        mesh.gap = trim.maxGap
        mesh.notes = trim.notes
        if trim.natural {
            mesh.triangles = structured(sp, flip: face.flip)
            return mesh
        }

        let s = sp.surface
        let rings = trim.rings
        let depth = TrimBuilder.nestingDepth(rings.map { $0.uv })
        let areas = rings.map { abs($0.area) }
        let minEdge = V2(1e-9 * sp.periodU, 1e-9 * sp.periodV)
        let degenerate = 1e-30 * sp.scale * sp.scale * sp.scale * sp.scale
        for outer in rings.indices where depth[outer] % 2 == 0 {
            // Holes: the rings nested exactly one level inside this one.
            var holes: [Int] = []
            for h in rings.indices where depth[h] == depth[outer] + 1 && areas[h] < areas[outer] {
                if Predicates.contains(rings[outer].uv, rings[h].uv[0]) || Predicates.contains(rings[outer].uv, rings[h].uv[rings[h].uv.count / 2]) {
                    // With several outer rings at this depth, a hole belongs to the smallest one around it.
                    let tighter = rings.indices.contains { o in
                        o != outer && depth[o] == depth[outer] && areas[o] < areas[outer] && areas[o] > areas[h]
                            && Predicates.contains(rings[o].uv, rings[h].uv[0])
                    }
                    if !tighter { holes.append(h) }
                }
            }
            var points: [V2] = []
            var xyz: [V3] = []
            func add(_ r: TrimRing) -> [Int] {
                let base = points.count
                points.append(contentsOf: r.uv)
                xyz.append(contentsOf: r.xyz)
                return Array(base..<points.count)
            }
            let outerIdx = add(rings[outer])
            let holeIdx = holes.map { add(rings[$0]) }
            let (tris, complete) = EarClip.triangulate(points: points, outer: outerIdx, holes: holeIdx)
            if !complete { mesh.notes.append("the trim boundary crosses itself; part of the face may be missing") }
            if tris.isEmpty { continue }

            var rm = RefineMesh(points: points, triangles: tris)
            let spacing: (V2) -> V2 = { sp.spacing($0) }
            rm.legalizeAll(spacing)
            if !rm.refine(maxLength: 1.5, maxVertices: vertexBudget, minEdge: minEdge, spacing) {
                mesh.notes.append("triangle budget reached; this face is coarser than the tolerance asks for")
            }
            // Interior vertices sit on the surface; boundary vertices keep the edge samples so
            // that neighbouring faces meet exactly.
            func extend() {
                xyz.reserveCapacity(rm.uv.count)
                for i in xyz.count..<rm.uv.count { xyz.append(s.evaluate(rm.uv[i].x, rm.uv[i].y)) }
            }
            extend()
            // Check the result against the surface itself and split where the sizing was optimistic:
            // at the middle of every triangle and of each of its sides, which is where a flat
            // triangle is furthest from a curved surface.
            for _ in 0..<6 {
                let known = xyz
                let at = rm.uv
                let splits = rm.refineWhere(maxVertices: vertexBudget, minEdge: minEdge, spacing) { ia, ib, ic, centre in
                    let a = known[ia], b = known[ib], c = known[ic]
                    let n = cross(b - a, c - a)
                    let n2 = dot(n, n)
                    if n2 <= degenerate { return false }
                    let limit = tol * n2.squareRoot()
                    if abs(dot(s.evaluate(centre.x, centre.y) - a, n)) > limit { return true }
                    let ua = at[ia], ub = at[ib], uc = at[ic]
                    for m in [(ua + ub) * 0.5, (ub + uc) * 0.5, (uc + ua) * 0.5] {
                        if abs(dot(s.evaluate(m.x, m.y) - a, n)) > limit { return true }
                    }
                    return false
                }
                extend()
                if splits == 0 { break }
            }
            let t = rm.tri
            mesh.triangles.reserveCapacity(mesh.triangles.count + t.count / 3)
            for k in stride(from: 0, to: t.count, by: 3) {
                let a = xyz[Int(t[k])], b = xyz[Int(t[k + 1])], c = xyz[Int(t[k + 2])]
                if lengthSq(cross(b - a, c - a)) <= degenerate { continue }
                mesh.triangles.append(face.flip ? Triangle(a, c, b) : Triangle(a, b, c))
            }
        }
        return mesh
    }

    /// Regular grid over the whole parameter domain.
    static func structured(_ sp: SurfaceSampling, flip: Bool) -> [Triangle] {
        let s = sp.surface
        let us = sp.uLines, vs = sp.vLines
        let nu = us.count, nv = vs.count
        var p = [V3](repeating: V3(0, 0, 0), count: nu * nv)
        for i in 0..<nu {
            for j in 0..<nv { p[i * nv + j] = s.evaluate(us[i], vs[j]) }
        }
        // Make seams and poles exact so the mesh closes on itself.
        if s.closedU { for j in 0..<nv { p[(nu - 1) * nv + j] = p[j] } }
        if s.closedV { for i in 0..<nu { p[i * nv + nv - 1] = p[i * nv] } }
        if sp.poleV0 { for i in 1..<nu { p[i * nv] = p[0] } }
        if sp.poleV1 { for i in 1..<nu { p[i * nv + nv - 1] = p[nv - 1] } }
        if sp.poleU0 { for j in 1..<nv { p[j] = p[0] } }
        if sp.poleU1 { for j in 1..<nv { p[(nu - 1) * nv + j] = p[(nu - 1) * nv] } }
        var out: [Triangle] = []
        out.reserveCapacity(2 * (nu - 1) * (nv - 1))
        func emit(_ a: V3, _ b: V3, _ c: V3) {
            if a == b || b == c || a == c { return }
            out.append(flip ? Triangle(a, c, b) : Triangle(a, b, c))
        }
        for i in 0..<(nu - 1) {
            for j in 0..<(nv - 1) {
                let p00 = p[i * nv + j], p10 = p[(i + 1) * nv + j]
                let p11 = p[(i + 1) * nv + j + 1], p01 = p[i * nv + j + 1]
                if lengthSq(p00 - p11) <= lengthSq(p10 - p01) {
                    emit(p00, p10, p11)
                    emit(p00, p11, p01)
                } else {
                    emit(p00, p10, p01)
                    emit(p10, p11, p01)
                }
            }
        }
        return out
    }
}

/// Fixed-size result buffer filled from concurrent iterations (each index written once).
final class Slots<T>: @unchecked Sendable {
    private var storage: [T?]
    private let lock = NSLock()

    init(count: Int) {
        storage = [T?](repeating: nil, count: count)
    }

    func set(_ i: Int, _ value: T) {
        lock.lock()
        storage[i] = value
        lock.unlock()
    }

    func values() -> [T] {
        lock.lock()
        defer { lock.unlock() }
        return storage.map { $0! }
    }
}

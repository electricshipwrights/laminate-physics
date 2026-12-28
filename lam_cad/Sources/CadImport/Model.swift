import Foundation

/// One edge use inside a trim loop.
///
/// Exactly one geometry is set: a curve in the face surface's own `(u, v)` parameters, a 3D
/// model-space curve, or points that were already sampled in loop order. Curves are traversed over
/// `[t0, t1]` (default: the whole domain), backwards when `reversed`.
public struct CadEdge: Sendable {
    public enum Geometry: Sendable {
        case uvCurve(NurbsCurve)
        case xyzCurve(NurbsCurve)
        case uvPoints([V2])
        case xyzPoints([V3])
    }

    public var geometry: Geometry
    public var t0: Double?
    public var t1: Double?
    public var reversed: Bool
    /// Identity of the underlying file edge (informational).
    public var edgeKey: Int?
    /// The file's vertex at the curve's first / last point (before `reversed` is applied). When
    /// set, the end samples are moved onto it, so every edge at a vertex ends on the same point.
    public var startVertex: V3?
    public var endVertex: V3?

    public init(
        _ geometry: Geometry, t0: Double? = nil, t1: Double? = nil, reversed: Bool = false, edgeKey: Int? = nil,
        startVertex: V3? = nil, endVertex: V3? = nil
    ) {
        self.geometry = geometry
        self.t0 = t0
        self.t1 = t1
        self.reversed = reversed
        self.edgeKey = edgeKey
        self.startVertex = startVertex
        self.endVertex = endVertex
    }

    public var isParameterSpace: Bool {
        switch geometry {
        case .uvCurve, .uvPoints: return true
        case .xyzCurve, .xyzPoints: return false
        }
    }

    /// The geometry and vertices are finite and of a sane size.
    var isUsable: Bool {
        let limit = Bspline.maxMagnitude
        guard startVertex?.isWithin(limit) ?? true, endVertex?.isWithin(limit) ?? true, t0?.isFinite ?? true, t1?.isFinite ?? true else {
            return false
        }
        switch geometry {
        case .uvCurve(let c), .xyzCurve(let c): return c.isUsable
        case .uvPoints(let p): return p.allSatisfy { abs($0.x) <= limit && abs($0.y) <= limit }
        case .xyzPoints(let p): return p.allSatisfy { $0.isWithin(limit) }
        }
    }
}

extension CadEdge {
    /// The same edge after an affine map of model space (parameter-space geometry is unaffected).
    public func transformed(_ m: Affine) -> CadEdge {
        if m.isIdentity { return self }
        var e = self
        switch geometry {
        case .xyzCurve(let c): e.geometry = .xyzCurve(c.transformed(m))
        case .xyzPoints(let p): e.geometry = .xyzPoints(p.map { m.point($0) })
        case .uvCurve, .uvPoints: break
        }
        e.startVertex = startVertex.map { m.point($0) }
        e.endVertex = endVertex.map { m.point($0) }
        return e
    }
}

/// Which side of a trim loop holds the face, for the formats that say so. Closed loops do not need
/// it (they are filled even-odd); it settles the cases the boundary alone leaves open: a loop that
/// winds once around a periodic surface, or a loop that runs through two poles.
public enum TrimSide: Sendable {
    /// Material lies to the left of the loop direction in the surface's `(u, v)` plane.
    case leftInUV
    /// Material lies to the right of the loop direction in the surface's `(u, v)` plane.
    case rightInUV
    /// The file does not say (IGES trimmed surfaces).
    case unknown

    var transposed: TrimSide {
        switch self {
        case .leftInUV: return .rightInUV
        case .rightInUV: return .leftInUV
        case .unknown: return .unknown
        }
    }
}

/// A trimmed surface.
///
/// `loops[k]` is a closed chain of edges; no loops means the surface's natural bounds. Loops are
/// filled with the even-odd rule, so neither the outer / inner distinction nor the loop directions
/// have to be reliable. `flip` reverses the face normal relative to `dS/du x dS/dv`.
public struct CadFace: Sendable {
    public var surface: NurbsSurface
    public var loops: [[CadEdge]]
    public var flip: Bool
    public var trimSide: TrimSide = .unknown
    /// The surface's own boundary is the outer loop and `loops` only holds holes (IGES 144 with `N1 = 0`).
    public var naturalOuter = false
    public var name: String
    public var layer: Int
    /// Index of the solid / shell / object this face belongs to (`-1`: loose surface).
    public var body: Int
    /// `true` when `flip` comes from a shell the file declares closed and outward-oriented.
    public var oriented: Bool
    /// File-specific identifier (STEP `#id`, IGES directory pointer, 3DM object index).
    public var sourceId: Int

    public init(
        surface: NurbsSurface, loops: [[CadEdge]] = [], flip: Bool = false, name: String = "",
        layer: Int = -1, body: Int = -1, oriented: Bool = false, sourceId: Int = 0
    ) {
        self.surface = surface
        self.loops = loops
        self.flip = flip
        self.name = name
        self.layer = layer
        self.body = body
        self.oriented = oriented
        self.sourceId = sourceId
    }
}

extension CadFace {
    /// The same face after an affine map of model space. A mirroring map turns `dS/du x dS/dv`
    /// inside out, so it toggles `flip`; the trim loops live in `(u, v)` and keep their side.
    public func transformed(_ m: Affine) -> CadFace {
        if m.isIdentity { return self }
        var f = self
        f.surface = surface.transformed(m)
        f.loops = loops.map { $0.map { $0.transformed(m) } }
        if m.determinant < 0 { f.flip.toggle() }
        return f
    }
}

/// Triangle mesh passed through from the file (for example a Rhino mesh object).
public struct CadMesh: Sendable {
    public var triangles: [Triangle]
    public var name: String
    public var layer: Int
    public var body: Int

    public init(triangles: [Triangle], name: String = "", layer: Int = -1, body: Int = -1) {
        self.triangles = triangles
        self.name = name
        self.layer = layer
        self.body = body
    }
}

public struct Triangle: Sendable, Equatable {
    public var a: V3
    public var b: V3
    public var c: V3

    public init(_ a: V3, _ b: V3, _ c: V3) {
        self.a = a
        self.b = b
        self.c = c
    }

    @inlinable public var areaVector: V3 { cross(b - a, c - a) * 0.5 }
    @inlinable public var flipped: Triangle { Triangle(a, c, b) }
}

public enum CadFormat: String, Sendable {
    case step
    case iges
    case rhino3dm = "3dm"
}

/// Everything a reader extracted from one file, in the file's own length unit.
public struct CadModel: Sendable {
    public var format: CadFormat
    public var faces: [CadFace] = []
    public var meshes: [CadMesh] = []
    public var layers: [String] = []
    /// Metres per file unit.
    public var unitScale: Double = 1
    public var unitName: String = "m"
    public var warnings: [String] = []
    /// Entities the reader recognized but could not convert, by kind.
    public var skipped: [String: Int] = [:]

    public init(format: CadFormat) {
        self.format = format
    }

    public mutating func warn(_ message: String) {
        if !warnings.contains(message) { warnings.append(message) }
    }

    public mutating func skip(_ kind: String) {
        skipped[kind, default: 0] += 1
    }

    /// Most faces and pass-through triangles one model may hold. Block instances and assembly
    /// placements multiply geometry, so without a ceiling a few hundred bytes of file can ask
    /// for any amount of memory. Both are far above what the tessellator can usefully mesh.
    public static let maxFaces = 250_000
    public static let maxMeshTriangles = 16_000_000

    /// Triangles added through `add(_:)`, kept as a count so the check stays cheap.
    private var meshTrianglesAdded = 0

    /// No more geometry fits: a reader can stop expanding instances.
    public var isFull: Bool { faces.count >= CadModel.maxFaces }

    /// Adds a face unless the model is full; what does not fit is counted as skipped.
    public mutating func add(_ face: CadFace) {
        guard faces.count < CadModel.maxFaces else {
            skip("face beyond the limit of \(CadModel.maxFaces) faces")
            return
        }
        faces.append(face)
    }

    public mutating func add(_ mesh: CadMesh) {
        guard meshTrianglesAdded + mesh.triangles.count <= CadModel.maxMeshTriangles else {
            skip("mesh beyond the limit of \(CadModel.maxMeshTriangles) triangles")
            return
        }
        meshTrianglesAdded += mesh.triangles.count
        meshes.append(mesh)
    }

    /// Last step of every reader: drops geometry whose coordinates are not finite (a transform or
    /// a coordinate in the file was not), then turns the skip counts into warnings.
    mutating func finish() {
        let limit = Bspline.maxMagnitude
        if !(unitScale > 0 && unitScale.isFinite) {
            warn("the file's length unit is not usable; assuming millimetres")
            unitScale = 1e-3
            unitName = "mm"
        }
        let kept = faces.filter { f in f.surface.isUsable && f.loops.allSatisfy { $0.allSatisfy { $0.isUsable } } }
        for _ in kept.count..<faces.count { skip("face with coordinates that are not finite") }
        faces = kept
        for i in meshes.indices {
            let ok = meshes[i].triangles.filter { $0.a.isWithin(limit) && $0.b.isWithin(limit) && $0.c.isWithin(limit) }
            if ok.count < meshes[i].triangles.count {
                skip("mesh triangles with coordinates that are not finite")
                meshes[i].triangles = ok
            }
        }
        for (kind, n) in skipped.sorted(by: { $0.key < $1.key }) {
            warn("skipped \(n) x \(kind)")
        }
    }

    /// Bounds of all control nets and meshes: a superset of the trimmed geometry.
    public var controlBounds: Bounds3 {
        var b = Bounds3()
        for f in faces {
            for c in f.surface.ctrl { b.add(c) }
        }
        for m in meshes {
            for t in m.triangles {
                b.add(t.a)
                b.add(t.b)
                b.add(t.c)
            }
        }
        return b
    }
}

public enum LengthUnit {
    /// Metres per unit for the unit names used by STEP, IGES and 3DM (case-insensitive).
    public static func metres(per name: String) -> Double? {
        switch name.lowercased().trimmingCharacters(in: .whitespaces) {
        case "m", "meter", "metre", "meters", "metres", "mtr": return 1
        case "mm", "millimeter", "millimetre", "millimeters", "millimetres": return 1e-3
        case "cm", "centimeter", "centimetre", "centimeters", "centimetres": return 1e-2
        case "dm", "decimeter", "decimetre": return 0.1
        case "km", "kilometer", "kilometre", "kilometers", "kilometres": return 1e3
        case "um", "micron", "microns", "micrometer", "micrometre": return 1e-6
        case "nm", "nanometer", "nanometre": return 1e-9
        case "in", "inch", "inches": return 0.0254
        case "ft", "foot", "feet": return 0.3048
        case "yd", "yard", "yards": return 0.9144
        case "mi", "mile", "miles": return 1609.344
        case "mil", "mils": return 2.54e-5
        case "uin", "microinch", "microinches": return 2.54e-8
        default: return nil
        }
    }
}

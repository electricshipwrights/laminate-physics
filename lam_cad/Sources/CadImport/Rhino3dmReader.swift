import Foundation

/// Rhino 3DM reader (openNURBS archive versions 2 to 8).
///
/// Reads breps (surfaces and polysurfaces), untrimmed surfaces, extrusions, meshes and block
/// instances from the object table, with their names, layers and the model unit. Like the STEP
/// reader, trim loops are built from the 3D edge curves, so an edge shared by two faces samples to
/// the same points on both. Hidden objects and objects on hidden layers are left out.
enum Rhino3dmReader {
    static func read(_ data: [UInt8]) throws -> CadModel {
        let magic = Array("3D Geometry File Format ".utf8)
        guard data.count >= 32, data[0..<magic.count].elementsEqual(magic) else {
            throw CadError.malformed("not a 3DM file")
        }
        let text = String(decoding: data[magic.count..<32], as: UTF8.self).trimmingCharacters(in: .whitespaces)
        guard let version = Int(text) else { throw CadError.malformed("3DM: unreadable version '\(text)'") }
        guard version >= 2 else { throw CadError.unsupportedFormat("3DM version 1 files (Rhino 1): re-save from a later Rhino") }

        var a = Rhino3dmArchive(data: data, pos: 32, version: version)
        var scene = Scene()
        do {
            while a.remaining >= 8 {
                let done = try a.chunk { a, h -> Bool in
                    switch h.code {
                    case Rhino3dmCode.endOfFile: return true
                    case Rhino3dmCode.propertiesTable:
                        try records(&a) { a, h in
                            if h.code == Rhino3dmCode.openNurbsVersion, h.value > 0 { a.writer = UInt32(truncatingIfNeeded: h.value) }
                        }
                    case Rhino3dmCode.settingsTable:
                        try records(&a) { a, h in
                            if h.code == Rhino3dmCode.unitsAndTolerances { scene.unit = try units(&a) }
                        }
                    case Rhino3dmCode.layerTable:
                        try records(&a) { a, h in
                            guard h.code == Rhino3dmCode.layerRecord else { return }
                            if let l = try? a.object({ a, id in try layer(&a, id) }) { scene.layers[l.index] = l }
                        }
                    case Rhino3dmCode.instanceDefinitionTable:
                        try records(&a) { a, h in
                            guard h.code == Rhino3dmCode.instanceDefinitionRecord else { return }
                            if let d = try? a.object({ a, id in try instanceDefinition(&a, id) }) { scene.definitions[d.id] = d.members }
                        }
                    case Rhino3dmCode.objectTable:
                        try records(&a) { a, h in
                            guard h.code == Rhino3dmCode.objectRecord else { return }
                            scene.add(try objectRecord(&a))
                        }
                    default: break
                    }
                    return false
                }
                if done { break }
            }
        } catch {
            // Keep what was read from a truncated or damaged file, if anything.
            if scene.items.isEmpty { throw error }
            scene.damage = "\(error)"
        }
        return scene.model()
    }

    // MARK: Tables

    private static func records(_ a: inout Rhino3dmArchive, _ body: (inout Rhino3dmArchive, Rhino3dmArchive.Header) throws -> Void) throws {
        while a.remaining >= 8 {
            let done = try a.chunk { a, h -> Bool in
                if h.code == Rhino3dmCode.endOfTable { return true }
                try body(&a, h)
                return false
            }
            if done { break }
        }
    }

    private static func units(_ a: inout Rhino3dmArchive) throws -> (Double, String) {
        let v = try a.i32()
        guard v >= 100, v < 200 else { return (1e-3, "mm") }
        let system = try a.i32()
        try a.skip(24)
        var custom = 1.0
        var customName = ""
        if v >= 101 { try a.skip(8) }
        if v >= 102 {
            custom = try a.f64()
            customName = try a.string()
        }
        switch system {
        case 1: return (1e-6, "um")
        case 2: return (1e-3, "mm")
        case 3: return (1e-2, "cm")
        case 4: return (1, "m")
        case 5: return (1e3, "km")
        case 6: return (2.54e-8, "uin")
        case 7: return (2.54e-5, "mil")
        case 8: return (0.0254, "in")
        case 9: return (0.3048, "ft")
        case 10: return (1609.344, "mi")
        case 11: return (custom > 0 && custom.isFinite ? custom : 1, customName.isEmpty ? "custom" : customName)
        case 12: return (1e-10, "angstrom")
        case 13: return (1e-9, "nm")
        case 14: return (0.1, "dm")
        case 15: return (10, "dam")
        case 16: return (100, "hm")
        case 17: return (1e6, "Mm")
        case 18: return (1e9, "Gm")
        case 19: return (0.9144, "yd")
        case 20: return (0.0254 / 72, "pt")
        case 21: return (0.0254 / 6, "pica")
        case 22: return (1852, "nmi")
        case 23: return (1.4959787e11, "au")
        case 24: return (9.4607304725808e15, "ly")
        case 25: return (3.08567758e16, "pc")
        default: return (1, "unitless")
        }
    }

    private struct Layer {
        var index: Int
        var name: String
        var visible: Bool
    }

    private static func layer(_ a: inout Rhino3dmArchive, _ id: Rhino3dmUuid) throws -> Layer {
        guard id == Class.layer else { throw CadError.malformed("3DM: layer record holds another class") }
        let v = try a.classVersion()
        guard v.major == 1 else { throw CadError.unsupportedFormat("3DM layer version \(v.major)") }
        let mode = try a.i32()
        let index = try a.i32()
        try a.skip(4 + 4 + 4 + 4 + 2 + 2 + 8 + 8)  // IGES level, material, obsolete, colour, obsolete line style
        let name = try a.string()
        var visible = mode != 1
        if v.minor >= 1 { visible = try a.bool() }
        return Layer(index: index, name: name, visible: visible)
    }

    private static func instanceDefinition(_ a: inout Rhino3dmArchive, _ id: Rhino3dmUuid) throws -> (id: Rhino3dmUuid, members: [Rhino3dmUuid]) {
        guard id == Class.instanceDefinition else { throw CadError.malformed("3DM: block record holds another class") }
        var legacy = a.version <= 50 || (a.version == 60 && a.writer <= 2_348_834_153)
        if !legacy && a.version == 60 {
            var peek = a
            legacy = try peek.header().code != Rhino3dmCode.anonymous
        }
        if legacy {
            let v = try a.classVersion()
            guard v.major == 1 else { throw CadError.unsupportedFormat("3DM block version \(v.major)") }
            let id = try a.uuid()
            return (id, try a.uuidArray())
        }
        return try a.versionedChunk { a, major, _ in
            guard major == 1 else { throw CadError.unsupportedFormat("3DM block version \(major)") }
            var id = Rhino3dmUuid(lo: 0, hi: 0)
            try a.versionedChunk(Rhino3dmCode.modelAttributes) { a, major, _ in
                guard major == 1 else { throw CadError.unsupportedFormat("3DM component attributes version \(major)") }
                if try a.u8() == 1 { try a.skip(12) }  // model serial numbers
                if try a.u8() == 1 { id = try a.uuid() }
            }
            try a.skip(4)  // update type
            try a.skipChunk()  // unit system
            _ = try a.string()
            _ = try a.string()
            _ = try a.string()
            try a.skip(48)
            return (id, try a.bool() ? try a.uuidArray() : [])
        }
    }

    // MARK: Object records

    fileprivate struct Item {
        var object: Object
        var id = Rhino3dmUuid(lo: 0, hi: 0)
        var name = ""
        var layer = -1
        /// 0 normal, 1 hidden, 2 locked, 3 member of a block definition.
        var mode = 0
        var visible = true
    }

    private static func objectRecord(_ a: inout Rhino3dmArchive) throws -> Item {
        let type = try a.chunk { _, h -> Int64 in
            guard h.code == Rhino3dmCode.objectType else { throw CadError.malformed("3DM: object record has no type") }
            return h.value
        }
        // Surfaces, breps, meshes, SubDs and extrusions: worth a warning when they cannot be read.
        let isShape = type & 0x4004_0038 != 0
        var item: Item
        do {
            item = Item(object: try a.object { a, id in try object(&a, id) })
        } catch let e as CadError {
            item = Item(object: isShape ? .unreadable("\(e)") : .other)
        }
        if case .unknownClass = item.object, !isShape { item.object = .other }
        while a.remaining >= 8 {
            let done = try a.chunk { a, h -> Bool in
                if h.code == Rhino3dmCode.objectEnd { return true }
                if h.code == Rhino3dmCode.objectAttributes { _ = try? attributes(&a, &item) }
                return false
            }
            if done { break }
        }
        return item
    }

    private static func attributes(_ a: inout Rhino3dmArchive, _ item: inout Item) throws {
        let v = try a.classVersion()
        // openNURBS's own test: archives from early in Rhino 5's development carry version 5, not 50.
        if a.version >= 5 && a.writerAtLeast(200_712_190) {
            guard v.major == 2 else { throw CadError.unsupportedFormat("3DM attributes version \(v.major)") }
            item.id = try a.uuid()
            item.layer = try a.i32()
            var field = try a.u8()
            while field != 0 {
                switch field {
                case 1: item.name = try a.string()
                case 2: _ = try a.string()
                case 3, 4, 6, 7, 10: try a.skip(4)
                case 5: try a.skipChunk()
                case 8: try a.skip(8)
                case 9: try a.skip(1)
                case 11: item.visible = try a.bool()
                case 12: item.mode = Int(try a.u8())
                default: return
                }
                field = try a.u8()
            }
            return
        }
        guard v.major == 1 else { throw CadError.unsupportedFormat("3DM attributes version \(v.major)") }
        item.id = try a.uuid()
        item.layer = try a.i32()
        try a.skip(4 + 4 + 2 + 2 + 8 + 8 + 4)  // material, colour, obsolete line style, wire density
        item.mode = Int(try a.u8())
        try a.skip(3)
        item.name = try a.string()
        _ = try a.string()
        item.visible = item.mode != 1
        if v.minor >= 1 {
            _ = try a.intArray()
            if v.minor >= 2 { item.visible = try a.bool() }
        }
    }

    // MARK: Geometry classes

    private enum Class {
        static let layer = Rhino3dmUuid("95809813-E985-11d3-BFE5-0010830122F0")
        static let instanceDefinition = Rhino3dmUuid("26F8BFF6-2618-417f-A158-153D64A94989")
        static let instanceRef = Rhino3dmUuid("F9CFB638-B9D4-4340-87E3-C56E7865D96A")
        static let brep = Rhino3dmUuid("60B5DBC5-E660-11d3-BFE4-0010830122F0")
        static let mesh = Rhino3dmUuid("4ED7D4E4-E947-11d3-BFE5-0010830122F0")
        static let subD = Rhino3dmUuid("F09BA4D9-455B-42C3-BA3B-E6CCACEF853B")
        static let extrusion = Rhino3dmUuid("36F53175-72B8-4d47-BF1F-B4E6FC24F4B9")
        static let nurbsSurface = Rhino3dmUuid("4ED7D4DE-E947-11d3-BFE5-0010830122F0")
        static let planeSurface = Rhino3dmUuid("4ED7D4DF-E947-11d3-BFE5-0010830122F0")
        static let revSurface = Rhino3dmUuid("A16220D3-163B-11d4-8000-0010830122F0")
        static let sumSurface = Rhino3dmUuid("C4CD5359-446D-4690-9FF5-29059732472B")
        static let nurbsCurve = Rhino3dmUuid("4ED7D4DD-E947-11d3-BFE5-0010830122F0")
        static let lineCurve = Rhino3dmUuid("4ED7D4DB-E947-11d3-BFE5-0010830122F0")
        static let arcCurve = Rhino3dmUuid("CF33BE2A-09B4-11d4-BFFB-0010830122F0")
        static let polylineCurve = Rhino3dmUuid("4ED7D4E6-E947-11d3-BFE5-0010830122F0")
        static let polyCurve = Rhino3dmUuid("4ED7D4E0-E947-11d3-BFE5-0010830122F0")

        /// Rhino itself writes its own subclasses of the openNURBS geometry classes (and older
        /// files use retired ids); all of them store the base class's data.
        private static let aliases: [Rhino3dmUuid: Rhino3dmUuid] = [
            Rhino3dmUuid("F06FC243-A32A-4608-9DD8-A7D2C4CE2A36"): brep,
            Rhino3dmUuid("0705FDEF-3E2A-11d4-800E-0010830122F0"): brep,
            Rhino3dmUuid("2D4CFEDB-3E2A-11d4-800E-0010830122F0"): brep,
            Rhino3dmUuid("5EAF1119-0B51-11d4-BFFE-0010830122F0"): nurbsCurve,
            Rhino3dmUuid("76A709D5-1550-11d4-8000-0010830122F0"): nurbsCurve,
            Rhino3dmUuid("4760C817-0BE3-11d4-BFFE-0010830122F0"): nurbsSurface,
            Rhino3dmUuid("FA4FD4B5-1613-11d4-8000-0010830122F0"): nurbsSurface,
            Rhino3dmUuid("EF638317-154B-11d4-8000-0010830122F0"): polyCurve,
            Rhino3dmUuid("0A8401B6-4D34-4b99-8615-1B4E723DC4E5"): revSurface,
            Rhino3dmUuid("665F6331-2A66-4cce-81D0-B5EEBD9B5417"): sumSurface,
        ]

        static func resolve(_ id: Rhino3dmUuid) -> Rhino3dmUuid { aliases[id] ?? id }
    }

    fileprivate enum Object {
        case brep(Brep)
        case surface(NurbsSurface)
        case extrusion(Extrusion)
        case mesh([Triangle])
        case instance(Rhino3dmUuid, Affine)
        case unknownClass
        case unreadable(String)
        /// Curves, points, annotations and the like: nothing to mesh.
        case other
    }

    private static func object(_ a: inout Rhino3dmArchive, _ rawId: Rhino3dmUuid) throws -> Object {
        let id = Class.resolve(rawId)
        switch id {
        case Class.brep: return .brep(try brep(&a))
        case Class.mesh: return .mesh(try mesh(&a))
        case Class.extrusion: return .extrusion(try extrusion(&a))
        case Class.nurbsSurface, Class.planeSurface, Class.revSurface, Class.sumSurface: return .surface(try surface(&a, id))
        case Class.subD: return .unreadable("SubD objects are not supported")
        case Class.instanceRef:
            let v = try a.classVersion()
            guard v.major == 1 else { throw CadError.unsupportedFormat("3DM block instance version \(v.major)") }
            let definition = try a.uuid()
            let m = try a.doubles(16)
            let placement = Affine(r0: V3(m[0], m[1], m[2]), r1: V3(m[4], m[5], m[6]), r2: V3(m[8], m[9], m[10]), t: V3(m[3], m[7], m[11]))
            guard placement.isWithin(Bspline.maxMagnitude) else { throw CadError.invalidGeometry("3DM: block instance with a transform that is not finite") }
            return .instance(definition, placement)
        default: return .unknownClass
        }
    }

    // MARK: Curves

    /// A curve in its own parameterization. Arcs stay analytic until a sub-range is asked for,
    /// because the file's arc parameter is the angle, which a rational B-spline does not keep.
    fileprivate indirect enum Curve {
        case nurbs(NurbsCurve)
        case arc(center: V3, x: V3, y: V3, angle: (Double, Double), domain: (Double, Double), dim: Int)
        case poly([Curve], [Double])

        var domain: (Double, Double) {
            switch self {
            case .nurbs(let c): return c.domain
            case .arc(_, _, _, _, let d, _): return d
            case .poly(_, let t): return (t[0], t[t.count - 1])
            }
        }

        /// B-spline pieces covering `[t0, t1]` in order, each with the part of its own domain to use.
        func pieces(_ t0: Double, _ t1: Double) throws -> [(NurbsCurve, Double, Double)] {
            switch self {
            case .nurbs(let c):
                return [(c, max(t0, c.domain.0), min(t1, c.domain.1))]
            case .arc(let center, let x, let y, let angle, let d, let dim):
                func at(_ t: Double) -> Double { angle.0 + (angle.1 - angle.0) * (t - d.0) / (d.1 - d.0) }
                let a0 = at(max(t0, d.0))
                let a1 = at(min(t1, d.1))
                guard a1 > a0 else { throw CadError.invalidGeometry("3DM arc with an empty range") }
                return [(try Analytic.conicArc(center: center, xAxis: x, yAxis: y, a0, a1, dim: dim), a0, a1)]
            case .poly(let segments, let t):
                var out: [(NurbsCurve, Double, Double)] = []
                let eps = 1e-12 * max(abs(t[0]), abs(t[t.count - 1]), t[t.count - 1] - t[0])
                for (i, s) in segments.enumerated() {
                    let lo = max(t0, t[i])
                    let hi = min(t1, t[i + 1])
                    guard hi - lo > eps, t[i + 1] > t[i] else { continue }
                    let d = s.domain
                    func own(_ v: Double) -> Double { d.0 + (d.1 - d.0) * (v - t[i]) / (t[i + 1] - t[i]) }
                    out.append(contentsOf: try s.pieces(lo <= t[i] ? d.0 : own(lo), hi >= t[i + 1] ? d.1 : own(hi)))
                }
                guard !out.isEmpty else { throw CadError.invalidGeometry("3DM polycurve range is empty") }
                return out
            }
        }

        /// The whole curve as one B-spline (parameterization not preserved).
        func single() throws -> NurbsCurve {
            let d = domain
            let parts = try pieces(d.0, d.1).map { $0.0 }
            return parts.count == 1 ? parts[0] : try Rhino3dmReader.join(parts)
        }
    }

    /// Joins end-to-end curves into one, raising Bezier and polyline pieces to the highest degree.
    private static func join(_ parts: [NurbsCurve]) throws -> NurbsCurve {
        let p = parts.map { $0.degree }.max()!
        var beziers: [(ctrl: [V3], weights: [Double], knots: [Double])] = []
        for c in parts {
            let n = c.count
            let clamped = c.knots[0] == c.knots[c.degree] && c.knots[n] == c.knots[n + c.degree]
            if c.degree == p && clamped {
                beziers.append((c.ctrl, c.weights, c.knots))
            } else if c.degree == 1 && !c.isRational {
                for i in 0..<(n - 1) {
                    let ctrl = (0...p).map { c.ctrl[i] + (c.ctrl[i + 1] - c.ctrl[i]) * (Double($0) / Double(p)) }
                    beziers.append((ctrl, [Double](repeating: 1, count: p + 1), [Double](repeating: 0, count: p + 1) + [Double](repeating: 1, count: p + 1)))
                }
            } else if n == c.degree + 1 && clamped {
                var h = (0..<n).map { (c.ctrl[$0] * c.weights[$0], c.weights[$0]) }
                for q in c.degree..<p {
                    var up = [(V3, Double)]()
                    for i in 0...(q + 1) {
                        let f = Double(i) / Double(q + 1)
                        let prev = i > 0 ? h[i - 1] : (V3(0, 0, 0), 0.0)
                        let cur = i <= q ? h[i] : (V3(0, 0, 0), 0.0)
                        up.append((prev.0 * f + cur.0 * (1 - f), prev.1 * f + cur.1 * (1 - f)))
                    }
                    h = up
                }
                beziers.append((h.map { $0.0 / $0.1 }, h.map { $0.1 }, [Double](repeating: 0, count: p + 1) + [Double](repeating: 1, count: p + 1)))
            } else {
                throw CadError.unsupportedFormat("3DM polycurve profile mixing multi-span curves of different degrees")
            }
        }
        var ctrl = beziers[0].ctrl
        var weights = beziers[0].weights
        var knots = [Double](repeating: 0, count: p + 1)
        var offset = 0.0
        for (k, b) in beziers.enumerated() {
            let n = b.ctrl.count
            let (lo, hi) = (b.knots[p], b.knots[n])
            if k > 0 {
                let scale = weights[weights.count - 1] / b.weights[0]
                ctrl.append(contentsOf: b.ctrl[1...])
                weights.append(contentsOf: b.weights[1...].map { $0 * scale })
            }
            if n > p + 1 { knots.append(contentsOf: b.knots[(p + 1)..<n].map { offset + ($0 - lo) / (hi - lo) }) }
            offset += 1
            knots.append(contentsOf: [Double](repeating: offset, count: k == beziers.count - 1 ? p + 1 : p))
        }
        return try NurbsCurve(degree: p, knots: knots, ctrl: ctrl, weights: weights, dim: parts[0].dim)
    }

    /// openNURBS drops the first and last knot of the usual clamped vector; neither affects the curve.
    private static func fullKnots(_ k: [Double]) throws -> [Double] {
        guard let first = k.first, let last = k.last else { throw CadError.malformed("3DM: spline without knots") }
        return [first] + k + [last]
    }

    private static func controlPoints(_ a: inout Rhino3dmArchive, count: Int, dim: Int, rational: Bool) throws -> ([V3], [Double]) {
        let size = dim + (rational ? 1 : 0)
        guard dim >= 1, count >= 0, count <= a.remaining / (8 * size) else { throw CadError.malformed("3DM: control net does not fit its chunk") }
        var ctrl = [V3](repeating: V3(0, 0, 0), count: count)
        var weights = [Double](repeating: 1, count: count)
        for i in 0..<count {
            var p = V3(0, 0, 0)
            for k in 0..<dim {
                let x = try a.f64()
                if k < 3 { p[k] = x }
            }
            if rational {
                let w = try a.f64()
                guard w > 0 else { throw CadError.invalidGeometry("3DM: non-positive spline weight") }
                p /= w
                weights[i] = w
            }
            ctrl[i] = p
        }
        return (ctrl, weights)
    }

    private static func plane(_ a: inout Rhino3dmArchive) throws -> (origin: V3, x: V3, y: V3, z: V3) {
        let frame = (try a.point(), try a.point(), try a.point(), try a.point())
        try a.skip(32)  // plane equation
        return frame
    }

    private static func curveObject(_ a: inout Rhino3dmArchive) throws -> Curve {
        try a.object { a, id in try curve(&a, id) }
    }

    private static func curve(_ a: inout Rhino3dmArchive, _ rawId: Rhino3dmUuid) throws -> Curve {
        let id = Class.resolve(rawId)
        let v = try a.classVersion()
        guard v.major == 1 else { throw CadError.unsupportedFormat("3DM curve version \(v.major)") }
        switch id {
        case Class.nurbsCurve:
            let dim = try a.i32()
            let rational = try a.i32() != 0
            let order = try a.i32()
            let count = try a.i32()
            try a.skip(8 + 48)
            let knots = try fullKnots(try a.doubleArray())
            guard order >= 2, count >= order, try a.i32() == count else { throw CadError.malformed("3DM: inconsistent curve header") }
            let (ctrl, weights) = try controlPoints(&a, count: count, dim: dim, rational: rational)
            return .nurbs(try NurbsCurve(degree: order - 1, knots: knots, ctrl: ctrl, weights: weights, dim: min(dim, 3)))
        case Class.lineCurve:
            let from = try a.point()
            let to = try a.point()
            let t = try a.interval()
            let dim = try a.i32()
            return .nurbs(try NurbsCurve(degree: 1, knots: [t.0, t.0, t.1, t.1], ctrl: [from, to], dim: dim == 2 ? 2 : 3))
        case Class.arcCurve:
            let frame = try plane(&a)
            let radius = try a.f64()
            try a.skip(72)
            let angle = try a.interval()
            let t = try a.interval()
            let dim = try a.i32()
            guard radius > 0, angle.1 > angle.0, t.1 > t.0 else { throw CadError.invalidGeometry("3DM: degenerate arc") }
            return .arc(center: frame.origin, x: frame.x * radius, y: frame.y * radius, angle: angle, domain: t, dim: dim == 2 ? 2 : 3)
        case Class.polylineCurve:
            let n = try a.count(elementSize: 24)
            var points: [V3] = []
            for _ in 0..<n { points.append(try a.point()) }
            let t = try a.doubleArray()
            let dim = try a.i32()
            return .nurbs(try Analytic.polyline(points, params: t, dim: dim == 2 ? 2 : 3))
        case Class.polyCurve:
            let n = try a.i32()
            try a.skip(8 + 48)
            let t = try a.doubleArray()
            guard n >= 1, t.count == n + 1 else { throw CadError.malformed("3DM: inconsistent polycurve") }
            var segments: [Curve] = []
            for _ in 0..<n { segments.append(try curveObject(&a)) }
            return .poly(segments, t)
        default:
            throw CadError.unsupportedFormat("3DM curve class")
        }
    }

    // MARK: Surfaces

    private static func transposed(_ s: NurbsSurface) throws -> NurbsSurface {
        var ctrl: [V3] = []
        var weights: [Double] = []
        for j in 0..<s.nv {
            for i in 0..<s.nu {
                ctrl.append(s.ctrl[i * s.nv + j])
                weights.append(s.weights[i * s.nv + j])
            }
        }
        return try NurbsSurface(
            degU: s.degV, degV: s.degU, knotsU: s.knotsV, knotsV: s.knotsU, nu: s.nv, nv: s.nu,
            ctrl: ctrl, weights: weights, closedU: s.closedV, closedV: s.closedU)
    }

    /// Every surface keeps openNURBS's `(u, v)` order and directions, so a face's reversal flag and
    /// "material to the left of the trim" mean the same here as in the file.
    private static func surface(_ a: inout Rhino3dmArchive, _ rawId: Rhino3dmUuid) throws -> NurbsSurface {
        let id = Class.resolve(rawId)
        let v = try a.classVersion()
        switch id {
        case Class.nurbsSurface:
            guard v.major == 1 else { throw CadError.unsupportedFormat("3DM surface version \(v.major)") }
            let dim = try a.i32()
            let rational = try a.i32() != 0
            let orderU = try a.i32()
            let orderV = try a.i32()
            let nu = try a.i32()
            let nv = try a.i32()
            try a.skip(8 + 48)
            let knotsU = try fullKnots(try a.doubleArray())
            let knotsV = try fullKnots(try a.doubleArray())
            guard orderU >= 2, orderV >= 2, nu >= orderU, nv >= orderV, nu <= a.remaining, nv <= a.remaining, try a.i32() == nu * nv else {
                throw CadError.malformed("3DM: inconsistent surface header")
            }
            let (ctrl, weights) = try controlPoints(&a, count: nu * nv, dim: dim, rational: rational)
            var s = try NurbsSurface(
                degU: orderU - 1, degV: orderV - 1, knotsU: knotsU, knotsV: knotsV, nu: nu, nv: nv, ctrl: ctrl, weights: weights)
            s.detectClosure()
            return s
        case Class.planeSurface:
            guard v.major == 1 else { throw CadError.unsupportedFormat("3DM plane version \(v.major)") }
            let frame = try plane(&a)
            let du = try a.interval()
            let dv = try a.interval()
            var eu = du
            var ev = dv
            if v.minor >= 1 {
                eu = try a.interval()
                ev = try a.interval()
            }
            guard du.1 > du.0, dv.1 > dv.0, eu.1 > eu.0, ev.1 > ev.0, [eu.0, eu.1, ev.0, ev.1].allSatisfy({ abs($0) < 1e100 }) else {
                throw CadError.invalidGeometry("3DM: plane with an empty or unbounded extent")
            }
            func at(_ x: Double, _ y: Double) -> V3 { frame.origin + frame.x * x + frame.y * y }
            return try NurbsSurface(
                degU: 1, degV: 1, knotsU: [du.0, du.0, du.1, du.1], knotsV: [dv.0, dv.0, dv.1, dv.1], nu: 2, nv: 2,
                ctrl: [at(eu.0, ev.0), at(eu.0, ev.1), at(eu.1, ev.0), at(eu.1, ev.1)])
        case Class.revSurface:
            guard v.major == 1 || v.major == 2 else { throw CadError.unsupportedFormat("3DM revolve version \(v.major)") }
            let from = try a.point()
            let to = try a.point()
            let angle = try a.interval()
            // Version 2 stores the domain of the angular parameter apart from the angle itself.
            let domain = v.major == 2 ? try a.interval() : angle
            try a.skip(48)
            let isTransposed = try a.i32() != 0
            guard try a.u8() != 0 else { throw CadError.invalidGeometry("3DM: surface of revolution without a profile") }
            let profile = try curveObject(&a).single()
            guard angle.1 > angle.0, length(to - from) > 0 else { throw CadError.invalidGeometry("3DM: degenerate surface of revolution") }
            var s = try Analytic.revolved(profile: profile, axisPoint: from, axisDir: to - from, angle.0, angle.1)
            if domain.0.isFinite, domain.1.isFinite, domain.1 > domain.0, domain.0 != angle.0 || domain.1 != angle.1 {
                // Same surface, with the parameter the file's trimming curves are written in.
                let k = (domain.1 - domain.0) / (angle.1 - angle.0)
                s = try NurbsSurface(
                    degU: s.degU, degV: s.degV, knotsU: s.knotsU.map { domain.0 + ($0 - angle.0) * k }, knotsV: s.knotsV, nu: s.nu, nv: s.nv,
                    ctrl: s.ctrl, weights: s.weights, closedU: s.closedU, closedV: s.closedV)
            }
            return isTransposed ? try transposed(s) : s
        case Class.sumSurface:
            guard v.major == 1 else { throw CadError.unsupportedFormat("3DM sum surface version \(v.major)") }
            let base = try a.point()
            try a.skip(48)
            let c0 = try curveObject(&a).single()
            let c1 = try curveObject(&a).single()
            var s = try Analytic.sum(c0, c1, basePoint: V3(0, 0, 0) - base)
            s.detectClosure()
            return s
        default:
            throw CadError.unsupportedFormat("3DM surface class")
        }
    }

    // MARK: Breps

    fileprivate struct Brep {
        struct Edge {
            var curve: Int
            var reversed: Bool
            var range: (Double, Double)
            var vertices: (Int, Int)
        }
        struct Trim {
            var curve: Int
            var range: (Double, Double)
            var edge: Int
            var reversed3d: Bool
            var type: Int
            var curveReversed = false
        }
        struct Loop {
            var trims: [Int]
            var type: Int
        }
        struct Face {
            var loops: [Int]
            var surface: Int
            var reversed: Bool
        }

        var curves2d: [Curve?] = []
        var curves3d: [Curve?] = []
        var surfaces: [NurbsSurface?] = []
        var problems: [String] = []
        var vertices: [V3] = []
        var edges: [Edge] = []
        var trims: [Trim] = []
        var loops: [Loop] = []
        var faces: [Face] = []
        /// 1: closed with outward normals, 2: closed with inward normals, otherwise not stated.
        var solid = 0
    }

    /// Polymorphic array: each slot is a flag and, when set, an object. A slot that cannot be
    /// converted becomes `nil` (with the reason noted) so the faces that do not need it still load.
    private static func objectArray<T>(
        _ a: inout Rhino3dmArchive, _ problems: inout [String], _ read: (inout Rhino3dmArchive, Rhino3dmUuid) throws -> T
    ) throws -> [T?] {
        var notes: [String] = []
        let out = try a.arrayChunk(elementSize: 4) { a, n, _ -> [T?] in
            var out: [T?] = []
            for _ in 0..<n {
                guard try a.i32() == 1 else {
                    out.append(nil)
                    continue
                }
                do {
                    out.append(try a.object { a, id in try read(&a, id) })
                } catch let e as CadError {
                    notes.append("\(e)")
                    out.append(nil)
                }
            }
            return out
        }
        problems.append(contentsOf: notes)
        return out
    }

    private static func brep(_ a: inout Rhino3dmArchive) throws -> Brep {
        let v = try a.classVersion()
        guard v.major == 3 else { throw CadError.unsupportedFormat("3DM brep version \(v.major) (Rhino 1 trimmed surface)") }
        var b = Brep()
        b.curves2d = try objectArray(&a, &b.problems) { a, id in try curve(&a, id) }
        b.curves3d = try objectArray(&a, &b.problems) { a, id in try curve(&a, id) }
        b.surfaces = try objectArray(&a, &b.problems) { a, id in try surface(&a, id) }
        b.vertices = try a.arrayChunk(elementSize: 40) { a, n, _ in
            try (0..<n).map { _ in
                try a.skip(4)
                let p = try a.point()
                _ = try a.intArray()
                try a.skip(8)
                return p
            }
        }
        let modern = a.version >= 3 && a.writerAtLeast(200_206_180)
        b.edges = try a.arrayChunk(elementSize: 48) { a, n, _ in
            try (0..<n).map { _ in
                try a.skip(4)
                let curve = try a.i32()
                let reversed = try a.i32() != 0
                let range = try a.interval()
                let vertices = (try a.i32(), try a.i32())
                _ = try a.intArray()
                try a.skip(8)
                if modern { try a.skip(16) }
                return Brep.Edge(curve: curve, reversed: reversed, range: range, vertices: vertices)
            }
        }
        b.trims = try a.arrayChunk(elementSize: 132) { a, n, _ in
            try (0..<n).map { _ in
                try a.skip(4)
                let curve = try a.i32()
                let range = try a.interval()
                let edge = try a.i32()
                try a.skip(8)
                let reversed3d = try a.i32() != 0
                let type = try a.i32()
                try a.skip(4 + 4 + 16)  // iso, loop, tolerances
                var t = Brep.Trim(curve: curve, range: range, edge: edge, reversed3d: reversed3d, type: type)
                if modern {
                    try a.skip(16)
                    t.curveReversed = try a.u8() == 1
                    try a.skip(7 + 24)
                } else {
                    try a.skip(48)
                }
                try a.skip(16)
                return t
            }
        }
        b.loops = try a.arrayChunk(elementSize: 16) { a, n, _ in
            try (0..<n).map { _ in
                try a.skip(4)
                let trims = try a.intArray()
                let type = try a.i32()
                try a.skip(4)
                return Brep.Loop(trims: trims, type: type)
            }
        }
        b.faces = try a.arrayChunk(elementSize: 20) { a, n, _ in
            try (0..<n).map { _ in
                try a.skip(4)
                let loops = try a.intArray()
                let surface = try a.i32()
                let reversed = try a.i32() != 0
                try a.skip(4)
                return Brep.Face(loops: loops, surface: surface, reversed: reversed)
            }
        }
        try a.skip(48)
        if v.minor >= 1 {
            try a.skipChunk()  // render meshes
            try a.skipChunk()  // analysis meshes
        }
        if v.minor >= 2, a.writerAtLeast(20_021_002) {
            let s = try a.i32()
            b.solid = s == 1 || s == 2 ? s : 0
        }
        return b
    }

    // MARK: Extrusions

    fileprivate struct Extrusion {
        var profile: Curve
        var from: V3
        var to: V3
        var t: (Double, Double)
        var up: V3
        var miter: (V3?, V3?)
        var isTransposed: Bool
        var profileCount: Int
        var cap: (Bool?, Bool?)
    }

    private static func extrusion(_ a: inout Rhino3dmArchive) throws -> Extrusion {
        try a.versionedChunk { a, major, minor in
            guard major == 1 else { throw CadError.unsupportedFormat("3DM extrusion version \(major)") }
            let profile = try curveObject(&a)
            let from = try a.point()
            let to = try a.point()
            let t = try a.interval()
            let up = try a.point()
            let have = (try a.bool(), try a.bool())
            let n = (try a.point(), try a.point())
            try a.skip(16)
            let isTransposed = try a.bool()
            var e = Extrusion(
                profile: profile, from: from, to: to, t: t, up: up, miter: (have.0 ? n.0 : nil, have.1 ? n.1 : nil),
                isTransposed: isTransposed, profileCount: 1, cap: (nil, nil))
            if minor >= 1 { e.profileCount = try a.i32() }
            if minor >= 2 { e.cap = (try a.bool(), try a.bool()) }
            return e
        }
    }

    // MARK: Meshes

    private static func mesh(_ a: inout Rhino3dmArchive) throws -> [Triangle] {
        let v = try a.classVersion()
        guard v.major == 1 || v.major == 3 else { throw CadError.unsupportedFormat("3DM mesh version \(v.major)") }
        let vertexCount = try a.i32()
        let faceCount = try a.i32()
        try a.skip(64 + 16 + 24 + 24 + 16 + 4)  // texture and surface domains, scale, boxes, closed flag
        if try a.u8() != 0 { try a.skipChunk() }  // meshing parameters
        for _ in 0..<4 {  // curvature statistics
            if try a.u8() != 0 { try a.skipChunk() }
        }
        let width = try a.i32()
        guard vertexCount >= 0, faceCount >= 0, [1, 2, 4].contains(width), faceCount <= a.remaining / (4 * width) else {
            throw CadError.malformed("3DM: inconsistent mesh header")
        }
        var quads = [(Int, Int, Int, Int)]()
        quads.reserveCapacity(faceCount)
        for _ in 0..<faceCount {
            switch width {
            case 1: quads.append((Int(try a.u8()), Int(try a.u8()), Int(try a.u8()), Int(try a.u8())))
            case 2: quads.append((Int(try a.u16()), Int(try a.u16()), Int(try a.u16()), Int(try a.u16())))
            default: quads.append((try a.i32(), try a.i32(), try a.i32(), try a.i32()))
            }
        }
        var points: [V3] = []
        func floats(_ raw: [UInt8]) -> [V3] {
            raw.withUnsafeBytes { p in
                (0..<(raw.count / 12)).map { i in
                    V3(
                        Double(Float(bitPattern: UInt32(littleEndian: p.loadUnaligned(fromByteOffset: 12 * i, as: UInt32.self)))),
                        Double(Float(bitPattern: UInt32(littleEndian: p.loadUnaligned(fromByteOffset: 12 * i + 4, as: UInt32.self)))),
                        Double(Float(bitPattern: UInt32(littleEndian: p.loadUnaligned(fromByteOffset: 12 * i + 8, as: UInt32.self)))))
                }
            }
        }
        if v.major == 1 {
            let n = try a.count(elementSize: 12)
            for _ in 0..<n { points.append(V3(Double(try a.f32()), Double(try a.f32()), Double(try a.f32()))) }
        } else if vertexCount > 0 {
            points = floats(try a.compressedBuffer() ?? [])
            // Newer files also carry the vertices in double precision, after the per-vertex extras.
            if let exact = try? doubleVertices(&a, minor: v.minor, vertexCount: vertexCount), exact.count == points.count { points = exact }
        }
        guard points.count == vertexCount else { throw CadError.malformed("3DM: mesh vertex buffer has the wrong size") }
        var out: [Triangle] = []
        out.reserveCapacity(2 * faceCount)
        for q in quads {
            guard [q.0, q.1, q.2, q.3].allSatisfy({ $0 >= 0 && $0 < vertexCount }) else { throw CadError.malformed("3DM: mesh face index out of range") }
            out.append(Triangle(points[q.0], points[q.1], points[q.2]))
            if q.3 != q.2 { out.append(Triangle(points[q.0], points[q.2], points[q.3])) }
        }
        return out
    }

    private static func doubleVertices(_ a: inout Rhino3dmArchive, minor: Int, vertexCount: Int) throws -> [V3]? {
        guard minor >= 7 else { return nil }
        for _ in 0..<4 { _ = try a.compressedBuffer(inflate: false) }  // normals, texture coordinates, curvatures, colours
        try a.skip(4 + 16)  // packed-texture flag, mapping id
        _ = try a.compressedBuffer(inflate: false)  // surface parameters
        if a.writerAtLeast(200_606_010) { try a.skipChunk() }  // mapping tag
        try a.skip(3)
        if try a.bool() { try a.skipChunk() }  // n-gons
        guard try a.bool() else { return nil }
        return try a.versionedChunk { a, major, _ -> [V3]? in
            guard major == 1, Int(try a.u32()) == vertexCount, let raw = try a.compressedBuffer(), raw.count == 24 * vertexCount else { return nil }
            return raw.withUnsafeBytes { p in
                (0..<vertexCount).map { i in
                    func d(_ k: Int) -> Double { Double(bitPattern: UInt64(littleEndian: p.loadUnaligned(fromByteOffset: 24 * i + 8 * k, as: UInt64.self))) }
                    return V3(d(0), d(1), d(2))
                }
            }
        }
    }

    // MARK: Model assembly

    private struct Scene {
        var unit: (Double, String) = (1e-3, "mm")
        var layers: [Int: Layer] = [:]
        var definitions: [Rhino3dmUuid: [Rhino3dmUuid]] = [:]
        var items: [Item] = []
        var byId: [Rhino3dmUuid: Int] = [:]
        var damage: String? = nil
        private var meshTriangles = 0

        mutating func add(_ itemIn: Item) {
            var item = itemIn
            if case .other = item.object { return }
            // Every object is held until the model is put together, so the ceiling on mesh
            // triangles has to apply here: compressed vertex buffers expand a thousandfold.
            if case .mesh(let triangles) = item.object {
                // A mesh that is turned away does not count against the ones that follow it.
                if triangles.count > CadModel.maxMeshTriangles - meshTriangles {
                    item.object = .unreadable("mesh beyond the limit of \(CadModel.maxMeshTriangles) triangles")
                } else {
                    meshTriangles += triangles.count
                }
            }
            byId[item.id] = items.count
            items.append(item)
        }

        func model() -> CadModel {
            var m = CadModel(format: .rhino3dm)
            m.unitScale = unit.0
            m.unitName = unit.1
            let order = layers.keys.sorted()
            m.layers = order.map { layers[$0]!.name }
            let layerSlot = Dictionary(uniqueKeysWithValues: order.enumerated().map { ($1, $0) })
            var emitter = Emitter(model: m, layerSlot: layerSlot)
            var hidden = 0
            for (index, item) in items.enumerated() where item.mode != 3 {
                if item.mode == 1 || !item.visible || layers[item.layer]?.visible == false {
                    hidden += 1
                    continue
                }
                emit(index, .identity, depth: 0, into: &emitter)
            }
            m = emitter.model
            if hidden > 0 { m.warn("\(hidden) hidden object\(hidden == 1 ? "" : "s") (or on hidden layers) left out") }
            if let d = damage { m.warn("file is damaged or truncated; kept what was read before: \(d)") }
            return m
        }

        private func emit(_ index: Int, _ transform: Affine, depth: Int, into e: inout Emitter) {
            let item = items[index]
            let layer = e.layerSlot[item.layer] ?? -1
            switch item.object {
            case .brep(let b): e.add(b, item.name, layer, index, transform)
            case .surface(let s):
                e.model.add(CadFace(surface: s, name: item.name, layer: layer, body: -1, sourceId: index).transformed(transform))
            case .extrusion(let x): e.add(x, item.name, layer, index, transform)
            case .mesh(let triangles):
                // Checked before the copy is made: an instanced mesh is copied once per instance.
                guard e.meshTriangles + triangles.count <= CadModel.maxMeshTriangles else {
                    e.model.skip("mesh beyond the limit of \(CadModel.maxMeshTriangles) triangles")
                    return
                }
                e.meshTriangles += triangles.count
                let mirrored = transform.determinant < 0
                let moved = transform.isIdentity ? triangles : triangles.map { t -> Triangle in
                    let q = Triangle(transform.point(t.a), transform.point(t.b), transform.point(t.c))
                    return mirrored ? q.flipped : q
                }
                e.model.add(CadMesh(triangles: moved, name: item.name, layer: layer, body: e.nextBody()))
            case .instance(let definition, let placement):
                guard let members = definitions[definition], !members.isEmpty else {
                    e.model.skip("3DM block instance without a readable definition (linked file?)")
                    return
                }
                guard depth < 32, !e.open.contains(definition) else {
                    e.model.skip("3DM block instance inside its own definition")
                    return
                }
                // Blocks form a graph: one used twice at every level doubles the instances per
                // level, so the nesting limit alone bounds nothing.
                guard e.instances < Emitter.maxInstances, !e.model.isFull else {
                    e.model.skip("3DM block instance beyond the limit of \(Emitter.maxInstances) instances or \(CadModel.maxFaces) faces")
                    return
                }
                e.instances += 1
                e.open.insert(definition)
                for member in members {
                    if let k = byId[member] { emit(k, transform.composed(placement), depth: depth + 1, into: &e) }
                }
                e.open.remove(definition)
            case .unreadable(let why): e.model.skip("3DM object: \(why)")
            case .unknownClass: e.model.skip("3DM object of an unsupported class")
            case .other: break
            }
        }
    }

    private struct Emitter {
        var model: CadModel
        var layerSlot: [Int: Int]
        var bodies = 0
        /// Block definitions being expanded, innermost last.
        var open = Set<Rhino3dmUuid>()
        var instances = 0
        var meshTriangles = 0
        static let maxInstances = 200_000

        mutating func nextBody() -> Int {
            bodies += 1
            return bodies - 1
        }

        mutating func add(_ b: Brep, _ name: String, _ layer: Int, _ index: Int, _ transform: Affine) {
            let body = nextBody()
            for f in b.faces {
                do {
                    guard f.surface >= 0, f.surface < b.surfaces.count, let surface = b.surfaces[f.surface] else {
                        throw CadError.unsupportedFormat(b.problems.first ?? "3DM face without a surface")
                    }
                    var loops: [[CadEdge]] = []
                    for li in f.loops {
                        guard li >= 0, li < b.loops.count else { throw CadError.malformed("3DM: loop index out of range") }
                        // Slits and curve-on-surface / point-on-surface loops bound no area.
                        if b.loops[li].type >= 3 { continue }
                        var edges: [CadEdge] = []
                        for ti in b.loops[li].trims {
                            guard ti >= 0, ti < b.trims.count else { throw CadError.malformed("3DM: trim index out of range") }
                            edges.append(contentsOf: try trimEdges(b, b.trims[ti]))
                        }
                        if !edges.isEmpty { loops.append(edges) }
                    }
                    var face = CadFace(
                        surface: surface, loops: loops, flip: f.reversed != (b.solid == 2), name: name, layer: layer, body: body,
                        oriented: b.solid != 0, sourceId: index)
                    face.trimSide = .leftInUV
                    model.add(face.transformed(transform))
                } catch {
                    model.skip("3DM face: \(error)")
                }
            }
        }

        /// The boundary pieces one trim contributes, in loop order. Trims with an edge use its 3D
        /// curve; singular trims (a surface side collapsed to a point) contribute nothing.
        private func trimEdges(_ b: Brep, _ t: Brep.Trim) throws -> [CadEdge] {
            if t.type == 4 { return [] }
            if t.edge >= 0, t.edge < b.edges.count {
                let e = b.edges[t.edge]
                guard e.curve >= 0, e.curve < b.curves3d.count, let c = b.curves3d[e.curve] else {
                    throw CadError.unsupportedFormat(b.problems.first ?? "3DM edge without a curve")
                }
                func vertex(_ i: Int) -> V3? { i >= 0 && i < b.vertices.count ? b.vertices[i] : nil }
                let ends = e.reversed ? (vertex(e.vertices.1), vertex(e.vertices.0)) : (vertex(e.vertices.0), vertex(e.vertices.1))
                let backwards = e.reversed != t.reversed3d
                var out = try c.pieces(e.range.0, e.range.1).map { p in
                    CadEdge(.xyzCurve(p.0), t0: p.1, t1: p.2, reversed: backwards, edgeKey: t.edge)
                }
                out[0].startVertex = ends.0
                out[out.count - 1].endVertex = ends.1
                return backwards ? out.reversed() : out
            }
            guard t.curve >= 0, t.curve < b.curves2d.count, let c = b.curves2d[t.curve] else {
                throw CadError.unsupportedFormat(b.problems.first ?? "3DM trim without a curve")
            }
            let out = try c.pieces(t.range.0, t.range.1).map { p in
                CadEdge(.uvCurve(p.0), t0: p.1, t1: p.2, reversed: t.curveReversed)
            }
            return t.curveReversed ? out.reversed() : out
        }

        mutating func add(_ x: Extrusion, _ name: String, _ layer: Int, _ index: Int, _ transform: Affine) {
            let body = nextBody()
            do {
                let axis = x.to - x.from
                guard length(axis) > 0, length(x.up) > 0, x.t.0.isFinite, x.t.1.isFinite, x.t.0 != x.t.1 else {
                    throw CadError.invalidGeometry("3DM: degenerate extrusion path")
                }
                let tangent = normalize(axis)
                let up = normalize(x.up)
                // An up direction along the path leaves the profile plane undefined.
                guard length(cross(up, tangent)) > 1e-9 else { throw CadError.invalidGeometry("3DM: extrusion whose up direction runs along its path") }
                let side = normalize(cross(up, tangent))
                /// Map from the profile's xy-plane to one end of the path, mitred when the end has a normal.
                func placement(_ t: Double, _ normal: V3?) -> Affine {
                    var m = Affine(columns: side, up, tangent, origin: x.from + axis * t)
                    guard let n = normal, n.z > 1.0 / 64, abs(length(n) - 1) < 1e-6 else { return m }
                    let sine = (n.x * n.x + n.y * n.y).squareRoot()
                    guard sine > 0 else { return m }
                    let k = V3(-n.y, n.x, 0) / sine
                    let c = 1 - 1 / n.z
                    let scale = Affine(
                        r0: V3(1 - c * k.y * k.y, c * k.x * k.y, 0), r1: V3(c * k.x * k.y, 1 - c * k.x * k.x, 0), r2: V3(0, 0, 1), t: V3(0, 0, 0))
                    // Rodrigues rotation by the mitre angle about `k`.
                    func row(_ i: Int) -> V3 {
                        var e = V3(0, 0, 0)
                        e[i] = 1
                        let crossRow = [V3(0, -k.z, k.y), V3(k.z, 0, -k.x), V3(-k.y, k.x, 0)][i]
                        return e * n.z + crossRow * sine + k * (k[i] * (1 - n.z))
                    }
                    m = m.composed(Affine(r0: row(0), r1: row(1), r2: row(2), t: V3(0, 0, 0))).composed(scale)
                    return m
                }
                let ends = (placement(x.t.0, x.miter.0), placement(x.t.1, x.miter.1))
                func lifted(_ c: NurbsCurve, _ m: Affine) throws -> NurbsCurve {
                    try NurbsCurve(degree: c.degree, knots: c.knots, ctrl: c.ctrl.map { m.point($0) }, weights: c.weights)
                }
                var profiles: [Curve] = [x.profile]
                if x.profileCount >= 2, case .poly(let segments, _) = x.profile { profiles = segments }
                var caps: ([[CadEdge]], [[CadEdge]]) = ([], [])
                var capPoints: ([V3], [V3]) = ([], [])
                var allClosed = true
                for profile in profiles {
                    let d = profile.domain
                    let parts = try profile.pieces(d.0, d.1)
                    var loop0: [CadEdge] = []
                    var loop1: [CadEdge] = []
                    for (c, t0, t1) in parts {
                        let c0 = try lifted(c, ends.0)
                        let c1 = try lifted(c, ends.1)
                        var s = try Analytic.ruled(c0, c1)
                        s.detectClosure()
                        if x.isTransposed { s = try Rhino3dmReader.transposed(s) }
                        model.add(CadFace(surface: s, name: name, layer: layer, body: body, sourceId: index).transformed(transform))
                        loop0.append(CadEdge(.xyzCurve(c0), t0: t0, t1: t1))
                        loop1.append(CadEdge(.xyzCurve(c1), t0: t0, t1: t1))
                        capPoints.0.append(contentsOf: c0.ctrl)
                        capPoints.1.append(contentsOf: c1.ctrl)
                    }
                    let start = parts[0].0.evaluate(parts[0].1)
                    let end = parts[parts.count - 1].0.evaluate(parts[parts.count - 1].2)
                    let size = parts.reduce(0.0) { max($0, $1.0.ctrl.reduce(0.0) { max($0, length($1 - start)) }) }
                    if length(end - start) > 1e-9 * max(size, 1e-300) { allClosed = false }
                    caps.0.append(loop0)
                    caps.1.append(loop1)
                }
                guard allClosed else { return }
                for (k, wanted) in [x.cap.0 ?? true, x.cap.1 ?? true].enumerated() where wanted {
                    let m = k == 0 ? ends.0 : ends.1
                    let ex = m.vector(V3(1, 0, 0))
                    let ey = m.vector(V3(0, 1, 0))
                    let frame = Frame(origin: m.point(V3(0, 0, 0)), axis: cross(ex, ey), refDir: ex)
                    let s = try Analytic.boundedPlane(frame, boundary: k == 0 ? capPoints.0 : capPoints.1)
                    let face = CadFace(surface: s, loops: k == 0 ? caps.0 : caps.1, name: name, layer: layer, body: body, sourceId: index)
                    model.add(face.transformed(transform))
                }
            } catch {
                model.skip("3DM extrusion: \(error)")
            }
        }
    }
}

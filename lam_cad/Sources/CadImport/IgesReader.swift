import Foundation

/// IGES 5.x reader: free and trimmed surfaces (128, 120, 122, 118, 108, 143, 144) and manifold
/// solid B-reps (186 / 514 / 510 with the analytic surfaces 190-198), lowered to NURBS faces.
struct IgesReader {
    private struct Entry {
        var type = 0
        var paramLine = 0
        var paramCount = 0
        var level = 0
        var matrix = 0
        var blank = 0
        var subordinate = 0
        var use = 0
        var form = 0
        var label = ""
    }

    /// A curve entity resolved to NURBS pieces, each used over `[t0, t1]`.
    private struct Piece {
        var curve: NurbsCurve
        var t0: Double
        var t1: Double

        var start: V3 { curve.evaluate(t0) }
        var end: V3 { curve.evaluate(t1) }
    }

    private let bytes: [UInt8]
    private var entries: [Int: Entry] = [:]  // by directory sequence number
    private var order: [Int] = []
    private var paramLines: [Int] = []  // byte offset of each P line
    private var paramDelim: UInt8 = 0x2C
    private var recordDelim: UInt8 = 0x3B
    private var paramCache: [Int: [Double]] = [:]
    private var model = CadModel(format: .iges)
    private var levelIndex: [Int: Int] = [:]
    private var curveBudget = 0
    private var blanked = 0

    static func read(_ data: [UInt8]) throws -> CadModel {
        var r = IgesReader(data)
        try r.parse()
        r.build()
        return r.model
    }

    private init(_ data: [UInt8]) {
        bytes = data
    }

    // MARK: File structure

    private mutating func parse() throws {
        var global: [UInt8] = []
        var dirLines: [Int] = []
        var i = 0
        let n = bytes.count
        while i < n {
            var e = i
            while e < n && bytes[e] != 0x0A && bytes[e] != 0x0D { e += 1 }
            if e - i >= 73 {
                switch bytes[i + 72] {
                case 0x47: global.append(contentsOf: bytes[i..<(i + 72)])  // G
                case 0x44: dirLines.append(i)  // D
                case 0x50: paramLines.append(i)  // P
                default: break
                }
            }
            i = e
            while i < n && (bytes[i] == 0x0A || bytes[i] == 0x0D) { i += 1 }
        }
        guard dirLines.count >= 2, !paramLines.isEmpty else {
            throw CadError.malformed("IGES file has no directory or parameter section")
        }
        parseGlobal(global)

        func field(_ line: Int, _ k: Int) -> String {
            let s = line + 8 * k
            return String(decoding: bytes[s..<(s + 8)], as: UTF8.self).trimmingCharacters(in: .whitespaces)
        }
        var k = 0
        while k + 1 < dirLines.count {
            let a = dirLines[k], b = dirLines[k + 1]
            var e = Entry()
            e.type = Int(field(a, 0)) ?? 0
            e.paramLine = Int(field(a, 1)) ?? 0
            e.level = Int(field(a, 4)) ?? 0
            e.matrix = Int(field(a, 6)) ?? 0
            let status = field(a, 8)
            let padded = String(repeating: "0", count: max(0, 8 - status.count)) + status
            let digits = Array(padded.utf8).map { Int($0) - 48 }
            if digits.count == 8 && digits.allSatisfy({ $0 >= 0 && $0 <= 9 }) {
                e.blank = digits[0] * 10 + digits[1]
                e.subordinate = digits[2] * 10 + digits[3]
                e.use = digits[4] * 10 + digits[5]
            }
            e.paramCount = Int(field(b, 3)) ?? 1
            e.form = Int(field(b, 4)) ?? 0
            e.label = field(b, 7)
            let seq = k + 1  // directory sequence number of the entry's first line
            entries[seq] = e
            order.append(seq)
            k += 2
        }
    }

    /// Splits free-format data into fields, honouring Hollerith strings (`5Hhello`).
    private func tokens(_ data: [UInt8], limit: Int = Int.max) -> [ArraySlice<UInt8>] {
        var out: [ArraySlice<UInt8>] = []
        var i = 0
        let n = data.count
        var start = 0
        while i < n && out.count < limit {
            let c = data[i]
            if c == 0x48 {  // 'H': a string if everything since the field start is a count
                var j = start
                while j < i && data[j] == 0x20 { j += 1 }
                var count = 0
                var digits = 0
                var ok = j < i
                while j < i {
                    if data[j] >= 0x30 && data[j] <= 0x39 {
                        if count <= n { count = count * 10 + Int(data[j]) - 48 }
                        digits += 1
                    } else {
                        ok = false
                        break
                    }
                    j += 1
                }
                if ok && digits > 0 {
                    i = min(n, i + 1 + count)
                    continue
                }
            }
            if c == paramDelim || c == recordDelim {
                out.append(data[start..<i])
                start = i + 1
                if c == recordDelim { return out }
            }
            i += 1
        }
        if start < n { out.append(data[start..<n]) }
        return out
    }

    private func hollerith(_ t: ArraySlice<UInt8>) -> String {
        guard let h = t.firstIndex(of: 0x48) else { return "" }
        return String(decoding: t[(h + 1)...], as: UTF8.self)
    }

    private mutating func parseGlobal(_ g: [UInt8]) {
        // The first two fields define the delimiters themselves.
        var i = 0
        if g.count >= 3 && g[0] == 0x31 && g[1] == 0x48 {
            paramDelim = g[2]
            i = 3
        }
        if i < g.count && g[i] == paramDelim { i += 1 }
        if i + 2 < g.count && g[i] == 0x31 && g[i + 1] == 0x48 { recordDelim = g[i + 2] }
        let t = tokens(g)
        func number(_ k: Int) -> Double? {
            k < t.count ? IgesReader.parseNumber(t[k]) : nil
        }
        let flag = IgesReader.int(number(13) ?? 2)
        let name = t.count > 14 ? hollerith(t[14]) : ""
        let table: [Int: (String, Double)] = [
            1: ("in", 0.0254), 2: ("mm", 1e-3), 4: ("ft", 0.3048), 5: ("mi", 1609.344), 6: ("m", 1), 7: ("km", 1e3),
            8: ("mil", 2.54e-5), 9: ("um", 1e-6), 10: ("cm", 1e-2), 11: ("uin", 2.54e-8),
        ]
        if let (unit, scale) = table[flag] {
            model.unitName = unit
            model.unitScale = scale
        } else if let scale = LengthUnit.metres(per: name) {
            model.unitName = name.lowercased()
            model.unitScale = scale
        } else {
            model.unitName = "mm"
            model.unitScale = 1e-3
            model.warn("IGES units flag \(flag) (\(name)) is not recognized; assuming millimetres")
        }
    }

    /// A parameter used as a pointer, index or count. `Int(x)` traps on a value out of range, and
    /// sums and products of unbounded counts overflow; nothing in a real file is near this bound
    /// (directory pointers have seven digits).
    private static func int(_ x: Double) -> Int { clampedInt(x, -(1 << 28), 1 << 28) }

    private static func parseNumber(_ t: ArraySlice<UInt8>) -> Double? {
        var buf = [CChar](repeating: 0, count: t.count + 1)
        var n = 0
        for c in t where c != 0x20 {
            buf[n] = CChar(bitPattern: (c == 0x44 || c == 0x64) ? 0x45 : c)  // Fortran 'D' exponent
            n += 1
        }
        if n == 0 { return nil }
        var end: UnsafeMutablePointer<CChar>? = nil
        let v = buf.withUnsafeMutableBufferPointer { p -> Double in strtod(p.baseAddress!, &end) }
        return v.isFinite ? v : nil
    }

    /// Numeric parameters of an entity, without the leading entity type (empty fields are 0).
    private mutating func params(_ seq: Int) -> [Double] {
        if let c = paramCache[seq] { return c }
        guard let e = entries[seq], e.paramLine >= 1, e.paramLine <= paramLines.count else { return [] }
        var data: [UInt8] = []
        let last = min(paramLines.count, e.paramLine + max(1, e.paramCount) - 1)
        data.reserveCapacity(64 * (last - e.paramLine + 1))
        for l in (e.paramLine - 1)..<last {
            let s = paramLines[l]
            data.append(contentsOf: bytes[s..<(s + 64)])
        }
        let t = tokens(data)
        var out: [Double] = []
        out.reserveCapacity(t.count)
        for k in 1..<max(1, t.count) { out.append(IgesReader.parseNumber(t[k]) ?? 0) }
        paramCache[seq] = out
        return out
    }

    private func type(_ seq: Int) -> Int { entries[seq]?.type ?? 0 }

    private mutating func transform(_ seq: Int) -> Affine {
        var m = Affine.identity
        var at = entries[seq]?.matrix ?? 0
        var depth = 0
        while at != 0, type(at) == 124, depth < 8 {
            let p = params(at)
            guard p.count >= 12 else { break }
            let t = Affine(r0: V3(p[0], p[1], p[2]), r1: V3(p[4], p[5], p[6]), r2: V3(p[8], p[9], p[10]), t: V3(p[3], p[7], p[11]))
            m = t.composed(m)
            at = entries[at]?.matrix ?? 0
            depth += 1
        }
        return m
    }

    // MARK: Curves

    private mutating func curve(_ seq: Int, depth: Int = 0) -> [Piece] {
        guard let e = entries[seq], depth < 8 else { return [] }
        // Composite curves can share members, so nesting alone does not bound the work.
        guard curveBudget > 0 else {
            if curveBudget == 0 { model.skip("IGES curve beyond the limit of curve evaluations for a file of this size") }
            curveBudget = -1
            return []
        }
        curveBudget -= 1
        let p = params(seq)
        let m = transform(seq)
        func whole(_ c: NurbsCurve) -> Piece {
            let t = c.transformed(m)
            return Piece(curve: t, t0: t.domain.0, t1: t.domain.1)
        }
        do {
            switch e.type {
            case 100:
                guard p.count >= 7 else { return [] }
                let c = V3(p[1], p[2], p[0])
                let r = ((p[3] - p[1]) * (p[3] - p[1]) + (p[4] - p[2]) * (p[4] - p[2])).squareRoot()
                guard r > 0 else { return [] }
                let a0 = atan2(p[4] - p[2], p[3] - p[1])
                var a1 = atan2(p[6] - p[2], p[5] - p[1])
                if a1 <= a0 + 1e-12 { a1 += 2 * Double.pi }
                let f = Frame(origin: c, x: V3(1, 0, 0), y: V3(0, 1, 0), z: V3(0, 0, 1))
                return [whole(try Analytic.circle(f, radius: r, a0, a1))]
            case 102:
                guard let n = p.first.map({ IgesReader.int($0) }), n >= 0, p.count >= n + 1 else { return [] }
                var out: [Piece] = []
                for k in 0..<n { out.append(contentsOf: curve(IgesReader.int(p[1 + k]), depth: depth + 1)) }
                // The composite's own matrix applies on top of its members'.
                if !m.isIdentity { out = out.map { Piece(curve: $0.curve.transformed(m), t0: $0.t0, t1: $0.t1) } }
                return out
            case 104:
                guard p.count >= 11, e.form == 1 || (p[1] == 0 && p[3] == 0 && p[4] == 0 && p[0] * p[2] > 0) else {
                    model.skip("IGES 104 conic (form \(e.form))")
                    return []
                }
                guard p[1] == 0, p[3] == 0, p[4] == 0, p[0] != 0, p[2] != 0, -p[5] / p[0] > 0, -p[5] / p[2] > 0 else {
                    model.skip("IGES 104 ellipse not in standard position")
                    return []
                }
                let a = (-p[5] / p[0]).squareRoot(), b = (-p[5] / p[2]).squareRoot()
                let a0 = atan2(p[8] / b, p[7] / a)
                var a1 = atan2(p[10] / b, p[9] / a)
                if a1 <= a0 + 1e-12 { a1 += 2 * Double.pi }
                return [whole(try Analytic.conicArc(center: V3(0, 0, p[6]), xAxis: V3(a, 0, 0), yAxis: V3(0, b, 0), a0, a1))]
            case 106:
                guard p.count >= 2 else { return [] }
                let ip = IgesReader.int(p[0]), n = IgesReader.int(p[1])
                guard n >= 0 else { return [] }
                var pts: [V3] = []
                if ip == 1 {
                    guard p.count >= 3 + 2 * n else { return [] }
                    for k in 0..<n { pts.append(V3(p[3 + 2 * k], p[4 + 2 * k], p[2])) }
                } else {
                    let stride = ip == 2 ? 3 : 6
                    guard p.count >= 2 + stride * n else { return [] }
                    for k in 0..<n { pts.append(V3(p[2 + stride * k], p[3 + stride * k], p[4 + stride * k])) }
                }
                var clean: [V3] = []
                for q in pts where clean.isEmpty || clean[clean.count - 1] != q { clean.append(q) }
                guard clean.count >= 2 else { return [] }
                return [whole(try Analytic.polyline(clean))]
            case 110:
                guard p.count >= 6 else { return [] }
                let a = V3(p[0], p[1], p[2]), b = V3(p[3], p[4], p[5])
                guard a != b else { return [] }
                return [whole(try Analytic.line(a, b))]
            case 112:
                guard p.count >= 4 else { return [] }
                let n = IgesReader.int(p[3])
                guard n >= 1, p.count >= 4 + (n + 1) + 12 * n else { return [] }
                let br = Array(p[4..<(4 + n + 1)])
                var coeffs: [(V3, V3, V3, V3)] = []
                for k in 0..<n {
                    let o = 4 + n + 1 + 12 * k
                    coeffs.append((V3(p[o], p[o + 4], p[o + 8]), V3(p[o + 1], p[o + 5], p[o + 9]), V3(p[o + 2], p[o + 6], p[o + 10]), V3(p[o + 3], p[o + 7], p[o + 11])))
                }
                return [whole(try Analytic.piecewiseCubic(breaks: br, coeffs: coeffs))]
            case 126:
                guard p.count >= 6 else { return [] }
                let k = IgesReader.int(p[0]), deg = IgesReader.int(p[1])
                let nKnots = k + deg + 2
                guard k >= 1, deg >= 1, p.count >= 6 + nKnots + (k + 1) + 3 * (k + 1) + 2 else { return [] }
                let knots = Array(p[6..<(6 + nKnots)])
                let wOff = 6 + nKnots
                let weights = Array(p[wOff..<(wOff + k + 1)])
                let cOff = wOff + k + 1
                var ctrl: [V3] = []
                for j in 0...k { ctrl.append(V3(p[cOff + 3 * j], p[cOff + 3 * j + 1], p[cOff + 3 * j + 2])) }
                let c = try NurbsCurve(degree: deg, knots: knots, ctrl: ctrl, weights: weights).transformed(m)
                let v0 = p[cOff + 3 * (k + 1)], v1 = p[cOff + 3 * (k + 1) + 1]
                let (lo, hi) = c.domain
                if v1 > v0 { return [Piece(curve: c, t0: max(lo, v0), t1: min(hi, v1))] }
                return [Piece(curve: c, t0: lo, t1: hi)]
            default:
                model.skip("IGES \(e.type) as a curve")
                return []
            }
        } catch {
            model.skip("IGES \(e.type) curve (\(error))")
            return []
        }
    }

    /// One NURBS curve for an entity that has to act as a single profile or rail.
    private mutating func singleCurve(_ seq: Int) -> NurbsCurve? {
        let pieces = curve(seq)
        guard !pieces.isEmpty else { return nil }
        if pieces.count == 1 {
            let pc = pieces[0]
            let (lo, hi) = pc.curve.domain
            let span = hi - lo
            if abs(pc.t0 - lo) <= 1e-12 * span && abs(pc.t1 - hi) <= 1e-12 * span { return pc.curve }
        }
        // Several pieces or a sub-range: fall back to a dense polyline through them.
        var pts: [V3] = []
        for pc in pieces {
            let br = pc.curve.breaks(pc.t0, pc.t1)
            for k in 1..<br.count {
                for j in 0..<32 {
                    pts.append(pc.curve.evaluate(br[k - 1] + (br[k] - br[k - 1]) * Double(j) / 32))
                }
            }
            pts.append(pc.end)
        }
        var clean: [V3] = []
        for q in pts where clean.isEmpty || clean[clean.count - 1] != q { clean.append(q) }
        model.warn("a composite or partial curve used as a surface profile was replaced by a polyline")
        return try? Analytic.polyline(clean)
    }

    private func edges(_ pieces: [Piece], reversed: Bool = false, dim2: Bool = false) -> [CadEdge] {
        let list = reversed ? pieces.reversed() : pieces
        return list.map { pc in
            CadEdge(dim2 ? .uvCurve(pc.curve) : .xyzCurve(pc.curve), t0: pc.t0, t1: pc.t1, reversed: reversed)
        }
    }

    private func samples(_ pieces: [Piece]) -> [V3] {
        var out: [V3] = []
        for pc in pieces {
            for k in 0...16 { out.append(pc.curve.evaluate(pc.t0 + (pc.t1 - pc.t0) * Double(k) / 16)) }
        }
        return out
    }

    // MARK: Surfaces

    private mutating func point(_ seq: Int) -> V3? {
        guard type(seq) == 116 || type(seq) == 123 else { return nil }
        let p = params(seq)
        guard p.count >= 3 else { return nil }
        let v = V3(p[0], p[1], p[2])
        let m = transform(seq)
        return type(seq) == 116 ? m.point(v) : m.vector(v)
    }

    /// - Parameter boundary: model-space samples of the face boundary, to size unbounded surfaces.
    private mutating func surface(_ seq: Int, boundary: [V3]) -> NurbsSurface? {
        guard let e = entries[seq] else { return nil }
        let p = params(seq)
        let m = transform(seq)
        do {
            var s: NurbsSurface
            switch e.type {
            case 128:
                guard p.count >= 9 else { return nil }
                let k1 = IgesReader.int(p[0]), k2 = IgesReader.int(p[1]), m1 = IgesReader.int(p[2]), m2 = IgesReader.int(p[3])
                let nKu = k1 + m1 + 2, nKv = k2 + m2 + 2
                let count = (k1 + 1) * (k2 + 1)
                guard k1 >= 1, k2 >= 1, m1 >= 1, m2 >= 1, p.count >= 9 + nKu + nKv + 4 * count else { return nil }
                let ku = Array(p[9..<(9 + nKu)])
                let kv = Array(p[(9 + nKu)..<(9 + nKu + nKv)])
                let wOff = 9 + nKu + nKv
                let cOff = wOff + count
                // The file runs the first index fastest; the model stores `u` major.
                var ctrl = [V3](repeating: V3(0, 0, 0), count: count)
                var w = [Double](repeating: 1, count: count)
                for j in 0...k2 {
                    for i in 0...k1 {
                        let src = j * (k1 + 1) + i
                        ctrl[i * (k2 + 1) + j] = V3(p[cOff + 3 * src], p[cOff + 3 * src + 1], p[cOff + 3 * src + 2])
                        w[i * (k2 + 1) + j] = p[wOff + src]
                    }
                }
                s = try NurbsSurface(degU: m1, degV: m2, knotsU: ku, knotsV: kv, nu: k1 + 1, nv: k2 + 1, ctrl: ctrl, weights: w)
            case 120:
                guard p.count >= 4, let axis = curve(IgesReader.int(p[0])).first, let profile = singleCurve(IgesReader.int(p[1])) else { return nil }
                let a = axis.start, b = axis.end
                guard a != b else { return nil }
                var a0 = p[2], a1 = p[3]
                if a1 <= a0 { a1 += 2 * Double.pi }
                if a1 - a0 > 2 * Double.pi { a1 = a0 + 2 * Double.pi }
                if a0 != 0 {
                    // `revolved` starts at the profile itself: turn the profile to the start angle first.
                    let spun = try Analytic.revolved(profile: profile, axisPoint: a, axisDir: b - a, 0, a1 - a0)
                    guard let turn = IgesReader.rotation(about: a, axis: b - a, angle: a0) else { return nil }
                    s = spun.transformed(turn)
                } else {
                    s = try Analytic.revolved(profile: profile, axisPoint: a, axisDir: b - a, 0, a1)
                }
            case 122:
                guard p.count >= 4, let directrix = singleCurve(IgesReader.int(p[0])) else { return nil }
                // The terminate point is given in the cylinder's own definition space.
                let start = directrix.evaluate(directrix.domain.0)
                s = try Analytic.extruded(profile: directrix, direction: V3(p[1], p[2], p[3]) - start)
            case 118:
                guard p.count >= 3, let c0 = singleCurve(IgesReader.int(p[0])), var c1 = singleCurve(IgesReader.int(p[1])) else { return nil }
                if IgesReader.int(p[2]) == 1 {
                    c1 = try NurbsCurve(
                        degree: c1.degree, knots: c1.knots.reversed().map { c1.domain.0 + c1.domain.1 - $0 },
                        ctrl: c1.ctrl.reversed(), weights: c1.weights.reversed())
                }
                if e.form == 0 { model.warn("ruled surface by arc length was read as ruled by parameter") }
                s = try Analytic.ruled(c0, c1)
            case 108:
                guard p.count >= 4 else { return nil }
                let n = V3(p[0], p[1], p[2])
                let l2 = dot(n, n)
                guard l2 > 0 else { return nil }
                let f = Frame(origin: n * (p[3] / l2), axis: n)
                s = try Analytic.boundedPlane(f, boundary: boundary.map { m.inverse?.point($0) ?? $0 })
            case 190:
                guard p.count >= 2, let o = point(IgesReader.int(p[0])), let n = point(IgesReader.int(p[1])) else { return nil }
                let ref = p.count >= 3 && p[2] != 0 ? point(IgesReader.int(p[2])) : nil
                s = try Analytic.boundedPlane(Frame(origin: o, axis: n, refDir: ref), boundary: boundary)
            case 192:
                guard p.count >= 3, let o = point(IgesReader.int(p[0])), let ax = point(IgesReader.int(p[1])) else { return nil }
                let ref = p.count >= 4 && p[3] != 0 ? point(IgesReader.int(p[3])) : nil
                s = try Analytic.boundedCylinder(Frame(origin: o, axis: ax, refDir: ref), radius: p[2], boundary: boundary)
            case 194:
                guard p.count >= 4, let o = point(IgesReader.int(p[0])), let ax = point(IgesReader.int(p[1])) else { return nil }
                let ref = p.count >= 5 && p[4] != 0 ? point(IgesReader.int(p[4])) : nil
                s = try Analytic.boundedCone(
                    Frame(origin: o, axis: ax, refDir: ref), radius: p[2], semiAngle: p[3] * Double.pi / 180, boundary: boundary)
            case 196:
                guard p.count >= 2, let o = point(IgesReader.int(p[0])) else { return nil }
                let ax = p.count >= 3 && p[2] != 0 ? point(IgesReader.int(p[2])) : nil
                let ref = p.count >= 4 && p[3] != 0 ? point(IgesReader.int(p[3])) : nil
                s = try Analytic.sphere(Frame(origin: o, axis: ax ?? V3(0, 0, 1), refDir: ref), radius: p[1])
            case 198:
                guard p.count >= 4, let o = point(IgesReader.int(p[0])), let ax = point(IgesReader.int(p[1])) else { return nil }
                let ref = p.count >= 5 && p[4] != 0 ? point(IgesReader.int(p[4])) : nil
                s = try Analytic.torus(Frame(origin: o, axis: ax, refDir: ref), majorRadius: p[2], minorRadius: p[3])
            default:
                model.skip("IGES \(e.type) surface")
                return nil
            }
            if e.type < 190 || e.type == 108 { s = s.transformed(m) }
            if e.type == 128 || e.type == 122 || e.type == 118 || e.type == 120 { s.detectClosure() }
            return s
        } catch {
            model.skip("IGES \(e.type) surface (\(error))")
            return nil
        }
    }

    private static func rotation(about point: V3, axis: V3, angle: Double) -> Affine? {
        let f = Frame(origin: point, axis: axis)
        let c = cos(angle), s = sin(angle)
        let local = Affine(r0: V3(c, -s, 0), r1: V3(s, c, 0), r2: V3(0, 0, 1), t: V3(0, 0, 0))
        let toWorld = f.affine
        guard let back = toWorld.inverse else { return nil }
        return toWorld.composed(local).composed(back)
    }

    // MARK: Faces

    private mutating func layer(_ level: Int) -> Int {
        if let i = levelIndex[level] { return i }
        model.layers.append("Level \(level)")
        levelIndex[level] = model.layers.count - 1
        return model.layers.count - 1
    }

    /// - Parameter placement: the matrices of the face entity and of the shell and solid around
    ///   it. They apply on top of the matrices of the surface and curves underneath, which those
    ///   already carry.
    private mutating func emit(_ faceIn: CadFace, from seq: Int, placement: Affine = .identity) {
        var face = faceIn.transformed(placement)
        if let e = entries[seq] {
            face.name = e.label
            face.layer = layer(e.level)
        }
        face.sourceId = seq
        model.add(face)
    }

    /// Entity 142 (curve on a parametric surface) as one trim loop.
    private mutating func loop142(_ seq: Int, surfaceType: Int) -> (edges: [CadEdge], samples: [V3]) {
        let p = params(seq)
        guard type(seq) == 142, p.count >= 5 else { return ([], []) }
        let bPtr = IgesReader.int(p[2]), cPtr = IgesReader.int(p[3]), pref = IgesReader.int(p[4])
        let model3 = cPtr != 0 ? curve(cPtr) : []
        // Parameter-space curves are only trusted on B-spline surfaces, whose parameters are
        // unambiguous; every analytic surface is re-parameterized on the way in.
        if surfaceType == 128, bPtr != 0, pref != 2 || model3.isEmpty {
            let uv = curve(bPtr)
            if !uv.isEmpty { return (edges(uv, dim2: true), samples(model3)) }
        }
        return (edges(model3), samples(model3))
    }

    private mutating func face144(_ seq: Int) {
        let p = params(seq)
        guard p.count >= 4 else { return }
        let sPtr = IgesReader.int(p[0]), n1 = IgesReader.int(p[1]), n2 = IgesReader.int(p[2]), outerPtr = IgesReader.int(p[3])
        let sType = type(sPtr)
        var loops: [[CadEdge]] = []
        var boundary: [V3] = []
        var pointers: [Int] = []
        if n1 != 0 && outerPtr != 0 { pointers.append(outerPtr) }
        if n2 > 0 && p.count >= 4 + n2 { pointers.append(contentsOf: (0..<n2).map { IgesReader.int(p[4 + $0]) }) }
        for ptr in pointers {
            let (es, smp) = loop142(ptr, surfaceType: sType)
            if !es.isEmpty { loops.append(es) }
            boundary.append(contentsOf: smp)
        }
        guard let s = surface(sPtr, boundary: boundary) else { return }
        var face = CadFace(surface: s, loops: loops)
        face.naturalOuter = n1 == 0 && !loops.isEmpty
        emit(face, from: seq, placement: transform(seq))
    }

    private mutating func face143(_ seq: Int) {
        let p = params(seq)
        guard p.count >= 3 else { return }
        let sPtr = IgesReader.int(p[1]), n = IgesReader.int(p[2])
        guard n >= 0, p.count >= 3 + n else { return }
        var loops: [[CadEdge]] = []
        var boundary: [V3] = []
        for k in 0..<n {
            let b = params(IgesReader.int(p[3 + k]))
            guard type(IgesReader.int(p[3 + k])) == 141, b.count >= 4 else { continue }
            let count = max(0, IgesReader.int(b[3]))
            var es: [CadEdge] = []
            var at = 4
            for _ in 0..<count {
                guard at + 2 < b.count else { break }
                let pieces = curve(IgesReader.int(b[at]))
                es.append(contentsOf: edges(pieces, reversed: IgesReader.int(b[at + 1]) == 2))
                boundary.append(contentsOf: samples(pieces))
                at += 3 + max(0, IgesReader.int(b[at + 2]))
            }
            if !es.isEmpty { loops.append(es) }
        }
        guard let s = surface(sPtr, boundary: boundary) else { return }
        emit(CadFace(surface: s, loops: loops), from: seq, placement: transform(seq))
    }

    private mutating func vertex(_ listSeq: Int, _ index: Int) -> V3? {
        guard type(listSeq) == 502 else { return nil }
        let p = params(listSeq)
        guard index >= 1, p.count >= 1 + 3 * index else { return nil }
        return transform(listSeq).point(V3(p[3 * index - 2], p[3 * index - 1], p[3 * index]))
    }

    /// Entity 510 (face of a B-rep). `flip`: the shell uses the face against its surface normal.
    private mutating func face510(_ seq: Int, flip: Bool, body: Int, oriented: Bool, placement: Affine = .identity) {
        let p = params(seq)
        guard type(seq) == 510, p.count >= 3 else { return }
        let sPtr = IgesReader.int(p[0]), n = IgesReader.int(p[1])
        guard n >= 0, p.count >= 3 + n else { return }
        var loops: [[CadEdge]] = []
        var boundary: [V3] = []
        for k in 0..<n {
            let lp = params(IgesReader.int(p[3 + k]))
            guard type(IgesReader.int(p[3 + k])) == 508, let count = lp.first.map({ max(0, IgesReader.int($0)) }) else { continue }
            var es: [CadEdge] = []
            var at = 1
            for _ in 0..<count {
                guard at + 4 < lp.count + 1, at + 3 < lp.count else { break }
                let kind = IgesReader.int(lp[at]), list = IgesReader.int(lp[at + 1]), index = IgesReader.int(lp[at + 2])
                let sameSense = IgesReader.int(lp[at + 3]) != 0
                let nParam = at + 4 < lp.count ? max(0, IgesReader.int(lp[at + 4])) : 0
                at += 5 + 2 * nParam
                guard kind == 0, type(list) == 504 else { continue }
                let el = params(list)
                let o = 1 + 5 * (index - 1)
                guard index >= 1, o + 4 < el.count else { continue }
                let pieces = curve(IgesReader.int(el[o]))
                guard !pieces.isEmpty else { continue }
                var used = edges(pieces, reversed: !sameSense)
                let v0 = vertex(IgesReader.int(el[o + 1]), IgesReader.int(el[o + 2])), v1 = vertex(IgesReader.int(el[o + 3]), IgesReader.int(el[o + 4]))
                // `edges` reverses the piece order for a reversed use: index by the curve's own order.
                let firstIdx = sameSense ? 0 : used.count - 1, lastIdx = sameSense ? used.count - 1 : 0
                used[firstIdx].startVertex = v0
                used[lastIdx].endVertex = v1
                for i in used.indices { used[i].edgeKey = list * 100_000 + index }
                es.append(contentsOf: used)
                boundary.append(contentsOf: samples(pieces))
            }
            if !es.isEmpty { loops.append(es) }
        }
        guard let s = surface(sPtr, boundary: boundary) else { return }
        var face = CadFace(surface: s, loops: loops, flip: flip, body: body, oriented: oriented)
        face.trimSide = .leftInUV
        emit(face, from: seq, placement: placement.composed(transform(seq)))
    }

    private mutating func shell(_ seq: Int, reversed: Bool, body: Int, placement: Affine = .identity) {
        let p = params(seq)
        guard type(seq) == 514, let n = p.first.map({ IgesReader.int($0) }), n >= 0, p.count >= 1 + 2 * n else { return }
        let closed = entries[seq]?.form == 1
        let m = placement.composed(transform(seq))
        for k in 0..<n {
            let agrees = IgesReader.int(p[2 + 2 * k]) != 0
            face510(IgesReader.int(p[1 + 2 * k]), flip: agrees == reversed, body: body, oriented: closed, placement: m)
        }
    }

    private mutating func build() {
        // Whatever another entity uses as its base surface, boundary or member is not a face of its own.
        var used = Set<Int>()
        var shellsInSolids = Set<Int>()
        var facesInShells = Set<Int>()
        var inSubfigure = Set<Int>()
        curveBudget = 4096 + 64 * order.count
        for seq in order {
            let t = type(seq)
            if t == 308 {
                // Subfigure definition: depth, name, member count, members.
                let p = params(seq)
                if p.count >= 3 {
                    let n = IgesReader.int(p[2])
                    if n >= 0, p.count >= 3 + n { for k in 0..<n { inSubfigure.insert(IgesReader.int(p[3 + k])) } }
                }
            } else if t == 144 {
                let p = params(seq)
                if let s = p.first { used.insert(IgesReader.int(s)) }
            } else if t == 143 {
                let p = params(seq)
                if p.count >= 2 { used.insert(IgesReader.int(p[1])) }
            } else if t == 510 {
                let p = params(seq)
                if let s = p.first { used.insert(IgesReader.int(s)) }
            } else if t == 514 {
                let p = params(seq)
                if let n = p.first.map({ IgesReader.int($0) }), n >= 0, p.count >= 1 + 2 * n {
                    for k in 0..<n { facesInShells.insert(IgesReader.int(p[1 + 2 * k])) }
                }
            } else if t == 186 {
                let p = params(seq)
                if p.count >= 3 {
                    shellsInSolids.insert(IgesReader.int(p[0]))
                    let n = IgesReader.int(p[2])
                    if n >= 0, p.count >= 3 + 2 * n { for k in 0..<n { shellsInSolids.insert(IgesReader.int(p[3 + 2 * k])) } }
                }
            } else if t == 140 {
                let p = params(seq)
                if p.count >= 5 { used.insert(IgesReader.int(p[4])) }
            }
        }
        var body = 0
        for seq in order {
            guard let e = entries[seq] else { continue }
            // Instances of subfigures (blocks) are not expanded: say so instead of dropping them.
            if e.type == 408 || e.type == 412 || e.type == 414 {
                model.skip("IGES \(e.type) subfigure instance")
                continue
            }
            // Annotation, definition and 2D parametric entities are not model geometry.
            if e.use == 1 || e.use == 2 || e.use == 5 { continue }
            let isShape = [186, 514, 510, 144, 143, 128, 120, 122, 118, 108, 114, 140].contains(e.type)
            // The members of a subfigure exist only where an instance places them, and instances
            // are not expanded: emitting the definition would put it where the model has nothing.
            if inSubfigure.contains(seq) {
                if isShape { model.skip("IGES \(e.type) inside a subfigure definition") }
                continue
            }
            // Blanked entities are hidden in the sending system; like hidden 3DM objects, left out.
            if e.blank == 1, isShape, !used.contains(seq), !shellsInSolids.contains(seq), !facesInShells.contains(seq) {
                blanked += 1
                continue
            }
            switch e.type {
            case 186:
                let p = params(seq)
                guard p.count >= 2 else { continue }
                let m = transform(seq)
                shell(IgesReader.int(p[0]), reversed: IgesReader.int(p[1]) == 0, body: body, placement: m)
                if p.count >= 3 {
                    let n = IgesReader.int(p[2])
                    if n >= 0, p.count >= 3 + 2 * n {
                        // Void shells bound the solid from inside: their outward is the solid's inward.
                        for k in 0..<n {
                            shell(IgesReader.int(p[3 + 2 * k]), reversed: IgesReader.int(p[4 + 2 * k]) != 0, body: body, placement: m)
                        }
                    }
                }
                body += 1
            case 514 where !shellsInSolids.contains(seq):
                shell(seq, reversed: false, body: body)
                body += 1
            case 510 where !facesInShells.contains(seq):
                face510(seq, flip: false, body: -1, oriented: false)
            case 144:
                face144(seq)
            case 143:
                face143(seq)
            case 128, 120, 122, 118:
                if used.contains(seq) { continue }
                if let s = surface(seq, boundary: []) { emit(CadFace(surface: s), from: seq) }
            case 108 where e.form == 1 && !used.contains(seq):
                let p = params(seq)
                guard p.count >= 5, IgesReader.int(p[4]) != 0 else { continue }
                let pieces = curve(IgesReader.int(p[4]))
                guard !pieces.isEmpty, let s = surface(seq, boundary: samples(pieces)) else { continue }
                emit(CadFace(surface: s, loops: [edges(pieces)]), from: seq)
            case 114, 140:
                if !used.contains(seq) { model.skip("IGES \(e.type) surface") }
            default:
                break
            }
        }
        if blanked > 0 { model.warn("\(blanked) blanked (hidden) IGES entit\(blanked == 1 ? "y" : "ies") left out") }
        if model.faces.isEmpty {
            model.warn("no surfaces found in the IGES file")
        }
    }
}

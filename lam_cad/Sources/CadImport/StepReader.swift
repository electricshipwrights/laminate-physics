import Foundation

/// STEP (ISO 10303-21) reader for the boundary-representation schemas AP203, AP214 and AP242.
///
/// Reads solids (`MANIFOLD_SOLID_BREP`, `BREP_WITH_VOIDS`, `FACETED_BREP`), surface models
/// (`SHELL_BASED_SURFACE_MODEL`) and loose B-spline surfaces, over the elementary, swept and
/// B-spline surface types, and places them through the assembly structure. Trim loops come from
/// the 3D edge curves, so the parameter-space copies (`PCURVE`) are never needed.
struct StepReader {
    static func read(_ data: [UInt8]) throws -> CadModel {
        var r = StepReader(file: try StepFile(data))
        r.build()
        return r.model
    }

    /// A stretch of a curve, traversed from `t0` to `t1` (`t0 > t1` runs against the parameter).
    private struct Piece {
        var curve: NurbsCurve
        var t0: Double
        var t1: Double
    }

    private indirect enum Curve {
        /// `origin + t dir`
        case line(origin: V3, dir: V3)
        /// `origin + a cos(t) x + b sin(t) y`
        case ellipse(Frame, Double, Double)
        /// `origin + f t^2 x + 2 f t y`
        case parabola(Frame, Double)
        /// `origin + a cosh(t) x + b sinh(t) y`
        case hyperbola(Frame, Double, Double)
        case nurbs(NurbsCurve)
        case trimmed(basis: Curve, t1: Double?, p1: V3?, t2: Double?, p2: V3?, sense: Bool)
        case composite([(curve: Curve, sameSense: Bool)])
    }

    private struct EdgeGeometry {
        var pieces: [Piece]
        var start: V3?
        var end: V3?
    }

    private struct Representation {
        var items: [Int]
        /// Metres per length unit, radians per plane-angle unit.
        var length: Double?
        var angle: Double?
    }

    private struct Placement {
        var child: Int
        /// Axis placements (entity ids) in the parent and in the child, and the representations
        /// whose units their coordinates are in.
        var parentFrame: Int
        var childFrame: Int
        var parentRep: Int
        var childRep: Int
    }

    private var file: StepFile
    private var model = CadModel(format: .step)
    /// Radians per plane-angle unit of the representation being read.
    private var angle = 1.0
    private var curveCache: [Int: Curve] = [:]
    private var vertexCache: [Int: V3] = [:]
    private var edgeCache: [Int: EdgeGeometry] = [:]
    private var surfaceCache: [Int: NurbsSurface] = [:]
    private var itemCache: [Int: [CadFace]] = [:]
    private var layerOf: [Int: Int] = [:]
    private var emitted = Set<Int>()
    private var nextBody = 0
    /// Curve expansions left for the edge being read. A composite curve can share its segments,
    /// so without a budget a short file could ask for any number of pieces.
    private var spanBudget = 0
    private static let spanBudgetPerEdge = 20_000
    /// Wrappers (`ORIENTED_FACE`, `ORIENTED_CLOSED_SHELL`) allowed around a face or shell.
    private static let maxWrapperDepth = 8
    /// Component placements one file may expand to.
    private static let maxPlacements = 200_000

    private init(file: StepFile) {
        self.file = file
    }

    // MARK: Points and placements

    private mutating func triple(_ id: Int, _ type: String) -> V3? {
        guard let a = file.record(id)?.args(type), a.count >= 2, let c = a[1].list else { return nil }
        func at(_ i: Int) -> Double { i < c.count ? (c[i].double ?? 0) : 0 }
        return V3(at(0), at(1), at(2))
    }

    private mutating func point(_ id: Int) -> V3? { triple(id, "CARTESIAN_POINT") }

    private mutating func direction(_ id: Int) -> V3? { triple(id, "DIRECTION") }

    private mutating func vector(_ id: Int) -> V3? {
        guard let a = file.record(id)?.args("VECTOR"), a.count >= 3, let did = a[1].ref, let m = a[2].double,
            let d = direction(did)
        else { return nil }
        let l = length(d)
        return l > 0 ? d * (m / l) : nil
    }

    private mutating func frame(_ id: Int) -> Frame? {
        guard let r = file.record(id), r.parts.count == 1 else { return nil }
        let a = r.parts[0].args
        switch r.parts[0].name {
        case "AXIS2_PLACEMENT_3D":
            guard a.count >= 2, let oid = a[1].ref, let o = point(oid) else { return nil }
            var axis = V3(0, 0, 1)
            if a.count >= 3, let zid = a[2].ref, let z = direction(zid), length(z) > 0 { axis = z }
            var ref = V3(1, 0, 0)
            if a.count >= 4, let xid = a[3].ref, let x = direction(xid), length(x) > 0 { ref = x }
            return Frame(origin: o, axis: axis, refDir: ref)
        case "AXIS2_PLACEMENT_2D":
            guard a.count >= 2, let oid = a[1].ref, let o = point(oid) else { return nil }
            var ref = V3(1, 0, 0)
            if a.count >= 3, let xid = a[2].ref, let x = direction(xid), length(x) > 0 { ref = x }
            return Frame(origin: o, axis: V3(0, 0, 1), refDir: ref)
        case "AXIS1_PLACEMENT":
            guard a.count >= 2, let oid = a[1].ref, let o = point(oid) else { return nil }
            var axis = V3(0, 0, 1)
            if a.count >= 3, let zid = a[2].ref, let z = direction(zid), length(z) > 0 { axis = z }
            return Frame(origin: o, axis: axis, refDir: V3(1, 0, 0))
        default:
            return nil
        }
    }

    private mutating func vertex(_ id: Int) -> V3? {
        if let v = vertexCache[id] { return v }
        guard let a = file.record(id)?.args("VERTEX_POINT"), a.count >= 2, let pid = a[1].ref, let p = point(pid) else { return nil }
        vertexCache[id] = p
        return p
    }

    // MARK: Units

    private static func siPrefix(_ name: String?) -> Double {
        switch name {
        case "EXA": return 1e18
        case "PETA": return 1e15
        case "TERA": return 1e12
        case "GIGA": return 1e9
        case "MEGA": return 1e6
        case "KILO": return 1e3
        case "HECTO": return 1e2
        case "DECA": return 1e1
        case "DECI": return 1e-1
        case "CENTI": return 1e-2
        case "MILLI": return 1e-3
        case "MICRO": return 1e-6
        case "NANO": return 1e-9
        case "PICO": return 1e-12
        case "FEMTO": return 1e-15
        case "ATTO": return 1e-18
        default: return 1
        }
    }

    /// Size of a unit entity in its SI base unit (`METRE` or `RADIAN`); `nil` for any other kind.
    private mutating func unit(_ id: Int, base: String, depth: Int = 0) -> Double? {
        guard depth < 8, let r = file.record(id) else { return nil }
        if let si = r.args("SI_UNIT") {
            // Simple instances carry the inherited `dimensions` attribute first.
            let a = r.parts.count == 1 ? Array(si.dropFirst()) : si
            guard a.count >= 2, a[1].name == base else { return nil }
            return StepReader.siPrefix(a[0].name)
        }
        if let cb = r.args("CONVERSION_BASED_UNIT") {
            let a = r.parts.count == 1 ? Array(cb.dropFirst()) : cb
            guard a.count >= 2, let mid = a[1].ref, let m = file.record(mid) else { return nil }
            for part in m.parts where part.args.count >= 2 {
                if let v = part.args[0].double, let uid = part.args[1].ref, let b = unit(uid, base: base, depth: depth + 1) {
                    return v * b
                }
            }
        }
        return nil
    }

    private mutating func units(ofContext id: Int) -> (length: Double?, angle: Double?) {
        guard let a = file.record(id)?.args("GLOBAL_UNIT_ASSIGNED_CONTEXT"), let list = a.last else { return (nil, nil) }
        var len: Double? = nil
        var ang: Double? = nil
        for uid in list.refs {
            if len == nil, let l = unit(uid, base: "METRE"), l > 0 { len = l }
            if ang == nil, let g = unit(uid, base: "RADIAN"), g > 0 { ang = g }
        }
        return (len, ang)
    }

    // MARK: Curves

    private mutating func curve(_ id: Int, depth: Int = 0) -> Curve? {
        if let c = curveCache[id] { return c }
        guard let c = makeCurve(id, depth) else { return nil }
        curveCache[id] = c
        return c
    }

    private static let splineCurveNames: Set<String> = [
        "B_SPLINE_CURVE_WITH_KNOTS", "B_SPLINE_CURVE", "BEZIER_CURVE", "QUASI_UNIFORM_CURVE", "UNIFORM_CURVE", "RATIONAL_B_SPLINE_CURVE",
    ]

    private mutating func makeCurve(_ id: Int, _ depth: Int) -> Curve? {
        guard depth < 16, let r = file.record(id) else { return nil }
        if r.has("B_SPLINE_CURVE") || StepReader.splineCurveNames.contains(r.name) {
            do {
                return .nurbs(try splineCurve(r))
            } catch {
                model.skip("STEP B-spline curve (\(error))")
                return nil
            }
        }
        guard r.parts.count == 1 else {
            model.skip("STEP complex curve entity")
            return nil
        }
        let a = r.parts[0].args
        let name = r.parts[0].name
        switch name {
        case "LINE":
            guard a.count >= 3, let pid = a[1].ref, let vid = a[2].ref, let o = point(pid), let v = vector(vid) else { return nil }
            return .line(origin: o, dir: v)
        case "CIRCLE":
            guard a.count >= 3, let fid = a[1].ref, let f = frame(fid), let rad = a[2].double, rad > 0 else { return nil }
            return .ellipse(f, rad, rad)
        case "ELLIPSE":
            guard a.count >= 4, let fid = a[1].ref, let f = frame(fid), let r1 = a[2].double, let r2 = a[3].double, r1 > 0, r2 > 0 else { return nil }
            return .ellipse(f, r1, r2)
        case "PARABOLA":
            guard a.count >= 3, let fid = a[1].ref, let f = frame(fid), let focal = a[2].double, focal > 0 else { return nil }
            return .parabola(f, focal)
        case "HYPERBOLA":
            guard a.count >= 4, let fid = a[1].ref, let f = frame(fid), let r1 = a[2].double, let r2 = a[3].double, r1 > 0, r2 > 0 else { return nil }
            return .hyperbola(f, r1, r2)
        case "POLYLINE":
            guard a.count >= 2 else { return nil }
            var pts: [V3] = []
            for pid in a[1].refs {
                if let p = point(pid), pts.isEmpty || pts[pts.count - 1] != p { pts.append(p) }
            }
            guard pts.count >= 2, let c = try? Analytic.polyline(pts) else { return nil }
            return .nurbs(c)
        case "TRIMMED_CURVE":
            guard a.count >= 5, let bid = a[1].ref, let basis = curve(bid, depth: depth + 1) else { return nil }
            var t1: Double? = nil, t2: Double? = nil
            var p1: V3? = nil, p2: V3? = nil
            for x in a[2].list ?? [] {
                if let pid = x.ref { p1 = point(pid) } else if let d = x.double { t1 = d }
            }
            for x in a[3].list ?? [] {
                if let pid = x.ref { p2 = point(pid) } else if let d = x.double { t2 = d }
            }
            if a.count >= 6, a[5].name == "CARTESIAN", p1 != nil, p2 != nil {
                t1 = nil
                t2 = nil
            }
            return .trimmed(basis: basis, t1: t1, p1: p1, t2: t2, p2: p2, sense: a[4].bool ?? true)
        case "SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE", "BOUNDED_SURFACE_CURVE":
            guard a.count >= 2, let cid = a[1].ref else { return nil }
            return curve(cid, depth: depth + 1)
        case "COMPOSITE_CURVE", "COMPOSITE_CURVE_ON_SURFACE", "BOUNDARY_CURVE", "OUTER_BOUNDARY_CURVE":
            guard a.count >= 2 else { return nil }
            var segs: [(curve: Curve, sameSense: Bool)] = []
            for sid in a[1].refs {
                guard let sa = file.record(sid)?.args("COMPOSITE_CURVE_SEGMENT"), sa.count >= 3, let cid = sa[2].ref,
                    let c = curve(cid, depth: depth + 1)
                else { return nil }
                segs.append((c, sa[1].bool ?? true))
            }
            return segs.isEmpty ? nil : .composite(segs)
        default:
            model.skip("STEP \(name) used as a curve")
            return nil
        }
    }

    private static func expand(_ mults: StepValue, _ knots: StepValue) -> [Double] {
        let m = mults.list?.compactMap { $0.int } ?? []
        let k = knots.doubles
        var out: [Double] = []
        for i in 0..<min(m.count, k.count) {
            for _ in 0..<max(0, min(m[i], 64)) { out.append(k[i]) }
        }
        return out
    }

    /// Knots of the B-spline subtypes that do not list them.
    private static func impliedKnots(_ kind: String, count n: Int, degree p: Int) throws -> [Double] {
        guard p >= 1, p <= Bspline.maxDegree, n > p else { throw CadError.invalidGeometry("\(n) control points for degree \(p)") }
        switch kind {
        case "UNIFORM":
            return (0..<(n + p + 1)).map { Double($0 - p) }
        case "BEZIER":
            guard (n - 1) % p == 0 else { throw CadError.invalidGeometry("piecewise Bezier with \(n) control points for degree \(p)") }
            let segments = (n - 1) / p
            var k = [Double](repeating: 0, count: p + 1)
            if segments > 1 {
                for s in 1..<segments { k.append(contentsOf: [Double](repeating: Double(s), count: p)) }
            }
            k.append(contentsOf: [Double](repeating: Double(segments), count: p + 1))
            return k
        default:
            // Quasi-uniform, and the fallback for a spline of unspecified kind.
            return Bspline.clampedUniformKnots(count: n, degree: p, 0, Double(n - p))
        }
    }

    private static func splineKind(_ r: StepRecord, suffix: String) -> String {
        for k in ["BEZIER", "QUASI_UNIFORM", "UNIFORM"] where r.has("\(k)_\(suffix)") { return k }
        return ""
    }

    private mutating func splineCurve(_ r: StepRecord) throws -> NurbsCurve {
        var core: [StepValue]
        var knotArgs: [StepValue]? = nil
        var weights: [Double]? = nil
        if r.parts.count == 1 {
            let a = r.parts[0].args
            guard a.count >= 6 else { throw CadError.malformed("B-spline curve with too few parameters") }
            core = Array(a[1..<6])
            if r.name == "B_SPLINE_CURVE_WITH_KNOTS", a.count >= 8 { knotArgs = Array(a[6..<8]) }
            if r.name == "RATIONAL_B_SPLINE_CURVE", a.count >= 7 { weights = a[6].doubles }
        } else {
            guard let a = r.args("B_SPLINE_CURVE"), a.count >= 5 else { throw CadError.malformed("B-spline curve with too few parameters") }
            core = Array(a[0..<5])
            if let k = r.args("B_SPLINE_CURVE_WITH_KNOTS"), k.count >= 2 { knotArgs = Array(k[0..<2]) }
            if let w = r.args("RATIONAL_B_SPLINE_CURVE"), let l = w.first { weights = l.doubles }
        }
        guard let degree = core[0].int else { throw CadError.malformed("B-spline curve without a degree") }
        var ctrl: [V3] = []
        for pid in core[1].refs {
            guard let p = point(pid) else { throw CadError.malformed("B-spline curve control point #\(pid) is missing") }
            ctrl.append(p)
        }
        let knots: [Double]
        if let k = knotArgs {
            knots = StepReader.expand(k[0], k[1])
        } else {
            knots = try StepReader.impliedKnots(StepReader.splineKind(r, suffix: "CURVE"), count: ctrl.count, degree: degree)
        }
        return try NurbsCurve(degree: degree, knots: knots, ctrl: ctrl, weights: weights)
    }

    /// `nil` when rounding collapses the reversed knot vector (a domain far narrower than its offset).
    private static func reversed(_ c: NurbsCurve) -> NurbsCurve? {
        let (lo, hi) = c.domain
        return try? NurbsCurve(
            degree: c.degree, knots: c.knots.reversed().map { lo + hi - $0 }, ctrl: c.ctrl.reversed(), weights: c.weights.reversed(), dim: c.dim)
    }

    /// Point of an unbounded or spline curve at the file's parameter value.
    private func evaluate(_ c: Curve, _ t: Double) -> V3? {
        switch c {
        case .line(let o, let d):
            return o + d * t
        case .ellipse(let f, let a, let b):
            let th = t * angle
            return f.origin + f.x * (a * cos(th)) + f.y * (b * sin(th))
        case .parabola(let f, let focal):
            return f.origin + f.x * (focal * t * t) + f.y * (2 * focal * t)
        case .hyperbola(let f, let a, let b):
            return f.origin + f.x * (a * cosh(t)) + f.y * (b * sinh(t))
        case .nurbs(let n):
            return n.evaluate(t)
        case .trimmed, .composite:
            return nil
        }
    }

    /// Parameter of the point of `c` on `[lo, hi]` closest to `p`, and the distance left.
    private static func closestParameter(_ c: NurbsCurve, _ lo: Double, _ hi: Double, _ p: V3) -> (Double, Double) {
        let br = c.breaks(lo, hi)
        let sub = max(8, 4 * c.degree)
        var t = lo
        var best = Double.infinity
        for k in 1..<br.count {
            for j in 0...sub {
                let s = br[k - 1] + (br[k] - br[k - 1]) * Double(j) / Double(sub)
                let d = lengthSq(c.evaluate(s) - p)
                if d < best {
                    best = d
                    t = s
                }
            }
        }
        for _ in 0..<40 {
            let (q, d1) = c.evaluateD1(t)
            let h = dot(d1, d1)
            guard h > 0 else { break }
            var step = -dot(q - p, d1) / h
            var moved = false
            for _ in 0..<8 {
                let tn = min(max(t + step, lo), hi)
                let d = lengthSq(c.evaluate(tn) - p)
                if d <= best {
                    moved = tn != t
                    step = tn - t
                    t = tn
                    best = d
                    break
                }
                step *= 0.5
            }
            if !moved || abs(step) <= 1e-14 * (hi - lo) { break }
        }
        return (t, best.squareRoot())
    }

    /// The stretch of a spline between the points `a` and `b`, for an edge that runs with the
    /// parameter (`sameSense`) or against it. A closed curve is cut at the points wherever they
    /// lie, which can take two pieces.
    private static func spanSpline(_ c: NurbsCurve, _ lo: Double, _ hi: Double, from a: V3?, to b: V3?, sameSense: Bool) -> [Piece] {
        guard hi > lo else { return [] }
        guard let a = a, let b = b else {
            return [sameSense ? Piece(curve: c, t0: lo, t1: hi) : Piece(curve: c, t0: hi, t1: lo)]
        }
        let pLo = c.evaluate(lo), pHi = c.evaluate(hi)
        var size = 0.0
        for q in c.ctrl { size = max(size, length(q - c.ctrl[0])) }
        let near = 1e-7 * size
        let closed = length(pLo - pHi) <= near
        let (ta0, da) = closestParameter(c, lo, hi, a)
        let (tb0, db) = closestParameter(c, lo, hi, b)
        var ta = ta0, tb = tb0
        let snap = 1e-9 * (hi - lo)
        let aLo = ta - lo <= snap || length(pLo - a) <= da + near
        let aHi = hi - ta <= snap || length(pHi - a) <= da + near
        let bLo = tb - lo <= snap || length(pLo - b) <= db + near
        let bHi = hi - tb <= snap || length(pHi - b) <= db + near
        var out: [Piece] = []
        func add(_ t0: Double, _ t1: Double) {
            if abs(t1 - t0) > snap { out.append(Piece(curve: c, t0: t0, t1: t1)) }
        }
        if sameSense {
            if aLo || (closed && aHi) { ta = lo }
            if bHi || (closed && bLo) { tb = hi }
            if tb > ta + snap || !closed {
                add(ta, tb)
            } else {
                add(ta, hi)
                add(lo, tb)
            }
        } else {
            if aHi || (closed && aLo) { ta = hi }
            if bLo || (closed && bHi) { tb = lo }
            if ta > tb + snap || !closed {
                add(ta, tb)
            } else {
                add(ta, lo)
                add(hi, tb)
            }
        }
        return out
    }

    /// Rational quadratic through `point(u0)` and `point(u1)` of a parabola or one hyperbola branch.
    private static func conicSegment(_ point: (Double) -> V3, _ tangent: (Double) -> V3, _ u0: Double, _ u1: Double, hyperbola: Bool) -> NurbsCurve? {
        let p0 = point(u0), p2 = point(u1), t0 = tangent(u0), t2 = tangent(u1)
        // The end tangents meet at the middle control point.
        let n = cross(t0, t2)
        let nn = dot(n, n)
        guard nn > 0 else { return nil }
        let p1 = p0 + t0 * (dot(cross(p2 - p0, t2), n) / nn)
        var w = 1.0
        if hyperbola {
            // The curve point where the tangent is parallel to the chord fixes the weight.
            let mid = (p0 + p2) * 0.5
            let den = length(p1 - mid)
            guard den > 0 else { return nil }
            let ratio = length(point(0.5 * (u0 + u1)) - mid) / den
            guard ratio > 0, ratio < 1 else { return nil }
            w = ratio / (1 - ratio)
        }
        return try? NurbsCurve(degree: 2, knots: [0, 0, 0, 1, 1, 1], ctrl: [p0, p1, p2], weights: [1, w, 1])
    }

    /// The stretch of `c` that an edge covers from `a` to `b`, as pieces in travel order.
    /// `sameSense`: the edge runs in the direction of the curve's parameter.
    private mutating func span(_ c: Curve, from a: V3?, to b: V3?, sameSense: Bool) -> [Piece] {
        guard spanBudget > 0 else {
            if spanBudget == 0 { model.skip("STEP curve with more than \(StepReader.spanBudgetPerEdge) pieces") }
            spanBudget = -1
            return []
        }
        spanBudget -= 1
        switch c {
        case .line(let o, let d):
            guard let a = a, let b = b else { return [] }
            let l2 = dot(d, d)
            guard l2 > 0 else { return [] }
            let pa = o + d * (dot(a - o, d) / l2), pb = o + d * (dot(b - o, d) / l2)
            guard pa != pb, let segment = try? Analytic.line(pa, pb) else { return [] }
            return [Piece(curve: segment, t0: 0, t1: 1)]
        case .ellipse(let f, let ra, let rb):
            func at(_ p: V3) -> Double {
                let l = f.local(p)
                return atan2(l.y / rb, l.x / ra)
            }
            var lo = 0.0
            var sweep = 2 * Double.pi
            if let a = a, let b = b {
                let ta = at(a), tb = at(b)
                lo = sameSense ? ta : tb
                sweep = (sameSense ? tb : ta) - lo
                sweep -= 2 * Double.pi * (sweep / (2 * Double.pi)).rounded(.down)
                // The same point twice is the whole curve, starting there.
                if sweep < 1e-9 || sweep > 2 * Double.pi - 1e-9 { sweep = 2 * Double.pi }
            } else if let a = a ?? b {
                lo = at(a)
            }
            let hi = lo + sweep
            guard let arc = try? Analytic.conicArc(center: f.origin, xAxis: f.x * ra, yAxis: f.y * rb, lo, hi) else { return [] }
            return [sameSense ? Piece(curve: arc, t0: lo, t1: hi) : Piece(curve: arc, t0: hi, t1: lo)]
        case .parabola(let f, let focal):
            guard let a = a, let b = b else { return [] }
            let ua = f.local(a).y / (2 * focal), ub = f.local(b).y / (2 * focal)
            guard ua != ub,
                let seg = StepReader.conicSegment(
                    { f.origin + f.x * (focal * $0 * $0) + f.y * (2 * focal * $0) }, { f.x * (2 * focal * $0) + f.y * (2 * focal) },
                    min(ua, ub), max(ua, ub), hyperbola: false)
            else { return [] }
            return [ua < ub ? Piece(curve: seg, t0: 0, t1: 1) : Piece(curve: seg, t0: 1, t1: 0)]
        case .hyperbola(let f, let ra, let rb):
            guard let a = a, let b = b else { return [] }
            let ua = asinh(f.local(a).y / rb), ub = asinh(f.local(b).y / rb)
            guard ua != ub,
                let seg = StepReader.conicSegment(
                    { f.origin + f.x * (ra * cosh($0)) + f.y * (rb * sinh($0)) }, { f.x * (ra * sinh($0)) + f.y * (rb * cosh($0)) },
                    min(ua, ub), max(ua, ub), hyperbola: true)
            else { return [] }
            return [ua < ub ? Piece(curve: seg, t0: 0, t1: 1) : Piece(curve: seg, t0: 1, t1: 0)]
        case .nurbs(let n):
            let (lo, hi) = n.domain
            return StepReader.spanSpline(n, lo, hi, from: a, to: b, sameSense: sameSense)
        case .trimmed(let basis, let t1, let p1, let t2, let p2, let sense):
            let q1 = t1.flatMap { evaluate(basis, $0) } ?? p1
            let q2 = t2.flatMap { evaluate(basis, $0) } ?? p2
            let own = span(basis, from: q1, to: q2, sameSense: sense)
            if own.count == 1, a != nil, b != nil {
                let pc = own[0]
                let forward = pc.t0 <= pc.t1
                return StepReader.spanSpline(pc.curve, min(pc.t0, pc.t1), max(pc.t0, pc.t1), from: a, to: b, sameSense: sameSense == forward)
            }
            return sameSense ? own : own.reversed().map { Piece(curve: $0.curve, t0: $0.t1, t1: $0.t0) }
        case .composite(let segments):
            var out: [Piece] = []
            for seg in segments { out.append(contentsOf: span(seg.curve, from: nil, to: nil, sameSense: seg.sameSense)) }
            return sameSense ? out : out.reversed().map { Piece(curve: $0.curve, t0: $0.t1, t1: $0.t0) }
        }
    }

    private static func samples(_ pieces: [Piece]) -> [V3] {
        var out: [V3] = []
        for pc in pieces {
            for k in 0...16 { out.append(pc.curve.evaluate(pc.t0 + (pc.t1 - pc.t0) * Double(k) / 16)) }
        }
        return out
    }

    // MARK: Surfaces

    private static let splineSurfaceNames: Set<String> = [
        "B_SPLINE_SURFACE_WITH_KNOTS", "B_SPLINE_SURFACE", "BEZIER_SURFACE", "QUASI_UNIFORM_SURFACE", "UNIFORM_SURFACE",
        "RATIONAL_B_SPLINE_SURFACE",
    ]

    private mutating func splineSurface(_ r: StepRecord) throws -> NurbsSurface {
        var core: [StepValue]
        var knotArgs: [StepValue]? = nil
        var weightRows: [StepValue]? = nil
        if r.parts.count == 1 {
            let a = r.parts[0].args
            guard a.count >= 8 else { throw CadError.malformed("B-spline surface with too few parameters") }
            core = Array(a[1..<8])
            if r.name == "B_SPLINE_SURFACE_WITH_KNOTS", a.count >= 12 { knotArgs = Array(a[8..<12]) }
            if r.name == "RATIONAL_B_SPLINE_SURFACE", a.count >= 9 { weightRows = a[8].list }
        } else {
            guard let a = r.args("B_SPLINE_SURFACE"), a.count >= 7 else { throw CadError.malformed("B-spline surface with too few parameters") }
            core = Array(a[0..<7])
            if let k = r.args("B_SPLINE_SURFACE_WITH_KNOTS"), k.count >= 4 { knotArgs = Array(k[0..<4]) }
            if let w = r.args("RATIONAL_B_SPLINE_SURFACE"), let l = w.first?.list { weightRows = l }
        }
        guard let p = core[0].int, let q = core[1].int, let rows = core[2].list, !rows.isEmpty else {
            throw CadError.malformed("B-spline surface without degrees or control points")
        }
        // Every row is counted before room is set aside for the net: the first row's length times
        // the number of rows is only a size once the rows are known to be that long.
        let rowIds = rows.map { $0.refs }
        let nu = rowIds.count
        let nv = rowIds[0].count
        guard nv > 0, rowIds.allSatisfy({ $0.count == nv }) else { throw CadError.malformed("B-spline surface control net is not rectangular") }
        var ctrl: [V3] = []
        ctrl.reserveCapacity(nu * nv)
        for ids in rowIds {
            for pid in ids {
                guard let pt = point(pid) else { throw CadError.malformed("B-spline surface control point #\(pid) is missing") }
                ctrl.append(pt)
            }
        }
        var weights: [Double]? = nil
        if let wr = weightRows {
            let flat = wr.flatMap { $0.doubles }
            guard wr.count == nu, flat.count == nu * nv else { throw CadError.malformed("B-spline surface weight net does not match the control net") }
            weights = flat
        }
        let ku: [Double], kv: [Double]
        if let k = knotArgs {
            ku = StepReader.expand(k[0], k[2])
            kv = StepReader.expand(k[1], k[3])
        } else {
            let kind = StepReader.splineKind(r, suffix: "SURFACE")
            ku = try StepReader.impliedKnots(kind, count: nu, degree: p)
            kv = try StepReader.impliedKnots(kind, count: nv, degree: q)
        }
        return try NurbsSurface(degU: p, degV: q, knotsU: ku, knotsV: kv, nu: nu, nv: nv, ctrl: ctrl, weights: weights)
    }

    private static func padded(_ lo: Double, _ hi: Double, floor: Double) -> (Double, Double) {
        let pad = max(0.05 * (hi - lo), floor)
        return (lo - pad, hi + pad)
    }

    /// The swept curve of a revolved or extruded surface as one spline in its own direction.
    /// `lineRange` bounds an infinite line by the face it has to cover.
    private mutating func profile(_ id: Int, lineRange: (V3, V3) -> (Double, Double)?) -> NurbsCurve? {
        guard let c = curve(id) else { return nil }
        if case .line(let o, let d) = c {
            guard let (t0, t1) = lineRange(o, d), t1 > t0 else { return nil }
            return try? Analytic.line(o + d * t0, o + d * t1)
        }
        // A trimmed stretch is taken as its whole basis curve: the face's own boundary trims it.
        spanBudget = StepReader.spanBudgetPerEdge
        let pieces = span(c, from: nil, to: nil, sameSense: true)
        guard pieces.count == 1 else {
            model.skip("STEP swept surface with a composite or unbounded profile")
            return nil
        }
        return pieces[0].t0 <= pieces[0].t1 ? pieces[0].curve : StepReader.reversed(pieces[0].curve)
    }

    /// - Parameter boundary: model-space samples of the face boundary, to size unbounded surfaces.
    private mutating func surface(_ id: Int, boundary: [V3], depth: Int = 0) -> NurbsSurface? {
        if let s = surfaceCache[id] { return s }
        guard depth < 8, let r = file.record(id) else { return nil }
        var what = r.name
        do {
            if r.has("B_SPLINE_SURFACE") || StepReader.splineSurfaceNames.contains(r.name) {
                what = "B-spline surface"
                var s = try splineSurface(r)
                s.detectClosure()
                surfaceCache[id] = s
                return s
            }
            guard r.parts.count == 1 else {
                model.skip("STEP complex surface entity")
                return nil
            }
            let a = r.parts[0].args
            func placement() -> Frame? {
                guard a.count >= 2, let fid = a[1].ref else { return nil }
                return frame(fid)
            }
            switch r.name {
            case "PLANE":
                guard let f = placement() else { return nil }
                return try Analytic.boundedPlane(f, boundary: boundary)
            case "CYLINDRICAL_SURFACE":
                guard let f = placement(), a.count >= 3, let rad = a[2].double else { return nil }
                return try Analytic.boundedCylinder(f, radius: rad, boundary: boundary)
            case "CONICAL_SURFACE":
                guard let f = placement(), a.count >= 4, let rad = a[2].double, let semi = a[3].double else { return nil }
                return try Analytic.boundedCone(f, radius: rad, semiAngle: semi * angle, boundary: boundary)
            case "SPHERICAL_SURFACE":
                guard let f = placement(), a.count >= 3, let rad = a[2].double else { return nil }
                let s = try Analytic.sphere(f, radius: rad)
                surfaceCache[id] = s
                return s
            case "TOROIDAL_SURFACE":
                guard let f = placement(), a.count >= 4, let major = a[2].double, let minor = a[3].double else { return nil }
                let s = try Analytic.torus(f, majorRadius: major, minorRadius: minor)
                surfaceCache[id] = s
                return s
            case "SURFACE_OF_REVOLUTION":
                guard a.count >= 3, let cid = a[1].ref, let aid = a[2].ref, let axis = frame(aid) else { return nil }
                let prof = profile(cid) { o, d in
                    // The line in its meridian half-plane, (height, radius); a face point may sit
                    // on either side of the axis.
                    let ho = dot(o - axis.origin, axis.z)
                    let radial = o - axis.origin - axis.z * ho
                    let dh = dot(d, axis.z)
                    let dRadial = d - axis.z * dh
                    let er = length(radial) > 1e-12 * max(length(o - axis.origin), 1e-300) ? normalize(radial) : normalize(dRadial)
                    let ro = dot(radial, er), dr = dot(dRadial, er)
                    let l2 = dh * dh + dr * dr
                    guard l2 > 0, !boundary.isEmpty else { return nil }
                    var lo = Double.infinity, hi = -Double.infinity
                    for p in boundary {
                        let h = dot(p - axis.origin, axis.z)
                        let rr = length(p - axis.origin - axis.z * h)
                        var bestT = 0.0, bestD = Double.infinity
                        for side in [rr, -rr] {
                            let t = ((h - ho) * dh + (side - ro) * dr) / l2
                            let eh = ho + t * dh - h, er2 = ro + t * dr - side
                            let d2 = eh * eh + er2 * er2
                            if d2 < bestD {
                                bestD = d2
                                bestT = t
                            }
                        }
                        lo = min(lo, bestT)
                        hi = max(hi, bestT)
                    }
                    return StepReader.padded(lo, hi, floor: 1e-6 * max(abs(lo), abs(hi), 1e-300))
                }
                guard let pc = prof else { return nil }
                var s = try Analytic.revolved(profile: pc, axisPoint: axis.origin, axisDir: axis.z)
                s.detectClosure()
                if !s.closedU { s.closedU = true }
                return s
            case "SURFACE_OF_LINEAR_EXTRUSION":
                guard a.count >= 3, let cid = a[1].ref, let vid = a[2].ref, let dir = vector(vid), !boundary.isEmpty else { return nil }
                let prof = profile(cid) { o, d in
                    // Least-squares line parameter of each face point, the sweep taken out.
                    let dd = dot(d, d), dv = dot(d, dir), vv = dot(dir, dir)
                    let det = dd * vv - dv * dv
                    guard det > 1e-14 * dd * vv else { return nil }
                    var lo = Double.infinity, hi = -Double.infinity
                    for p in boundary {
                        let t = (dot(p - o, d) * vv - dot(p - o, dir) * dv) / det
                        lo = min(lo, t)
                        hi = max(hi, t)
                    }
                    return StepReader.padded(lo, hi, floor: 1e-6 * max(abs(lo), abs(hi), 1e-300))
                }
                guard let pc = prof else { return nil }
                let len = length(dir)
                let unit = dir / len
                var pLo = Double.infinity, pHi = -Double.infinity, cLo = Double.infinity, cHi = -Double.infinity
                for p in boundary {
                    pLo = min(pLo, dot(p, unit))
                    pHi = max(pHi, dot(p, unit))
                }
                for q in pc.ctrl {
                    cLo = min(cLo, dot(q, unit))
                    cHi = max(cHi, dot(q, unit))
                }
                let range = StepReader.padded((pLo - cHi) / len, (pHi - cLo) / len, floor: 1e-6 * max(abs(pLo - cHi), abs(pHi - cLo), 1e-300) / len)
                var s = try Analytic.extruded(profile: pc, direction: dir, vRange: range)
                s.detectClosure()
                return s
            case "RECTANGULAR_TRIMMED_SURFACE":
                guard a.count >= 2, let bid = a[1].ref else { return nil }
                return surface(bid, boundary: boundary, depth: depth + 1)
            default:
                model.skip("STEP \(r.name)")
                return nil
            }
        } catch {
            model.skip("STEP \(what) (\(error))")
            return nil
        }
    }

    // MARK: Topology

    private mutating func edge(_ id: Int) -> EdgeGeometry? {
        if let e = edgeCache[id] { return e }
        guard let a = file.record(id)?.args("EDGE_CURVE"), a.count >= 5, let gid = a[3].ref else { return nil }
        var start: V3? = nil, end: V3? = nil
        if let vid = a[1].ref { start = vertex(vid) }
        if let vid = a[2].ref { end = a[1].ref == vid ? start : vertex(vid) }
        guard let c = curve(gid) else { return nil }
        spanBudget = StepReader.spanBudgetPerEdge
        let g = EdgeGeometry(pieces: span(c, from: start, to: end, sameSense: a[4].bool ?? true), start: start, end: end)
        edgeCache[id] = g
        return g
    }

    /// - Parameter reversed: the shell uses the face against its own orientation.
    private mutating func face(_ id: Int, reversed: Bool, oriented: Bool, depth: Int = 0) -> CadFace? {
        guard let r = file.record(id), r.parts.count == 1 else { return nil }
        let a = r.parts[0].args
        if r.name == "ORIENTED_FACE" {
            // A wrapper that (directly or not) wraps itself would otherwise never end.
            guard depth < StepReader.maxWrapperDepth, a.count >= 4, let inner = a[2].ref else { return nil }
            return face(inner, reversed: reversed != !(a[3].bool ?? true), oriented: oriented, depth: depth + 1)
        }
        guard r.name == "ADVANCED_FACE" || r.name == "FACE_SURFACE", a.count >= 4, let sid = a[2].ref else { return nil }
        let same = a[3].bool ?? true
        var loops: [[CadEdge]] = []
        var boundary: [V3] = []
        for bid in a[1].refs {
            guard let b = file.record(bid), b.parts.count == 1, b.parts[0].args.count >= 3, let lid = b.parts[0].args[1].ref,
                let l = file.record(lid), l.parts.count == 1
            else { continue }
            let la = l.parts[0].args
            var es: [CadEdge] = []
            switch l.name {
            case "EDGE_LOOP":
                for oid in la.count >= 2 ? la[1].refs : [] {
                    guard let oa = file.record(oid)?.args("ORIENTED_EDGE"), oa.count >= 5, let eid = oa[3].ref, let g = edge(eid) else {
                        model.skip("STEP edge without usable geometry")
                        continue
                    }
                    let along = oa[4].bool ?? true
                    var used = g.pieces.map { CadEdge(.xyzCurve($0.curve), t0: $0.t0, t1: $0.t1, reversed: !along, edgeKey: eid) }
                    guard !used.isEmpty else { continue }
                    used[0].startVertex = g.start
                    used[used.count - 1].endVertex = g.end
                    if !along { used.reverse() }
                    es.append(contentsOf: used)
                    boundary.append(contentsOf: StepReader.samples(g.pieces))
                }
            case "POLY_LOOP":
                var pts: [V3] = []
                for pid in la.count >= 2 ? la[1].refs : [] {
                    if let p = point(pid), pts.isEmpty || pts[pts.count - 1] != p { pts.append(p) }
                }
                if pts.count >= 3 {
                    boundary.append(contentsOf: pts)
                    if pts[pts.count - 1] != pts[0] { pts.append(pts[0]) }
                    es = [CadEdge(.xyzPoints(pts))]
                }
            case "VERTEX_LOOP":
                // A single point (an apex, or the mark on an otherwise unbounded sphere): no boundary.
                break
            default:
                model.skip("STEP \(l.name) as a face bound")
            }
            if !(b.parts[0].args[2].bool ?? true) {
                es = es.reversed().map { e in
                    var e = e
                    e.reversed.toggle()
                    return e
                }
            }
            if !es.isEmpty { loops.append(es) }
        }
        guard let s = surface(sid, boundary: boundary) else { return nil }
        var f = CadFace(surface: s, loops: loops, flip: same == reversed, name: a[0].string ?? "", oriented: oriented, sourceId: id)
        // The loops run counter-clockwise about the face normal, which is the surface normal or its opposite.
        f.trimSide = same ? .leftInUV : .rightInUV
        f.layer = layerOf[id] ?? -1
        return f
    }

    private mutating func shell(_ id: Int, reversed: Bool, inSolid: Bool, depth: Int = 0) -> [CadFace] {
        guard let r = file.record(id), r.parts.count == 1 else { return [] }
        let a = r.parts[0].args
        switch r.name {
        case "ORIENTED_CLOSED_SHELL", "ORIENTED_OPEN_SHELL":
            guard depth < StepReader.maxWrapperDepth, a.count >= 4, let inner = a[2].ref else { return [] }
            return shell(inner, reversed: reversed != !(a[3].bool ?? true), inSolid: inSolid, depth: depth + 1)
        case "CLOSED_SHELL", "OPEN_SHELL":
            guard a.count >= 2 else { return [] }
            var out: [CadFace] = []
            for fid in a[1].refs {
                // Only the closed shell of a solid promises normals that point out of the material.
                guard var f = face(fid, reversed: reversed, oriented: inSolid && r.name == "CLOSED_SHELL") else { continue }
                if f.layer < 0 { f.layer = layerOf[id] ?? -1 }
                out.append(f)
            }
            return out
        default:
            return []
        }
    }

    private static let bodyTypes: Set<String> = [
        "MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "FACETED_BREP", "SHELL_BASED_SURFACE_MODEL", "CLOSED_SHELL", "OPEN_SHELL",
        "ORIENTED_CLOSED_SHELL",
    ]

    /// Faces of one representation item in its own coordinates; `nil` when it is not geometry.
    private mutating func faces(ofItem id: Int) -> [CadFace]? {
        if let c = itemCache[id] { return c }
        guard let r = file.record(id), r.parts.count == 1 else { return nil }
        let a = r.parts[0].args
        var out: [CadFace] = []
        switch r.name {
        case "MANIFOLD_SOLID_BREP", "FACETED_BREP":
            guard a.count >= 2, let sid = a[1].ref else { return nil }
            out = shell(sid, reversed: false, inSolid: true)
        case "BREP_WITH_VOIDS":
            guard a.count >= 3, let sid = a[1].ref else { return nil }
            out = shell(sid, reversed: false, inSolid: true)
            // Void shells are listed oriented, so their normals already leave the material.
            for vid in a[2].refs { out.append(contentsOf: shell(vid, reversed: false, inSolid: true)) }
        case "SHELL_BASED_SURFACE_MODEL":
            guard a.count >= 2 else { return nil }
            for sid in a[1].refs { out.append(contentsOf: shell(sid, reversed: false, inSolid: false)) }
        case "CLOSED_SHELL", "OPEN_SHELL", "ORIENTED_CLOSED_SHELL":
            out = shell(id, reversed: false, inSolid: false)
        case "ADVANCED_FACE", "FACE_SURFACE":
            if let f = face(id, reversed: false, oriented: false) { out = [f] }
        case "GEOMETRIC_SET", "GEOMETRIC_CURVE_SET":
            guard a.count >= 2 else { return nil }
            for eid in a[1].refs {
                guard let e = file.record(eid) else { continue }
                // Only surfaces that are bounded by themselves can stand alone.
                if e.has("B_SPLINE_SURFACE") || StepReader.splineSurfaceNames.contains(e.name) || e.name == "SPHERICAL_SURFACE"
                    || e.name == "TOROIDAL_SURFACE"
                {
                    if let s = surface(eid, boundary: []) { out.append(CadFace(surface: s, sourceId: eid)) }
                } else if e.name.hasSuffix("SURFACE") {
                    model.skip("STEP \(e.name) in a geometric set")
                }
            }
        default:
            return nil
        }
        let own = a.first?.string ?? ""
        for i in out.indices {
            if out[i].layer < 0 { out[i].layer = layerOf[id] ?? -1 }
            if out[i].name.isEmpty { out[i].name = own }
        }
        itemCache[id] = out
        return out
    }

    private mutating func emit(item id: Int, transform: Affine, product: String) {
        guard let local = faces(ofItem: id) else { return }
        emitted.insert(id)
        guard !local.isEmpty else { return }
        let body = StepReader.bodyTypes.contains(file.type(id)) ? nextBody : -1
        if body >= 0 { nextBody += 1 }
        for f in local {
            var g = f.transformed(transform)
            g.body = body
            if g.name.isEmpty || g.name == "NONE" { g.name = product }
            model.add(g)
        }
    }

    // MARK: Structure

    private mutating func build() {
        // Layers.
        for id in file.ids(of: "PRESENTATION_LAYER_ASSIGNMENT") {
            guard let a = file.record(id)?.parts.first?.args, a.count >= 3 else { continue }
            model.layers.append(a[0].string ?? "")
            for item in a[2].refs {
                var target = item
                if file.type(item).hasSuffix("STYLED_ITEM"), let sa = file.record(item)?.parts.first?.args, sa.count >= 3, let t = sa[2].ref {
                    target = t
                }
                layerOf[target] = model.layers.count - 1
            }
        }

        // Representations and their units.
        var reps: [Int: Representation] = [:]
        var repOrder: [Int] = []
        var contextUnits: [Int: (length: Double?, angle: Double?)] = [:]
        func addRep(_ id: Int, _ a: [StepValue], _ this: inout StepReader) {
            guard a.count >= 3, reps[id] == nil else { return }
            var u: (length: Double?, angle: Double?) = (nil, nil)
            if let cid = a[2].ref {
                if let known = contextUnits[cid] {
                    u = known
                } else {
                    u = this.units(ofContext: cid)
                    contextUnits[cid] = u
                }
            }
            reps[id] = Representation(items: a[1].refs, length: u.length, angle: u.angle)
            repOrder.append(id)
        }
        for t in file.types where t == "SHAPE_REPRESENTATION" || t.hasSuffix("_SHAPE_REPRESENTATION") {
            for id in file.ids(of: t) {
                if let a = file.record(id)?.parts.first?.args { addRep(id, a, &self) }
            }
        }
        var relations: [(id: Int, rep1: Int, rep2: Int, op: Int?)] = []
        for id in file.complexIds {
            guard let r = file.record(id) else { continue }
            if let a = r.args("REPRESENTATION"), r.parts.contains(where: { $0.name.hasSuffix("SHAPE_REPRESENTATION") }) {
                addRep(id, a, &self)
            }
            if let a = r.args("REPRESENTATION_RELATIONSHIP"), a.count >= 4, let r1 = a[2].ref, let r2 = a[3].ref {
                relations.append((id, r1, r2, r.args("REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION")?.first?.ref))
            }
        }
        for t in ["SHAPE_REPRESENTATION_RELATIONSHIP", "REPRESENTATION_RELATIONSHIP", "REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"] {
            for id in file.ids(of: t) {
                guard let a = file.record(id)?.parts.first?.args, a.count >= 4, let r1 = a[2].ref, let r2 = a[3].ref else { continue }
                relations.append((id, r1, r2, a.count >= 5 ? a[4].ref : nil))
            }
        }

        // Representations related without a transformation describe the same shape in the same frame.
        var parentOf: [Int: Int] = [:]
        func find(_ x: Int) -> Int {
            var x = x
            while let p = parentOf[x], p != x { x = p }
            return x
        }
        for rel in relations where rel.op == nil {
            let a = find(rel.rep1), b = find(rel.rep2)
            if a != b { parentOf[max(a, b)] = min(a, b) }
        }

        // Which side of a placement is the component: the assembly structure says, when it is there.
        var repOfDefinition: [Int: Int] = [:]
        var productOfRep: [Int: String] = [:]
        for id in file.ids(of: "SHAPE_DEFINITION_REPRESENTATION") {
            guard let a = file.record(id)?.parts.first?.args, a.count >= 2, let pds = a[0].ref, let rep = a[1].ref,
                let pa = file.record(pds)?.parts.first?.args, pa.count >= 3, let def = pa[2].ref
            else { continue }
            repOfDefinition[def] = rep
            // PRODUCT_DEFINITION -> formation -> product name.
            if let da = file.record(def)?.args("PRODUCT_DEFINITION"), da.count >= 3, let fid = da[2].ref,
                let fa = file.record(fid)?.parts.first?.args, fa.count >= 3, let pid = fa[2].ref,
                let pr = file.record(pid)?.args("PRODUCT"), pr.count >= 2
            {
                let name = pr[1].string ?? ""
                productOfRep[find(rep)] = name.isEmpty ? (pr[0].string ?? "") : name
            }
        }
        var childOfRelation: [Int: Int] = [:]
        for id in file.ids(of: "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION") {
            guard let a = file.record(id)?.parts.first?.args, a.count >= 2, let rel = a[0].ref, let pds = a[1].ref,
                let pa = file.record(pds)?.parts.first?.args, pa.count >= 3, let nauo = pa[2].ref,
                let na = file.record(nauo)?.args("NEXT_ASSEMBLY_USAGE_OCCURRENCE"), na.count >= 5, let related = na[4].ref,
                let rep = repOfDefinition[related]
            else { continue }
            childOfRelation[rel] = find(rep)
        }

        var children: [Int: [Placement]] = [:]
        var isChild = Set<Int>()
        func link(parent: Int, _ p: Placement) {
            let g = find(parent), c = find(p.child)
            guard g != c else { return }
            children[g, default: []].append(p)
            isChild.insert(c)
        }
        for rel in relations {
            guard let op = rel.op, let oa = file.record(op)?.args("ITEM_DEFINED_TRANSFORMATION"), oa.count >= 4, let i1 = oa[2].ref,
                let i2 = oa[3].ref
            else {
                if let op = rel.op { model.skip("STEP \(file.type(op)) placement") }
                continue
            }
            // By default the first representation is the component and the second the assembly.
            if childOfRelation[rel.id] == find(rel.rep2), find(rel.rep1) != find(rel.rep2) {
                link(parent: rel.rep1, Placement(child: rel.rep2, parentFrame: i1, childFrame: i2, parentRep: rel.rep1, childRep: rel.rep2))
            } else {
                link(parent: rel.rep2, Placement(child: rel.rep1, parentFrame: i2, childFrame: i1, parentRep: rel.rep2, childRep: rel.rep1))
            }
        }
        for rep in repOrder {
            for item in reps[rep]?.items ?? [] where file.type(item) == "MAPPED_ITEM" {
                guard let a = file.record(item)?.parts.first?.args, a.count >= 3, let map = a[1].ref, let target = a[2].ref,
                    let ma = file.record(map)?.args("REPRESENTATION_MAP"), ma.count >= 2, let origin = ma[0].ref, let mapped = ma[1].ref
                else { continue }
                link(parent: rep, Placement(child: mapped, parentFrame: target, childFrame: origin, parentRep: rep, childRep: mapped))
            }
        }
        var groups: [Int: [Int]] = [:]
        var groupOrder: [Int] = []
        for rep in repOrder {
            let g = find(rep)
            if groups[g] == nil { groupOrder.append(g) }
            groups[g, default: []].append(rep)
        }

        // The file's unit is the unit of the first top-level shape.
        var roots = groupOrder.filter { !isChild.contains($0) }
        if roots.isEmpty { roots = groupOrder }
        var rootLength: Double? = nil
        var defaultAngle: Double? = nil
        for g in roots + groupOrder {
            for rep in groups[g] ?? [] {
                if rootLength == nil { rootLength = reps[rep]?.length }
                if defaultAngle == nil { defaultAngle = reps[rep]?.angle }
            }
        }
        if rootLength == nil {
            model.warn("the STEP file names no length unit; assuming millimetres")
        }
        let fileLength = rootLength ?? 1e-3
        model.unitScale = fileLength
        model.unitName = "unit"
        for (name, size) in [("mm", 1e-3), ("cm", 1e-2), ("m", 1.0), ("in", 0.0254), ("ft", 0.3048), ("um", 1e-6), ("km", 1e3)]
        where abs(fileLength - size) <= 1e-9 * size {
            model.unitName = name
        }

        func scaled(_ frameId: Int, rep: Int, _ this: inout StepReader) -> Affine? {
            guard var f = this.frame(frameId) else { return nil }
            f.origin *= (reps[rep]?.length ?? fileLength) / fileLength
            return f.affine
        }
        var visiting = Set<Int>()
        // An assembly is a graph: a component used twice at every level doubles the placements
        // per level, so the nesting limit alone bounds nothing.
        var placements = 0
        func place(_ g: Int, _ transform: Affine, _ depth: Int, _ this: inout StepReader) {
            guard depth < 64, !visiting.contains(g) else { return }
            guard placements < StepReader.maxPlacements, !this.model.isFull else {
                this.model.skip("STEP component placement beyond the limit of \(StepReader.maxPlacements) placements or \(CadModel.maxFaces) faces")
                return
            }
            placements += 1
            visiting.insert(g)
            let product = productOfRep[g] ?? ""
            var seen = Set<Int>()
            for rep in groups[g] ?? [] {
                this.angle = reps[rep]?.angle ?? defaultAngle ?? 1
                let k = (reps[rep]?.length ?? fileLength) / fileLength
                let t = k == 1 ? transform : transform.composed(.scale(k))
                for item in reps[rep]?.items ?? [] where !seen.contains(item) {
                    seen.insert(item)
                    this.emit(item: item, transform: t, product: product)
                }
            }
            for p in children[g] ?? [] {
                guard let to = scaled(p.parentFrame, rep: p.parentRep, &this), let from = scaled(p.childFrame, rep: p.childRep, &this),
                    let back = from.inverse
                else {
                    this.model.warn("a STEP component placement could not be read; the component was left out")
                    continue
                }
                place(find(p.child), transform.composed(to).composed(back), depth + 1, &this)
            }
            visiting.remove(g)
        }
        for g in roots { place(g, .identity, 0, &self) }

        // Geometry that no shape representation lists, in file coordinates.
        angle = defaultAngle ?? 1
        var nested = Set<Int>()
        for t in ["MANIFOLD_SOLID_BREP", "FACETED_BREP", "BREP_WITH_VOIDS"] {
            for id in file.ids(of: t) {
                guard let a = file.record(id)?.parts.first?.args, a.count >= 2 else { continue }
                if let s = a[1].ref { nested.insert(s) }
                if a.count >= 3 { nested.formUnion(a[2].refs) }
            }
        }
        for id in file.ids(of: "SHELL_BASED_SURFACE_MODEL") {
            if let a = file.record(id)?.parts.first?.args, a.count >= 2 { nested.formUnion(a[1].refs) }
        }
        for t in ["ORIENTED_CLOSED_SHELL", "ORIENTED_OPEN_SHELL", "ORIENTED_FACE"] {
            for id in file.ids(of: t) {
                if let a = file.record(id)?.parts.first?.args, a.count >= 3, let s = a[2].ref { nested.insert(s) }
            }
        }
        for t in ["CLOSED_SHELL", "OPEN_SHELL"] {
            for id in file.ids(of: t) {
                if let a = file.record(id)?.parts.first?.args, a.count >= 2 { nested.formUnion(a[1].refs) }
            }
        }
        var strays = 0
        for t in [
            "MANIFOLD_SOLID_BREP", "FACETED_BREP", "BREP_WITH_VOIDS", "SHELL_BASED_SURFACE_MODEL", "CLOSED_SHELL", "OPEN_SHELL", "ADVANCED_FACE",
            "FACE_SURFACE",
        ] {
            for id in file.ids(of: t) where !emitted.contains(id) && !nested.contains(id) {
                let before = model.faces.count
                emit(item: id, transform: .identity, product: "")
                if model.faces.count > before { strays += 1 }
            }
        }
        if strays > 0, !groupOrder.isEmpty {
            model.warn("\(strays) STEP shape(s) outside any shape representation were read in file coordinates")
        }

        for t in file.types where t.hasPrefix("TESSELLATED_") || t.contains("TRIANGULATED_") {
            for _ in file.ids(of: t) { model.skip("STEP \(t) (tessellated geometry)") }
        }
        if model.faces.isEmpty {
            model.warn("no surfaces found in the STEP file")
        }
    }
}

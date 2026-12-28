import Foundation

public enum CadError: Error, CustomStringConvertible, Sendable {
    case unsupportedFormat(String)
    case malformed(String)
    case invalidGeometry(String)

    public var description: String {
        switch self {
        case .unsupportedFormat(let s): return "Unsupported CAD format: \(s)"
        case .malformed(let s): return "Malformed CAD file: \(s)"
        case .invalidGeometry(let s): return "Invalid geometry: \(s)"
        }
    }
}

/// B-spline basis evaluation (Piegl & Tiller A2.1 / A2.2) on raw knot storage.
public enum Bspline {
    /// Span `s` with `knots[s] <= u < knots[s + 1]` for `u` inside `[knots[p], knots[n]]`.
    /// At the right end (`u >= knots[n]`) the span is left-continuous, so the closed domain is covered.
    @inlinable
    public static func findSpan(_ knots: UnsafePointer<Double>, degree p: Int, count n: Int, _ u: Double) -> Int {
        if u >= knots[n] {
            var s = n - 1
            while s > p && knots[s] >= knots[n] { s -= 1 }
            return s
        }
        if u <= knots[p] {
            var s = p
            while s < n - 1 && knots[s + 1] <= knots[p] { s += 1 }
            return s
        }
        var lo = p
        var hi = n
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if u >= knots[mid] { lo = mid } else { hi = mid }
        }
        return lo
    }

    /// Non-zero basis values `N[0...p]` and first derivatives `dN[0...p]` on `span` at `u`.
    /// `lower` is scratch for the degree `p - 1` values (`p + 1` slots).
    @inlinable
    public static func basis(
        _ knots: UnsafePointer<Double>, degree p: Int, span: Int, _ u: Double,
        N: UnsafeMutablePointer<Double>, dN: UnsafeMutablePointer<Double>?, lower: UnsafeMutablePointer<Double>
    ) {
        N[0] = 1
        if p == 0 {
            dN?[0] = 0
            return
        }
        for j in 1...p {
            if j == p {
                for r in 0..<p { lower[r] = N[r] }
            }
            var saved = 0.0
            for r in 0..<j {
                let right = knots[span + r + 1] - u
                let left = u - knots[span + 1 - (j - r)]
                let den = right + left
                let temp = den != 0 ? N[r] / den : 0
                N[r] = saved + right * temp
                saved = left * temp
            }
            N[j] = saved
        }
        guard let dN = dN else { return }
        let dp = Double(p)
        for a in 0...p {
            var d = 0.0
            if a >= 1 {
                let den = knots[span + a] - knots[span - p + a]
                if den != 0 { d += dp * lower[a - 1] / den }
            }
            if a <= p - 1 {
                let den = knots[span + a + 1] - knots[span - p + a + 1]
                if den != 0 { d -= dp * lower[a] / den }
            }
            dN[a] = d
        }
    }

    /// Clamped knot vector with uniformly spaced interior knots on `[t0, t1]`.
    public static func clampedUniformKnots(count n: Int, degree p: Int, _ t0: Double = 0, _ t1: Double = 1) -> [Double] {
        var k = [Double](repeating: t0, count: p + 1)
        let interior = n - p - 1
        if interior > 0 {
            for i in 1...interior { k.append(t0 + (t1 - t0) * Double(i) / Double(interior + 1)) }
        }
        k.append(contentsOf: [Double](repeating: t1, count: p + 1))
        return k
    }

    /// Distinct knot values bounding the non-degenerate spans of the domain `[knots[p], knots[n]]`.
    public static func breaks(_ knots: [Double], degree p: Int, count n: Int) -> [Double] {
        var out: [Double] = []
        for i in p...n where out.isEmpty || knots[i] > out[out.count - 1] {
            out.append(knots[i])
        }
        return out
    }

    /// Highest degree accepted. Far above anything a CAD system writes; it bounds the scratch
    /// space an evaluation takes and keeps the count arithmetic below from overflowing.
    public static let maxDegree = 255
    /// Largest coordinate or knot magnitude accepted. Squares of anything smaller stay finite.
    public static let maxMagnitude = 1e100

    /// Positive, and within `1 / maxMagnitude ... maxMagnitude`: a weight of `1e300` on a large
    /// control point overflows the weighted sum, and one of `1e-300` vanishes from the divisor.
    @inlinable public static func isUsableWeight(_ w: Double) -> Bool { w >= 1 / maxMagnitude && w <= maxMagnitude }

    static func validate(knots: [Double], degree p: Int, count n: Int, what: String) throws {
        guard p >= 1 else { throw CadError.invalidGeometry("\(what): degree \(p) < 1") }
        guard p <= maxDegree else { throw CadError.invalidGeometry("\(what): degree \(p) > \(maxDegree)") }
        guard n >= p + 1 else { throw CadError.invalidGeometry("\(what): \(n) control points for degree \(p)") }
        guard knots.count == n + p + 1 else {
            throw CadError.invalidGeometry("\(what): \(knots.count) knots, expected n + p + 1 = \(n + p + 1)")
        }
        guard knots.allSatisfy({ abs($0) <= maxMagnitude }) else { throw CadError.invalidGeometry("\(what): knot that is not finite") }
        for i in 1..<knots.count where !(knots[i] >= knots[i - 1]) {
            throw CadError.invalidGeometry("\(what): knots are not non-decreasing")
        }
        guard knots[n] > knots[p] else { throw CadError.invalidGeometry("\(what): empty parameter domain") }
    }
}

/// Rational B-spline curve. `ctrl` holds Euclidean (unweighted) control points; 2D parameter-space
/// curves keep `z = 0` and set `dim = 2`.
public struct NurbsCurve: Sendable {
    public let degree: Int
    public let knots: [Double]
    public let ctrl: [V3]
    public let weights: [Double]
    public let dim: Int
    public let isRational: Bool

    public init(degree: Int, knots: [Double], ctrl: [V3], weights: [Double]? = nil, dim: Int = 3) throws {
        try Bspline.validate(knots: knots, degree: degree, count: ctrl.count, what: "curve")
        let w = weights ?? [Double](repeating: 1, count: ctrl.count)
        guard w.count == ctrl.count else { throw CadError.invalidGeometry("curve: weight count mismatch") }
        guard w.allSatisfy(Bspline.isUsableWeight) else { throw CadError.invalidGeometry("curve: weight that is not positive, or out of range") }
        guard ctrl.allSatisfy({ $0.isWithin(Bspline.maxMagnitude) }) else {
            throw CadError.invalidGeometry("curve: control point that is not finite")
        }
        self.degree = degree
        self.knots = knots
        self.ctrl = ctrl
        self.weights = w
        self.dim = dim
        self.isRational = w.contains { abs($0 - w[0]) > 1e-14 }
    }

    public var count: Int { ctrl.count }
    public var domain: (Double, Double) { (knots[degree], knots[ctrl.count]) }

    public func evaluate(_ t: Double) -> V3 { evaluateD1(t, wantDerivative: false).0 }

    public func evaluateD1(_ t: Double, wantDerivative: Bool = true) -> (V3, V3) {
        let p = degree
        let n = ctrl.count
        let u = min(max(t, knots[p]), knots[n])
        return withUnsafeTemporaryAllocation(of: Double.self, capacity: 3 * (p + 1)) { s in
            let N = s.baseAddress!
            let dN = N + (p + 1)
            let lower = N + 2 * (p + 1)
            return knots.withUnsafeBufferPointer { kb in
                let span = Bspline.findSpan(kb.baseAddress!, degree: p, count: n, u)
                Bspline.basis(kb.baseAddress!, degree: p, span: span, u, N: N, dN: wantDerivative ? dN : nil, lower: lower)
                var a = V3(0, 0, 0), ad = V3(0, 0, 0)
                var w = 0.0, wd = 0.0
                for k in 0...p {
                    let i = span - p + k
                    let bw = N[k] * weights[i]
                    a += ctrl[i] * bw
                    w += bw
                    if wantDerivative {
                        let dbw = dN[k] * weights[i]
                        ad += ctrl[i] * dbw
                        wd += dbw
                    }
                }
                let pt = a / w
                return (pt, wantDerivative ? (ad - pt * wd) / w : V3(0, 0, 0))
            }
        }
    }

    /// Memberwise, for maps of a curve that is already valid. The control points are not checked:
    /// `isUsable` says whether they are still finite.
    private init(unchecked c: NurbsCurve, ctrl: [V3]) {
        degree = c.degree
        knots = c.knots
        self.ctrl = ctrl
        weights = c.weights
        dim = c.dim
        isRational = c.isRational
    }

    /// Every control point is finite and of a sane size. Always true of a curve made by `init`;
    /// a transform read from a file can break it.
    public var isUsable: Bool { ctrl.allSatisfy { $0.isWithin(Bspline.maxMagnitude) } }

    public func transformed(_ m: Affine) -> NurbsCurve {
        if m.isIdentity { return self }
        // Affine maps commute with rational B-splines: map the control points, keep the weights.
        return NurbsCurve(unchecked: self, ctrl: ctrl.map { m.point($0) })
    }

    /// Distinct knot values of `[t0, t1]` (default: the whole domain), including both ends.
    public func breaks(_ t0: Double? = nil, _ t1: Double? = nil) -> [Double] {
        let (lo, hi) = domain
        var a = min(max(t0 ?? lo, lo), hi)
        var b = min(max(t1 ?? hi, lo), hi)
        if b < a { swap(&a, &b) }
        var out = [a]
        for k in Bspline.breaks(knots, degree: degree, count: count) where k > a && k < b { out.append(k) }
        out.append(b)
        return out
    }
}

/// Rational tensor-product B-spline surface; `ctrl[i * nv + j]` is Euclidean, `i` along `u`.
public struct NurbsSurface: Sendable {
    public let degU: Int
    public let degV: Int
    public let knotsU: [Double]
    public let knotsV: [Double]
    public let nu: Int
    public let nv: Int
    public let ctrl: [V3]
    public let weights: [Double]
    public let isRational: Bool
    /// `S(uMin, v) == S(uMax, v)`: the surface closes on itself along `u`, so `u` may run past the seam.
    public var closedU: Bool
    public var closedV: Bool

    public init(
        degU: Int, degV: Int, knotsU: [Double], knotsV: [Double], nu: Int, nv: Int,
        ctrl: [V3], weights: [Double]? = nil, closedU: Bool = false, closedV: Bool = false
    ) throws {
        try Bspline.validate(knots: knotsU, degree: degU, count: nu, what: "surface u")
        try Bspline.validate(knots: knotsV, degree: degV, count: nv, what: "surface v")
        guard ctrl.count == nu * nv else { throw CadError.invalidGeometry("surface: control net size mismatch") }
        let w = weights ?? [Double](repeating: 1, count: ctrl.count)
        guard w.count == ctrl.count else { throw CadError.invalidGeometry("surface: weight count mismatch") }
        guard w.allSatisfy(Bspline.isUsableWeight) else { throw CadError.invalidGeometry("surface: weight that is not positive, or out of range") }
        guard ctrl.allSatisfy({ $0.isWithin(Bspline.maxMagnitude) }) else {
            throw CadError.invalidGeometry("surface: control point that is not finite")
        }
        self.degU = degU
        self.degV = degV
        self.knotsU = knotsU
        self.knotsV = knotsV
        self.nu = nu
        self.nv = nv
        self.ctrl = ctrl
        self.weights = w
        self.isRational = w.contains { abs($0 - w[0]) > 1e-14 }
        self.closedU = closedU
        self.closedV = closedV
    }

    public var domainU: (Double, Double) { (knotsU[degU], knotsU[nu]) }
    public var domainV: (Double, Double) { (knotsV[degV], knotsV[nv]) }

    /// Map (possibly unwrapped) parameters into the domain: periodic along closed directions, clamped otherwise.
    @inlinable
    public func wrap(_ u: Double, _ v: Double) -> (Double, Double) {
        let (u0, u1) = domainU
        let (v0, v1) = domainV
        let uu = closedU ? wrapPeriodic(u, u0, u1) : u
        let vv = closedV ? wrapPeriodic(v, v0, v1) : v
        return (min(max(uu, u0), u1), min(max(vv, v0), v1))
    }

    public func evaluate(_ u: Double, _ v: Double) -> V3 { evaluateD1(u, v, wantDerivatives: false).0 }

    public func evaluateD1(_ uIn: Double, _ vIn: Double, wantDerivatives: Bool = true) -> (V3, V3, V3) {
        let p = degU
        let q = degV
        let (u, v) = wrap(uIn, vIn)
        return withUnsafeTemporaryAllocation(of: Double.self, capacity: 3 * (p + 1) + 3 * (q + 1)) { s in
            let Nu = s.baseAddress!
            let dNu = Nu + (p + 1)
            let lowU = Nu + 2 * (p + 1)
            let Nv = Nu + 3 * (p + 1)
            let dNv = Nv + (q + 1)
            let lowV = Nv + 2 * (q + 1)
            let su = knotsU.withUnsafeBufferPointer { kb -> Int in
                let sp = Bspline.findSpan(kb.baseAddress!, degree: p, count: nu, u)
                Bspline.basis(kb.baseAddress!, degree: p, span: sp, u, N: Nu, dN: wantDerivatives ? dNu : nil, lower: lowU)
                return sp
            }
            let sv = knotsV.withUnsafeBufferPointer { kb -> Int in
                let sp = Bspline.findSpan(kb.baseAddress!, degree: q, count: nv, v)
                Bspline.basis(kb.baseAddress!, degree: q, span: sp, v, N: Nv, dN: wantDerivatives ? dNv : nil, lower: lowV)
                return sp
            }
            return ctrl.withUnsafeBufferPointer { cb in
                weights.withUnsafeBufferPointer { wb in
                    var a = V3(0, 0, 0), au = V3(0, 0, 0), av = V3(0, 0, 0)
                    var w = 0.0, wu = 0.0, wv = 0.0
                    for i in 0...p {
                        let row = (su - p + i) * nv + (sv - q)
                        // Contract along v first: one weighted row point (and its v-derivative).
                        var ra = V3(0, 0, 0), rav = V3(0, 0, 0)
                        var rw = 0.0, rwv = 0.0
                        for j in 0...q {
                            let wt = wb[row + j]
                            let c = cb[row + j]
                            let b = Nv[j] * wt
                            ra += c * b
                            rw += b
                            if wantDerivatives {
                                let db = dNv[j] * wt
                                rav += c * db
                                rwv += db
                            }
                        }
                        a += ra * Nu[i]
                        w += rw * Nu[i]
                        if wantDerivatives {
                            au += ra * dNu[i]
                            wu += rw * dNu[i]
                            av += rav * Nu[i]
                            wv += rwv * Nu[i]
                        }
                    }
                    let pt = a / w
                    if !wantDerivatives { return (pt, V3(0, 0, 0), V3(0, 0, 0)) }
                    return (pt, (au - pt * wu) / w, (av - pt * wv) / w)
                }
            }
        }
    }

    /// Memberwise, for maps of a surface that is already valid (see `NurbsCurve`).
    private init(unchecked s: NurbsSurface, ctrl: [V3]) {
        degU = s.degU
        degV = s.degV
        knotsU = s.knotsU
        knotsV = s.knotsV
        nu = s.nu
        nv = s.nv
        self.ctrl = ctrl
        weights = s.weights
        isRational = s.isRational
        closedU = s.closedU
        closedV = s.closedV
    }

    /// Every control point is finite and of a sane size (see `NurbsCurve.isUsable`).
    public var isUsable: Bool { ctrl.allSatisfy { $0.isWithin(Bspline.maxMagnitude) } }

    public func transformed(_ m: Affine) -> NurbsSurface {
        if m.isIdentity { return self }
        return NurbsSurface(unchecked: self, ctrl: ctrl.map { m.point($0) })
    }

    public var breaksU: [Double] { Bspline.breaks(knotsU, degree: degU, count: nu) }
    public var breaksV: [Double] { Bspline.breaks(knotsV, degree: degV, count: nv) }

    /// Extent of the control net: a length scale for tolerances.
    public var controlBounds: Bounds3 {
        var b = Bounds3()
        for c in ctrl { b.add(c) }
        return b
    }

    /// Flags `closedU` / `closedV` when the two opposite boundary curves coincide (the seam of a
    /// periodic surface) without the surface collapsing to a point there.
    public mutating func detectClosure(relTol: Double = 1e-7) {
        let scale = max(controlBounds.diagonal, 1e-300)
        let (u0, u1) = domainU
        let (v0, v1) = domainV
        func coincide(_ f: (Double) -> (V3, V3)) -> Bool {
            var maxGap = 0.0
            var spread = 0.0
            var first: V3? = nil
            for k in 0...16 {
                let (a, b) = f(Double(k) / 16)
                maxGap = max(maxGap, length(a - b))
                if let f0 = first { spread = max(spread, length(a - f0)) } else { first = a }
            }
            return maxGap <= relTol * scale && spread > relTol * scale
        }
        closedU = coincide { t in
            let v = v0 + (v1 - v0) * t
            return (self.evaluateUnwrapped(u0, v), self.evaluateUnwrapped(u1, v))
        }
        closedV = coincide { t in
            let u = u0 + (u1 - u0) * t
            return (self.evaluateUnwrapped(u, v0), self.evaluateUnwrapped(u, v1))
        }
    }

    private func evaluateUnwrapped(_ u: Double, _ v: Double) -> V3 {
        var s = self
        s.closedU = false
        s.closedV = false
        return s.evaluate(u, v)
    }
}

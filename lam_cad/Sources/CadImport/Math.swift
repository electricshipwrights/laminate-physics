import Foundation

public typealias V2 = SIMD2<Double>
public typealias V3 = SIMD3<Double>

@inlinable public func dot(_ a: V3, _ b: V3) -> Double { a.x * b.x + a.y * b.y + a.z * b.z }
@inlinable public func dot(_ a: V2, _ b: V2) -> Double { a.x * b.x + a.y * b.y }
@inlinable public func cross(_ a: V3, _ b: V3) -> V3 {
    V3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}
@inlinable public func length(_ a: V3) -> Double { dot(a, a).squareRoot() }
@inlinable public func length(_ a: V2) -> Double { dot(a, a).squareRoot() }
@inlinable public func lengthSq(_ a: V3) -> Double { dot(a, a) }
@inlinable public func normalize(_ a: V3) -> V3 {
    let l = length(a)
    return l > 0 ? a / l : a
}

/// `x` rounded toward zero and clamped to `lo...hi`; NaN gives `lo`. `Int(x)` traps on a value
/// that is not finite or out of range, and every number here can come from a file.
@inlinable public func clampedInt(_ x: Double, _ lo: Int, _ hi: Int) -> Int {
    if !(x > Double(lo)) { return lo }
    if x >= Double(hi) { return hi }
    return Int(x)
}

extension SIMD3 where Scalar == Double {
    /// All three components are finite and no larger than `limit` in magnitude.
    @inlinable public func isWithin(_ limit: Double) -> Bool {
        abs(x) <= limit && abs(y) <= limit && abs(z) <= limit
    }
}

/// Affine map `x -> m * x + t` (rows of `m` are `r0`, `r1`, `r2`).
public struct Affine: Sendable, Equatable {
    public var r0: V3
    public var r1: V3
    public var r2: V3
    public var t: V3

    public init(r0: V3, r1: V3, r2: V3, t: V3) {
        self.r0 = r0
        self.r1 = r1
        self.r2 = r2
        self.t = t
    }

    public static let identity = Affine(r0: V3(1, 0, 0), r1: V3(0, 1, 0), r2: V3(0, 0, 1), t: V3(0, 0, 0))

    /// Map whose columns are the images of the unit axes, plus a translation.
    public init(columns ex: V3, _ ey: V3, _ ez: V3, origin: V3) {
        self.init(r0: V3(ex.x, ey.x, ez.x), r1: V3(ex.y, ey.y, ez.y), r2: V3(ex.z, ey.z, ez.z), t: origin)
    }

    public static func translation(_ d: V3) -> Affine {
        Affine(r0: V3(1, 0, 0), r1: V3(0, 1, 0), r2: V3(0, 0, 1), t: d)
    }

    public static func scale(_ s: Double) -> Affine {
        Affine(r0: V3(s, 0, 0), r1: V3(0, s, 0), r2: V3(0, 0, s), t: V3(0, 0, 0))
    }

    @inlinable public func point(_ p: V3) -> V3 {
        V3(dot(r0, p) + t.x, dot(r1, p) + t.y, dot(r2, p) + t.z)
    }

    @inlinable public func vector(_ v: V3) -> V3 {
        V3(dot(r0, v), dot(r1, v), dot(r2, v))
    }

    public var isIdentity: Bool { self == .identity }

    /// Every entry is finite and no larger than `limit` in magnitude.
    public func isWithin(_ limit: Double) -> Bool {
        r0.isWithin(limit) && r1.isWithin(limit) && r2.isWithin(limit) && t.isWithin(limit)
    }

    public var determinant: Double { dot(r0, cross(r1, r2)) }

    /// `self * other`: apply `other` first, then `self`.
    public func composed(_ other: Affine) -> Affine {
        let c0 = V3(other.r0.x, other.r1.x, other.r2.x)
        let c1 = V3(other.r0.y, other.r1.y, other.r2.y)
        let c2 = V3(other.r0.z, other.r1.z, other.r2.z)
        return Affine(
            r0: V3(dot(r0, c0), dot(r0, c1), dot(r0, c2)),
            r1: V3(dot(r1, c0), dot(r1, c1), dot(r1, c2)),
            r2: V3(dot(r2, c0), dot(r2, c1), dot(r2, c2)),
            t: point(other.t))
    }

    public var inverse: Affine? {
        let d = determinant
        guard d.isFinite, abs(d) > 1e-300 else { return nil }
        let c0 = cross(r1, r2) / d
        let c1 = cross(r2, r0) / d
        let c2 = cross(r0, r1) / d
        // Rows of the inverse are the columns (c0, c1, c2) transposed.
        let i0 = V3(c0.x, c1.x, c2.x)
        let i1 = V3(c0.y, c1.y, c2.y)
        let i2 = V3(c0.z, c1.z, c2.z)
        let it = V3(-dot(i0, t), -dot(i1, t), -dot(i2, t))
        return Affine(r0: i0, r1: i1, r2: i2, t: it)
    }
}

/// Right-handed orthonormal frame with `z` along `axis` and `x` the part of `refDir` normal to it.
public struct Frame: Sendable {
    public var origin: V3
    public var x: V3
    public var y: V3
    public var z: V3

    public init(origin: V3, axis: V3, refDir: V3? = nil) {
        let ez = normalize(axis)
        var ex: V3? = nil
        if let r = refDir {
            let rp = r - ez * dot(r, ez)
            if length(rp) > 1e-12 { ex = normalize(rp) }
        }
        if ex == nil {
            let seed = abs(ez.x) < 0.9 ? V3(1, 0, 0) : V3(0, 1, 0)
            ex = normalize(seed - ez * dot(seed, ez))
        }
        self.origin = origin
        self.z = ez
        self.x = ex!
        self.y = cross(ez, ex!)
    }

    public init(origin: V3, x: V3, y: V3, z: V3) {
        self.origin = origin
        self.x = x
        self.y = y
        self.z = z
    }

    /// Local coordinates of a world point.
    @inlinable public func local(_ p: V3) -> V3 {
        let d = p - origin
        return V3(dot(d, x), dot(d, y), dot(d, z))
    }

    @inlinable public func world(_ l: V3) -> V3 { origin + x * l.x + y * l.y + z * l.z }

    public var affine: Affine { Affine(columns: x, y, z, origin: origin) }
}

/// Map `x` into `[lo, hi]` modulo the period `hi - lo`; values already inside are unchanged.
@inlinable public func wrapPeriodic(_ x: Double, _ lo: Double, _ hi: Double) -> Double {
    let period = hi - lo
    if !(period > 0) || (x >= lo && x <= hi) { return x }
    // Not a number, or so far out that the quotient is not: there is no meaningful wrap.
    let turns = ((x - lo) / period).rounded(.down)
    guard turns.isFinite else { return lo }
    return x - turns * period
}

/// Axis-aligned bounding box.
public struct Bounds3: Sendable {
    public var lo = V3(repeating: .infinity)
    public var hi = V3(repeating: -.infinity)

    public init() {}

    public mutating func add(_ p: V3) {
        lo = pointwiseMin(lo, p)
        hi = pointwiseMax(hi, p)
    }

    public var isEmpty: Bool { !(lo.x <= hi.x) }
    public var diagonal: Double { isEmpty ? 0 : length(hi - lo) }
}

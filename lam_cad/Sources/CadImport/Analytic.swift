import Foundation

/// Exact conversions of analytic CAD geometry to rational B-splines, so the tessellator only ever
/// sees `NurbsCurve` / `NurbsSurface`.
public enum Analytic {
    // MARK: Curves

    /// Degree-1 segment from `a` to `b` on `[0, 1]`.
    public static func line(_ a: V3, _ b: V3, dim: Int = 3) -> NurbsCurve {
        try! NurbsCurve(degree: 1, knots: [0, 0, 1, 1], ctrl: [a, b], dim: dim)
    }

    /// Degree-1 curve through `points`, parameterized by `params` (default: chord length).
    public static func polyline(_ points: [V3], params: [Double]? = nil, dim: Int = 3) throws -> NurbsCurve {
        guard points.count >= 2 else { throw CadError.invalidGeometry("polyline needs at least 2 points") }
        var t: [Double]
        if let p = params {
            guard p.count == points.count else { throw CadError.invalidGeometry("polyline parameter count mismatch") }
            t = p
        } else {
            t = [0]
            for i in 1..<points.count { t.append(t[i - 1] + max(length(points[i] - points[i - 1]), 1e-300)) }
        }
        // Strictly increasing parameters keep every span non-degenerate.
        for i in 1..<t.count where !(t[i] > t[i - 1]) {
            t[i] = t[i - 1] + max(abs(t[i - 1]) * 1e-12, 1e-300)
        }
        return try NurbsCurve(degree: 1, knots: [t[0]] + t + [t[t.count - 1]], ctrl: points, dim: dim)
    }

    /// Exact rational-quadratic elliptical arc `center + cos(a) xAxis + sin(a) yAxis` for `a0 <= a <= a1`.
    ///
    /// `xAxis` / `yAxis` carry the semi-axis lengths. Knots sit at the arc-segment end angles, so the
    /// parameter runs over `[a0, a1]` and equals the angle at every segment end (not in between).
    public static func conicArc(center: V3, xAxis: V3, yAxis: V3, _ a0: Double, _ a1: Double, dim: Int = 3) throws -> NurbsCurve {
        let sweep = a1 - a0
        guard sweep > 0, sweep <= 2 * Double.pi * (1 + 1e-9) else {
            throw CadError.invalidGeometry("conic arc sweep \(sweep) outside (0, 2*pi]")
        }
        let nSeg = max(1, Int((sweep / (0.5 * Double.pi) - 1e-9).rounded(.up)))
        let da = sweep / Double(nSeg)
        let wMid = cos(0.5 * da)
        func at(_ a: Double, _ scale: Double = 1) -> V3 { center + (xAxis * cos(a) + yAxis * sin(a)) * scale }
        var ctrl = [at(a0)]
        var weights = [1.0]
        var knots = [a0, a0, a0]
        for i in 0..<nSeg {
            let s0 = a0 + Double(i) * da
            let s1 = i == nSeg - 1 ? a1 : s0 + da
            ctrl.append(at(s0 + 0.5 * da, 1 / wMid))
            weights.append(wMid)
            ctrl.append(at(s1))
            weights.append(1)
            knots.append(s1)
            knots.append(s1)
        }
        knots.append(a1)
        // A full turn ends exactly where it started, so loops built from it close without a gap.
        if abs(sweep - 2 * Double.pi) <= 1e-12 { ctrl[ctrl.count - 1] = ctrl[0] }
        return try NurbsCurve(degree: 2, knots: knots, ctrl: ctrl, weights: weights, dim: dim)
    }

    /// Exact circular arc of `radius` in `frame`'s xy-plane, angle 0 along `frame.x`.
    public static func circle(_ frame: Frame, radius: Double, _ a0: Double = 0, _ a1: Double = 2 * Double.pi) throws -> NurbsCurve {
        try conicArc(center: frame.origin, xAxis: frame.x * radius, yAxis: frame.y * radius, a0, a1)
    }

    /// Cubic curve through piecewise-cubic polynomial segments given in power basis
    /// (`p(s) = a + b s + c s^2 + d s^3`, `s = t - breaks[i]`), as used by IGES entity 112.
    public static func piecewiseCubic(breaks: [Double], coeffs: [(V3, V3, V3, V3)], dim: Int = 3) throws -> NurbsCurve {
        guard breaks.count == coeffs.count + 1, !coeffs.isEmpty else {
            throw CadError.invalidGeometry("piecewise cubic: break / segment count mismatch")
        }
        var ctrl: [V3] = []
        var knots = [Double](repeating: breaks[0], count: 4)
        for (i, c) in coeffs.enumerated() {
            let h = breaks[i + 1] - breaks[i]
            let b0 = c.0
            let b1 = c.0 + c.1 * (h / 3)
            let b2 = c.0 + c.1 * (2 * h / 3) + c.2 * (h * h / 3)
            let b3 = c.0 + c.1 * h + c.2 * (h * h) + c.3 * (h * h * h)
            if i == 0 { ctrl.append(b0) }
            ctrl.append(contentsOf: [b1, b2, b3])
            knots.append(contentsOf: [Double](repeating: breaks[i + 1], count: i == coeffs.count - 1 ? 4 : 3))
        }
        return try NurbsCurve(degree: 3, knots: knots, ctrl: ctrl, dim: dim)
    }

    // MARK: Surfaces

    /// Bilinear patch `origin + u xDir + v yDir` on `uRange x vRange` (parameters are plane coordinates).
    public static func plane(origin: V3, xDir: V3, yDir: V3, uRange: (Double, Double), vRange: (Double, Double)) throws -> NurbsSurface {
        let (u0, u1) = uRange
        let (v0, v1) = vRange
        guard u1 > u0, v1 > v0 else { throw CadError.invalidGeometry("plane patch has an empty range") }
        func at(_ u: Double, _ v: Double) -> V3 { origin + xDir * u + yDir * v }
        return try NurbsSurface(
            degU: 1, degV: 1, knotsU: [u0, u0, u1, u1], knotsV: [v0, v0, v1, v1], nu: 2, nv: 2,
            ctrl: [at(u0, v0), at(u0, v1), at(u1, v0), at(u1, v1)])
    }

    /// Exact surface of revolution of a 3D `profile` about the axis through `axisPoint` along
    /// `axisDir` (P&T A8.1). `u` sweeps the rotation from angle `a0` to `a1` (angle 0 is the profile
    /// itself), `v` is the profile parameter. A full turn is flagged `closedU`.
    public static func revolved(profile: NurbsCurve, axisPoint: V3, axisDir: V3, _ a0: Double = 0, _ a1: Double = 2 * Double.pi) throws -> NurbsSurface {
        let ez = normalize(axisDir)
        let unit = try conicArc(center: V3(0, 0, 0), xAxis: V3(1, 0, 0), yAxis: V3(0, 1, 0), a0, a1)
        let nu = unit.count
        let nv = profile.count
        var ctrl = [V3](repeating: V3(0, 0, 0), count: nu * nv)
        var weights = [Double](repeating: 1, count: nu * nv)
        for j in 0..<nv {
            let rel = profile.ctrl[j] - axisPoint
            let h = dot(rel, ez)
            let radial = rel - ez * h
            let tangent = cross(ez, radial)  // same length as `radial`, a quarter turn ahead
            let foot = axisPoint + ez * h
            for i in 0..<nu {
                ctrl[i * nv + j] = foot + radial * unit.ctrl[i].x + tangent * unit.ctrl[i].y
                weights[i * nv + j] = unit.weights[i] * profile.weights[j]
            }
        }
        let full = abs((a1 - a0) - 2 * Double.pi) <= 1e-9
        return try NurbsSurface(
            degU: 2, degV: profile.degree, knotsU: unit.knots, knotsV: profile.knots, nu: nu, nv: nv,
            ctrl: ctrl, weights: weights, closedU: full)
    }

    /// Exact extrusion `profile(u) + v * direction` on `vRange`.
    public static func extruded(profile: NurbsCurve, direction: V3, vRange: (Double, Double) = (0, 1)) throws -> NurbsSurface {
        let (v0, v1) = vRange
        guard v1 > v0 else { throw CadError.invalidGeometry("extrusion has an empty range") }
        var ctrl: [V3] = []
        var weights: [Double] = []
        for i in 0..<profile.count {
            ctrl.append(profile.ctrl[i] + direction * v0)
            ctrl.append(profile.ctrl[i] + direction * v1)
            weights.append(profile.weights[i])
            weights.append(profile.weights[i])
        }
        return try NurbsSurface(
            degU: profile.degree, degV: 1, knotsU: profile.knots, knotsV: [v0, v0, v1, v1],
            nu: profile.count, nv: 2, ctrl: ctrl, weights: weights)
    }

    /// Exact full cylinder of `radius` about `frame.z`, `hRange.0 <= h <= hRange.1`.
    public static func cylinder(_ frame: Frame, radius: Double, hRange: (Double, Double)) throws -> NurbsSurface {
        guard radius > 0, hRange.1 > hRange.0 else { throw CadError.invalidGeometry("degenerate cylinder") }
        let a = frame.origin + frame.x * radius + frame.z * hRange.0
        let b = frame.origin + frame.x * radius + frame.z * hRange.1
        let prof = try NurbsCurve(degree: 1, knots: [hRange.0, hRange.0, hRange.1, hRange.1], ctrl: [a, b])
        return try revolved(profile: prof, axisPoint: frame.origin, axisDir: frame.z)
    }

    /// Exact cone whose radius is `radius + h tan(semiAngle)` at height `h` along `frame.z`.
    public static func cone(_ frame: Frame, radius: Double, semiAngle: Double, hRange: (Double, Double)) throws -> NurbsSurface {
        guard hRange.1 > hRange.0 else { throw CadError.invalidGeometry("degenerate cone") }
        let t = tan(semiAngle)
        let r0 = radius + hRange.0 * t
        let r1 = radius + hRange.1 * t
        let a = frame.origin + frame.x * r0 + frame.z * hRange.0
        let b = frame.origin + frame.x * r1 + frame.z * hRange.1
        let prof = try NurbsCurve(degree: 1, knots: [hRange.0, hRange.0, hRange.1, hRange.1], ctrl: [a, b])
        return try revolved(profile: prof, axisPoint: frame.origin, axisDir: frame.z)
    }

    /// Exact full sphere: `u` is longitude about `frame.z`, `v` latitude from the south to the north pole.
    public static func sphere(_ frame: Frame, radius: Double) throws -> NurbsSurface {
        guard radius > 0 else { throw CadError.invalidGeometry("degenerate sphere") }
        let prof = try conicArc(center: frame.origin, xAxis: frame.x * radius, yAxis: frame.z * radius, -0.5 * Double.pi, 0.5 * Double.pi)
        return try revolved(profile: prof, axisPoint: frame.origin, axisDir: frame.z)
    }

    /// Exact full torus: `u` about `frame.z`, `v` about the tube (closed in both directions).
    public static func torus(_ frame: Frame, majorRadius: Double, minorRadius: Double) throws -> NurbsSurface {
        guard minorRadius > 0 else { throw CadError.invalidGeometry("degenerate torus") }
        let prof = try conicArc(
            center: frame.origin + frame.x * majorRadius, xAxis: frame.x * minorRadius, yAxis: frame.z * minorRadius, 0, 2 * Double.pi)
        var s = try revolved(profile: prof, axisPoint: frame.origin, axisDir: frame.z)
        s.closedV = true
        return s
    }

    /// Exact translational sum surface `curveU(u) + curveV(v) - basePoint`.
    public static func sum(_ curveU: NurbsCurve, _ curveV: NurbsCurve, basePoint: V3 = V3(0, 0, 0)) throws -> NurbsSurface {
        var ctrl: [V3] = []
        var weights: [Double] = []
        for i in 0..<curveU.count {
            for j in 0..<curveV.count {
                ctrl.append(curveU.ctrl[i] + curveV.ctrl[j] - basePoint)
                weights.append(curveU.weights[i] * curveV.weights[j])
            }
        }
        return try NurbsSurface(
            degU: curveU.degree, degV: curveV.degree, knotsU: curveU.knots, knotsV: curveV.knots,
            nu: curveU.count, nv: curveV.count, ctrl: ctrl, weights: weights)
    }

    /// Ruled surface between `c0` (v = 0) and `c1` (v = 1) at equal normalized parameters.
    ///
    /// Exact when both rails share a degree and normalized knot vector; otherwise both are sampled
    /// (8 points per span) and joined by straight rulings: exact along `v`, chord-accurate along `u`.
    public static func ruled(_ c0: NurbsCurve, _ c1: NurbsCurve) throws -> NurbsSurface {
        func normalized(_ c: NurbsCurve) -> [Double] {
            let (lo, hi) = c.domain
            return c.knots.map { ($0 - lo) / (hi - lo) }
        }
        let k0 = normalized(c0)
        let k1 = normalized(c1)
        if c0.degree == c1.degree, c0.count == c1.count, zip(k0, k1).allSatisfy({ abs($0 - $1) <= 1e-12 }) {
            var ctrl: [V3] = []
            var weights: [Double] = []
            for i in 0..<c0.count {
                ctrl.append(contentsOf: [c0.ctrl[i], c1.ctrl[i]])
                weights.append(contentsOf: [c0.weights[i], c1.weights[i]])
            }
            return try NurbsSurface(
                degU: c0.degree, degV: 1, knotsU: k0, knotsV: [0, 0, 1, 1], nu: c0.count, nv: 2, ctrl: ctrl, weights: weights)
        }
        let n = 8 * max(c0.breaks().count - 1, c1.breaks().count - 1) + 1
        var ctrl: [V3] = []
        var t: [Double] = []
        for k in 0..<n {
            let s = Double(k) / Double(n - 1)
            t.append(s)
            ctrl.append(c0.evaluate(c0.domain.0 + s * (c0.domain.1 - c0.domain.0)))
            ctrl.append(c1.evaluate(c1.domain.0 + s * (c1.domain.1 - c1.domain.0)))
        }
        return try NurbsSurface(degU: 1, degV: 1, knotsU: [0] + t + [1], knotsV: [0, 0, 1, 1], nu: n, nv: 2, ctrl: ctrl)
    }

    /// Bicubic surface from a grid of bicubic Bezier patches: `patches[i][j]` holds 16 control
    /// points `b[r * 4 + s]` (`r` along `u`). Used for IGES entity 114.
    public static func bezierPatches(breaksU: [Double], breaksV: [Double], patches: [[[V3]]]) throws -> NurbsSurface {
        let m = breaksU.count - 1
        let n = breaksV.count - 1
        guard m >= 1, n >= 1, patches.count == m, patches.allSatisfy({ $0.count == n && $0.allSatisfy { $0.count == 16 } }) else {
            throw CadError.invalidGeometry("bezier patch grid size mismatch")
        }
        let nu = 3 * m + 1
        let nv = 3 * n + 1
        var ctrl = [V3](repeating: V3(0, 0, 0), count: nu * nv)
        for i in 0..<m {
            for j in 0..<n {
                for r in 0..<4 {
                    for s in 0..<4 {
                        ctrl[(3 * i + r) * nv + (3 * j + s)] = patches[i][j][r * 4 + s]
                    }
                }
            }
        }
        func knots(_ br: [Double]) -> [Double] {
            var k = [Double](repeating: br[0], count: 4)
            for i in 1..<br.count {
                k.append(contentsOf: [Double](repeating: br[i], count: i == br.count - 1 ? 4 : 3))
            }
            return k
        }
        return try NurbsSurface(degU: 3, degV: 3, knotsU: knots(breaksU), knotsV: knots(breaksV), nu: nu, nv: nv, ctrl: ctrl)
    }

    // MARK: Unbounded analytic surfaces sized to a boundary

    private static func extent(_ values: [Double], margin: Double, floor: Double) -> (Double, Double) {
        let lo = values.min() ?? 0
        let hi = values.max() ?? 0
        let pad = max(margin * (hi - lo), floor)
        return (lo - pad, hi + pad)
    }

    /// Plane patch in `frame`'s xy-plane sized to cover `boundary` plus a margin.
    public static func boundedPlane(_ frame: Frame, boundary: [V3], margin: Double = 0.05) throws -> NurbsSurface {
        guard !boundary.isEmpty else { throw CadError.invalidGeometry("plane face has no boundary to size it by") }
        let loc = boundary.map { frame.local($0) }
        let xs = loc.map { $0.x }
        let ys = loc.map { $0.y }
        let size = max((xs.max()! - xs.min()!), (ys.max()! - ys.min()!), 1e-12)
        return try plane(
            origin: frame.origin, xDir: frame.x, yDir: frame.y,
            uRange: extent(xs, margin: margin, floor: 1e-3 * size), vRange: extent(ys, margin: margin, floor: 1e-3 * size))
    }

    /// Full-turn cylinder whose height range covers `boundary` plus a margin.
    public static func boundedCylinder(_ frame: Frame, radius: Double, boundary: [V3], margin: Double = 0.05) throws -> NurbsSurface {
        guard !boundary.isEmpty else { throw CadError.invalidGeometry("cylindrical face has no boundary to size it by") }
        let hs = boundary.map { frame.local($0).z }
        return try cylinder(frame, radius: radius, hRange: extent(hs, margin: margin, floor: 1e-3 * max(radius, 1e-12)))
    }

    /// Full-turn cone covering `boundary` plus a margin, never extending past the apex.
    public static func boundedCone(_ frame: Frame, radius: Double, semiAngle: Double, boundary: [V3], margin: Double = 0.05) throws -> NurbsSurface {
        guard !boundary.isEmpty else { throw CadError.invalidGeometry("conical face has no boundary to size it by") }
        let hs = boundary.map { frame.local($0).z }
        let t = tan(semiAngle)
        let span = (hs.max()! - hs.min()!)
        var (h0, h1) = extent(hs, margin: margin, floor: 1e-3 * max(abs(radius), span * abs(t), 1e-12))
        if abs(t) > 1e-14 {
            let apex = -radius / t
            let mean = hs.reduce(0, +) / Double(hs.count)
            // Stay on the nappe that holds the boundary.
            if (mean - apex) * t >= 0 {
                if t > 0 { h0 = max(h0, apex) } else { h1 = min(h1, apex) }
            } else {
                if t > 0 { h1 = min(h1, apex) } else { h0 = max(h0, apex) }
            }
            if !(h1 > h0) { h1 = h0 + 1e-9 * max(abs(h0), 1) }
        }
        return try cone(frame, radius: radius, semiAngle: semiAngle, hRange: (h0, h1))
    }
}

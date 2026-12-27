import Foundation

/// What the tessellator needs to know about one surface: how finely each knot span has to be
/// divided to stay within the chord tolerance, where the surface collapses to a point, and a
/// lattice of sample points to start point inversion from.
final class SurfaceSampling: @unchecked Sendable {
    let surface: NurbsSurface
    let u0: Double, u1: Double, v0: Double, v1: Double
    let uBreaks: [Double]
    let vBreaks: [Double]
    private(set) var uDiv: [Int]
    private(set) var vDiv: [Int]
    /// Sample lattice (`latU.count * latV.count` points, `u` index major).
    let latU: [Double]
    let latV: [Double]
    let lat: [V3]
    /// Diagonal of the sampled surface: the length scale for relative tolerances.
    let scale: Double
    /// The surface collapses to a single point along this boundary.
    let poleU0: Bool, poleU1: Bool, poleV0: Bool, poleV1: Bool
    let bounds: Bounds3

    var periodU: Double { u1 - u0 }
    var periodV: Double { v1 - v0 }

    /// The most divisions one knot span is cut into.
    static let defaultMaxDivisions = 4096

    init(surface s: NurbsSurface, tol: Double, maxEdge: Double, maxDivisions: Int = SurfaceSampling.defaultMaxDivisions) {
        surface = s
        (u0, u1) = s.domainU
        (v0, v1) = s.domainV
        uBreaks = s.breaksU
        vBreaks = s.breaksV
        let su = uBreaks.count - 1, sv = vBreaks.count - 1
        func subSamples(_ spans: Int) -> Int { spans <= 1 ? 8 : (spans <= 64 ? 4 : 2) }
        let mu = subSamples(su), mv = subSamples(sv)
        func positions(_ br: [Double], _ m: Int) -> [Double] {
            var out: [Double] = []
            out.reserveCapacity((br.count - 1) * m + 1)
            for i in 0..<(br.count - 1) {
                for k in 0..<m { out.append(br[i] + (br[i + 1] - br[i]) * Double(k) / Double(m)) }
            }
            out.append(br[br.count - 1])
            return out
        }
        let lu = positions(uBreaks, mu), lv = positions(vBreaks, mv)
        let nu = lu.count, nv = lv.count
        var pts = [V3](repeating: V3(0, 0, 0), count: nu * nv)
        // Unit normals; zero where the surface is singular.
        var nrm = [V3](repeating: V3(0, 0, 0), count: nu * nv)
        // Evaluate without periodic wrapping so both ends of a closed direction are sampled.
        var open = s
        open.closedU = false
        open.closedV = false
        var bb = Bounds3()
        for i in 0..<nu {
            for j in 0..<nv {
                let (p, du, dv) = open.evaluateD1(lu[i], lv[j])
                pts[i * nv + j] = p
                let n = cross(du, dv)
                let l = length(n)
                if l > 1e-12 * length(du) * length(dv) && l > 0 { nrm[i * nv + j] = n / l }
                bb.add(p)
            }
        }
        latU = lu
        latV = lv
        lat = pts
        bounds = bb
        let diag = max(bb.diagonal, 1e-300)
        scale = diag

        func isPole(_ idx: (Int) -> Int, _ n: Int) -> Bool {
            let first = pts[idx(0)]
            for k in 1..<n where length(pts[idx(k)] - first) > 1e-9 * diag { return false }
            return true
        }
        poleU0 = isPole({ $0 }, nv)
        poleU1 = isPole({ (nu - 1) * nv + $0 }, nv)
        poleV0 = isPole({ $0 * nv }, nu)
        poleV1 = isPole({ $0 * nv + nv - 1 }, nu)

        // A collapsed edge that is a hair short of a point (a cone clamped just off its apex) still
        // has derivatives, but they are rounding noise: no normal there.
        if poleU0 { for j in 0..<nv { nrm[j] = V3(0, 0, 0) } }
        if poleU1 { for j in 0..<nv { nrm[(nu - 1) * nv + j] = V3(0, 0, 0) } }
        if poleV0 { for i in 0..<nu { nrm[i * nv] = V3(0, 0, 0) } }
        if poleV1 { for i in 0..<nu { nrm[i * nv + nv - 1] = V3(0, 0, 0) } }

        // Divisions per span from second differences: a piece of a span cut in `n` has a sag of
        // about |S''| (span / n)^2 / 8, and |S''| (span / m)^2 is the second difference `d`.
        let tolSafe = max(tol, 1e-12 * diag)
        func divisions(_ d: Double, _ len: Double, _ m: Int) -> Int {
            var n = clampedInt((Double(m) * (d / (8 * tolSafe)).squareRoot()).rounded(.up), 1, maxDivisions)
            if maxEdge > 0 { n = max(n, clampedInt((len / maxEdge).rounded(.up), 1, maxDivisions)) }
            return n
        }
        // Only the part of a second difference along the surface normal is a chord error; the
        // rest is the parameterization sliding within the surface. On the surface's own boundary
        // the whole of it counts, because there the curve itself is the edge of the mesh.
        // Returned by sign (towards the normal, away from it), so that bends in `u` and in `v`
        // can be told apart from a saddle, where they do not add up.
        func bend(_ d: V3, _ at: Int, boundary: Bool) -> (Double, Double) {
            let n = nrm[at]
            if boundary || (n.x == 0 && n.y == 0 && n.z == 0) {
                let l = length(d)
                return (l, l)
            }
            let b = dot(d, n)
            return (max(b, 0), max(-b, 0))
        }
        var du = [Int](repeating: 1, count: su)
        var dv = [Int](repeating: 1, count: sv)
        var bendU = [(Double, Double)](repeating: (0, 0), count: su)
        var bendV = [(Double, Double)](repeating: (0, 0), count: sv)
        for i in 0..<su {
            var worst = 1
            for j in 0..<nv {
                let edge = j == 0 || j == nv - 1
                var d = 0.0, len = 0.0
                for k in 0..<mu {
                    let a = pts[(i * mu + k) * nv + j], b = pts[(i * mu + k + 1) * nv + j]
                    len += length(b - a)
                    if k >= 1 {
                        let z = pts[(i * mu + k - 1) * nv + j]
                        let (up, down) = bend(z - a * 2 + b, (i * mu + k) * nv + j, boundary: edge)
                        d = max(d, up, down)
                        bendU[i] = (max(bendU[i].0, up), max(bendU[i].1, down))
                    }
                }
                worst = max(worst, divisions(d, len, mu))
            }
            du[i] = worst
        }
        for j in 0..<sv {
            var worst = 1
            for i in 0..<nu {
                let edge = i == 0 || i == nu - 1
                var d = 0.0, len = 0.0
                for k in 0..<mv {
                    let a = pts[i * nv + j * mv + k], b = pts[i * nv + j * mv + k + 1]
                    len += length(b - a)
                    if k >= 1 {
                        let z = pts[i * nv + j * mv + k - 1]
                        let (up, down) = bend(z - a * 2 + b, i * nv + j * mv + k, boundary: edge)
                        d = max(d, up, down)
                        bendV[j] = (max(bendV[j].0, up), max(bendV[j].1, down))
                    }
                }
                worst = max(worst, divisions(d, len, mv))
            }
            dv[j] = worst
        }
        // Twist: a bilinear cell split along a diagonal is off by |S_uv . n| du dv / 4 at its centre.
        var twists = [Double](repeating: 0, count: su * sv)
        for i in 0..<su {
            for j in 0..<sv {
                var twist = 0.0
                for a in 0..<mu {
                    for b in 0..<mv {
                        let i0 = i * mu + a, j0 = j * mv + b
                        let c00 = i0 * nv + j0, c10 = (i0 + 1) * nv + j0, c01 = i0 * nv + j0 + 1, c11 = (i0 + 1) * nv + j0 + 1
                        let t = pts[c00] - pts[c10] - pts[c01] + pts[c11]
                        let n = nrm[c00] + nrm[c10] + nrm[c01] + nrm[c11]
                        let l = length(n)
                        twist = max(twist, l > 1e-6 ? abs(dot(t, n)) / l : length(t))
                    }
                }
                twists[i * sv + j] = twist
                let need = Double(mu * mv) * twist / (4 * tolSafe)
                let have = Double(du[i] * dv[j])
                if need > have {
                    let f = (need / have).squareRoot()
                    du[i] = clampedInt((Double(du[i]) * f).rounded(.up), 1, maxDivisions)
                    dv[j] = clampedInt((Double(dv[j]) * f).rounded(.up), 1, maxDivisions)
                }
            }
        }
        // The three add up along the diagonal of a cell: a triangle whose legs sag by `a` and `b`
        // is off by `a + b` (plus the twist) at the middle of its long side when both bend the
        // same way. Scale the divisions until the sum, not each part, is within the tolerance.
        var growU = [Double](repeating: 1, count: su)
        var growV = [Double](repeating: 1, count: sv)
        for i in 0..<su {
            let ku = Double(mu * mu) / (8 * tolSafe * Double(du[i] * du[i]))
            for j in 0..<sv {
                let kv = Double(mv * mv) / (8 * tolSafe * Double(dv[j] * dv[j]))
                let sameWay = max(bendU[i].0 * ku + bendV[j].0 * kv, bendU[i].1 * ku + bendV[j].1 * kv)
                let total = sameWay + Double(mu * mv) * twists[i * sv + j] / (4 * tolSafe * Double(du[i] * dv[j]))
                if total > 1 {
                    let f = total.squareRoot()
                    growU[i] = max(growU[i], f)
                    growV[j] = max(growV[j], f)
                }
            }
        }
        for i in 0..<su where growU[i] > 1 { du[i] = clampedInt((Double(du[i]) * growU[i]).rounded(.up), 1, maxDivisions) }
        for j in 0..<sv where growV[j] > 1 { dv[j] = clampedInt((Double(dv[j]) * growV[j]).rounded(.up), 1, maxDivisions) }
        uDiv = du
        vDiv = dv
    }

    /// Grid cells of the untrimmed surface at the current divisions.
    /// A floating-point number: summed over the faces of a large model it can pass any integer.
    var cellCount: Double { Double(uDiv.reduce(0, +)) * Double(vDiv.reduce(0, +)) }

    private static func lines(_ br: [Double], _ div: [Int]) -> [Double] {
        var out: [Double] = []
        for i in 0..<div.count {
            for k in 0..<div[i] { out.append(br[i] + (br[i + 1] - br[i]) * Double(k) / Double(div[i])) }
        }
        out.append(br[br.count - 1])
        return out
    }

    var uLines: [Double] { SurfaceSampling.lines(uBreaks, uDiv) }
    var vLines: [Double] { SurfaceSampling.lines(vBreaks, vDiv) }

    @inline(__always)
    private static func span(_ br: [Double], _ x: Double) -> Int {
        var lo = 0
        var hi = br.count - 1
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if x >= br[mid] { lo = mid } else { hi = mid }
        }
        return lo
    }

    /// Target grid spacing `(du, dv)` at a (possibly unwrapped) parameter point.
    func spacing(_ p: V2) -> V2 {
        let (u, v) = surface.wrap(p.x, p.y)
        let i = SurfaceSampling.span(uBreaks, u)
        let j = SurfaceSampling.span(vBreaks, v)
        return V2((uBreaks[i + 1] - uBreaks[i]) / Double(uDiv[i]), (vBreaks[j + 1] - vBreaks[j]) / Double(vDiv[j]))
    }

    // MARK: Point inversion

    /// The `count` lattice parameters closest to `p`, nearest first.
    func seeds(_ p: V3, count: Int = 3) -> [V2] {
        var best: [(Double, Int)] = []
        best.reserveCapacity(count + 1)
        for k in 0..<lat.count {
            let d = lengthSq(lat[k] - p)
            if best.count < count || d < best[best.count - 1].0 {
                var at = best.count
                while at > 0 && best[at - 1].0 > d { at -= 1 }
                best.insert((d, k), at: at)
                if best.count > count { best.removeLast() }
            }
        }
        let nv = latV.count
        return best.map { V2(latU[$0.1 / nv], latV[$0.1 % nv]) }
    }

    /// Damped Gauss-Newton descent on the squared distance to `p`, from `seed`.
    /// Returns the (unwrapped) parameters it stops at and the squared distance there.
    private func descend(_ p: V3, from seed: V2) -> (V2, Double) {
        let s = surface
        let ru = u1 - u0, rv = v1 - v0
        var u = seed.x, v = seed.y
        var (pt, su, sv) = s.evaluateD1(u, v)
        var r = pt - p
        var f = dot(r, r)
        let stop = 1e-30 * scale * scale
        for _ in 0..<60 {
            if f <= stop { break }
            let a = dot(su, su), b = dot(su, sv), c = dot(sv, sv)
            let gu = dot(su, r), gv = dot(sv, r)
            let aOK = a * ru * ru > 1e-20 * scale * scale
            let cOK = c * rv * rv > 1e-20 * scale * scale
            if !aOK && !cOK { break }
            var du = 0.0, dv = 0.0
            let det = a * c - b * b
            if aOK && cOK && det > 1e-10 * a * c {
                du = -(c * gu - b * gv) / det
                dv = -(a * gv - b * gu) / det
            } else if aOK && (!cOK || gu * gu * c >= gv * gv * a) {
                du = -gu / a
            } else {
                dv = -gv / c
            }
            // Open directions stop at the boundary: a step that points outwards is dropped and
            // the other parameter is solved on its own.
            let pinU = !s.closedU && ((u <= u0 && du < 0) || (u >= u1 && du > 0))
            let pinV = !s.closedV && ((v <= v0 && dv < 0) || (v >= v1 && dv > 0))
            if pinU && pinV { break }
            if pinU {
                du = 0
                dv = cOK ? -gv / c : 0
                if !s.closedV && ((v <= v0 && dv < 0) || (v >= v1 && dv > 0)) { break }
            } else if pinV {
                dv = 0
                du = aOK ? -gu / a : 0
                if !s.closedU && ((u <= u0 && du < 0) || (u >= u1 && du > 0)) { break }
            }
            if !s.closedU { du = min(max(u + du, u0), u1) - u }
            if !s.closedV { dv = min(max(v + dv, v0), v1) - v }
            let cap = 0.3
            if abs(du) > cap * ru { du = du < 0 ? -cap * ru : cap * ru }
            if abs(dv) > cap * rv { dv = dv < 0 ? -cap * rv : cap * rv }
            if du * du * a + dv * dv * c <= 1e-30 * scale * scale { break }
            var step = 1.0
            var improved = false
            for _ in 0..<8 {
                let un = u + step * du, vn = v + step * dv
                let (pn, sun, svn) = s.evaluateD1(un, vn)
                let rn = pn - p
                let fn = dot(rn, rn)
                if fn < f {
                    u = un
                    v = vn
                    pt = pn
                    su = sun
                    sv = svn
                    r = rn
                    f = fn
                    improved = true
                    break
                }
                step *= 0.5
            }
            if !improved { break }
        }
        return (V2(u, v), f)
    }

    /// Closest point on the surface by damped Gauss-Newton from `seed`.
    /// Returns parameters inside the domain and the remaining distance.
    func project(_ p: V3, from seed: V2) -> (V2, Double) {
        let s = surface
        var (q, f) = descend(p, from: seed)
        // A descent that runs into a pole stops there: every direction along the collapsed edge
        // is the same point, so the solver cannot tell which meridian leads on. Look around.
        if f > 1e-24 * scale * scale {
            let ru = u1 - u0, rv = v1 - v0
            var restart: V2? = nil
            func scan(alongU: Bool, at fixed: Double, inward: Double) {
                // Step off the pole by about the remaining distance, on every lattice meridian.
                let (_, du, dv) = s.evaluateD1(alongU ? q.x : fixed + inward * 1e-3 * ru, alongU ? fixed + inward * 1e-3 * rv : q.y)
                let speed = max(length(alongU ? dv : du), 1e-300)
                let range = alongU ? rv : ru
                let step = min(0.05 * range, f.squareRoot() / speed)
                var best = f
                for c in alongU ? latU : latV {
                    let cand = alongU ? V2(c, fixed + inward * step) : V2(fixed + inward * step, c)
                    let d = lengthSq(s.evaluate(cand.x, cand.y) - p)
                    if d < best {
                        best = d
                        restart = cand
                    }
                }
            }
            if poleV0 && q.y <= v0 + 1e-12 * rv { scan(alongU: true, at: v0, inward: 1) }
            if poleV1 && q.y >= v1 - 1e-12 * rv { scan(alongU: true, at: v1, inward: -1) }
            if poleU0 && q.x <= u0 + 1e-12 * ru { scan(alongU: false, at: u0, inward: 1) }
            if poleU1 && q.x >= u1 - 1e-12 * ru { scan(alongU: false, at: u1, inward: -1) }
            if let r = restart {
                let (q2, f2) = descend(p, from: r)
                if f2 < f {
                    q = q2
                    f = f2
                }
            }
        }
        let (uw, vw) = s.wrap(q.x, q.y)
        return (V2(uw, vw), f.squareRoot())
    }

    /// Parameters of the surface point closest to `p`; `hint` is tried first (curve continuation).
    ///
    /// - Parameter searching: when the projection from `hint` does not land on `p`, look from
    ///   every other seed as well. Without it the hint's projection is the answer.
    func invert(_ p: V3, hint: V2?, searching: Bool = true) -> (V2, Double) {
        let good = 1e-7 * scale
        var best: (V2, Double)? = nil
        if let h = hint {
            let r = project(p, from: h)
            if r.1 <= good || !searching { return r }
            best = r
        }
        for seed in seeds(p) {
            let r = project(p, from: seed)
            if best == nil || r.1 < best!.1 { best = r }
            if r.1 <= good { break }
        }
        return best!
    }
}

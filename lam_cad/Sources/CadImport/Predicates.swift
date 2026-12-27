import Foundation

/// Geometric predicates for the planar (parameter-space) triangulation.
enum Predicates {
    @inline(__always)
    private static func twoSum(_ a: Double, _ b: Double) -> (Double, Double) {
        let x = a + b
        let bv = x - a
        let av = x - bv
        return (x, (a - av) + (b - bv))
    }

    /// Twice the signed area of `a, b, c`: positive when counter-clockwise. The sign is exact.
    @inline(__always)
    static func orient(_ a: V2, _ b: V2, _ c: V2) -> Double {
        let l = (a.x - c.x) * (b.y - c.y)
        let r = (a.y - c.y) * (b.x - c.x)
        let det = l - r
        if abs(det) > 3.3306690738754716e-16 * (abs(l) + abs(r)) { return det }
        return orientExact(a, b, c)
    }

    /// Exact evaluation of `ax by - ax cy - cx by - ay bx + ay cx + cy bx` with floating-point
    /// expansions (Shewchuk): each product is split into two doubles and summed without rounding.
    static func orientExact(_ a: V2, _ b: V2, _ c: V2) -> Double {
        withUnsafeTemporaryAllocation(of: Double.self, capacity: 16) { e in
            var n = 0
            func add(_ x: Double) {
                var q = x
                var out = 0
                for i in 0..<n {
                    let (s, err) = twoSum(q, e[i])
                    q = s
                    if err != 0 {
                        e[out] = err
                        out += 1
                    }
                }
                e[out] = q
                n = out + 1
            }
            func addProduct(_ x: Double, _ y: Double) {
                let hi = x * y
                let lo = (-hi).addingProduct(x, y)
                if lo != 0 { add(lo) }
                add(hi)
            }
            addProduct(a.x, b.y)
            addProduct(-a.x, c.y)
            addProduct(-c.x, b.y)
            addProduct(-a.y, b.x)
            addProduct(a.y, c.x)
            addProduct(c.y, b.x)
            var i = n - 1
            while i >= 0 {
                if e[i] != 0 { return e[i] }
                i -= 1
            }
            return 0
        }
    }

    /// Positive when `d` lies strictly inside the circle through the counter-clockwise `a, b, c`.
    @inline(__always)
    static func inCircle(_ a: V2, _ b: V2, _ c: V2, _ d: V2) -> Double {
        let ax = a.x - d.x, ay = a.y - d.y
        let bx = b.x - d.x, by = b.y - d.y
        let cx = c.x - d.x, cy = c.y - d.y
        let a2 = ax * ax + ay * ay
        let b2 = bx * bx + by * by
        let c2 = cx * cx + cy * cy
        return ax * (by * c2 - b2 * cy) - ay * (bx * c2 - b2 * cx) + a2 * (bx * cy - by * cx)
    }

    /// Signed area of a closed ring (positive: counter-clockwise).
    static func signedArea(_ ring: [V2]) -> Double {
        guard ring.count >= 3 else { return 0 }
        let o = ring[0]
        var s = 0.0
        for i in 1..<(ring.count - 1) {
            let p = ring[i] - o
            let q = ring[i + 1] - o
            s += p.x * q.y - p.y * q.x
        }
        return 0.5 * s
    }

    /// Even-odd point-in-ring test (half-open rule, so shared vertices are counted once).
    static func contains(_ ring: [V2], _ p: V2) -> Bool {
        var inside = false
        var j = ring.count - 1
        for i in 0..<ring.count {
            let a = ring[i], b = ring[j]
            if (a.y <= p.y) != (b.y <= p.y) {
                // Side of `p` relative to the edge, oriented upwards.
                let o = a.y < b.y ? orient(a, b, p) : orient(b, a, p)
                if o > 0 { inside.toggle() }
            }
            j = i
        }
        return inside
    }
}

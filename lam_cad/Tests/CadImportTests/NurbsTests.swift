import XCTest

@testable import CadImport

final class NurbsTests: XCTestCase {
    func testCircleIsExact() throws {
        let f = Frame(origin: V3(1, 2, 3), axis: V3(0.3, -0.2, 1), refDir: V3(1, 0, 0))
        let c = try Analytic.circle(f, radius: 2.5)
        var worst = 0.0
        for k in 0...400 {
            let t = 2 * Double.pi * Double(k) / 400
            let l = f.local(c.evaluate(t))
            worst = max(worst, abs((l.x * l.x + l.y * l.y).squareRoot() - 2.5), abs(l.z))
        }
        XCTAssertLessThan(worst, 1e-13)
        // Parameter equals the angle at the segment ends.
        let q = f.local(c.evaluate(0.5 * Double.pi))
        XCTAssertEqual(q.x, 0, accuracy: 1e-13)
        XCTAssertEqual(q.y, 2.5, accuracy: 1e-13)
    }

    func testPartialArcEnds() throws {
        let f = Frame(origin: V3(0, 0, 0), axis: V3(0, 0, 1), refDir: V3(1, 0, 0))
        let c = try Analytic.circle(f, radius: 1, 0.3, 4.1)
        let a = c.evaluate(0.3), b = c.evaluate(4.1)
        XCTAssertEqual(a.x, cos(0.3), accuracy: 1e-14)
        XCTAssertEqual(a.y, sin(0.3), accuracy: 1e-14)
        XCTAssertEqual(b.x, cos(4.1), accuracy: 1e-14)
        XCTAssertEqual(b.y, sin(4.1), accuracy: 1e-14)
    }

    func testQuadricsAreExact() throws {
        let f = Frame(origin: V3(-1, 0.5, 2), axis: V3(1, 1, 0.2), refDir: V3(0, 0, 1))
        let sph = try Analytic.sphere(f, radius: 3)
        let tor = try Analytic.torus(f, majorRadius: 4, minorRadius: 1.25)
        let cyl = try Analytic.cylinder(f, radius: 2, hRange: (-1, 5))
        let cone = try Analytic.cone(f, radius: 2, semiAngle: 0.4, hRange: (-1, 3))
        var eS = 0.0, eT = 0.0, eC = 0.0, eK = 0.0
        for i in 0...40 {
            for j in 0...40 {
                let a = Double(i) / 40, b = Double(j) / 40
                func at(_ s: NurbsSurface) -> V3 {
                    let (u0, u1) = s.domainU
                    let (v0, v1) = s.domainV
                    return f.local(s.evaluate(u0 + a * (u1 - u0), v0 + b * (v1 - v0)))
                }
                eS = max(eS, abs(length(at(sph)) - 3))
                let t = at(tor)
                let rho = (t.x * t.x + t.y * t.y).squareRoot() - 4
                eT = max(eT, abs((rho * rho + t.z * t.z).squareRoot() - 1.25))
                let c = at(cyl)
                eC = max(eC, abs((c.x * c.x + c.y * c.y).squareRoot() - 2))
                let k = at(cone)
                eK = max(eK, abs((k.x * k.x + k.y * k.y).squareRoot() - (2 + k.z * tan(0.4))))
            }
        }
        XCTAssertLessThan(eS, 1e-12)
        XCTAssertLessThan(eT, 1e-12)
        XCTAssertLessThan(eC, 1e-12)
        XCTAssertLessThan(eK, 1e-12)
        XCTAssertTrue(sph.closedU)
        XCTAssertFalse(sph.closedV)
        XCTAssertTrue(tor.closedU && tor.closedV)
    }

    func testDerivativesMatchFiniteDifferences() throws {
        // A rational bicubic with non-uniform knots and weights.
        var ctrl: [V3] = []
        var w: [Double] = []
        for i in 0..<6 {
            for j in 0..<5 {
                let x = Double(i), y = Double(j)
                ctrl.append(V3(x + 0.1 * sin(y), y + 0.2 * cos(x), sin(0.7 * x) * cos(0.5 * y)))
                w.append(1 + 0.3 * sin(Double(i * 3 + j)))
            }
        }
        let s = try NurbsSurface(
            degU: 3, degV: 3, knotsU: [0, 0, 0, 0, 0.3, 0.75, 1, 1, 1, 1], knotsV: [0, 0, 0, 0, 0.4, 1, 1, 1, 1],
            nu: 6, nv: 5, ctrl: ctrl, weights: w)
        let h = 1e-6
        var worst = 0.0
        for (u, v) in [(0.11, 0.2), (0.3, 0.4), (0.5, 0.9), (0.99, 0.01), (0.76, 0.5)] {
            let (_, su, sv) = s.evaluateD1(u, v)
            let fu = (s.evaluate(u + h, v) - s.evaluate(u - h, v)) / (2 * h)
            let fv = (s.evaluate(u, v + h) - s.evaluate(u, v - h)) / (2 * h)
            worst = max(worst, length(su - fu), length(sv - fv))
        }
        XCTAssertLessThan(worst, 1e-7)

        let c = try NurbsCurve(
            degree: 3, knots: [0, 0, 0, 0, 0.5, 1, 1, 1, 1],
            ctrl: [V3(0, 0, 0), V3(1, 2, 0), V3(2, -1, 1), V3(3, 0, 2), V3(4, 1, 0)], weights: [1, 2, 0.5, 1.5, 1])
        for t in [0.1, 0.5, 0.77] {
            let (_, d) = c.evaluateD1(t)
            let fd = (c.evaluate(t + h) - c.evaluate(t - h)) / (2 * h)
            XCTAssertLessThan(length(d - fd), 1e-7)
        }
    }

    func testEndpointsInterpolate() throws {
        let c = try NurbsCurve(
            degree: 2, knots: [0, 0, 0, 1, 2, 2, 2], ctrl: [V3(0, 0, 0), V3(1, 1, 0), V3(2, 0, 0), V3(3, 3, 3)])
        XCTAssertEqual(c.evaluate(0), V3(0, 0, 0))
        XCTAssertEqual(c.evaluate(2), V3(3, 3, 3))
        XCTAssertEqual(c.evaluate(5), V3(3, 3, 3))
        XCTAssertEqual(c.breaks(), [0, 1, 2])
    }

    func testPiecewiseCubic() throws {
        let seg: [(V3, V3, V3, V3)] = [
            (V3(0, 0, 0), V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1)),
            (V3(1, 1, 1), V3(1, 2, 3), V3(0, -1, 0), V3(0.5, 0, 0)),
        ]
        let c = try Analytic.piecewiseCubic(breaks: [0, 1, 3], coeffs: seg)
        for (t, i) in [(0.25, 0), (0.9, 0), (1.5, 1), (2.75, 1)] {
            let s = t - [0.0, 1.0][i]
            let want = seg[i].0 + seg[i].1 * s + seg[i].2 * (s * s) + seg[i].3 * (s * s * s)
            XCTAssertLessThan(length(c.evaluate(t) - want), 1e-13)
        }
    }

    func testRejectsBadInput() {
        XCTAssertThrowsError(try NurbsCurve(degree: 3, knots: [0, 0, 1, 1], ctrl: [V3(0, 0, 0), V3(1, 0, 0)]))
        XCTAssertThrowsError(try NurbsCurve(degree: 1, knots: [0, 0, 1, 1], ctrl: [V3(0, 0, 0), V3(.nan, 0, 0)]))
        XCTAssertThrowsError(try NurbsCurve(degree: 1, knots: [0, 0, 0, 0], ctrl: [V3(0, 0, 0), V3(1, 0, 0)]))
    }
}

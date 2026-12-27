import XCTest

@testable import CadImport

final class TessellateTests: XCTestCase {
    let zFrame = Frame(origin: V3(0, 0, 0), axis: V3(0, 0, 1), refDir: V3(1, 0, 0))

    func options(_ tol: Double) -> TessellationOptions {
        var o = TessellationOptions()
        o.tolerance = tol
        return o
    }

    func testEarClipKeepsCollinearVertices() {
        // A square with extra vertices on every side and a square hole.
        let outer: [V2] = [V2(0, 0), V2(1, 0), V2(2, 0), V2(2, 1), V2(2, 2), V2(1, 2), V2(0, 2), V2(0, 1)]
        let hole: [V2] = [V2(0.5, 0.5), V2(0.5, 1.5), V2(1.5, 1.5), V2(1.5, 0.5)]
        let pts = outer + hole
        let (tris, ok) = EarClip.triangulate(points: pts, outer: Array(0..<8), holes: [Array(8..<12)])
        XCTAssertTrue(ok)
        var area = 0.0
        var used = Set<Int32>()
        for k in stride(from: 0, to: tris.count, by: 3) {
            let a = pts[Int(tris[k])], b = pts[Int(tris[k + 1])], c = pts[Int(tris[k + 2])]
            let o = Predicates.orient(a, b, c)
            XCTAssertGreaterThan(o, 0)
            area += 0.5 * o
            used.formUnion([tris[k], tris[k + 1], tris[k + 2]])
        }
        XCTAssertEqual(area, 3, accuracy: 1e-12)
        XCTAssertEqual(used.count, 12)
    }

    func testEarClipRandomStarPolygons() {
        var rng = SystemRandomNumberGenerator()
        for trial in 0..<40 {
            let n = 20 + trial * 7
            var pts: [V2] = []
            for i in 0..<n {
                let a = 2 * Double.pi * Double(i) / Double(n)
                let r = Double.random(in: 0.3...1, using: &rng)
                pts.append(V2(r * cos(a), r * sin(a)))
            }
            let want = Predicates.signedArea(pts)
            let (tris, ok) = EarClip.triangulate(points: pts, outer: Array(0..<n), holes: [])
            XCTAssertTrue(ok)
            XCTAssertEqual(tris.count, 3 * (n - 2))
            var area = 0.0
            for k in stride(from: 0, to: tris.count, by: 3) {
                area += 0.5 * Predicates.orient(pts[Int(tris[k])], pts[Int(tris[k + 1])], pts[Int(tris[k + 2])])
            }
            XCTAssertEqual(area, want, accuracy: 1e-10)
        }
    }

    func testEarClipCuresCornerOvershoot() {
        // Two boundary edges that overshoot each other at a corner by a rounding error.
        var pts: [V2] = []
        for k in 0...20 { pts.append(V2(Double(k) / 20 + (k == 20 ? 1e-9 : 0), 1 - 7e-11)) }
        pts.append(V2(1 - 1e-10, 1))
        pts.append(V2(1 + 2e-9, 1e-10))
        for k in stride(from: 19, through: 0, by: -1) { pts.append(V2(Double(k) / 20, k % 2 == 0 ? 0 : 5e-17)) }
        let (tris, ok) = EarClip.triangulate(points: pts, outer: Array(0..<pts.count), holes: [])
        XCTAssertTrue(ok)
        var area = 0.0
        for k in stride(from: 0, to: tris.count, by: 3) {
            area += 0.5 * Predicates.orient(pts[Int(tris[k])], pts[Int(tris[k + 1])], pts[Int(tris[k + 2])])
        }
        XCTAssertEqual(area, 1, accuracy: 1e-6)
    }

    func testUntrimmedSphere() throws {
        var model = CadModel(format: .step)
        model.faces = [CadFace(surface: try Analytic.sphere(zFrame, radius: 5), oriented: true)]
        let mesh = Tessellator.tessellate(model, options: options(0.005))
        XCTAssertEqual(mesh.area, 4 * Double.pi * 25, accuracy: 0.004 * 4 * Double.pi * 25)
        XCTAssertEqual(mesh.signedVolume, 4.0 / 3 * Double.pi * 125, accuracy: 0.004 * 523.6)
        XCTAssertTrue(Healing.freeEdges(mesh.triangles).isEmpty)
    }

    func testUntrimmedTorusIsClosed() throws {
        var model = CadModel(format: .step)
        model.faces = [CadFace(surface: try Analytic.torus(zFrame, majorRadius: 6, minorRadius: 2), oriented: true)]
        let mesh = Tessellator.tessellate(model, options: options(0.005))
        XCTAssertEqual(mesh.signedVolume, 2 * Double.pi * Double.pi * 6 * 4, accuracy: 0.004 * 473.7)
        XCTAssertTrue(Healing.freeEdges(mesh.triangles).isEmpty)
    }

    /// A solid cylinder the way a STEP file describes it: 3D edge curves only.
    func cylinderSolid(seam: Bool, radius r: Double = 3, height h: Double = 7) throws -> CadModel {
        var model = CadModel(format: .step)
        let bottom = try Analytic.circle(zFrame, radius: r)
        let topFrame = Frame(origin: V3(0, 0, h), axis: V3(0, 0, 1), refDir: V3(1, 0, 0))
        let top = try Analytic.circle(topFrame, radius: r)
        let seamLine = try Analytic.line(V3(r, 0, 0), V3(r, 0, h))
        let side = try Analytic.cylinder(zFrame, radius: r, hRange: (-1, h + 1))
        var lateral = CadFace(surface: side, oriented: true, sourceId: 1)
        lateral.trimSide = .leftInUV
        if seam {
            lateral.loops = [[
                CadEdge(.xyzCurve(bottom), edgeKey: 1),
                CadEdge(.xyzCurve(seamLine), edgeKey: 3),
                CadEdge(.xyzCurve(top), reversed: true, edgeKey: 2),
                CadEdge(.xyzCurve(seamLine), reversed: true, edgeKey: 3),
            ]]
        } else {
            lateral.loops = [[CadEdge(.xyzCurve(bottom), edgeKey: 1)], [CadEdge(.xyzCurve(top), reversed: true, edgeKey: 2)]]
        }
        let capBottom = try Analytic.plane(origin: V3(0, 0, 0), xDir: V3(1, 0, 0), yDir: V3(0, 1, 0), uRange: (-4, 4), vRange: (-4, 4))
        let capTop = try Analytic.plane(origin: V3(0, 0, h), xDir: V3(1, 0, 0), yDir: V3(0, 1, 0), uRange: (-4, 4), vRange: (-4, 4))
        var fb = CadFace(surface: capBottom, loops: [[CadEdge(.xyzCurve(bottom), reversed: true, edgeKey: 1)]], flip: true, oriented: true, sourceId: 2)
        fb.trimSide = .rightInUV
        var ft = CadFace(surface: capTop, loops: [[CadEdge(.xyzCurve(top), edgeKey: 2)]], oriented: true, sourceId: 3)
        ft.trimSide = .leftInUV
        model.faces = [lateral, fb, ft]
        return model
    }

    func checkCylinder(_ model: CadModel, file: StaticString = #filePath, line: UInt = #line) {
        let mesh = Tessellator.tessellate(model, options: options(0.002))
        let vol = Double.pi * 9 * 7, area = 2 * Double.pi * 3 * 7 + 2 * Double.pi * 9
        XCTAssertEqual(mesh.signedVolume, vol, accuracy: 0.003 * vol, file: file, line: line)
        XCTAssertEqual(mesh.area, area, accuracy: 0.003 * area, file: file, line: line)
        XCTAssertTrue(mesh.warnings.isEmpty, "\(mesh.warnings)", file: file, line: line)
        XCTAssertTrue(mesh.reversedFaces.isEmpty, file: file, line: line)
        // Faces share their edge samples exactly, so the triangle soup is watertight.
        XCTAssertEqual(Healing.freeEdges(mesh.triangles).count, 0, file: file, line: line)
        XCTAssertLessThan(mesh.maxTrimGap, 1e-9, file: file, line: line)
    }

    func testCylinderSolidWithSeam() throws {
        checkCylinder(try cylinderSolid(seam: true))
    }

    func testCylinderSolidWithWindingLoops() throws {
        checkCylinder(try cylinderSolid(seam: false))
    }

    func testPlaneWithHole() throws {
        var model = CadModel(format: .iges)
        let plane = try Analytic.plane(origin: V3(0, 0, 1), xDir: V3(1, 0, 0), yDir: V3(0, 1, 0), uRange: (0, 10), vRange: (0, 6))
        let outline = try Analytic.polyline([V3(1, 1, 1), V3(9, 1, 1), V3(9, 5, 1), V3(1, 5, 1), V3(1, 1, 1)])
        let hole = try Analytic.circle(Frame(origin: V3(5, 3, 1), axis: V3(0, 0, 1), refDir: V3(1, 0, 0)), radius: 1.5)
        model.faces = [CadFace(surface: plane, loops: [[CadEdge(.xyzCurve(outline))], [CadEdge(.xyzCurve(hole))]])]
        let mesh = Tessellator.tessellate(model, options: options(0.001))
        let want = 32 - Double.pi * 2.25
        XCTAssertEqual(mesh.area, want, accuracy: 0.002 * want)
        XCTAssertTrue(mesh.warnings.isEmpty, "\(mesh.warnings)")
    }

    func testSphericalCapUsesDeclaredSide() throws {
        // One circle of latitude on a sphere: the loop direction says which cap is meant.
        let r = 5.0, z = 3.0
        let circle = try Analytic.circle(Frame(origin: V3(0, 0, z), axis: V3(0, 0, 1), refDir: V3(1, 0, 0)), radius: 4)
        let capArea = 2 * Double.pi * r * (r - z)
        for (reversed, want) in [(false, capArea), (true, 4 * Double.pi * r * r - capArea)] {
            var model = CadModel(format: .step)
            var face = CadFace(surface: try Analytic.sphere(zFrame, radius: r), loops: [[CadEdge(.xyzCurve(circle), reversed: reversed)]], oriented: true)
            face.trimSide = .leftInUV
            model.faces = [face]
            let mesh = Tessellator.tessellate(model, options: options(0.002))
            XCTAssertEqual(mesh.area, want, accuracy: 0.003 * want, "reversed: \(reversed)")
        }
    }

    func testSphereLuneThroughBothPoles() throws {
        // Two meridians, 60 degrees apart: the face is the lune on the declared side.
        let r = 2.0
        func meridian(_ a: Double) throws -> NurbsCurve {
            try Analytic.conicArc(center: V3(0, 0, 0), xAxis: V3(r * cos(a), r * sin(a), 0), yAxis: V3(0, 0, r), -0.5 * Double.pi, 0.5 * Double.pi)
        }
        let a = 0.4, b = 0.4 + Double.pi / 3
        let full = 4 * Double.pi * r * r
        for (side, want) in [(TrimSide.rightInUV, full / 6), (TrimSide.leftInUV, full * 5 / 6)] {
            var model = CadModel(format: .step)
            var face = CadFace(
                surface: try Analytic.sphere(zFrame, radius: r),
                loops: [[CadEdge(.xyzCurve(try meridian(a))), CadEdge(.xyzCurve(try meridian(b)), reversed: true)]], oriented: true)
            face.trimSide = side
            model.faces = [face]
            let mesh = Tessellator.tessellate(model, options: options(0.001))
            XCTAssertEqual(mesh.area, want, accuracy: 0.004 * want, "side: \(side)")
        }
    }

    func testHealingOrientsLooseFaces() throws {
        // A box given as six unoriented planes, some facing inwards.
        var model = CadModel(format: .iges)
        func quad(_ o: V3, _ x: V3, _ y: V3) throws -> CadFace {
            CadFace(surface: try Analytic.plane(origin: o, xDir: x, yDir: y, uRange: (0, 1), vRange: (0, 1)))
        }
        model.faces = [
            try quad(V3(0, 0, 0), V3(2, 0, 0), V3(0, 3, 0)),  // bottom, facing up (inwards)
            try quad(V3(0, 0, 4), V3(2, 0, 0), V3(0, 3, 0)),  // top, facing up
            try quad(V3(0, 0, 0), V3(2, 0, 0), V3(0, 0, 4)),
            try quad(V3(0, 3, 0), V3(2, 0, 0), V3(0, 0, 4)),
            try quad(V3(0, 0, 0), V3(0, 3, 0), V3(0, 0, 4)),
            try quad(V3(2, 0, 0), V3(0, 3, 0), V3(0, 0, 4)),
        ]
        let mesh = Tessellator.tessellate(model, options: options(0.01))
        XCTAssertEqual(mesh.signedVolume, 24, accuracy: 1e-9)
        XCTAssertEqual(mesh.sewnFraction, 1, accuracy: 1e-9)
        XCTAssertEqual(mesh.reversedFaces.count, 3)
    }
}

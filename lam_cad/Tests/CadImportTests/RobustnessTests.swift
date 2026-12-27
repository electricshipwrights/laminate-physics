import CLamBundleABI
import Foundation
import XCTest

#if canImport(Metal)
import Metal
#endif

@testable import CadImport
@testable import CadImportPlugin

/// Files here are hostile on purpose: cyclic references, counts and coordinates out of range,
/// compressed buffers that lie about their size. The readers run inside the host process, so
/// each of them has to end in a thrown error or a (possibly empty) model, never in a trap, a
/// stack overflow or an allocation sized by the file's say-so.
final class RobustnessTests: XCTestCase {
    private func fixture(_ name: String) throws -> [UInt8] {
        let dir = try XCTUnwrap(Bundle.module.url(forResource: "Fixtures", withExtension: nil))
        return [UInt8](try Data(contentsOf: dir.appendingPathComponent(name)))
    }

    /// Reads and meshes coarsely. Returns `nil` when the reader refused the file.
    @discardableResult
    private func survive(_ data: [UInt8], fileName: String? = nil, file: StaticString = #filePath, line: UInt = #line) -> (CadModel, CadTessellation)? {
        guard let model = try? CadImporter.read(data, fileName: fileName) else { return nil }
        var options = TessellationOptions()
        options.relativeTolerance = 5e-3
        options.maxTriangles = 20_000
        let mesh = Tessellator.tessellate(model, options: options)
        XCTAssertEqual(mesh.faceIndex.count, mesh.triangles.count, file: file, line: line)
        XCTAssertEqual(mesh.faceRanges.count, model.faces.count + model.meshes.count, file: file, line: line)
        XCTAssertEqual(mesh.faceRanges.reduce(0) { $0 + $1.count }, mesh.triangles.count, file: file, line: line)
        return (model, mesh)
    }

    // MARK: Face ranges

    private func assertRangesPartition(_ mesh: CadTessellation, file: StaticString = #filePath, line: UInt = #line) {
        var next = 0
        for (f, r) in mesh.faceRanges.enumerated() {
            XCTAssertEqual(r.lowerBound, next, "face \(f) does not start where face \(f - 1) ends", file: file, line: line)
            for k in r { XCTAssertEqual(Int(mesh.faceIndex[k]), f, file: file, line: line) }
            next = r.upperBound
        }
        XCTAssertEqual(next, mesh.triangles.count, file: file, line: line)
    }

    func testMeshObjectsAreFacesOfTheirOwn() throws {
        let model = try CadImporter.read(try fixture("meshbig.3dm"))
        XCTAssertTrue(model.faces.isEmpty)
        XCTAssertFalse(model.meshes.isEmpty)
        let mesh = Tessellator.tessellate(model)
        XCTAssertEqual(mesh.faceRanges.count, model.meshes.count)
        XCTAssertGreaterThan(mesh.triangles.count, 0)
        assertRangesPartition(mesh)
    }

    func testMirrorKeepsEachFaceInOneRange() throws {
        let model = try CadImporter.read(try fixture("cylinder.3dm"))
        var options = TessellationOptions()
        options.relativeTolerance = 1e-3
        let plain = Tessellator.tessellate(model, options: options)
        options.mirrorY = true
        let mirrored = Tessellator.tessellate(model, options: options)
        XCTAssertEqual(mirrored.triangles.count, 2 * plain.triangles.count)
        XCTAssertEqual(mirrored.faceRanges.count, plain.faceRanges.count)
        XCTAssertEqual(mirrored.area / plain.area, 2, accuracy: 1e-9)
        assertRangesPartition(mirrored)
        for r in mirrored.faceRanges {
            // A face's own triangles, then their images across y = 0 with the winding reversed.
            let half = r.count / 2
            XCTAssertEqual(r.count, 2 * half)
            for k in 0..<half {
                let t = mirrored.triangles[r.lowerBound + k], m = mirrored.triangles[r.lowerBound + half + k]
                XCTAssertEqual(m, Triangle(V3(t.a.x, -t.a.y, t.a.z), V3(t.c.x, -t.c.y, t.c.z), V3(t.b.x, -t.b.y, t.b.z)))
            }
        }
    }

    func testDuplicateFacesAreDroppedOnce() throws {
        var model = try CadImporter.read(try fixture("patch_brep.3dm"))
        let single = Tessellator.tessellate(model)
        let n = model.faces.count
        model.faces += model.faces
        let doubled = Tessellator.tessellate(model)
        XCTAssertEqual(doubled.area / single.area, 1, accuracy: 1e-9)
        XCTAssertTrue(doubled.warnings.contains { $0.hasPrefix("dropped \(n) duplicate face") }, "\(doubled.warnings)")
        assertRangesPartition(doubled)
    }

    func testVolumeOfASmallBodyFarFromTheOrigin() throws {
        // A unit cube a hundred thousand kilometres out. Summed about the origin, the terms are
        // of the order of 1e24 and their sum of the order of 1: nothing would be left of it.
        let o = V3(1e8, -2e8, 3e8)
        func p(_ x: Double, _ y: Double, _ z: Double) -> V3 { o + V3(x, y, z) }
        let quads: [(V3, V3, V3, V3)] = [
            (p(0, 0, 0), p(0, 1, 0), p(1, 1, 0), p(1, 0, 0)), (p(0, 0, 1), p(1, 0, 1), p(1, 1, 1), p(0, 1, 1)),
            (p(0, 0, 0), p(1, 0, 0), p(1, 0, 1), p(0, 0, 1)), (p(0, 1, 0), p(0, 1, 1), p(1, 1, 1), p(1, 1, 0)),
            (p(0, 0, 0), p(0, 0, 1), p(0, 1, 1), p(0, 1, 0)), (p(1, 0, 0), p(1, 1, 0), p(1, 1, 1), p(1, 0, 1)),
        ]
        var model = CadModel(format: .rhino3dm)
        model.add(CadMesh(triangles: quads.flatMap { [Triangle($0.0, $0.1, $0.2), Triangle($0.0, $0.2, $0.3)] }, body: 0))
        let mesh = Tessellator.tessellate(model)
        XCTAssertEqual(mesh.signedVolume, 1, accuracy: 1e-6)
        XCTAssertEqual(mesh.area, 6, accuracy: 1e-6)
        assertRangesPartition(mesh)
    }

    // MARK: STEP

    private func step(_ data: String) -> [UInt8] {
        Array("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n\(data)\nENDSEC;\nEND-ISO-10303-21;\n".utf8)
    }

    func testStepWrappersThatWrapThemselves() throws {
        let file = step(
            """
            #1=ORIENTED_FACE('',*,#1,.T.);
            #2=CLOSED_SHELL('',(#1));
            #3=MANIFOLD_SOLID_BREP('',#2);
            #4=ORIENTED_CLOSED_SHELL('',*,#4,.T.);
            #5=MANIFOLD_SOLID_BREP('',#4);
            #6=ORIENTED_FACE('',*,#7,.T.);
            #7=ORIENTED_FACE('',*,#6,.F.);
            #8=OPEN_SHELL('',(#6,#7));
            """)
        let model = try CadImporter.read(file)
        XCTAssertTrue(model.faces.isEmpty)
    }

    func testStepNumbersOutOfRange() throws {
        let text = String(decoding: try fixture("boxhole.step"), as: UTF8.self)
        // 1E999 is not a number at all, 1E200 squares to infinity, 1E120 is past the size limit.
        for bad in ["1E999", "-1E999", "1E200", "1E120", "9223372036854775807"] {
            let hostile = text.replacingOccurrences(of: "CARTESIAN_POINT('',(", with: "CARTESIAN_POINT('',(\(bad),")
            XCTAssertNotEqual(hostile, text)
            survive(Array(hostile.utf8))
            let radius = text.replacingOccurrences(of: "CYLINDRICAL_SURFACE('',", with: "CYLINDRICAL_SURFACE('',#999999,\(bad),")
            survive(Array(radius.utf8))
        }
        // A degree no curve has, where the knot count would overflow.
        let degree = step(
            """
            #1=CARTESIAN_POINT('',(0.,0.,0.));
            #2=CARTESIAN_POINT('',(1.,0.,0.));
            #3=B_SPLINE_CURVE_WITH_KNOTS('',9223372036854775807,(#1,#2),.UNSPECIFIED.,.F.,.F.,(2,2),(0.,1.),.UNSPECIFIED.);
            #4=QUASI_UNIFORM_CURVE('',9223372036854775807,(#1,#2),.UNSPECIFIED.,.F.,.F.);
            #5=VERTEX_POINT('',#1);
            #6=VERTEX_POINT('',#2);
            #7=EDGE_CURVE('',#5,#6,#3,.T.);
            #8=EDGE_CURVE('',#5,#6,#4,.T.);
            #9=ORIENTED_EDGE('',*,*,#7,.T.);
            #10=ORIENTED_EDGE('',*,*,#8,.T.);
            #11=EDGE_LOOP('',(#9,#10));
            #12=FACE_BOUND('',#11,.T.);
            #13=AXIS2_PLACEMENT_3D('',#1,$,$);
            #14=PLANE('',#13);
            #15=ADVANCED_FACE('',(#12),#14,.T.);
            """)
        survive(degree)
    }

    func testStepBoundaryFarBeyondTheModel() throws {
        // One vertex of a 30 mm box moved four million kilometres away (found by the damaged-file
        // test below). The faces at that vertex stretch out to it, and matching their boundaries
        // at the spacing the box's own tolerance asks for would take millions of probe points.
        let text = String(decoding: try fixture("boxhole.step"), as: UTF8.self)
        let far = text.replacingOccurrences(of: "#410 = CARTESIAN_POINT('',(8.,10.,-5.));", with: "#410 = CARTESIAN_POINT('',(8.,4294967296.5,-5.));")
        XCTAssertNotEqual(far, text)
        let started = Date()
        let (model, mesh) = try XCTUnwrap(survive(Array(far.utf8)))
        XCTAssertLessThan(Date().timeIntervalSince(started), 30)
        XCTAssertFalse(model.faces.isEmpty)
        XCTAssertGreaterThan(mesh.bounds.hi.y, 1e9)
    }

    func testStepControlNetWithRowsOfDifferentLength() throws {
        // Ten thousand points in the first row, then a hundred thousand empty rows: the product
        // is a billion control points that the file does not have.
        let first = [String](repeating: "#1", count: 10_000).joined(separator: ",")
        let empty = [String](repeating: "()", count: 100_000).joined(separator: ",")
        let file = step(
            """
            #1=CARTESIAN_POINT('',(0.,0.,0.));
            #2=B_SPLINE_SURFACE_WITH_KNOTS('',1,1,((\(first)),\(empty)),.UNSPECIFIED.,.F.,.F.,.F.,(2,2),(2,2),(0.,1.),(0.,1.),.UNSPECIFIED.);
            #3=ADVANCED_FACE('',(),#2,.T.);
            #4=OPEN_SHELL('',(#3));
            #5=SHELL_BASED_SURFACE_MODEL('',(#4));
            """)
        let started = Date()
        let model = try CadImporter.read(file)
        XCTAssertLessThan(Date().timeIntervalSince(started), 30)
        XCTAssertTrue(model.faces.isEmpty)
        XCTAssertTrue((Array(model.skipped.keys) + model.warnings).contains { $0.contains("not rectangular") }, "\(model.skipped) \(model.warnings)")
    }

    func testWeightsOutOfRangeAreRefused() throws {
        let line = [V3(0, 0, 0), V3(1, 0, 0), V3(2, 1, 0)]
        let net = [V3(0, 0, 0), V3(0, 1, 0), V3(1, 0, 0), V3(1, 1, 0)]
        // Too large overflows the weighted sum; too small vanishes from the divisor.
        for w in [1e300, 1e-300, 1e101, 1e-101, Double.infinity, .nan, 0, -1] {
            XCTAssertThrowsError(try NurbsCurve(degree: 2, knots: [0, 0, 0, 1, 1, 1], ctrl: line, weights: [1, w, 1]), "\(w)")
            XCTAssertThrowsError(
                try NurbsSurface(degU: 1, degV: 1, knotsU: [0, 0, 1, 1], knotsV: [0, 0, 1, 1], nu: 2, nv: 2, ctrl: net, weights: [1, w, 1, 1]), "\(w)")
        }
        let curve = try NurbsCurve(degree: 2, knots: [0, 0, 0, 1, 1, 1], ctrl: line, weights: [1e-100, 1, 1e100])
        XCTAssertTrue(curve.evaluate(0.5).isWithin(10))
        // Wrapping a parameter whose distance from the interval is itself out of range.
        XCTAssertTrue(wrapPeriodic(1.7e308, -1e308, 0).isFinite)
        XCTAssertEqual(wrapPeriodic(7, 0, 2), 1)
    }

    func testStepSharedCompositeCurveIsBounded() throws {
        // Twelve levels of a composite curve that lists the level below ten times: 10^12 pieces.
        var lines = [
            "#1=CARTESIAN_POINT('',(0.,0.,0.));", "#2=DIRECTION('',(1.,0.,0.));", "#3=VECTOR('',#2,1.);", "#4=LINE('',#1,#3);",
            "#5=CARTESIAN_POINT('',(1.,0.,0.));", "#6=VERTEX_POINT('',#1);", "#7=VERTEX_POINT('',#5);",
        ]
        var below = 4
        var id = 100
        for _ in 0..<12 {
            lines.append("#\(id)=COMPOSITE_CURVE_SEGMENT(.CONTINUOUS.,.T.,#\(below));")
            lines.append("#\(id + 1)=COMPOSITE_CURVE('',(\([String](repeating: "#\(id)", count: 10).joined(separator: ","))),.F.);")
            below = id + 1
            id += 2
        }
        lines += [
            "#50=EDGE_CURVE('',#6,#7,#\(below),.T.);", "#51=ORIENTED_EDGE('',*,*,#50,.T.);", "#52=EDGE_LOOP('',(#51));", "#53=FACE_BOUND('',#52,.T.);",
            "#54=AXIS2_PLACEMENT_3D('',#1,$,$);", "#55=PLANE('',#54);", "#56=ADVANCED_FACE('',(#53),#55,.T.);",
        ]
        let started = Date()
        let model = try CadImporter.read(step(lines.joined(separator: "\n")))
        XCTAssertLessThan(Date().timeIntervalSince(started), 20)
        XCTAssertTrue(model.skipped.keys.contains { $0.contains("pieces") }, "\(model.skipped)")
    }

    func testStepSharedComponentsAreBounded() throws {
        // Forty assembly levels, each placing the level below twice: 2^40 placements.
        var lines = ["#1=CARTESIAN_POINT('',(0.,0.,0.));", "#2=AXIS2_PLACEMENT_3D('',#1,$,$);"]
        let levels = 40
        for k in 0..<levels {
            let rep = 100 + 10 * k
            if k + 1 < levels {
                lines.append("#\(rep + 1)=REPRESENTATION_MAP(#2,#\(rep + 10));")
                lines.append("#\(rep + 2)=MAPPED_ITEM('',#\(rep + 1),#2);")
                lines.append("#\(rep + 3)=MAPPED_ITEM('',#\(rep + 1),#2);")
                lines.append("#\(rep)=SHAPE_REPRESENTATION('',(#2,#\(rep + 2),#\(rep + 3)),$);")
            } else {
                lines.append("#\(rep)=SHAPE_REPRESENTATION('',(#2),$);")
            }
        }
        let started = Date()
        let model = try CadImporter.read(step(lines.joined(separator: "\n")))
        XCTAssertLessThan(Date().timeIntervalSince(started), 60)
        XCTAssertTrue(model.skipped.keys.contains { $0.contains("placement beyond the limit") }, "\(model.skipped)")
    }

    // MARK: IGES

    private struct IgesEntity {
        var type: Int
        var params: String
        var form = 0
        var matrix = 0
        var status = "00000000"
        var paramLines: Int? = nil
    }

    /// A fixed-column IGES file. Entity `i` (from zero) has directory pointer `2 i + 1`.
    private func iges(_ entities: [IgesEntity], global: String? = nil) -> [UInt8] {
        func line(_ text: String, _ section: String, _ sequence: Int) -> String {
            text.padding(toLength: 72, withPad: " ", startingAt: 0) + section + String(format: "%7d", sequence) + "\n"
        }
        func field(_ v: Int) -> String { String(format: "%8d", v) }
        var out = line("hostile input for the reader tests", "S", 1)
        out += line(global ?? "1H,,1H;,4Htest,4Htest,4Htest,4Htest,32,38,6,308,15,4Htest,1.0,2,2HMM,1,0.01,", "G", 1)
        out += line("15H20200101.000000,1E-6,100.0,,,11,0,;", "G", 2)
        var parameters: [String] = []
        var directory = ""
        for (i, e) in entities.enumerated() {
            let first = parameters.count + 1
            var rest = Substring("\(e.type),\(e.params);")
            var count = 0
            while !rest.isEmpty {
                parameters.append(String(rest.prefix(64)).padding(toLength: 64, withPad: " ", startingAt: 0) + " " + String(format: "%7d", 2 * i + 1))
                rest = rest.dropFirst(64)
                count += 1
            }
            directory += line(field(e.type) + field(first) + field(0) + field(0) + field(0) + field(0) + field(e.matrix) + field(0) + e.status, "D", 2 * i + 1)
            directory += line(
                field(e.type) + field(0) + field(0) + field(e.paramLines ?? count) + field(e.form) + String(repeating: " ", count: 24) + field(0),
                "D", 2 * i + 2)
        }
        out += directory
        for (k, p) in parameters.enumerated() { out += line(p, "P", k + 1) }
        out += line("S      1G      2D\(String(format: "%7d", 2 * entities.count))P\(String(format: "%7d", parameters.count))", "T", 1)
        return Array(out.utf8)
    }

    /// The unit square in the plane z = 0 as a bilinear B-spline surface.
    private let unitPatch = "1,1,1,1,0,0,1,0,0,0.,0.,1.,1.,0.,0.,1.,1.,1.,1.,1.,1.,0.,0.,0.,1.,0.,0.,0.,1.,0.,1.,1.,0.,0.,1.,0.,1."

    func testIgesEntityMatrixMovesTheFace() throws {
        // A trimmed surface (144) whose own directory entry points at a translation (124).
        let moved = iges([
            IgesEntity(type: 128, params: unitPatch, status: "00010000"),
            IgesEntity(type: 124, params: "1.,0.,0.,10.,0.,1.,0.,20.,0.,0.,1.,30."),
            IgesEntity(type: 144, params: "1,0,0,0", matrix: 3),
        ])
        XCTAssertEqual(CadImporter.detectFormat(moved), .iges)
        let (model, mesh) = try XCTUnwrap(survive(moved))
        XCTAssertEqual(model.faces.count, 1)
        XCTAssertEqual(mesh.area, 1, accuracy: 1e-9)
        XCTAssertLessThan(length(mesh.bounds.lo - V3(10, 20, 30)), 1e-9)
        XCTAssertLessThan(length(mesh.bounds.hi - V3(11, 21, 30)), 1e-9)

        // A bare surface carries its own matrix once, not twice.
        let bare = iges([IgesEntity(type: 124, params: "1.,0.,0.,10.,0.,1.,0.,20.,0.,0.,1.,30."), IgesEntity(type: 128, params: unitPatch, matrix: 1)])
        let (_, bareMesh) = try XCTUnwrap(survive(bare))
        XCTAssertLessThan(length(bareMesh.bounds.lo - V3(10, 20, 30)), 1e-9)
    }

    func testIgesHiddenAndSubfigureGeometryIsLeftOut() throws {
        let blanked = try CadImporter.read(iges([IgesEntity(type: 128, params: unitPatch, status: "01000000"), IgesEntity(type: 128, params: unitPatch)]))
        XCTAssertEqual(blanked.faces.count, 1)
        XCTAssertTrue(blanked.warnings.contains { $0.contains("blanked") }, "\(blanked.warnings)")

        // The patch belongs to a subfigure definition (308); only an instance (408) would place it.
        let block = try CadImporter.read(
            iges([
                IgesEntity(type: 128, params: unitPatch, status: "00010000"), IgesEntity(type: 308, params: "0,4Hpart,1,1", status: "00000200"),
                IgesEntity(type: 408, params: "3,5.,0.,0.,1."),
            ]))
        XCTAssertTrue(block.faces.isEmpty)
        XCTAssertTrue(block.skipped.keys.contains { $0.contains("subfigure definition") }, "\(block.skipped)")
        XCTAssertTrue(block.skipped.keys.contains { $0.contains("subfigure instance") }, "\(block.skipped)")
    }

    func testIgesCountsAndPointersOutOfRange() throws {
        let line = "0.,0.,0.,1.,0.,0."
        let cases: [[IgesEntity]] = [
            // Composite curve with a negative member count, used as an axis and a profile.
            [IgesEntity(type: 102, params: "-5,1,3"), IgesEntity(type: 120, params: "1,1,0.,6.")],
            // A count and pointers far outside the range of an integer.
            [IgesEntity(type: 102, params: "1E300,1E300"), IgesEntity(type: 120, params: "1E300,-1E300,0.,6.")],
            [IgesEntity(type: 144, params: "1E300,1E300,1E300,1E300")],
            [IgesEntity(type: 144, params: "3,1,-7,1E19"), IgesEntity(type: 128, params: unitPatch)],
            // B-spline curve and surface with absurd sizes.
            [IgesEntity(type: 126, params: "1E300,1,0,0,0,0,0.,0.,1.,1.,1.,1.,\(line),0.,1."), IgesEntity(type: 110, params: line), IgesEntity(type: 120, params: "3,1,0.,6.")],
            [IgesEntity(type: 128, params: "1E300,1E300,1E300,1E300,0,0,1,0,0,0.,0.,1.,1.")],
            [IgesEntity(type: 128, params: "268435456,268435456,1,1,0,0,1,0,0,0.,0.,1.,1.")],
            // Copious data with a negative point count.
            [IgesEntity(type: 106, params: "2,-3,0.,0.,0."), IgesEntity(type: 110, params: line), IgesEntity(type: 120, params: "3,1,0.,6.")],
            // Boundary (141) whose counts would walk the cursor backwards.
            [
                IgesEntity(type: 128, params: unitPatch), IgesEntity(type: 110, params: line),
                IgesEntity(type: 141, params: "0,0,1,3,3,1,-9,3,1,-9,3,1,-2"), IgesEntity(type: 143, params: "1,1,1,5"),
                IgesEntity(type: 143, params: "1,1,-4,5"),
            ],
            // Loop (508) and face (510) with negative counts.
            [
                IgesEntity(type: 128, params: unitPatch), IgesEntity(type: 110, params: line), IgesEntity(type: 502, params: "2,\(line)"),
                IgesEntity(type: 504, params: "1,3,5,1,5,2"), IgesEntity(type: 508, params: "3,0,7,1,1,-7,0,7,1,1,-7,0,7,1,1,-1"),
                IgesEntity(type: 510, params: "1,1,0,9"), IgesEntity(type: 510, params: "1,-2,0,9"), IgesEntity(type: 508, params: "-3,0,7,1,1,0"),
                IgesEntity(type: 514, params: "-1,11,1"), IgesEntity(type: 514, params: "2,11,1,13,0"), IgesEntity(type: 186, params: "19,1,-3"),
                IgesEntity(type: 186, params: "17,1,1,19,0"),
            ],
            // A Hollerith length with more digits than an integer holds.
            [IgesEntity(type: 308, params: "0,999999999999999999999999999999Hx,1,3"), IgesEntity(type: 128, params: unitPatch)],
            // A directory entry that claims a hundred million parameter lines.
            [IgesEntity(type: 128, params: unitPatch, paramLines: 99_999_999), IgesEntity(type: 128, params: unitPatch, paramLines: -5)],
            // Revolution about an axis whose ends are too far apart to subtract.
            [IgesEntity(type: 110, params: "-1E300,0.,0.,1E300,0.,0."), IgesEntity(type: 110, params: line), IgesEntity(type: 120, params: "1,3,1.,2.")],
        ]
        for (i, entities) in cases.enumerated() {
            let file = iges(entities)
            XCTAssertEqual(CadImporter.detectFormat(file), .iges, "case \(i)")
            survive(file)
        }
        survive(iges([IgesEntity(type: 128, params: unitPatch)], global: "1H,,1H;,99999999999999999999999999Hx,,,,,,,,,,1E300,1E300,2HMM,"))
    }

    func testIgesSharedCompositeCurveIsBounded() throws {
        // A composite curve that lists itself eight times, eight levels deep: 8^8 evaluations.
        let file = iges([IgesEntity(type: 102, params: "8,1,1,1,1,1,1,1,1"), IgesEntity(type: 120, params: "1,1,0.,6.")])
        let started = Date()
        let model = try CadImporter.read(file)
        XCTAssertLessThan(Date().timeIntervalSince(started), 20)
        XCTAssertTrue(model.skipped.keys.contains { $0.contains("limit of curve evaluations") }, "\(model.skipped)")
    }

    func testTextThatOnlyLooksLikeIgesIsUnrecognized() throws {
        let prose = Array((String(repeating: "x", count: 72) + "Something else entirely\n").utf8)
        XCTAssertNil(CadImporter.detectFormat(prose))
        // A line that ends at the section letter, or has it followed by blanks only, has no sequence number.
        XCTAssertNil(CadImporter.detectFormat(Array((String(repeating: "x", count: 72) + "S\nmore\n").utf8)))
        XCTAssertNil(CadImporter.detectFormat(Array((String(repeating: "x", count: 72) + "S       \nmore\n").utf8)))
        XCTAssertEqual(CadImporter.detectFormat(Array((String(repeating: " ", count: 72) + "S      1\n").utf8)), .iges)
        XCTAssertThrowsError(try CadImporter.read(prose)) { error in
            guard case CadError.unsupportedFormat = error else { return XCTFail("\(error)") }
        }
    }

    // MARK: 3DM

    private struct Blob {
        var bytes: [UInt8] = []
        mutating func u8(_ v: UInt8) { bytes.append(v) }
        mutating func u32(_ v: UInt32) { for k in 0..<4 { bytes.append(UInt8(truncatingIfNeeded: v >> UInt32(8 * k))) } }
        mutating func i32(_ v: Int32) { u32(UInt32(bitPattern: v)) }
        mutating func u64(_ v: UInt64) { for k in 0..<8 { bytes.append(UInt8(truncatingIfNeeded: v >> UInt64(8 * k))) } }
        mutating func f64(_ v: Double) { u64(v.bitPattern) }
        mutating func uuid(_ id: Rhino3dmUuid) {
            u64(id.lo)
            u64(id.hi)
        }
        mutating func zeros(_ n: Int) { bytes.append(contentsOf: [UInt8](repeating: 0, count: n)) }
        mutating func raw(_ b: [UInt8]) { bytes.append(contentsOf: b) }
    }

    private enum Rhino {
        static let definition = Rhino3dmUuid("26F8BFF6-2618-417f-A158-153D64A94989")
        static let instance = Rhino3dmUuid("F9CFB638-B9D4-4340-87E3-C56E7865D96A")
        static let plane = Rhino3dmUuid("4ED7D4DF-E947-11d3-BFE5-0010830122F0")
        static let polyCurve = Rhino3dmUuid("4ED7D4E0-E947-11d3-BFE5-0010830122F0")
        static let lineCurve = Rhino3dmUuid("4ED7D4DB-E947-11d3-BFE5-0010830122F0")
        static let extrusion = Rhino3dmUuid("36F53175-72B8-4d47-BF1F-B4E6FC24F4B9")
        static let revolution = Rhino3dmUuid("A16220D3-163B-11d4-8000-0010830122F0")
    }

    /// A chunk of a version 2 archive: typecode, 32-bit length, body.
    private func chunk(_ code: UInt32, _ body: [UInt8]) -> [UInt8] {
        var b = Blob()
        b.u32(code)
        b.u32(UInt32(body.count))
        b.raw(body)
        return b.bytes
    }

    private func shortChunk(_ code: UInt32, _ value: Int32) -> [UInt8] {
        var b = Blob()
        b.u32(code)
        b.i32(value)
        return b.bytes
    }

    private func object(_ classId: Rhino3dmUuid, _ data: [UInt8]) -> [UInt8] {
        var id = Blob()
        id.uuid(classId)
        return chunk(Rhino3dmCode.classChunk, chunk(Rhino3dmCode.classUuid, id.bytes) + chunk(Rhino3dmCode.classData, data))
    }

    /// An object-table record: type, the object, version 1 attributes, end mark.
    private func record(type: Int32, _ classId: Rhino3dmUuid, _ data: [UInt8], id: Rhino3dmUuid, mode: UInt8 = 0) -> [UInt8] {
        var a = Blob()
        a.u8(0x10)
        a.uuid(id)
        a.i32(0)
        a.zeros(32)
        a.u8(mode)
        a.zeros(3)
        a.u32(0)
        a.u32(0)
        return chunk(
            Rhino3dmCode.objectRecord,
            shortChunk(Rhino3dmCode.objectType, type) + object(classId, data) + chunk(Rhino3dmCode.objectAttributes, a.bytes)
                + shortChunk(Rhino3dmCode.objectEnd, 0))
    }

    private func archive(definitions: [(Rhino3dmUuid, [Rhino3dmUuid])] = [], records: [[UInt8]]) -> [UInt8] {
        var out = Array(("3D Geometry File Format " + String(repeating: " ", count: 7) + "2").utf8)
        var table: [UInt8] = []
        for (id, members) in definitions {
            var d = Blob()
            d.u8(0x10)
            d.uuid(id)
            d.i32(Int32(members.count))
            for m in members { d.uuid(m) }
            table += chunk(Rhino3dmCode.instanceDefinitionRecord, object(Rhino.definition, d.bytes))
        }
        out += chunk(Rhino3dmCode.instanceDefinitionTable, table + shortChunk(Rhino3dmCode.endOfTable, 0))
        out += chunk(Rhino3dmCode.objectTable, records.joined() + shortChunk(Rhino3dmCode.endOfTable, 0))
        out += chunk(Rhino3dmCode.endOfFile, [])
        return out
    }

    private func id(_ n: Int) -> Rhino3dmUuid { Rhino3dmUuid(lo: UInt64(n + 1), hi: 0xCAD0_0000_0000_0000) }

    private func planeRecord(_ id: Rhino3dmUuid, mode: UInt8 = 0) -> [UInt8] {
        var p = Blob()
        p.u8(0x10)
        for v in [0.0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1] { p.f64(v) }
        p.zeros(32)
        for v in [0.0, 1, 0, 1] { p.f64(v) }
        return record(type: 0x8, Rhino.plane, p.bytes, id: id, mode: mode)
    }

    private func instanceRecord(_ id: Rhino3dmUuid, of definition: Rhino3dmUuid, mode: UInt8 = 0, matrix: [Double]? = nil) -> [UInt8] {
        var p = Blob()
        p.u8(0x10)
        p.uuid(definition)
        for v in matrix ?? [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] { p.f64(v) }
        return record(type: 0x1000, Rhino.instance, p.bytes, id: id, mode: mode)
    }

    func testRhinoRevolutionKeepsItsParameterDomain() throws {
        // A quarter cylinder of radius 2 and height 3 whose angular parameter runs over 10...30,
        // as version 2 of the class stores it, and the same with the parameters transposed.
        for transposed in [false, true] {
            var line = Blob()
            line.u8(0x10)
            for v in [2.0, 0, 0, 2, 0, 3, 0, 1] { line.f64(v) }
            line.i32(3)
            var rev = Blob()
            rev.u8(0x20)
            for v in [0.0, 0, 0, 0, 0, 1, 0, Double.pi / 2, 10, 30] { rev.f64(v) }
            rev.zeros(48)
            rev.i32(transposed ? 1 : 0)
            rev.u8(1)
            rev.raw(object(Rhino.lineCurve, line.bytes))
            let (model, mesh) = try XCTUnwrap(survive(archive(records: [record(type: 0x8, Rhino.revolution, rev.bytes, id: id(1))])))
            let surface = try XCTUnwrap(model.faces.first).surface
            let angular = transposed ? surface.domainV : surface.domainU
            XCTAssertEqual(angular.0, 10, accuracy: 1e-12)
            XCTAssertEqual(angular.1, 30, accuracy: 1e-12)
            let mid = transposed ? surface.evaluate(0.5, 20) : surface.evaluate(20, 0.5)
            XCTAssertLessThan(length(mid - V3(2.0.squareRoot(), 2.0.squareRoot(), 1.5)), 1e-12)
            // Meshed coarsely (see `survive`), so the chords fall a little short of the arc.
            XCTAssertEqual(mesh.area / (3 * Double.pi), 1, accuracy: 1e-2)
        }
    }

    func testRhinoBlockInsideItself() throws {
        // The block holds a plane and an instance of the block.
        let file = archive(
            definitions: [(id(100), [id(1), id(2)])],
            records: [planeRecord(id(1), mode: 3), instanceRecord(id(2), of: id(100), mode: 3), instanceRecord(id(3), of: id(100))])
        let (model, mesh) = try XCTUnwrap(survive(file))
        XCTAssertEqual(model.faces.count, 1)
        XCTAssertEqual(mesh.area, 1, accuracy: 1e-9)
        XCTAssertEqual(mesh.bounds.lo.x, 1, accuracy: 1e-12)
        XCTAssertTrue(model.skipped.keys.contains { $0.contains("inside its own definition") }, "\(model.skipped)")
    }

    func testRhinoSharedBlocksAreBounded() throws {
        // Thirty levels of a block that holds the block below twice: 2^30 planes.
        let levels = 30
        var definitions: [(Rhino3dmUuid, [Rhino3dmUuid])] = []
        var records = [planeRecord(id(1), mode: 3), instanceRecord(id(2), of: id(1000))]
        for k in 0..<levels {
            let a = id(10 + 2 * k), b = id(11 + 2 * k)
            if k + 1 < levels {
                definitions.append((id(1000 + k), [a, b]))
                records.append(instanceRecord(a, of: id(1000 + k + 1), mode: 3))
                records.append(instanceRecord(b, of: id(1000 + k + 1), mode: 3))
            } else {
                definitions.append((id(1000 + k), [id(1)]))
            }
        }
        let started = Date()
        let model = try CadImporter.read(archive(definitions: definitions, records: records))
        XCTAssertLessThan(Date().timeIntervalSince(started), 60)
        XCTAssertLessThanOrEqual(model.faces.count, CadModel.maxFaces)
        XCTAssertTrue(model.skipped.keys.contains { $0.contains("instance beyond the limit") }, "\(model.skipped)")
    }

    func testRhinoInstanceTransformThatIsNotFinite() throws {
        let file = archive(
            definitions: [(id(100), [id(1)])],
            records: [
                planeRecord(id(1), mode: 3), instanceRecord(id(2), of: id(100), matrix: [.nan, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
                instanceRecord(id(3), of: id(100), matrix: [1e200, 0, 0, 1e200, 0, 1e200, 0, 0, 0, 0, 1e200, 0, 0, 0, 0, 1]),
                instanceRecord(id(4), of: id(100), matrix: [1e60, 0, 0, 0, 0, 1e60, 0, 0, 0, 0, 1e60, 0, 0, 0, 0, 1]),
            ])
        survive(file)
    }

    func testRhinoCurvesNestedThousandsDeep() throws {
        // A polycurve of one segment, which is a polycurve of one segment, and so on. Each level
        // adds a fixed prefix in front of everything below it, so the sizes follow from the depth.
        let levels = 5000
        var line = Blob()
        line.u8(0x10)
        for v in [0.0, 0, 0, 1, 0, 0, 0, 1] { line.f64(v) }
        line.i32(3)
        let innermost = object(Rhino.lineCurve, line.bytes)
        let perLevel = 8 + 24 + 8 + 81
        var nested = Blob()
        for k in stride(from: levels, to: 0, by: -1) {
            let size = innermost.count + perLevel * k
            nested.u32(Rhino3dmCode.classChunk)
            nested.u32(UInt32(size - 8))
            nested.u32(Rhino3dmCode.classUuid)
            nested.u32(16)
            nested.uuid(Rhino.polyCurve)
            nested.u32(Rhino3dmCode.classData)
            nested.u32(UInt32(size - 40))
            nested.u8(0x10)
            nested.i32(1)
            nested.zeros(56)
            nested.i32(2)
            nested.f64(0)
            nested.f64(1)
        }
        nested.raw(innermost)
        var x = Blob()
        x.i32(1)
        x.i32(0)
        x.raw(nested.bytes)
        x.zeros(160)
        let file = archive(records: [record(type: 0x4000_0000, Rhino.extrusion, chunk(Rhino3dmCode.anonymous, x.bytes), id: id(1))])
        let model = try CadImporter.read(file)
        XCTAssertTrue(model.faces.isEmpty)
        XCTAssertTrue(model.skipped.keys.contains { $0.contains("nested more than") }, "\(model.skipped)")
    }

    // MARK: zlib

    func testInflateRefusesWhatItCannotBelieve() throws {
        let stream = [UInt8](try XCTUnwrap(Data(base64Encoded: "eNrLSM3JyVfIQCcBaAMIsQ==")))
        let expected = Array("hello hello hello hello".utf8)
        XCTAssertEqual(try Inflate.zlib(stream, 0..<stream.count, expectedSize: expected.count), expected)
        // More output than this many bytes of DEFLATE can produce: refused before any is set aside.
        XCTAssertThrowsError(try Inflate.zlib(stream, 0..<stream.count, expectedSize: 1 << 29))
        XCTAssertThrowsError(try Inflate.zlib(stream, 0..<stream.count, expectedSize: Int.max))
        XCTAssertThrowsError(try Inflate.zlib(stream, 0..<stream.count, expectedSize: -1))
        // Smaller than the stream really is: stops at the declared size.
        XCTAssertThrowsError(try Inflate.zlib(stream, 0..<stream.count, expectedSize: 4))
        // The right bytes with the wrong checksum.
        var damaged = stream
        damaged[damaged.count - 1] ^= 0x40
        XCTAssertThrowsError(try Inflate.zlib(damaged, 0..<damaged.count, expectedSize: expected.count))
        // A stored block longer than declared, and a window size no zlib stream may ask for.
        let stored: [UInt8] = [0x78, 0x01, 0x01, 0x05, 0x00, 0xFA, 0xFF, 1, 2, 3, 4, 5, 0, 0, 0, 0]
        XCTAssertThrowsError(try Inflate.zlib(stored, 0..<stored.count, expectedSize: 3))
        XCTAssertThrowsError(try Inflate.zlib([0x88, 0x1C] + stream.dropFirst(2), 0..<stream.count, expectedSize: expected.count))
        XCTAssertEqual(Inflate.adler32(Array("Wikipedia".utf8)), 0x11E6_0398)
    }

    // MARK: Ear clipping

    private func clippedArea(_ points: [V2], outer: [Int], holes: [[Int]]) -> (area: Double, complete: Bool) {
        let (triangles, complete) = EarClip.triangulate(points: points, outer: outer, holes: holes)
        var area = 0.0
        for k in stride(from: 0, to: triangles.count, by: 3) {
            let a = points[Int(triangles[k])], b = points[Int(triangles[k + 1])], c = points[Int(triangles[k + 2])]
            area += 0.5 * ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y))
        }
        return (area, complete)
    }

    func testHoleThatTouchesTheOuterRing() throws {
        // The hole's leftmost vertex is a corner of the square.
        let touching = [V2(0, 0), V2(4, 0), V2(4, 4), V2(0, 4), V2(0, 0), V2(2, 1), V2(1, 2)]
        let plain = clippedArea(touching, outer: [0, 1, 2, 3], holes: [[4, 5, 6]])
        XCTAssertEqual(plain.area, 14.5, accuracy: 1e-12)
        // The same with a zero-width spike on the outer ring at that corner, and a second hole
        // that touches the first: every vertex removed there is a neighbour of the bridge.
        let spiked = [V2(0, 0), V2(4, 0), V2(4, 4), V2(0, 4), V2(-1, 2), V2(0, 4), V2(0, 0), V2(2, 1), V2(1, 2), V2(2, 1), V2(3, 1), V2(3, 3)]
        let both = clippedArea(spiked, outer: [0, 1, 2, 3, 4, 5], holes: [[6, 7, 8], [9, 10, 11]])
        XCTAssertGreaterThan(both.area, 10)
        XCTAssertLessThan(both.area, 16.5)
        let corner = [V2(0, 0), V2(-1, 0), V2(0, 0), V2(4, 0), V2(4, 4), V2(0, 4), V2(0, 0), V2(2, 1), V2(1, 2)]
        let spike = clippedArea(corner, outer: [0, 1, 2, 3, 4, 5], holes: [[6, 7, 8]])
        XCTAssertEqual(spike.area, 14.5, accuracy: 1e-9)
    }

    // MARK: Plugin

    private func call(
        _ kernel: UInt32, file: [UInt8], dims extra: [Int32] = [], buffers: [UnsafeMutableRawPointer?] = [], out: UnsafeMutableRawPointer,
        tol: Double = 0, relTol: Double = 1e-3, maxEdge: Double = 0, flags: Int32 = 0
    ) throws -> Int32 {
        let callC = try XCTUnwrap(try XCTUnwrap(lamBundleDescriptor()).pointee.call_c)
        let values = [tol, relTol, maxEdge]
        var flags = flags
        var fault: UInt32 = 99
        let dims = [Int32(file.count)] + extra
        return file.withUnsafeBytes { bytes in
            values.withUnsafeBufferPointer { v in
                withUnsafePointer(to: &flags) { f in
                    let inVals: [UnsafeRawPointer?] = (0..<3).map { UnsafeRawPointer(v.baseAddress! + $0) } + [UnsafeRawPointer(f)]
                    return callC(kernel, dims, [bytes.baseAddress], inVals, buffers, [out], &fault)
                }
            }
        }
    }

    private func scan(_ file: [UInt8], tol: Double = 0, relTol: Double = 1e-3, maxEdge: Double = 0, flags: Int32 = 0) throws -> CadInfo {
        let raw = UnsafeMutableRawPointer.allocate(byteCount: CadInfo.byteSize, alignment: 8)
        defer { raw.deallocate() }
        XCTAssertEqual(try call(0, file: file, out: raw, tol: tol, relTol: relTol, maxEdge: maxEdge, flags: flags), 0)
        return CadInfo(reading: raw)
    }

    /// `cad_tris` and `cad_faces` for a file, checked against each other and against `cad_scan`.
    private func assertFacesCoverTriangles(_ file: [UInt8], flags: Int32, line: UInt = #line) throws {
        let info = try scan(file, flags: flags)
        XCTAssertEqual(info.status, 0, line: line)
        XCTAssertGreaterThan(info.faces, 0, line: line)
        XCTAssertGreaterThan(info.bodies, 0, line: line)
        let n = Int(info.triangles), nf = Int(info.faces)
        var tris = [Float](repeating: 0, count: 9 * n)
        var face = [Int32](repeating: 0, count: n)
        var rows = [Int32](repeating: 0, count: 4 * nf)
        var count: Int32 = -1
        let status = try tris.withUnsafeMutableBytes { t in
            try face.withUnsafeMutableBytes { f in try call(1, file: file, dims: [Int32(n)], buffers: [t.baseAddress, f.baseAddress], out: &count, flags: flags) }
        }
        XCTAssertEqual(status, 0, line: line)
        XCTAssertEqual(Int(count), n, line: line)
        XCTAssertEqual(try rows.withUnsafeMutableBytes { try call(2, file: file, dims: [Int32(nf)], buffers: [$0.baseAddress], out: &count, flags: flags) }, 0, line: line)
        XCTAssertEqual(Int(count), nf, line: line)
        var next = 0
        for f in 0..<nf {
            XCTAssertEqual(Int(rows[4 * f + 2]), next, "face \(f) starts where the last one ended", line: line)
            for k in 0..<Int(rows[4 * f + 3]) { XCTAssertEqual(Int(face[next + k]), f, line: line) }
            next += Int(rows[4 * f + 3])
        }
        XCTAssertEqual(next, n, "the faces cover every triangle", line: line)
    }

    func testPluginFacesCoverMeshesAndMirroredHalves() throws {
        try assertFacesCoverTriangles(try fixture("meshbig.3dm"), flags: 0)
        try assertFacesCoverTriangles(try fixture("meshbig.3dm"), flags: 2)
        try assertFacesCoverTriangles(try fixture("cylinder.3dm"), flags: 2)
        try assertFacesCoverTriangles(try fixture("boxhole.step"), flags: 2 | 4)
        let plain = try scan(try fixture("cylinder.3dm"))
        let mirrored = try scan(try fixture("cylinder.3dm"), flags: 2)
        XCTAssertEqual(mirrored.triangles, 2 * plain.triangles)
        XCTAssertEqual(mirrored.faces, plain.faces)
    }

    func testPluginOptionsThatAreNotNumbers() throws {
        let file = try fixture("sphere.3dm")
        let plain = try scan(file, relTol: 0)
        for bad in [Double.nan, -.infinity, .infinity, -1, 0] {
            // Each means "use the default", and none may reach the output as it is.
            let info = try scan(file, tol: bad, relTol: bad, maxEdge: bad)
            XCTAssertEqual(info, plain, "\(bad)")
            XCTAssertTrue(info.tolerance.isFinite && info.tolerance > 0)
        }
        // Bits the kernels do not define change nothing.
        XCTAssertEqual(try scan(file, relTol: 0, flags: 1 << 20), plain)
    }

    func testTinyTolerancesGiveWayToTheTriangleLimit() throws {
        let model = try CadImporter.read(try fixture("sphere.3dm"))
        var options = TessellationOptions()
        options.tolerance = 1e-300
        options.maxEdge = 1e-300
        options.maxTriangles = 20_000
        let mesh = Tessellator.tessellate(model, options: options)
        XCTAssertGreaterThan(mesh.triangles.count, 1000)
        XCTAssertLessThan(mesh.triangles.count, 200_000)
        XCTAssertTrue(mesh.warnings.contains { $0.contains("tolerance loosened") })
    }

    func testPluginCacheComparesTheBytes() throws {
        // Two files of the same length that differ in one coordinate must not share a result.
        let a = String(decoding: try fixture("nsph.step"), as: UTF8.self)
        let b = a.replacingOccurrences(of: "5.", with: "4.")
        XCTAssertEqual(a.utf8.count, b.utf8.count)
        XCTAssertNotEqual(a, b)
        let first = try scan(Array(a.utf8))
        let second = try scan(Array(b.utf8))
        XCTAssertEqual(try scan(Array(a.utf8)), first)
        XCTAssertNotEqual(first.volume, second.volume)
        // Calls from several threads at once: every one gets the answer for its own file.
        let files = [Array(a.utf8), Array(b.utf8), try fixture("sphere.3dm"), try fixture("cylinder.3dm")]
        let expected = try files.map { try scan($0) }
        let results = Slots<CadInfo>(count: 16)
        DispatchQueue.concurrentPerform(iterations: 16) { i in
            if let info = try? self.scan(files[i % files.count]) { results.set(i, info) } else { results.set(i, CadInfo()) }
        }
        for (i, info) in results.values().enumerated() { XCTAssertEqual(info, expected[i % files.count], "call \(i)") }
    }

    func testPluginWritesToUnalignedOutputs() throws {
        let file = try fixture("cylinder.3dm")
        let n = Int(try scan(file).triangles)
        // Every output one byte off any alignment.
        let tris = UnsafeMutableRawPointer.allocate(byteCount: 36 * n + 1, alignment: 8)
        let face = UnsafeMutableRawPointer.allocate(byteCount: 4 * n + 1, alignment: 8)
        let value = UnsafeMutableRawPointer.allocate(byteCount: CadInfo.byteSize + 1, alignment: 8)
        defer {
            tris.deallocate()
            face.deallocate()
            value.deallocate()
        }
        XCTAssertEqual(try call(1, file: file, dims: [Int32(n)], buffers: [tris + 1, face + 1], out: value + 1), 0)
        XCTAssertEqual(Int((value + 1).loadUnaligned(as: Int32.self)), n)
        XCTAssertEqual(try call(0, file: file, out: value + 1), 0)
        XCTAssertEqual(CadInfo(reading: value + 1).triangles, Int32(n))
    }

    #if canImport(Metal)
    func testMetalPathChecksEveryBufferLength() throws {
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("no Metal device") }
        let desc = try XCTUnwrap(lamBundleDescriptor())
        let encode = try XCTUnwrap(desc.pointee.encode_metal)
        let scratch = try XCTUnwrap(try XCTUnwrap(desc.pointee.create_scratch)(nil))
        defer { desc.pointee.destroy_scratch?(scratch) }
        let file = try fixture("cylinder.3dm")
        func buffer(_ bytes: Int) throws -> MTLBuffer { try XCTUnwrap(device.makeBuffer(length: bytes, options: .storageModeShared)) }
        func opaque(_ b: MTLBuffer) -> UnsafeMutableRawPointer { Unmanaged.passUnretained(b as AnyObject).toOpaque() }
        let fileBuffer = try buffer(file.count)
        file.withUnsafeBytes { fileBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: file.count) }
        let values = [0.0, 1e-3, 0.0]
        var flags: Int32 = 0

        func run(_ kernel: UInt32, dims: [Int32], slab: MTLBuffer?, offset: Int, outputs: [MTLBuffer]) -> Int32 {
            values.withUnsafeBufferPointer { v in
                withUnsafePointer(to: &flags) { f in
                    let inVals: [UnsafeRawPointer?] = (0..<3).map { UnsafeRawPointer(v.baseAddress! + $0) } + [UnsafeRawPointer(f)]
                    let outBufs: [UnsafeMutableRawPointer?] = outputs.map(opaque)
                    return encode(
                        kernel, nil, nil, nil, nil, slab.map(opaque), offset, nil, scratch, nil, dims, [UnsafeRawPointer(opaque(fileBuffer))], inVals,
                        outBufs, nil)
                }
            }
        }
        let invalid = Int32(LAM_WEB_ERR_INVALID_ARG)
        let slab = try buffer(256)
        XCTAssertEqual(run(0, dims: [Int32(file.count)], slab: slab, offset: 16, outputs: []), 0)
        let n = Int(CadInfo(reading: slab.contents() + 16).triangles)
        XCTAssertGreaterThan(n, 0)

        // The struct would run past the end of the slab; the file dimension past the end of the file.
        XCTAssertEqual(run(0, dims: [Int32(file.count)], slab: slab, offset: 256 - CadInfo.byteSize + 16, outputs: []), invalid)
        XCTAssertEqual(run(0, dims: [Int32(file.count)], slab: slab, offset: 1 << 40, outputs: []), invalid)
        XCTAssertEqual(run(0, dims: [Int32(file.count + 1)], slab: slab, offset: 16, outputs: []), invalid)
        XCTAssertEqual(run(0, dims: [-1], slab: slab, offset: 16, outputs: []), invalid)

        // Output buffers shorter than the triangle count they are handed.
        let tris = try buffer(36 * n), face = try buffer(4 * n)
        XCTAssertEqual(run(1, dims: [Int32(file.count), Int32(n)], slab: slab, offset: 0, outputs: [tris, face]), 0)
        XCTAssertEqual(run(1, dims: [Int32(file.count), Int32(n + 1)], slab: slab, offset: 0, outputs: [tris, face]), invalid)
        XCTAssertEqual(run(1, dims: [Int32(file.count), Int32(n)], slab: slab, offset: 0, outputs: [try buffer(36 * n - 4), face]), invalid)
        XCTAssertEqual(run(1, dims: [Int32(file.count), Int32(n)], slab: slab, offset: 0, outputs: [tris, try buffer(4 * n - 4)]), invalid)
        XCTAssertEqual(run(2, dims: [Int32(file.count), 3], slab: slab, offset: 0, outputs: [try buffer(44)]), invalid)
        XCTAssertEqual(run(2, dims: [Int32(file.count), 3], slab: slab, offset: 0, outputs: [try buffer(48)]), 0)

        // No slab of the caller's: the value goes to the kernel's own scratch, the buffers are filled.
        memset(tris.contents(), 0, 36 * n)
        XCTAssertEqual(run(1, dims: [Int32(file.count), Int32(n)], slab: nil, offset: 0, outputs: [tris, face]), 0)
        XCTAssertEqual(Int(scratch.loadUnaligned(as: Int32.self)), n)
        XCTAssertNotEqual(tris.contents().load(as: UInt64.self) | (tris.contents() + 8).load(as: UInt64.self), 0)
    }
    #endif

    // MARK: Fuzzing

    private struct SplitMix64 {
        var state: UInt64
        mutating func next() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
        mutating func below(_ n: Int) -> Int { n <= 1 ? 0 : Int(next() % UInt64(n)) }
        mutating func pick<T>(_ a: [T]) -> T { a[below(a.count)] }
    }

    private static let hostileNumbers = [
        "1E300", "-1E300", "1E999", "0", "-1", "99999999", "1E-300", "2147483648", "9223372036854775807", "-9223372036854775808", "1E19", "1E120",
        "-0.", "1E-999", "4294967296.5",
    ]

    /// Replaces one number with a hostile one. `fixedWidth` keeps the byte count (IGES columns).
    private func replaceNumber(_ d: inout [UInt8], _ rng: inout SplitMix64, fixedWidth: Bool) {
        guard d.count > 16 else { return }
        func isNumeric(_ c: UInt8) -> Bool { (c >= 0x30 && c <= 0x39) || c == 0x2E || c == 0x2D || c == 0x2B || c == 0x45 || c == 0x44 }
        var i = rng.below(d.count)
        var steps = 0
        while steps < d.count, !(d[i] >= 0x30 && d[i] <= 0x39) {
            i = (i + 1) % d.count
            steps += 1
        }
        var lo = i, hi = i
        while lo > 0, isNumeric(d[lo - 1]) { lo -= 1 }
        while hi < d.count, isNumeric(d[hi]) { hi += 1 }
        guard hi > lo else { return }
        if fixedWidth {
            let fits = RobustnessTests.hostileNumbers.filter { $0.utf8.count <= hi - lo }
            let text = fits.isEmpty ? "9" : rng.pick(fits)
            let padded = Array(text.utf8) + [UInt8](repeating: 0x20, count: hi - lo - text.utf8.count)
            d.replaceSubrange(lo..<hi, with: rng.below(4) == 0 ? [UInt8](repeating: 0x39, count: hi - lo) : padded)
        } else {
            d.replaceSubrange(lo..<hi, with: Array(rng.pick(RobustnessTests.hostileNumbers).utf8))
        }
    }

    private func mutate(_ d: inout [UInt8], _ rng: inout SplitMix64, name: String) {
        let step = name.hasSuffix(".step"), igs = name.hasSuffix(".igs")
        for _ in 0...rng.below(4) {
            guard d.count > 64 else { return }
            if step || igs {
                switch rng.below(igs ? 5 : 7) {
                case 0, 1, 2: replaceNumber(&d, &rng, fixedWidth: igs)
                case 3: d[rng.below(d.count)] = UInt8(0x20 + rng.below(95))
                case 4:
                    // One line copied over another of the same length (a different entity in the same place).
                    let lines = d.split(separator: 0x0A, omittingEmptySubsequences: false)
                    let a = lines[rng.below(lines.count)], b = lines[rng.below(lines.count)]
                    if a.count == b.count, a.startIndex != b.startIndex { d.replaceSubrange(a.startIndex..<a.endIndex, with: Array(b)) }
                case 5:
                    // A reference redirected to another entity.
                    if let hash = d[rng.below(d.count)...].firstIndex(of: 0x23) {
                        var end = hash + 1
                        while end < d.count, d[end] >= 0x30, d[end] <= 0x39 { end += 1 }
                        if end > hash + 1 { d.replaceSubrange((hash + 1)..<end, with: Array(String(1 + rng.below(600)).utf8)) }
                    }
                default:
                    let at = rng.below(d.count), n = min(d.count - at, 1 + rng.below(200))
                    d.removeSubrange(at..<(at + n))
                }
            } else {
                switch rng.below(6) {
                case 0: d[rng.below(d.count)] = UInt8(truncatingIfNeeded: rng.next())
                case 1: d[rng.below(d.count)] ^= UInt8(1 << rng.below(8))
                case 2:
                    let v = rng.pick([UInt32(0), 0xFFFF_FFFF, 0x7FFF_FFFF, 0x8000_0000, 1 << 20, 65536, 1, 0xFFFF_FFFE])
                    let at = 32 + rng.below(d.count - 36)
                    for k in 0..<4 { d[at + k] = UInt8(truncatingIfNeeded: v >> UInt32(8 * k)) }
                case 3:
                    let v = rng.pick([Double.infinity, -.infinity, .nan, 1e300, -1e300, 1e-300, 0, 1e120]).bitPattern
                    let at = 32 + rng.below(d.count - 40)
                    for k in 0..<8 { d[at + k] = UInt8(truncatingIfNeeded: v >> UInt64(8 * k)) }
                case 4:
                    // A stretch of the file copied somewhere else (chunks land inside other chunks).
                    let n = min(4 + rng.below(64), d.count - 33)
                    let from = 32 + rng.below(d.count - 32 - n), to = 32 + rng.below(d.count - 32 - n)
                    d.replaceSubrange(to..<(to + n), with: Array(d[from..<(from + n)]))
                default: d.removeLast(1 + rng.below(min(d.count - 40, 400)))
                }
            }
        }
    }

    /// The fixture as round `round` of the test below damages it: the same bytes on every run.
    private func damage(_ data: [UInt8], name: String, round: Int) -> [UInt8] {
        var seed: UInt64 = 0xCAD0_5EED &+ UInt64(round) &* 0x1_0000_0001
        for c in name.utf8 { seed = (seed ^ UInt64(c)) &* 0x0000_0100_0000_01B3 }
        var rng = SplitMix64(state: seed)
        var damaged = data
        mutate(&damaged, &rng, name: name)
        return damaged
    }

    /// Cases that a long run of the test below found to take minutes: a trim curve nowhere near
    /// its surface, sampled tens of thousands of times with a search of the whole surface for
    /// every sample (`disk.3dm`), and a boundary far beyond the model (`inch.step`).
    func testDamagedFilesThatUsedToTakeMinutes() throws {
        for (name, round) in [("disk.3dm", 138), ("inch.step", 9484), ("boxhole.step", 5334)] {
            let damaged = damage(try fixture(name), name: name, round: round)
            let started = Date()
            XCTAssertNotNil(survive(damaged, fileName: name), "\(name) round \(round) is no longer readable: the case tests nothing")
            // Seconds in a debug build now; the slowest machine has room, and what this guards
            // against took from several minutes to no end at all.
            XCTAssertLessThan(Date().timeIntervalSince(started), 120, "\(name) round \(round)")
        }
    }

    /// Every fixture, damaged at random a few times over. `CAD_FUZZ_ROUNDS` sets how many times
    /// (the default keeps the suite quick); `CAD_FUZZ_LOG` names a file that always holds the case
    /// being run, which is how to find the input behind a crash or a hang. `CAD_FUZZ_ONLY` and
    /// `CAD_FUZZ_ROUND` then repeat that one case, and `CAD_FUZZ_DUMP` names a file to write its
    /// damaged bytes to.
    func testDamagedFixturesNeverCrash() throws {
        let environment = ProcessInfo.processInfo.environment
        let rounds = Int(environment["CAD_FUZZ_ROUNDS"] ?? "") ?? 6
        let only = environment["CAD_FUZZ_ONLY"]
        let onlyRound = environment["CAD_FUZZ_ROUND"].flatMap { Int($0) }
        let names = [
            "boxhole.step", "void.step", "nsph.step", "inch.step", "asm.step", "boxhole_faces.igs", "boxhole_brep.igs", "sphere.3dm", "cylinder.3dm",
            "cone.3dm", "disk.3dm", "torus.3dm", "revpoly.3dm", "patch_brep.3dm", "ext_hole.3dm", "meshbig.3dm", "blocks.3dm", "layers.3dm", "v2.3dm",
            "v4.3dm",
        ]
        var read = 0, cases = 0
        var slowest = (seconds: 0.0, name: "none")
        for name in names where only == nil || only == name {
            let data = try fixture(name)
            for round in 0..<rounds where onlyRound == nil || onlyRound == round {
                let damaged = damage(data, name: name, round: round)
                if let log = environment["CAD_FUZZ_LOG"] { try? "\(name) round \(round)\n".write(toFile: log, atomically: false, encoding: .utf8) }
                if let dump = environment["CAD_FUZZ_DUMP"] { try Data(damaged).write(to: URL(fileURLWithPath: dump)) }
                cases += 1
                let started = Date()
                if survive(damaged, fileName: name) != nil { read += 1 }
                let took = Date().timeIntervalSince(started)
                if took > slowest.seconds { slowest = (took, "\(name) round \(round)") }
                // The fixtures are small: a damaged one that takes this long has found a loop
                // whose length the file controls. (In a release build; a debug build is some
                // hundred times slower, and the limits on the work alone can take ten seconds.)
                XCTAssertLessThan(took, 60, "\(name) round \(round)")
            }
        }
        print("damaged fixtures: \(read) of \(cases) were still readable and went on to be meshed")
        print(String(format: "slowest: %@ (%.2f s)", slowest.name, slowest.seconds))
        if only == nil, onlyRound == nil { XCTAssertGreaterThan(read, 0, "no damaged file was readable at all: the mutations are too harsh to test anything") }
    }
}

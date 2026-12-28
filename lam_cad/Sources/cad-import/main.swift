import CadImport
import CadImportPlugin
import Foundation

// cad-import: read a STEP / IGES / Rhino 3DM file, tessellate it, print a summary and
// optionally write a binary STL.

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

var args = Array(CommandLine.arguments.dropFirst())

// `cad-import --write-lamp DIR`: write the plugin bundle's manifest.json and kernels.metal into
// DIR (the packaging script adds libkernels.dylib beside them).
if args.first == "--write-lamp" {
    guard args.count == 2 else { fail("usage: cad-import --write-lamp DIR") }
    let dir = URL(fileURLWithPath: args[1])
    do {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data(CadImportBundle.manifest.utf8).write(to: dir.appendingPathComponent("manifest.json"))
        try Data(CadImportBundle.metalSource.utf8).write(to: dir.appendingPathComponent("kernels.metal"))
    } catch {
        fail("\(error)")
    }
    exit(0)
}
var options = TessellationOptions()
var stlPath: String? = nil
var json = false
var debugFace: Int? = nil
var onlyFace: Int? = nil
var listFaces = false
var inputs: [String] = []
while !args.isEmpty {
    let a = args.removeFirst()
    func value() -> String {
        guard !args.isEmpty else { fail("missing value for \(a)") }
        return args.removeFirst()
    }
    switch a {
    case "--tol": options.tolerance = Double(value()) ?? 0
    case "--rel-tol": options.relativeTolerance = Double(value()) ?? options.relativeTolerance
    case "--max-edge": options.maxEdge = Double(value()) ?? 0
    case "--max-triangles": options.maxTriangles = Int(value()) ?? options.maxTriangles
    case "--stl": stlPath = value()
    case "--metres", "--meters": options.toMetres = true
    case "--mirror-y": options.mirrorY = true
    case "--flip": options.flipAll = true
    case "--no-heal": options.heal = false
    case "--serial": options.parallel = false
    case "--json": json = true
    case "--debug-face": debugFace = Int(value())
    case "--only-face": onlyFace = Int(value())
    case "--list-faces": listFaces = true
    case "-h", "--help":
        print(
            """
            usage: cad-import FILE [--tol T | --rel-tol R] [--max-edge E] [--max-triangles N]
                              [--metres] [--mirror-y] [--flip] [--no-heal] [--stl OUT.stl] [--json]
            Reads STEP (.step/.stp), IGES (.igs/.iges) or Rhino (.3dm) geometry and tessellates it.
            """)
        exit(0)
    default:
        if a.hasPrefix("--") { fail("unknown option \(a)") }
        inputs.append(a)
    }
}
guard inputs.count == 1 else { fail("usage: cad-import FILE [options] (see --help)") }

do {
    let t0 = Date()
    var model = try CadImporter.read(path: inputs[0])
    let t1 = Date()
    if listFaces {
        for (i, f) in model.faces.enumerated() {
            var one = model
            one.faces = [f]
            var o = options
            o.heal = false
            let m = Tessellator.tessellate(one, options: o)
            let (natural, rings, _) = Tessellator.trimPolygons(model, face: i, options: options)
            print("\(i)\tsrc \(f.sourceId)\tloops \(f.loops.map { $0.count })\tnatural \(natural)\trings \(rings.map { $0.count })\ttris \(m.triangles.count)\tarea \(m.area)\tgap \(m.maxTrimGap)\tflip \(f.flip)\t\(f.name)")
        }
        exit(0)
    }
    for f in [onlyFace, debugFace].compactMap({ $0 }) where !model.faces.indices.contains(f) {
        fail("face \(f) is out of range: the file has \(model.faces.count) face(s)")
    }
    if let f = onlyFace, debugFace == nil { model.faces = [model.faces[f]] }
    if let f = debugFace {
        let (natural, rings, notes) = Tessellator.trimPolygons(model, face: f, options: options)
        print("face \(f) source \(model.faces[f].sourceId) natural \(natural) loops \(model.faces[f].loops.map { $0.count })")
        for n in notes { print("  note: \(n)") }
        for (i, r) in rings.enumerated() {
            print("  ring \(i): \(r.count) points")
            for p in r { print(String(format: "    %.17g %.17g", p.x, p.y)) }
        }
        exit(0)
    }
    let mesh = Tessellator.tessellate(model, options: options)
    let t2 = Date()
    if let path = stlPath {
        try StlWriter.binary(mesh.triangles).write(to: URL(fileURLWithPath: path))
    }
    if json {
        let summary: [String: Any] = [
            "format": model.format.rawValue,
            "unit": model.unitName,
            "unit_scale_m": model.unitScale,
            "faces": model.faces.count,
            "meshes": model.meshes.count,
            "layers": model.layers,
            "triangles": mesh.triangles.count,
            "area": mesh.area,
            "signed_volume": mesh.signedVolume,
            "bbox_min": mesh.bounds.isEmpty ? [] : [mesh.bounds.lo.x, mesh.bounds.lo.y, mesh.bounds.lo.z],
            "bbox_max": mesh.bounds.isEmpty ? [] : [mesh.bounds.hi.x, mesh.bounds.hi.y, mesh.bounds.hi.z],
            "tolerance": mesh.tolerance,
            "max_trim_gap": mesh.maxTrimGap,
            "sewn_fraction": mesh.sewnFraction,
            "reversed_faces": mesh.reversedFaces.count,
            "warnings": mesh.warnings,
            "read_seconds": t1.timeIntervalSince(t0),
            "tessellate_seconds": t2.timeIntervalSince(t1),
        ]
        let data = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    } else {
        print("format      \(model.format.rawValue)   unit \(model.unitName) (\(model.unitScale) m)")
        print("faces       \(model.faces.count)   meshes \(model.meshes.count)   layers \(model.layers.count)")
        print("triangles   \(mesh.triangles.count)   tolerance \(mesh.tolerance)")
        print("area        \(mesh.area)")
        print("volume      \(mesh.signedVolume)")
        if !mesh.bounds.isEmpty { print("bounds      \(mesh.bounds.lo) .. \(mesh.bounds.hi)") }
        print("sewn        \(mesh.sewnFraction)   reversed faces \(mesh.reversedFaces.count)   max trim gap \(mesh.maxTrimGap)")
        print(String(format: "time        read %.3f s, tessellate %.3f s", t1.timeIntervalSince(t0), t2.timeIntervalSince(t1)))
        for w in mesh.warnings { print("warning     \(w)") }
    }
} catch {
    fail("cad-import: \(error)")
}

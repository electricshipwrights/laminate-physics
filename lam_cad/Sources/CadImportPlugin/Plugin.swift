import CLamBundleABI
import CadImport
import Foundation

#if canImport(Metal)
import Metal
#endif

// `cad_import.lamp`: STEP / IGES / Rhino 3DM import as Laminate kernels. They are CPU code,
// reachable through both entry points of the bundle ABI (`call_c` and `encode_metal`).
//
// The host hands a kernel the bytes of a CAD file and gets triangles back. Output sizes are host
// dimensions, so a load is two calls: `cad_scan` reports how many triangles and faces the file
// tessellates to, then `cad_tris` / `cad_faces` fill buffers of that size. The tessellation is
// cached between the calls (keyed by the file bytes and options), so the file is read once.
//
//   cad_scan (file: Buf[U8, NB], tol, relTol, maxEdge: f64, flags: i32) -> CadInfo
//   cad_tris (same inputs)[NT] -> (tris: Buf[F32, 9*NT], face: Buf[I32, NT], count: i32)
//   cad_faces(same inputs)[NF] -> (faces: Buf[I32, 4*NF], count: i32)
//
// `tris` holds three xyz corners per triangle, the layout of `geom.sdf_mesh_bake.MeshTri[F32]`.
// `faces` holds (layer, body, first triangle, triangle count) per face.
// `flags`: 1 = convert to metres, 2 = mirror across y = 0 (half models), 4 = flip all normals,
// 8 = skip orientation healing.

public enum CadImportKernel: UInt32, CaseIterable {
    case scan = 0
    case tris = 1
    case faces = 2

    var selector: String {
        switch self {
        case .scan: return "cad_scan"
        case .tris: return "cad_tris"
        case .faces: return "cad_faces"
        }
    }

    /// Number of buffer outputs.
    var outputBuffers: Int {
        switch self {
        case .scan: return 0
        case .tris: return 2
        case .faces: return 1
        }
    }
}

/// `CadInfo` as `cad_scan` writes it: ten doubles, then eight 32-bit integers.
public struct CadInfo: Equatable {
    public var bboxMin = V3(0, 0, 0)
    public var bboxMax = V3(0, 0, 0)
    public var area = 0.0
    public var volume = 0.0
    /// Metres per unit of the returned coordinates.
    public var unitScale = 1.0
    /// Chordal tolerance used, in units of the returned coordinates.
    public var tolerance = 0.0
    public var triangles: Int32 = 0
    public var faces: Int32 = 0
    public var layers: Int32 = 0
    public var bodies: Int32 = 0
    /// 1 STEP, 2 IGES, 3 Rhino 3DM; 0 when the file could not be read.
    public var format: Int32 = 0
    public var warnings: Int32 = 0
    public var reversedFaces: Int32 = 0
    /// 0 ok, 1 unrecognized format, 2 malformed file, 3 no surfaces or meshes in the file.
    public var status: Int32 = 0

    public static let byteSize = 112
    static let doubleFields = ["minX", "minY", "minZ", "maxX", "maxY", "maxZ", "area", "volume", "unitScale", "tolerance"]
    static let intFields = ["triangles", "faces", "layers", "bodies", "format", "warnings", "reversedFaces", "status"]

    func write(to p: UnsafeMutableRawPointer) {
        let d = [bboxMin.x, bboxMin.y, bboxMin.z, bboxMax.x, bboxMax.y, bboxMax.z, area, volume, unitScale, tolerance]
        for (i, v) in d.enumerated() { p.storeBytes(of: v, toByteOffset: 8 * i, as: Double.self) }
        let n = [triangles, faces, layers, bodies, format, warnings, reversedFaces, status]
        for (i, v) in n.enumerated() { p.storeBytes(of: v, toByteOffset: 80 + 4 * i, as: Int32.self) }
    }

    public init() {}

    public init(reading p: UnsafeRawPointer) {
        func d(_ i: Int) -> Double { p.loadUnaligned(fromByteOffset: 8 * i, as: Double.self) }
        func n(_ i: Int) -> Int32 { p.loadUnaligned(fromByteOffset: 80 + 4 * i, as: Int32.self) }
        bboxMin = V3(d(0), d(1), d(2))
        bboxMax = V3(d(3), d(4), d(5))
        (area, volume, unitScale, tolerance) = (d(6), d(7), d(8), d(9))
        (triangles, faces, layers, bodies, format, warnings, reversedFaces, status) = (n(0), n(1), n(2), n(3), n(4), n(5), n(6), n(7))
    }
}

public enum CadImportBundle {
    public static let name = "cad_import"

    /// The bundle manifest, in the schema Lam hosts read.
    public static let manifest: String = {
        func val(_ name: String, _ type: String, _ size: Int, _ index: Int) -> [String: Any] {
            ["name": name, "label": name, "kind": "val", "type": type, "metalSize": size, "cSize": size, "valIndex": index, "hostOffset": 0]
        }
        func buf(_ name: String, _ type: String, _ dim: String, _ size: Int, _ index: Int) -> [String: Any] {
            ["name": name, "label": name, "kind": "buf", "type": type, "dimExpr": dim, "metalSize": size, "cSize": size, "bufIndex": index]
        }
        let inputs: [[String: Any]] = [
            buf("file", "u8", "NB", 1, 0), val("tol", "f64", 8, 0), val("relTol", "f64", 8, 1), val("maxEdge", "f64", 8, 2), val("flags", "i32", 4, 3),
        ]
        // `hostSync`: a host flushes pending GPU work before the call and collects the results
        // right after it. `hostBytes`: room for the one scalar / struct output on the Metal path.
        func kernel(_ k: CadImportKernel, dims: [String], outputs: [[String: Any]]) -> [String: Any] {
            let hostBytes = outputs.filter { $0["kind"] as? String == "val" }.reduce(0) { $0 + ($1["metalSize"] as? Int ?? 0) }
            return [
                "index": Int(k.rawValue), "selector": k.selector, "package": "cad", "hasGrad": false, "hostSync": true, "hostBytes": hostBytes,
                "dims": dims, "psoNames": [String](), "inputs": inputs, "outputs": outputs,
            ]
        }
        var fields: [[String: Any]] = []
        for (i, f) in CadInfo.doubleFields.enumerated() { fields.append(["name": f, "type": "f64", "metalOffset": 8 * i, "cOffset": 8 * i]) }
        for (i, f) in CadInfo.intFields.enumerated() { fields.append(["name": f, "type": "i32", "metalOffset": 80 + 4 * i, "cOffset": 80 + 4 * i]) }
        let info: [String: Any] = [
            "kind": "struct", "metalSize": CadInfo.byteSize, "metalAlign": 8, "cSize": CadInfo.byteSize, "cAlign": 8, "fields": fields,
        ]
        let kernels: [String: Any] = [
            "cad.cad_scan": kernel(.scan, dims: ["NB"], outputs: [val("info", "CadInfo", CadInfo.byteSize, 0)]),
            "cad.cad_tris": kernel(
                .tris, dims: ["NB", "NT"], outputs: [buf("tris", "f32", "9*NT", 4, 0), buf("face", "i32", "NT", 4, 1), val("count", "i32", 4, 0)]),
            "cad.cad_faces": kernel(.faces, dims: ["NB", "NF"], outputs: [buf("faces", "i32", "4*NF", 4, 0), val("count", "i32", 4, 0)]),
        ]
        let root: [String: Any] = [
            "schemaVersion": 1, "bundleName": name, "allStageNames": [String](), "structs": ["CadInfo": info], "kernels": kernels,
            "kernelOrder": CadImportKernel.allCases.map { "cad.\($0.selector)" },
        ]
        let data = try! JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted, .sortedKeys])
        return String(decoding: data, as: UTF8.self)
    }()

    /// Metal source shipped beside the dylib. No kernel has a GPU stage (both backends run the
    /// same CPU code); the host only needs the file to exist and compile.
    public static let metalSource = """
        // cad_import.lamp has no Metal stages: its kernels run on the CPU on either backend.
        #include <metal_stdlib>
        using namespace metal;

        kernel void cad_import_no_stages(device float* unused [[buffer(0)]]) {}

        """
}

// MARK: Tessellation cache

private struct Loaded {
    var info = CadInfo()
    var mesh = CadTessellation()
    var faceRows: [Int32] = []
}

private struct CacheKey: Equatable {
    var hash: UInt64
    var length: Int
    var tol: Double
    var relTol: Double
    var maxEdge: Double
    var flags: Int32
}

private final class Cache: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [(CacheKey, Loaded)] = []

    func load(_ key: CacheKey, _ make: () -> Loaded) -> Loaded {
        lock.lock()
        defer { lock.unlock() }
        if let i = entries.firstIndex(where: { $0.0 == key }) { return entries[i].1 }
        let value = make()
        entries.append((key, value))
        // A scan is followed by its fills; a couple of files at most are in flight at once.
        if entries.count > 2 { entries.removeFirst() }
        return value
    }
}

private let cache = Cache()

private func fnv1a(_ bytes: UnsafeRawBufferPointer) -> UInt64 {
    var h: UInt64 = 0xcbf2_9ce4_8422_2325
    for b in bytes { h = (h ^ UInt64(b)) &* 0x0000_0100_0000_01b3 }
    return h
}

private func load(_ bytes: UnsafeRawBufferPointer, tol: Double, relTol: Double, maxEdge: Double, flags: Int32) -> Loaded {
    let key = CacheKey(hash: fnv1a(bytes), length: bytes.count, tol: tol, relTol: relTol, maxEdge: maxEdge, flags: flags)
    return cache.load(key) {
        var out = Loaded()
        let model: CadModel
        do {
            model = try CadImporter.read([UInt8](bytes))
        } catch CadError.unsupportedFormat {
            out.info.status = 1
            return out
        } catch {
            out.info.status = 2
            return out
        }
        var options = TessellationOptions()
        if tol > 0 { options.tolerance = tol }
        if relTol > 0 { options.relativeTolerance = relTol }
        if maxEdge > 0 { options.maxEdge = maxEdge }
        options.toMetres = flags & 1 != 0
        options.mirrorY = flags & 2 != 0
        options.flipAll = flags & 4 != 0
        options.heal = flags & 8 == 0
        let mesh = Tessellator.tessellate(model, options: options)
        var info = CadInfo()
        switch model.format {
        case .step: info.format = 1
        case .iges: info.format = 2
        case .rhino3dm: info.format = 3
        }
        info.triangles = Int32(clamping: mesh.triangles.count)
        info.faces = Int32(clamping: mesh.faceRanges.count)
        info.layers = Int32(clamping: model.layers.count)
        info.warnings = Int32(clamping: mesh.warnings.count)
        info.reversedFaces = Int32(clamping: mesh.reversedFaces.count)
        info.unitScale = options.toMetres ? 1 : model.unitScale
        info.tolerance = mesh.tolerance
        info.area = mesh.area
        info.volume = mesh.signedVolume
        if !mesh.bounds.isEmpty {
            info.bboxMin = mesh.bounds.lo
            info.bboxMax = mesh.bounds.hi
        }
        if mesh.triangles.isEmpty { info.status = 3 }
        var bodies = Set<Int>()
        var rows: [Int32] = []
        rows.reserveCapacity(4 * mesh.faceRanges.count)
        for (i, r) in mesh.faceRanges.enumerated() {
            let (layer, body) = i < model.faces.count
                ? (model.faces[i].layer, model.faces[i].body)
                : (model.meshes[i - model.faces.count].layer, model.meshes[i - model.faces.count].body)
            if body >= 0 { bodies.insert(body) }
            rows.append(contentsOf: [Int32(clamping: layer), Int32(clamping: body), Int32(clamping: r.lowerBound), Int32(clamping: r.count)])
        }
        info.bodies = Int32(clamping: bodies.count)
        out.info = info
        out.mesh = mesh
        out.faceRows = rows
        return out
    }
}

// MARK: Bundle ABI

private let statusOK = Int32(LAM_WEB_OK)
private let statusBadKernel = Int32(LAM_WEB_ERR_BAD_KERNEL)
private let statusNoGrad = Int32(LAM_WEB_ERR_NO_GRAD)
private let statusUnsupported = Int32(LAM_WEB_ERR_UNSUPPORTED)
private let statusInvalid = Int32(LAM_WEB_ERR_INVALID_ARG)

private func callC(
    _ kernelIndex: UInt32, _ dims: UnsafePointer<Int32>?, _ inBufs: UnsafePointer<UnsafeRawPointer?>?,
    _ inVals: UnsafePointer<UnsafeRawPointer?>?, _ outBufs: UnsafePointer<UnsafeMutableRawPointer?>?,
    _ outVals: UnsafePointer<UnsafeMutableRawPointer?>?, _ faultBits: UnsafeMutablePointer<UInt32>?
) -> Int32 {
    faultBits?.pointee = 0
    guard let kernel = CadImportKernel(rawValue: kernelIndex) else { return statusBadKernel }
    guard let dims, let inBufs, let inVals, let outVals, dims[0] >= 0,
        let tolP = inVals[0], let relTolP = inVals[1], let maxEdgeP = inVals[2], let flagsP = inVals[3], let firstOut = outVals[0]
    else { return statusInvalid }
    let bytes = UnsafeRawBufferPointer(start: inBufs[0], count: inBufs[0] == nil ? 0 : Int(dims[0]))
    let loaded = load(
        bytes, tol: tolP.loadUnaligned(as: Double.self), relTol: relTolP.loadUnaligned(as: Double.self),
        maxEdge: maxEdgeP.loadUnaligned(as: Double.self), flags: flagsP.loadUnaligned(as: Int32.self))
    switch kernel {
    case .scan:
        loaded.info.write(to: firstOut)
        return statusOK
    case .tris:
        let capacity = Int(dims[1])
        let n = loaded.mesh.triangles.count
        guard let outBufs, capacity >= n, let trisP = outBufs[0], let faceP = outBufs[1] else { return statusInvalid }
        let tris = trisP.bindMemory(to: Float.self, capacity: 9 * capacity)
        let face = faceP.bindMemory(to: Int32.self, capacity: capacity)
        for (i, t) in loaded.mesh.triangles.enumerated() {
            for (k, p) in [t.a, t.b, t.c].enumerated() {
                tris[9 * i + 3 * k] = Float(p.x)
                tris[9 * i + 3 * k + 1] = Float(p.y)
                tris[9 * i + 3 * k + 2] = Float(p.z)
            }
            face[i] = loaded.mesh.faceIndex[i]
        }
        // Unused capacity becomes zero-area triangles that belong to no face.
        for i in n..<capacity {
            for k in 0..<9 { tris[9 * i + k] = 0 }
            face[i] = -1
        }
        firstOut.storeBytes(of: Int32(clamping: n), as: Int32.self)
        return statusOK
    case .faces:
        let capacity = Int(dims[1])
        let n = loaded.faceRows.count / 4
        guard let outBufs, capacity >= n, let rowsP = outBufs[0] else { return statusInvalid }
        let rows = rowsP.bindMemory(to: Int32.self, capacity: 4 * capacity)
        for i in 0..<(4 * capacity) { rows[i] = i < 4 * n ? loaded.faceRows[i] : -1 }
        firstOut.storeBytes(of: Int32(clamping: n), as: Int32.self)
        return statusOK
    }
}

/// A host's default (Metal) path. Nothing is encoded on the command buffer: the kernels are CPU
/// work, done here straight into the buffers' host memory. The values have the same layout on
/// both backends (`f64` and `i32` only), and the scalar / struct output goes to the host slab,
/// where the host reads it once the call returns.
private func encodeMetal(
    _ kernelIndex: UInt32, _ hostSlab: UnsafeMutableRawPointer?, _ hostOffset: Int, _ dims: UnsafePointer<Int32>?,
    _ inBufs: UnsafePointer<UnsafeRawPointer?>?, _ inVals: UnsafePointer<UnsafeRawPointer?>?,
    _ outBufs: UnsafePointer<UnsafeMutableRawPointer?>?
) -> Int32 {
    #if canImport(Metal)
    func contents(_ object: UnsafeRawPointer?) -> UnsafeMutableRawPointer? {
        guard let object, let buffer = Unmanaged<AnyObject>.fromOpaque(object).takeUnretainedValue() as? MTLBuffer,
            buffer.storageMode != .private
        else { return nil }
        return buffer.contents()
    }
    guard let kernel = CadImportKernel(rawValue: kernelIndex) else { return statusBadKernel }
    guard let inBufs, let file = contents(inBufs[0]), let slab = contents(hostSlab) else { return statusInvalid }
    var outputs: [UnsafeMutableRawPointer?] = []
    for i in 0..<kernel.outputBuffers {
        guard let outBufs, let p = contents(outBufs[i]) else { return statusInvalid }
        outputs.append(p)
    }
    var fault: UInt32 = 0
    return callC(kernelIndex, dims, [UnsafeRawPointer(file)], inVals, outputs, [slab + hostOffset], &fault)
    #else
    return statusUnsupported
    #endif
}

private let descriptor: UnsafeMutablePointer<LamBundleDesc> = {
    let d = UnsafeMutablePointer<LamBundleDesc>.allocate(capacity: 1)
    d.initialize(
        to: LamBundleDesc(
            abi_version: UInt32(LAM_BUNDLE_ABI_VERSION),
            struct_size: UInt32(MemoryLayout<LamBundleDesc>.size),
            manifest_json: UnsafePointer(strdup(CadImportBundle.manifest)),
            create_scratch: { _ in UnsafeMutableRawPointer.allocate(byteCount: 16, alignment: 16) },
            destroy_scratch: { $0?.deallocate() },
            encode_metal: { kernel, _, _, _, _, slab, offset, _, _, _, dims, inBufs, inVals, outBufs, _ in
                encodeMetal(kernel, slab, offset, dims, inBufs, inVals, outBufs)
            },
            call_c: { callC($0, $1, $2, $3, $4, $5, $6) },
            encode_fwd: { _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ in statusNoGrad },
            encode_bwd: { _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ in statusNoGrad },
            destroy_tape: { _, _ in }))
    return d
}()

@_cdecl("lam_bundle_descriptor")
public func lamBundleDescriptor() -> UnsafePointer<LamBundleDesc>? {
    UnsafePointer(descriptor)
}

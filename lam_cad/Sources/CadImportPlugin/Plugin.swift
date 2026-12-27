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

    /// Writes the 112 bytes. `storeBytes` copies, so `p` needs no particular alignment.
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

/// What a load depends on besides the file itself. Options that mean "use the default" (zero,
/// negative, not a number) are folded to zero, so they share one cache entry and never reach
/// the tessellator.
private struct LoadOptions: Equatable {
    var tol: Double
    var relTol: Double
    var maxEdge: Double
    var flags: Int32

    init(tol: Double, relTol: Double, maxEdge: Double, flags: Int32) {
        func usable(_ v: Double) -> Double { v.isFinite && v > 0 ? v : 0 }
        self.tol = usable(tol)
        self.relTol = usable(relTol)
        self.maxEdge = usable(maxEdge)
        self.flags = flags & 15
    }
}

/// The last two loads. A scan is followed by its fills, so the file is read once per load; a
/// hit is decided by comparing the bytes themselves, not a hash of them.
private final class Cache: @unchecked Sendable {
    private struct Entry {
        var id: Int
        var options: LoadOptions
        var bytes: [UInt8]
        /// `nil` while another thread is still reading the file.
        var value: Loaded?
    }

    private let condition = NSCondition()
    private var entries: [Entry] = []
    private var nextId = 0

    func load(_ bytes: UnsafeRawBufferPointer, _ options: LoadOptions, _ make: ([UInt8]) -> Loaded) -> Loaded {
        condition.lock()
        while let i = entries.firstIndex(where: { e in
            e.options == options && e.bytes.count == bytes.count
                && e.bytes.withUnsafeBytes { bytes.count == 0 || memcmp($0.baseAddress!, bytes.baseAddress!, bytes.count) == 0 }
        }) {
            if let value = entries[i].value {
                condition.unlock()
                return value
            }
            condition.wait()
        }
        let id = nextId
        nextId += 1
        let copy = [UInt8](bytes)
        entries.append(Entry(id: id, options: options, bytes: copy, value: nil))
        condition.unlock()

        // Reading and meshing run outside the lock, so loads of different files do not queue.
        let value = make(copy)

        condition.lock()
        if let i = entries.firstIndex(where: { $0.id == id }) { entries[i].value = value }
        while entries.filter({ $0.value != nil }).count > 2, let oldest = entries.firstIndex(where: { $0.value != nil }) {
            entries.remove(at: oldest)
        }
        condition.broadcast()
        condition.unlock()
        return value
    }
}

private let cache = Cache()

private func load(_ bytes: UnsafeRawBufferPointer, tol: Double, relTol: Double, maxEdge: Double, flags: Int32) -> Loaded {
    let wanted = LoadOptions(tol: tol, relTol: relTol, maxEdge: maxEdge, flags: flags)
    return cache.load(bytes, wanted) { data in
        var out = Loaded()
        let model: CadModel
        do {
            model = try CadImporter.read(data)
        } catch CadError.unsupportedFormat {
            out.info.status = 1
            return out
        } catch {
            out.info.status = 2
            return out
        }
        var options = TessellationOptions()
        if wanted.tol > 0 { options.tolerance = wanted.tol }
        if wanted.relTol > 0 { options.relativeTolerance = wanted.relTol }
        if wanted.maxEdge > 0 { options.maxEdge = wanted.maxEdge }
        options.toMetres = wanted.flags & 1 != 0
        options.mirrorY = wanted.flags & 2 != 0
        options.flipAll = wanted.flags & 4 != 0
        options.heal = wanted.flags & 8 == 0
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
        // One row per face, then one per mesh object: the order of `mesh.faceRanges`.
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
        guard let outBufs, capacity >= n, let tris = outBufs[0], let face = outBufs[1] else { return statusInvalid }
        for (i, t) in loaded.mesh.triangles.enumerated() {
            let corners = (t.a, t.b, t.c)
            withUnsafeBytes(of: (
                Float(corners.0.x), Float(corners.0.y), Float(corners.0.z), Float(corners.1.x), Float(corners.1.y), Float(corners.1.z),
                Float(corners.2.x), Float(corners.2.y), Float(corners.2.z)
            )) { (tris + 36 * i).copyMemory(from: $0.baseAddress!, byteCount: 36) }
            face.storeBytes(of: loaded.mesh.faceIndex[i], toByteOffset: 4 * i, as: Int32.self)
        }
        // Unused capacity becomes zero-area triangles that belong to no face.
        if capacity > n {
            (tris + 36 * n).initializeMemory(as: UInt8.self, repeating: 0, count: 36 * (capacity - n))
            for i in n..<capacity { face.storeBytes(of: Int32(-1), toByteOffset: 4 * i, as: Int32.self) }
        }
        firstOut.storeBytes(of: Int32(clamping: n), as: Int32.self)
        return statusOK
    case .faces:
        let capacity = Int(dims[1])
        let n = loaded.faceRows.count / 4
        guard let outBufs, capacity >= n, let rows = outBufs[0] else { return statusInvalid }
        for i in 0..<(4 * capacity) { rows.storeBytes(of: i < 4 * n ? loaded.faceRows[i] : Int32(-1), toByteOffset: 4 * i, as: Int32.self) }
        firstOut.storeBytes(of: Int32(clamping: n), as: Int32.self)
        return statusOK
    }
}

/// Host memory a kernel instance owns: where the scalar / struct output goes when the caller
/// passes no host slab of its own (the ABI's fallback).
private let scratchBytes = 128

/// A host's default (Metal) path. Nothing is encoded on the command buffer: the kernels are CPU
/// work, done here straight into the buffers' host memory. The values have the same layout on
/// both backends (`f64` and `i32` only), and the scalar / struct output goes to the host slab,
/// where the host reads it once the call returns. The manifest marks every kernel `hostSync`, so
/// a host finishes GPU work on the input buffer before the call and picks up the outputs after.
private func encodeMetal(
    _ kernelIndex: UInt32, _ hostSlab: UnsafeMutableRawPointer?, _ hostOffset: Int, _ scratch: UnsafeMutableRawPointer?,
    _ dims: UnsafePointer<Int32>?, _ inBufs: UnsafePointer<UnsafeRawPointer?>?, _ inVals: UnsafePointer<UnsafeRawPointer?>?,
    _ outBufs: UnsafePointer<UnsafeMutableRawPointer?>?
) -> Int32 {
    #if canImport(Metal)
    func buffer(_ object: UnsafeRawPointer?) -> MTLBuffer? {
        guard let object, let b = Unmanaged<AnyObject>.fromOpaque(object).takeUnretainedValue() as? MTLBuffer, b.storageMode != .private else {
            return nil
        }
        return b
    }
    /// Tells Metal the CPU wrote to a buffer that keeps a separate GPU copy (Intel and external GPUs).
    func wrote(_ b: MTLBuffer, _ range: Range<Int>) {
        #if os(macOS)
        if b.storageMode == .managed, !range.isEmpty { b.didModifyRange(range) }
        #endif
    }
    guard let kernel = CadImportKernel(rawValue: kernelIndex) else { return statusBadKernel }
    guard let dims, let inBufs, dims[0] >= 0, let file = buffer(inBufs[0]), file.length >= Int(dims[0]) else { return statusInvalid }

    // Every output buffer must hold what its dimension promises before anything is written.
    let capacity = kernel == .scan ? 0 : max(0, Int(dims[1]))
    let needed: [Int]
    switch kernel {
    case .scan: needed = []
    case .tris: needed = [36 * capacity, 4 * capacity]
    case .faces: needed = [16 * capacity]
    }
    var outputs: [MTLBuffer] = []
    for (i, bytes) in needed.enumerated() {
        guard let outBufs, let b = buffer(outBufs[i]), b.length >= bytes else { return statusInvalid }
        outputs.append(b)
    }
    let valueBytes = kernel == .scan ? CadInfo.byteSize : 4
    var slab: MTLBuffer? = nil
    let value: UnsafeMutableRawPointer
    if hostSlab != nil {
        guard let b = buffer(hostSlab), hostOffset >= 0, hostOffset <= b.length - valueBytes else { return statusInvalid }
        slab = b
        value = b.contents() + hostOffset
    } else if let scratch {
        value = scratch
    } else {
        return statusInvalid
    }

    var fault: UInt32 = 0
    let pointers: [UnsafeMutableRawPointer?] = outputs.map { $0.contents() }
    let status = callC(kernelIndex, dims, [UnsafeRawPointer(file.contents())], inVals, pointers, [value], &fault)
    if status == statusOK {
        for (b, bytes) in zip(outputs, needed) { wrote(b, 0..<bytes) }
        if let slab { wrote(slab, hostOffset..<(hostOffset + valueBytes)) }
    }
    return status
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
            create_scratch: { _ in
                let p = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 16)
                p.initializeMemory(as: UInt8.self, repeating: 0, count: scratchBytes)
                return p
            },
            destroy_scratch: { $0?.deallocate() },
            encode_metal: { kernel, _, _, _, _, slab, offset, _, scratch, _, dims, inBufs, inVals, outBufs, _ in
                encodeMetal(kernel, slab, offset, scratch, dims, inBufs, inVals, outBufs)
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

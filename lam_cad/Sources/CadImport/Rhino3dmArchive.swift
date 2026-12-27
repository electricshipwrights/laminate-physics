import Foundation

/// 16-byte id in the byte order a 3DM archive stores it.
struct Rhino3dmUuid: Hashable, Sendable {
    var lo: UInt64
    var hi: UInt64

    init(lo: UInt64, hi: UInt64) {
        self.lo = lo
        self.hi = hi
    }

    /// From the canonical text form (`60B5DBC5-E660-11d3-BFE4-0010830122F0`). The first three
    /// fields are stored little-endian, the last eight bytes as written.
    init(_ text: String) {
        let digits = text.utf8.compactMap { c -> UInt8? in
            switch c {
            case 0x30...0x39: return c - 0x30
            case 0x41...0x46: return c - 0x41 + 10
            case 0x61...0x66: return c - 0x61 + 10
            default: return nil
            }
        }
        precondition(digits.count == 32, "malformed UUID literal")
        let b = (0..<16).map { digits[2 * $0] << 4 | digits[2 * $0 + 1] }
        let file = [b[3], b[2], b[1], b[0], b[5], b[4], b[7], b[6]] + b[8...]
        var lo: UInt64 = 0
        var hi: UInt64 = 0
        for k in 0..<8 {
            lo |= UInt64(file[k]) << UInt64(8 * k)
            hi |= UInt64(file[8 + k]) << UInt64(8 * k)
        }
        self.lo = lo
        self.hi = hi
    }
}

/// Chunk typecodes of the openNURBS archive format.
enum Rhino3dmCode {
    static let short: UInt32 = 0x8000_0000
    static let crc: UInt32 = 0x0000_8000
    static let table: UInt32 = 0x1000_0000
    static let record: UInt32 = 0x2000_0000
    static let interface: UInt32 = 0x0200_0000

    static let endOfFile: UInt32 = 0x0000_7FFF
    static let endOfTable: UInt32 = 0xFFFF_FFFF
    static let anonymous: UInt32 = 0x4000_8000
    static let modelAttributes: UInt32 = 0x4000_8002

    static let propertiesTable = table | 0x0014
    static let settingsTable = table | 0x0015
    static let layerTable = table | 0x0011
    static let objectTable = table | 0x0013
    static let instanceDefinitionTable = table | 0x0021

    static let openNurbsVersion = record | short | 0x0026
    static let unitsAndTolerances = record | crc | 0x0031
    static let layerRecord = record | crc | 0x0050
    static let objectRecord = record | crc | 0x0070
    static let instanceDefinitionRecord = record | crc | 0x0076

    static let objectType = interface | short | 0x0071
    static let objectAttributes = interface | crc | 0x0072
    static let objectEnd = interface | short | 0x007F

    static let classChunk: UInt32 = 0x0002_7FFA
    static let classUuid: UInt32 = 0x0002_FFFB
    static let classData: UInt32 = 0x0002_FFFC
}

/// Cursor over a 3DM archive: little-endian scalars and length-delimited chunks.
///
/// `limit` is the end of the innermost open chunk, so a damaged or unfamiliar record can never
/// read into its neighbours; `chunk` always leaves the cursor at the end of the chunk it opened.
struct Rhino3dmArchive {
    let data: [UInt8]
    var pos: Int
    var limit: Int
    /// Archive version from the file header: 2, 3, 4, then 50, 60, 70, 80.
    var version: Int
    /// Version of openNURBS that wrote the file (0: not stated).
    var writer: UInt32 = 0
    /// Chunks open around the cursor. Objects nest (a polycurve holds curves, which may be
    /// polycurves), and every level of the file is a level of recursion in the reader.
    var depth = 0
    static let maxDepth = 64

    struct Header {
        var code: UInt32
        var value: Int64
        var isShort: Bool { code & Rhino3dmCode.short != 0 }
    }

    init(data: [UInt8], pos: Int, version: Int) {
        self.data = data
        self.pos = pos
        self.limit = data.count
        self.version = version
    }

    /// `true` when the writer is at least `threshold` (a year-month-day openNURBS version). Files
    /// that do not state a writer are judged by their archive version.
    func writerAtLeast(_ threshold: UInt32) -> Bool {
        writer == 0 ? version >= 4 : writer >= threshold
    }

    var remaining: Int { limit - pos }

    @inline(__always) private mutating func take<T>(_ type: T.Type) throws -> T {
        let n = MemoryLayout<T>.size
        guard pos >= 0, pos + n <= limit else { throw CadError.malformed("3DM: read past the end of a chunk") }
        let v = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: pos, as: T.self) }
        pos += n
        return v
    }

    mutating func skip(_ n: Int) throws {
        guard n >= 0, pos + n <= limit else { throw CadError.malformed("3DM: skip past the end of a chunk") }
        pos += n
    }

    mutating func u8() throws -> UInt8 { try take(UInt8.self) }
    mutating func u16() throws -> UInt16 { UInt16(littleEndian: try take(UInt16.self)) }
    mutating func u32() throws -> UInt32 { UInt32(littleEndian: try take(UInt32.self)) }
    mutating func i32() throws -> Int { Int(Int32(bitPattern: try u32())) }
    mutating func u64() throws -> UInt64 { UInt64(littleEndian: try take(UInt64.self)) }
    mutating func f32() throws -> Float { Float(bitPattern: try u32()) }
    mutating func f64() throws -> Double { Double(bitPattern: try u64()) }
    mutating func bool() throws -> Bool { try u8() != 0 }

    /// Element count of an array about to be read, checked against the bytes actually left.
    mutating func count(elementSize: Int) throws -> Int {
        let n = try i32()
        guard n >= 0, n <= remaining / max(elementSize, 1) else { throw CadError.malformed("3DM: array count \(n) does not fit its chunk") }
        return n
    }

    mutating func doubles(_ n: Int) throws -> [Double] {
        guard n >= 0, n <= remaining / 8 else { throw CadError.malformed("3DM: array does not fit its chunk") }
        var out = [Double](repeating: 0, count: n)
        for i in 0..<n { out[i] = try f64() }
        return out
    }

    mutating func doubleArray() throws -> [Double] { try doubles(try count(elementSize: 8)) }

    mutating func intArray() throws -> [Int] {
        let n = try count(elementSize: 4)
        var out = [Int](repeating: 0, count: n)
        for i in 0..<n { out[i] = try i32() }
        return out
    }

    mutating func point() throws -> V3 { V3(try f64(), try f64(), try f64()) }
    mutating func interval() throws -> (Double, Double) { (try f64(), try f64()) }
    mutating func uuid() throws -> Rhino3dmUuid { Rhino3dmUuid(lo: try u64(), hi: try u64()) }

    mutating func uuidArray() throws -> [Rhino3dmUuid] {
        let n = try count(elementSize: 16)
        var out: [Rhino3dmUuid] = []
        out.reserveCapacity(n)
        for _ in 0..<n { out.append(try uuid()) }
        return out
    }

    /// UTF-16 string: code-unit count including the terminator, then the code units.
    mutating func string() throws -> String {
        let n = Int(try u32())
        guard n <= remaining / 2 else { throw CadError.malformed("3DM: string does not fit its chunk") }
        var units = [UInt16](repeating: 0, count: n)
        for i in 0..<n { units[i] = try u16() }
        while units.last == 0 { units.removeLast() }
        return String(decoding: units, as: UTF16.self)
    }

    /// One-byte class version: major in the high nibble.
    mutating func classVersion() throws -> (major: Int, minor: Int) {
        let v = Int(try u8())
        return (v >> 4, v & 15)
    }

    mutating func header() throws -> Header {
        let code = try u32()
        if version >= 50 { return Header(code: code, value: Int64(bitPattern: try u64())) }
        let raw = try u32()
        // Short chunks carry a signed value; long chunks an unsigned length.
        return Header(code: code, value: code & Rhino3dmCode.short != 0 ? Int64(Int32(bitPattern: raw)) : Int64(raw))
    }

    /// Opens the chunk at the cursor, runs `body` confined to it and leaves the cursor at its end,
    /// whether or not `body` consumed it or threw.
    mutating func chunk<R>(_ body: (inout Rhino3dmArchive, Header) throws -> R) throws -> R {
        let h = try header()
        let saved = limit
        var end = pos
        if !h.isShort {
            guard h.value >= 0, h.value <= Int64(saved - pos) else { throw CadError.malformed("3DM: chunk runs past its container") }
            end = pos + Int(h.value)
        }
        guard depth < Rhino3dmArchive.maxDepth else { throw CadError.malformed("3DM: chunks nested more than \(Rhino3dmArchive.maxDepth) deep") }
        limit = end
        depth += 1
        defer {
            pos = end
            limit = saved
            depth -= 1
        }
        return try body(&self, h)
    }

    mutating func skipChunk() throws {
        try chunk { _, _ in }
    }

    /// A chunk that starts with a 32-bit major and minor version.
    mutating func versionedChunk<R>(
        _ code: UInt32 = Rhino3dmCode.anonymous, _ body: (inout Rhino3dmArchive, Int, Int) throws -> R
    ) throws -> R {
        try chunk { a, h -> R in
            guard h.code == code else { throw CadError.malformed("3DM: unexpected chunk \(String(h.code, radix: 16))") }
            let major = try a.i32()
            let minor = try a.i32()
            return try body(&a, major, minor)
        }
    }

    /// An anonymous chunk holding an array: one-byte version, element count, elements.
    /// `elementSize` is the fewest bytes one element takes, so that the count (and whatever the
    /// caller sets aside for it) is bounded by the bytes that are really there.
    mutating func arrayChunk<R>(elementSize: Int = 1, _ body: (inout Rhino3dmArchive, Int, Int) throws -> R) throws -> R {
        try chunk { a, h -> R in
            guard h.code == Rhino3dmCode.anonymous else { throw CadError.malformed("3DM: expected an array chunk") }
            let v = try a.classVersion()
            guard v.major == 1 else { throw CadError.unsupportedFormat("3DM array version \(v.major)") }
            let n = try a.i32()
            guard n >= 0, n <= a.remaining / max(elementSize, 1) else { throw CadError.malformed("3DM: array count \(n) does not fit its chunk") }
            return try body(&a, n, v.minor)
        }
    }

    /// A polymorphic object: class id, then its data. User data that follows is skipped.
    mutating func object<R>(_ body: (inout Rhino3dmArchive, Rhino3dmUuid) throws -> R) throws -> R {
        try chunk { a, h -> R in
            guard h.code == Rhino3dmCode.classChunk else { throw CadError.malformed("3DM: expected an object chunk") }
            let id = try a.chunk { a, h -> Rhino3dmUuid in
                guard h.code == Rhino3dmCode.classUuid else { throw CadError.malformed("3DM: object has no class id") }
                return try a.uuid()
            }
            return try a.chunk { a, h -> R in
                guard h.code == Rhino3dmCode.classData else { throw CadError.malformed("3DM: object has no data") }
                return try body(&a, id)
            }
        }
    }

    /// Compressed buffer: declared size, then (when non-empty) a CRC, a method byte and either the
    /// raw bytes or a chunk holding a zlib stream. `nil` when the buffer is empty.
    mutating func compressedBuffer(inflate: Bool = true) throws -> [UInt8]? {
        let size = Int(try u32())
        if size == 0 { return nil }
        try skip(4)
        switch try u8() {
        case 0:
            guard size <= remaining else { throw CadError.malformed("3DM: buffer does not fit its chunk") }
            let out = inflate ? Array(data[pos..<(pos + size)]) : []
            pos += size
            return out
        case 1:
            return try chunk { a, h -> [UInt8] in
                guard h.code == Rhino3dmCode.anonymous, a.remaining > 4 else { throw CadError.malformed("3DM: bad compressed buffer") }
                if !inflate { return [] }
                return try Inflate.zlib(a.data, a.pos..<(a.limit - 4), expectedSize: size)
            }
        default:
            throw CadError.unsupportedFormat("3DM buffer compression method")
        }
    }
}

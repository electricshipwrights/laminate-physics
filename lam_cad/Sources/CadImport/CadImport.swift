import Foundation

/// Front door: detect the format of a CAD file and read it into a `CadModel`.
public enum CadImporter {
    /// Format from the file's leading bytes, falling back to the file name's extension.
    public static func detectFormat(_ data: [UInt8], fileName: String? = nil) -> CadFormat? {
        func hasPrefix(_ s: String, at offset: Int = 0) -> Bool {
            let p = Array(s.utf8)
            return data.count >= offset + p.count && data[offset..<(offset + p.count)].elementsEqual(p)
        }
        if hasPrefix("3D Geometry File Format ") { return .rhino3dm }
        var i = 0
        if hasPrefix("\u{FEFF}") { i = 3 }
        while i < data.count && (data[i] == 0x20 || data[i] == 0x09 || data[i] == 0x0A || data[i] == 0x0D) { i += 1 }
        if hasPrefix("ISO-10303-21", at: i) { return .step }
        // IGES: fixed 80-column records with the section letter in column 73.
        var eol = 0
        while eol < data.count && data[eol] != 0x0A && data[eol] != 0x0D { eol += 1 }
        // The start section's sequence number fills columns 74 to 80: blanks, then digits.
        if eol >= 74 && data[72] == 0x53 {
            let sequence = data[73..<min(eol, 80)]
            func isDigit(_ c: UInt8) -> Bool { c >= 0x30 && c <= 0x39 }
            if sequence.allSatisfy({ $0 == 0x20 || isDigit($0) }) && sequence.contains(where: isDigit) { return .iges }
        }
        switch (fileName ?? "").split(separator: ".").last.map({ $0.lowercased() }) {
        case "step", "stp", "p21": return .step
        case "iges", "igs": return .iges
        case "3dm": return .rhino3dm
        default: return nil
        }
    }

    public static func read(_ data: [UInt8], format: CadFormat? = nil, fileName: String? = nil) throws -> CadModel {
        guard let f = format ?? detectFormat(data, fileName: fileName) else {
            throw CadError.unsupportedFormat("not a STEP, IGES or Rhino 3DM file")
        }
        var model: CadModel
        switch f {
        case .iges: model = try IgesReader.read(data)
        case .step: model = try StepReader.read(data)
        case .rhino3dm: model = try Rhino3dmReader.read(data)
        }
        model.finish()
        return model
    }

    public static func read(path: String) throws -> CadModel {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        return try read([UInt8](data), fileName: path)
    }
}

public enum StlWriter {
    /// Binary STL (little-endian, 32-bit floats).
    public static func binary(_ triangles: [Triangle]) -> Data {
        var out = Data(count: 80)
        var n = UInt32(triangles.count).littleEndian
        withUnsafeBytes(of: &n) { out.append(contentsOf: $0) }
        out.reserveCapacity(84 + 50 * triangles.count)
        var record = [UInt8](repeating: 0, count: 50)
        for t in triangles {
            let nrm = normalize(cross(t.b - t.a, t.c - t.a))
            let v: [Float] = [
                Float(nrm.x), Float(nrm.y), Float(nrm.z), Float(t.a.x), Float(t.a.y), Float(t.a.z),
                Float(t.b.x), Float(t.b.y), Float(t.b.z), Float(t.c.x), Float(t.c.y), Float(t.c.z),
            ]
            for (k, f) in v.enumerated() {
                let bits = f.bitPattern.littleEndian
                record[4 * k] = UInt8(truncatingIfNeeded: bits)
                record[4 * k + 1] = UInt8(truncatingIfNeeded: bits >> 8)
                record[4 * k + 2] = UInt8(truncatingIfNeeded: bits >> 16)
                record[4 * k + 3] = UInt8(truncatingIfNeeded: bits >> 24)
            }
            out.append(contentsOf: record)
        }
        return out
    }
}

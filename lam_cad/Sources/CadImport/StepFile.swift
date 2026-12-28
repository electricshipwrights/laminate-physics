import Foundation

/// One parameter of an ISO 10303-21 ("Part 21") entity instance.
enum StepValue {
    /// `$`
    case null
    /// `*`
    case derived
    case int(Int)
    case real(Double)
    case string(String)
    /// `.NAME.`, stored without the dots.
    case enumeration(String)
    /// `#123`
    case ref(Int)
    case list([StepValue])
    /// `KEYWORD(...)`, for example `LENGTH_MEASURE(25.4)`.
    case typed(String, [StepValue])

    var ref: Int? {
        if case .ref(let i) = self { return i }
        return nil
    }

    var double: Double? {
        switch self {
        case .real(let d): return d
        case .int(let i): return Double(i)
        case .typed(_, let a): return a.first?.double
        default: return nil
        }
    }

    var int: Int? {
        switch self {
        case .int(let i): return i
        case .real(let d) where d == d.rounded() && abs(d) < 1e15: return Int(d)
        default: return nil
        }
    }

    var list: [StepValue]? {
        if case .list(let l) = self { return l }
        return nil
    }

    var string: String? {
        if case .string(let s) = self { return s }
        return nil
    }

    var name: String? {
        if case .enumeration(let s) = self { return s }
        return nil
    }

    var bool: Bool? {
        switch name {
        case "T": return true
        case "F": return false
        default: return nil
        }
    }

    var refs: [Int] { list?.compactMap { $0.ref } ?? [] }
    var doubles: [Double] { list?.compactMap { $0.double } ?? [] }
}

/// A parsed entity instance: one part for `#1 = NAME(...)`, several for the complex form
/// `#1 = (A(...) B(...))`.
struct StepRecord {
    var parts: [(name: String, args: [StepValue])]

    /// Keyword of a simple instance; empty for a complex one.
    var name: String { parts.count == 1 ? parts[0].name : "" }

    func args(_ part: String) -> [StepValue]? {
        for p in parts where p.name == part { return p.args }
        return nil
    }

    func has(_ part: String) -> Bool { parts.contains { $0.name == part } }
}

/// Index over the entity instances of a Part 21 file. Instances are parsed on demand.
struct StepFile {
    private let bytes: [UInt8]
    /// Instance ids in file order.
    private(set) var ids: [Int] = []
    private var slot: [Int: Int] = [:]
    private var starts: [Int] = []
    private var ends: [Int] = []
    /// Keyword code per instance (`-1`: complex).
    private var code: [Int32] = []
    private var names: [String] = []
    private var codeOf: [String: Int32] = [:]
    private var members: [[Int]] = []
    private(set) var complexIds: [Int] = []
    private var complexCache: [Int: StepRecord] = [:]

    init(_ data: [UInt8]) throws {
        bytes = data
        var hashed: [UInt64: Int32] = [:]
        data.withUnsafeBufferPointer { buf in
            guard let p = buf.baseAddress else { return }
            let n = buf.count
            var i = 0
            // Statement by statement; quotes and comments can hold any character.
            while i < n {
                StepFile.skipSpace(p, &i, n)
                if i >= n { break }
                var id = -1
                var start = -1
                var kw: Int32 = -2
                if p[i] == 0x23 {  // '#'
                    var j = i + 1
                    var v = 0
                    var digits = 0
                    while j < n, p[j] >= 0x30, p[j] <= 0x39, digits < 18 {
                        v = v * 10 + Int(p[j] - 0x30)
                        j += 1
                        digits += 1
                    }
                    StepFile.skipSpace(p, &j, n)
                    if digits > 0, j < n, p[j] == 0x3D {  // '='
                        j += 1
                        StepFile.skipSpace(p, &j, n)
                        id = v
                        start = j
                        if j < n, p[j] == 0x28 {
                            kw = -1
                        } else {
                            var h: UInt64 = 0xcbf2_9ce4_8422_2325
                            var k = j
                            while k < n, StepFile.isKeyword(p[k]) {
                                h = (h ^ UInt64(p[k] >= 0x61 ? p[k] - 0x20 : p[k])) &* 0x0000_0100_0000_01B3
                                k += 1
                            }
                            if let c = hashed[h] {
                                kw = c
                            } else if k > j {
                                let s = String(decoding: UnsafeBufferPointer(start: p + j, count: k - j), as: UTF8.self).uppercased()
                                let c = Int32(names.count)
                                names.append(s)
                                codeOf[s] = c
                                members.append([])
                                hashed[h] = c
                                kw = c
                            }
                        }
                        i = j
                    }
                }
                // To the terminating ';'.
                while i < n {
                    let c = p[i]
                    if c == 0x3B { break }
                    if c == 0x27 {  // quoted string; a doubled quote re-enters at once
                        i += 1
                        while i < n, p[i] != 0x27 { i += 1 }
                    } else if c == 0x2F, i + 1 < n, p[i + 1] == 0x2A {
                        i += 2
                        while i + 1 < n, !(p[i] == 0x2A && p[i + 1] == 0x2F) { i += 1 }
                        i += 1
                    }
                    i += 1
                }
                if id >= 0, kw != -2, slot[id] == nil {
                    slot[id] = ids.count
                    ids.append(id)
                    starts.append(start)
                    ends.append(min(i, n))
                    code.append(kw)
                    if kw >= 0 { members[Int(kw)].append(id) } else { complexIds.append(id) }
                }
                i += 1
            }
        }
        if ids.isEmpty { throw CadError.malformed("no entity instances found in the STEP file") }
    }

    /// Ids of the simple instances with this keyword, in file order.
    func ids(of type: String) -> [Int] {
        guard let c = codeOf[type] else { return [] }
        return members[Int(c)]
    }

    /// Keyword of a simple instance; empty for a complex or unknown one.
    func type(_ id: Int) -> String {
        guard let s = slot[id], code[s] >= 0 else { return "" }
        return names[Int(code[s])]
    }

    func isComplex(_ id: Int) -> Bool {
        guard let s = slot[id] else { return false }
        return code[s] < 0
    }

    /// All simple keywords present in the file.
    var types: [String] { names }

    mutating func record(_ id: Int) -> StepRecord? {
        guard let s = slot[id] else { return nil }
        let complex = code[s] < 0
        if complex, let c = complexCache[id] { return c }
        let start = starts[s], end = ends[s]
        let rec = bytes.withUnsafeBufferPointer { buf -> StepRecord? in
            guard let p = buf.baseAddress else { return nil }
            var i = start
            var parts: [(name: String, args: [StepValue])] = []
            StepFile.skipSpace(p, &i, end)
            if complex {
                i += 1
                while i < end {
                    StepFile.skipSpace(p, &i, end)
                    if i >= end || p[i] == 0x29 { break }
                    guard let part = StepFile.parsePart(p, &i, end) else { return nil }
                    parts.append(part)
                }
            } else {
                guard let part = StepFile.parsePart(p, &i, end) else { return nil }
                parts.append(part)
            }
            return parts.isEmpty ? nil : StepRecord(parts: parts)
        }
        if complex, let r = rec { complexCache[id] = r }
        return rec
    }

    /// Text of the header section's `FILE_SCHEMA`, for diagnostics.
    var schema: String {
        let needle = Array("FILE_SCHEMA".utf8)
        let limit = min(bytes.count, 8192)
        var i = 0
        while i + needle.count < limit {
            if bytes[i] == needle[0], bytes[i..<(i + needle.count)].elementsEqual(needle) {
                var j = i + needle.count
                var out: [UInt8] = []
                var inside = false
                while j < limit, bytes[j] != 0x3B {
                    if bytes[j] == 0x27 { inside.toggle() } else if inside { out.append(bytes[j]) }
                    j += 1
                }
                return String(decoding: out, as: UTF8.self)
            }
            i += 1
        }
        return ""
    }

    // MARK: Lexer

    @inline(__always) private static func isKeyword(_ c: UInt8) -> Bool {
        (c >= 0x41 && c <= 0x5A) || (c >= 0x61 && c <= 0x7A) || (c >= 0x30 && c <= 0x39) || c == 0x5F || c == 0x2D || c == 0x21
    }

    private static func skipSpace(_ p: UnsafePointer<UInt8>, _ i: inout Int, _ n: Int) {
        while i < n {
            let c = p[i]
            if c == 0x20 || c == 0x0A || c == 0x0D || c == 0x09 || c == 0x0C {
                i += 1
            } else if c == 0x2F, i + 1 < n, p[i + 1] == 0x2A {
                i += 2
                while i + 1 < n, !(p[i] == 0x2A && p[i + 1] == 0x2F) { i += 1 }
                i = min(n, i + 2)
            } else {
                break
            }
        }
    }

    private static func parsePart(_ p: UnsafePointer<UInt8>, _ i: inout Int, _ n: Int) -> (name: String, args: [StepValue])? {
        let s = i
        while i < n, isKeyword(p[i]) { i += 1 }
        guard i > s else { return nil }
        let name = String(decoding: UnsafeBufferPointer(start: p + s, count: i - s), as: UTF8.self).uppercased()
        skipSpace(p, &i, n)
        guard i < n, p[i] == 0x28 else { return nil }
        i += 1
        return (name, parseList(p, &i, n, depth: 0))
    }

    /// Values up to the closing parenthesis; `i` starts just after the opening one.
    private static func parseList(_ p: UnsafePointer<UInt8>, _ i: inout Int, _ n: Int, depth: Int) -> [StepValue] {
        var out: [StepValue] = []
        while i < n {
            skipSpace(p, &i, n)
            if i >= n { break }
            let c = p[i]
            if c == 0x29 {
                i += 1
                break
            }
            if c == 0x2C {
                i += 1
                continue
            }
            out.append(parseValue(p, &i, n, depth: depth))
        }
        return out
    }

    private static let pow10: [Double] = (0...22).map { pow(10, Double($0)) }

    private static func parseValue(_ p: UnsafePointer<UInt8>, _ i: inout Int, _ n: Int, depth: Int) -> StepValue {
        let c = p[i]
        switch c {
        case 0x24:  // $
            i += 1
            return .null
        case 0x2A:  // *
            i += 1
            return .derived
        case 0x23:  // #
            i += 1
            var v = 0
            while i < n, p[i] >= 0x30, p[i] <= 0x39 {
                v = v &* 10 &+ Int(p[i] - 0x30)
                i += 1
            }
            return .ref(v)
        case 0x27:  // '
            i += 1
            var out: [UInt8] = []
            while i < n {
                if p[i] == 0x27 {
                    if i + 1 < n, p[i + 1] == 0x27 {
                        out.append(0x27)
                        i += 2
                        continue
                    }
                    i += 1
                    break
                }
                out.append(p[i])
                i += 1
            }
            return .string(String(decoding: out, as: UTF8.self))
        case 0x22:  // "binary"
            i += 1
            while i < n, p[i] != 0x22 { i += 1 }
            i += 1
            return .null
        case 0x28:  // (
            i += 1
            if depth > 64 { return .null }
            return .list(parseList(p, &i, n, depth: depth + 1))
        case 0x2E where !(i + 1 < n && p[i + 1] >= 0x30 && p[i + 1] <= 0x39):  // .ENUM.
            i += 1
            let s = i
            while i < n, p[i] != 0x2E, isKeyword(p[i]) { i += 1 }
            let name = String(decoding: UnsafeBufferPointer(start: p + s, count: i - s), as: UTF8.self).uppercased()
            if i < n, p[i] == 0x2E { i += 1 }
            return .enumeration(name)
        default:
            break
        }
        if (c >= 0x30 && c <= 0x39) || c == 0x2B || c == 0x2D || c == 0x2E {
            return parseNumber(p, &i, n)
        }
        if isKeyword(c) {
            let s = i
            while i < n, isKeyword(p[i]) { i += 1 }
            let name = String(decoding: UnsafeBufferPointer(start: p + s, count: i - s), as: UTF8.self).uppercased()
            skipSpace(p, &i, n)
            if i < n, p[i] == 0x28 {
                i += 1
                if depth > 64 { return .null }
                return .typed(name, parseList(p, &i, n, depth: depth + 1))
            }
            return .enumeration(name)
        }
        // Unknown character: step over it so the caller always makes progress.
        i += 1
        return .null
    }

    private static func parseNumber(_ p: UnsafePointer<UInt8>, _ i: inout Int, _ n: Int) -> StepValue {
        let s = i
        var negative = false
        if p[i] == 0x2B || p[i] == 0x2D {
            negative = p[i] == 0x2D
            i += 1
        }
        var mantissa: UInt64 = 0
        var exp10 = 0
        var lost = false
        var real = false
        while i < n, p[i] >= 0x30, p[i] <= 0x39 {
            if mantissa < 100_000_000_000_000_000 {
                mantissa = mantissa * 10 + UInt64(p[i] - 0x30)
            } else {
                exp10 += 1
                lost = true
            }
            i += 1
        }
        if i < n, p[i] == 0x2E {
            real = true
            i += 1
            while i < n, p[i] >= 0x30, p[i] <= 0x39 {
                if mantissa < 100_000_000_000_000_000 {
                    mantissa = mantissa * 10 + UInt64(p[i] - 0x30)
                    exp10 -= 1
                } else {
                    lost = true
                }
                i += 1
            }
        }
        if i < n, p[i] == 0x45 || p[i] == 0x65 || p[i] == 0x44 || p[i] == 0x64 {
            var j = i + 1
            var eneg = false
            if j < n, p[j] == 0x2B || p[j] == 0x2D {
                eneg = p[j] == 0x2D
                j += 1
            }
            if j < n, p[j] >= 0x30, p[j] <= 0x39 {
                var e = 0
                while j < n, p[j] >= 0x30, p[j] <= 0x39 {
                    if e < 100_000 { e = e * 10 + Int(p[j] - 0x30) }
                    j += 1
                }
                exp10 += eneg ? -e : e
                real = true
                i = j
            }
        }
        if i == s || (i == s + 1 && (p[s] == 0x2B || p[s] == 0x2D || p[s] == 0x2E)) {
            i = max(i, s + 1)
            return .null
        }
        if !real, !lost, mantissa <= UInt64(Int.max) {
            return .int(negative ? -Int(mantissa) : Int(mantissa))
        }
        var v: Double
        if !lost, mantissa <= (1 << 53), abs(exp10) <= 22 {
            // One correctly rounded operation on two exact doubles.
            v = Double(mantissa)
            v = exp10 < 0 ? v / pow10[-exp10] : v * pow10[exp10]
            if negative { v = -v }
        } else {
            var buf = [CChar](repeating: 0, count: i - s + 1)
            for k in 0..<(i - s) {
                let ch = p[s + k]
                buf[k] = CChar(bitPattern: (ch == 0x44 || ch == 0x64) ? 0x45 : ch)
            }
            v = buf.withUnsafeMutableBufferPointer { strtod($0.baseAddress!, nil) }
        }
        // `1E999` overflows to infinity: not a value any entity can use.
        return v.isFinite ? .real(v) : .null
    }
}

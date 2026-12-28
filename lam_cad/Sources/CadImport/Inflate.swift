import Foundation

/// zlib (RFC 1950) / DEFLATE (RFC 1951) decompression, for the compressed buffers inside 3DM files.
enum Inflate {
    /// Largest buffer that will be inflated. The declared size is read from the file before a
    /// single byte is decoded, so it has to be believable before memory is set aside for it.
    static let maxOutput = 1 << 30
    /// DEFLATE cannot expand its input by more than this factor (a run of 258-byte matches at
    /// two bits each).
    static let maxRatio = 1032

    /// Decompresses the zlib stream in `data[range]`: two header bytes, the DEFLATE data and an
    /// Adler-32 checksum of the result. The output must be exactly `expectedSize` bytes.
    static func zlib(_ data: [UInt8], _ range: Range<Int>, expectedSize: Int) throws -> [UInt8] {
        guard range.count >= 6, range.lowerBound >= 0, range.upperBound <= data.count else {
            throw CadError.malformed("compressed buffer is too short")
        }
        guard expectedSize >= 0, expectedSize <= maxOutput, expectedSize / maxRatio <= range.count else {
            throw CadError.malformed("compressed buffer declares \(expectedSize) bytes, more than its \(range.count) bytes can hold")
        }
        let cmf = Int(data[range.lowerBound])
        let flg = Int(data[range.lowerBound + 1])
        guard cmf & 0x0F == 8, cmf >> 4 <= 7, (cmf << 8 | flg) % 31 == 0, flg & 0x20 == 0 else {
            throw CadError.malformed("compressed buffer is not a zlib stream")
        }
        return try data.withUnsafeBufferPointer { buf in
            let trailer = range.upperBound - 4
            var d = Decoder(input: buf, pos: range.lowerBound + 2, end: trailer, expectedSize: expectedSize)
            try d.run()
            guard d.out.count == expectedSize else {
                throw CadError.malformed("compressed buffer inflates to \(d.out.count) bytes, expected \(expectedSize)")
            }
            let stored = UInt32(buf[trailer]) << 24 | UInt32(buf[trailer + 1]) << 16 | UInt32(buf[trailer + 2]) << 8 | UInt32(buf[trailer + 3])
            guard adler32(d.out) == stored else { throw CadError.malformed("compressed buffer fails its checksum") }
            return d.out
        }
    }

    static func adler32(_ bytes: [UInt8]) -> UInt32 {
        var a: UInt32 = 1
        var b: UInt32 = 0
        var i = 0
        // 5552 bytes is the most that can be summed before the 32-bit sums need reducing.
        while i < bytes.count {
            let stop = min(bytes.count, i + 5552)
            while i < stop {
                a &+= UInt32(bytes[i])
                b &+= a
                i += 1
            }
            a %= 65521
            b %= 65521
        }
        return b << 16 | a
    }

    /// Canonical Huffman code as a direct lookup table indexed by the next `maxBits` input bits
    /// (DEFLATE packs codes most-significant bit first into a least-significant-bit-first stream,
    /// so the table is indexed by bit-reversed codes). Entry: `symbol << 4 | length`, 0 = invalid.
    private struct Huffman {
        var table: [UInt16]
        var maxBits: Int

        init(lengths: [UInt8]) throws {
            var count = [Int](repeating: 0, count: 16)
            for l in lengths { count[Int(l)] += 1 }
            count[0] = 0
            var maxBits = 15
            while maxBits > 1 && count[maxBits] == 0 { maxBits -= 1 }
            var left = 1
            for len in 1...15 {
                left = left << 1 - count[len]
                if left < 0 { throw CadError.malformed("compressed buffer: over-subscribed Huffman code") }
            }
            var next = [Int](repeating: 0, count: 16)
            var code = 0
            for len in 1...15 {
                code = (code + count[len - 1]) << 1
                next[len] = code
            }
            var table = [UInt16](repeating: 0, count: 1 << maxBits)
            for (symbol, l) in lengths.enumerated() where l != 0 {
                let len = Int(l)
                let c = next[len]
                next[len] += 1
                var reversed = 0
                for b in 0..<len where c & (1 << b) != 0 { reversed |= 1 << (len - 1 - b) }
                let entry = UInt16(symbol << 4 | len)
                var i = reversed
                while i < table.count {
                    table[i] = entry
                    i += 1 << len
                }
            }
            self.table = table
            self.maxBits = maxBits
        }
    }

    private static let lengthBase: [Int] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ]
    private static let lengthExtra: [Int] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ]
    private static let distBase: [Int] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
        8193, 12289, 16385, 24577,
    ]
    private static let distExtra: [Int] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ]
    private static let codeLengthOrder: [Int] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15]

    private struct Decoder {
        let input: UnsafeBufferPointer<UInt8>
        var pos: Int
        let end: Int
        let expectedSize: Int
        var bitBuf: UInt64 = 0
        var bitCount = 0
        /// Zero bits supplied past the end of the input; consuming any of them is an error.
        var padded = 0
        var out: [UInt8] = []

        init(input: UnsafeBufferPointer<UInt8>, pos: Int, end: Int, expectedSize: Int) {
            self.input = input
            self.pos = pos
            self.end = end
            self.expectedSize = expectedSize
            out.reserveCapacity(expectedSize)
        }

        @inline(__always) mutating func fill(_ n: Int) {
            while bitCount < n {
                if pos < end {
                    bitBuf |= UInt64(input[pos]) << UInt64(bitCount)
                    pos += 1
                } else {
                    padded += 8
                }
                bitCount += 8
            }
        }

        @inline(__always) mutating func drop(_ n: Int) throws {
            bitBuf >>= UInt64(n)
            bitCount -= n
            if bitCount < padded { throw CadError.malformed("compressed buffer ends early") }
        }

        @inline(__always) mutating func bits(_ n: Int) throws -> Int {
            if n == 0 { return 0 }
            fill(n)
            let v = Int(bitBuf & ((1 << UInt64(n)) - 1))
            try drop(n)
            return v
        }

        @inline(__always) mutating func symbol(_ h: Huffman) throws -> Int {
            fill(h.maxBits)
            let e = h.table[Int(bitBuf & UInt64(h.table.count - 1))]
            if e == 0 { throw CadError.malformed("compressed buffer: invalid Huffman code") }
            try drop(Int(e & 15))
            return Int(e >> 4)
        }

        mutating func run() throws {
            var last = false
            while !last {
                last = try bits(1) == 1
                switch try bits(2) {
                case 0:
                    // Stored block: skip to the next byte boundary, then LEN / NLEN.
                    try drop(bitCount % 8)
                    let len = try bits(16)
                    let nlen = try bits(16)
                    guard len == (~nlen & 0xFFFF) else { throw CadError.malformed("compressed buffer: bad stored block") }
                    guard out.count + len <= expectedSize else { throw CadError.malformed("compressed buffer is larger than declared") }
                    for _ in 0..<len { out.append(UInt8(try bits(8))) }
                case 1:
                    var lit = [UInt8](repeating: 8, count: 288)
                    for i in 144..<256 { lit[i] = 9 }
                    for i in 256..<280 { lit[i] = 7 }
                    try block(try Huffman(lengths: lit), try Huffman(lengths: [UInt8](repeating: 5, count: 30)))
                case 2:
                    let nLit = try bits(5) + 257
                    let nDist = try bits(5) + 1
                    let nCode = try bits(4) + 4
                    guard nLit <= 286, nDist <= 30 else { throw CadError.malformed("compressed buffer: bad code counts") }
                    var codeLengths = [UInt8](repeating: 0, count: 19)
                    for i in 0..<nCode { codeLengths[Inflate.codeLengthOrder[i]] = UInt8(try bits(3)) }
                    let codeCode = try Huffman(lengths: codeLengths)
                    var lengths = [UInt8](repeating: 0, count: nLit + nDist)
                    var i = 0
                    while i < lengths.count {
                        let s = try symbol(codeCode)
                        if s < 16 {
                            lengths[i] = UInt8(s)
                            i += 1
                            continue
                        }
                        var value: UInt8 = 0
                        var rep = 0
                        switch s {
                        case 16:
                            guard i > 0 else { throw CadError.malformed("compressed buffer: repeat with no previous length") }
                            value = lengths[i - 1]
                            rep = 3 + (try bits(2))
                        case 17: rep = 3 + (try bits(3))
                        default: rep = 11 + (try bits(7))
                        }
                        guard i + rep <= lengths.count else { throw CadError.malformed("compressed buffer: too many code lengths") }
                        for _ in 0..<rep {
                            lengths[i] = value
                            i += 1
                        }
                    }
                    guard lengths[256] != 0 else { throw CadError.malformed("compressed buffer: no end-of-block code") }
                    try block(try Huffman(lengths: Array(lengths[0..<nLit])), try Huffman(lengths: Array(lengths[nLit...])))
                default:
                    throw CadError.malformed("compressed buffer: reserved block type")
                }
            }
        }

        private mutating func block(_ lit: Huffman, _ dist: Huffman) throws {
            while true {
                let s = try symbol(lit)
                if s < 256 {
                    guard out.count < expectedSize else { throw CadError.malformed("compressed buffer is larger than declared") }
                    out.append(UInt8(s))
                    continue
                }
                if s == 256 { return }
                let li = s - 257
                guard li < 29 else { throw CadError.malformed("compressed buffer: invalid length code") }
                let len = Inflate.lengthBase[li] + (try bits(Inflate.lengthExtra[li]))
                let di = try symbol(dist)
                guard di < 30 else { throw CadError.malformed("compressed buffer: invalid distance code") }
                let distance = Inflate.distBase[di] + (try bits(Inflate.distExtra[di]))
                guard distance <= out.count else { throw CadError.malformed("compressed buffer: distance before start") }
                guard out.count + len <= expectedSize else { throw CadError.malformed("compressed buffer is larger than declared") }
                var from = out.count - distance
                for _ in 0..<len {
                    out.append(out[from])
                    from += 1
                }
            }
        }
    }
}

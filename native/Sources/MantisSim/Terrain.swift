import Foundation
import Metal
import simd

// MARK: - real-world scenery data (built by tools/world/build.py into Resources/world)
//
// Sim frame: x = east, z = south, y = metres above sea level; the origin is the midpoint of runway 10/28 at
// Meiringen air base (LSMM). Every raster is north-up, so (u, v) = ((x - x0) / size, (z - z0) / size).

struct Extent: Decodable {
    let x: Float, z: Float, size: Float
    let cell: Float?, n: Int?
    var min: SIMD2<Float> { SIMD2(x, z) }
    func contains(_ px: Float, _ pz: Float) -> Bool { px >= x && pz >= z && px <= x + size && pz <= z + size }
}

struct WorldMeta: Decodable {
    struct Runway: Decodable { let east: [Float], west: [Float]; let width: Float; let padAlong: Float?, halfAcross: Float? }
    struct Sun: Decodable { let dir: [Float]; let azimuth: Float, elevation: Float }
    let runway: Runway, sun: Sun
    let height: [String: Extent], ortho: [String: Extent], normal: [String: Extent], light: [String: Extent], veg: [String: Extent]
}

/// one square grid of terrain heights (uint16 decimetres at the nodes), memory-mapped
final class HeightLevel {
    let ext: Extent, n: Int, cell: Float
    private let data: Data
    private let p: UnsafePointer<UInt16>
    init(_ name: String, _ e: Extent) throws {
        ext = e; n = e.n!; cell = e.cell!
        data = try Data(contentsOf: World.url("\(name).r16"), options: .alwaysMapped)
        precondition(data.count == n * n * 2, "\(name).r16 has the wrong size")
        p = data.withUnsafeBytes { $0.baseAddress!.assumingMemoryBound(to: UInt16.self) }
    }
    @inline(__always) func node(_ i: Int, _ j: Int) -> Float { Float(p[j * n + i]) * 0.1 }
    /// same triangulation as the rendered mesh at full detail (diagonal from (i+1, j) to (i, j+1))
    @inline(__always) func sample(_ x: Float, _ z: Float) -> Float? {
        let gx = (x - ext.x) / cell, gz = (z - ext.z) / cell
        if gx < 0 || gz < 0 || gx >= Float(n - 1) || gz >= Float(n - 1) { return nil }
        let i = Int(gx), j = Int(gz), fx = gx - Float(i), fz = gz - Float(j)
        let a = node(i, j), b = node(i + 1, j), c = node(i, j + 1), d = node(i + 1, j + 1)
        if fx + fz < 1 { return a + (b - a) * fx + (c - a) * fz }
        return d + (c - d) * (1 - fx) + (b - d) * (1 - fz)
    }
    func range(i0: Int, j0: Int, count: Int) -> (Float, Float) {
        var lo = UInt16.max, hi = UInt16.min
        for j in j0...min(j0 + count, n - 1) { for i in i0...min(i0 + count, n - 1) { let v = p[j * n + i]; lo = Swift.min(lo, v); hi = Swift.max(hi, v) } }
        return (Float(lo) * 0.1, Float(hi) * 0.1)
    }
    func texture() -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r16Unorm, width: n, height: n, mipmapped: false)
        d.usage = [.shaderRead]; d.storageMode = .shared
        let t = GPUTex.device.makeTexture(descriptor: d)!
        t.replace(region: MTLRegionMake2D(0, 0, n, n), mipmapLevel: 0, withBytes: p, bytesPerRow: n * 2)
        return t
    }
}

/// a raw 8-bit raster (vegetation height, 0.25 m units), memory-mapped
final class ByteLevel {
    let ext: Extent, n: Int, cell: Float
    private let data: Data
    let p: UnsafePointer<UInt8>
    init(_ name: String, _ e: Extent) throws {
        ext = e; n = e.n!; cell = e.cell!
        data = try Data(contentsOf: World.url("\(name).r8"), options: .alwaysMapped)
        precondition(data.count == n * n, "\(name).r8 has the wrong size")
        p = data.withUnsafeBytes { $0.baseAddress!.assumingMemoryBound(to: UInt8.self) }
    }
    @inline(__always) func at(_ x: Float, _ z: Float) -> UInt8? {
        let i = Int((x - ext.x) / cell), j = Int((z - ext.z) / cell)
        if x < ext.x || z < ext.z || i >= n || j >= n { return nil }
        return p[j * n + i]
    }
}

enum Terrain {
    static let meta: WorldMeta = {
        do { return try JSONDecoder().decode(WorldMeta.self, from: Data(contentsOf: World.url("world.json"))) }
        catch { fatalError("world data missing (\(World.url("world.json").path)): run tools/world/build.sh first — \(error)") }
    }()
    static let hC = try! HeightLevel("hC", meta.height["C"]!)
    static let hD = try! HeightLevel("hD", meta.height["D"]!)
    static let hE = try! HeightLevel("hE", meta.height["E"]!)

    // runway 10/28: the aircraft starts at the east end and takes off towards the lake (runway 28)
    static let rwE = SIMD3<Float>(meta.runway.east[0], meta.runway.east[2], meta.runway.east[1])
    static let rwW = SIMD3<Float>(meta.runway.west[0], meta.runway.west[2], meta.runway.west[1])
    static let rwLen = simd_distance(SIMD2(rwE.x, rwE.z), SIMD2(rwW.x, rwW.z))
    static let rwDir = simd_normalize(SIMD3(rwW.x - rwE.x, 0, rwW.z - rwE.z))               // take-off direction
    static let rwRight = SIMD3<Float>(-rwDir.z, 0, rwDir.x)
    static let rwHeading = atan2f(rwDir.x, -rwDir.z)                                          // true heading, radians
    static let rwHalfW = meta.runway.width / 2
    static let startXZ = SIMD2<Float>(rwE.x, rwE.z) + SIMD2(rwDir.x, rwDir.z) * 70
    static let runwayElev = ground(startXZ.x, startXZ.y)
    static var startPos: SIMD3<Float> { SIMD3(startXZ.x, runwayElev + 1.43, startXZ.y) }
    static var startQ: simd_quatf { simd_quatf(angle: -rwHeading, axis: SIMD3(0, 1, 0)) }
    /// a point on / beside the runway: `along` metres from the east threshold, `right` metres to the right of the take-off direction
    static func rw(_ along: Float, _ right: Float, up: Float = 0) -> SIMD3<Float> {
        let p = SIMD2(rwE.x, rwE.z) + SIMD2(rwDir.x, rwDir.z) * along + SIMD2(rwRight.x, rwRight.z) * right
        return SIMD3(p.x, ground(p.x, p.y) + up, p.y)
    }

    static func build() { _ = runwayElev }

    @inline(__always) static func ground(_ x: Float, _ z: Float) -> Float {
        if let h = hC.sample(x, z) { return h }
        if let h = hD.sample(x, z) { return h }
        return hE.sample(x, z) ?? 0
    }
    static func surface(_ x: Float, _ z: Float) -> Float { ground(x, z) }
    static func normal(_ x: Float, _ z: Float) -> SIMD3<Float> {
        let e: Float = 10
        return simd_normalize(SIMD3(ground(x - e, z) - ground(x + e, z), 2 * e, ground(x, z - e) - ground(x, z + e)))
    }

    // small value-noise helpers (cloud cover map, procedural textures)
    @inline(__always) static func hash(_ ix: Int32, _ iz: Int32) -> Float {
        var h = ix &* 374761393 &+ iz &* 668265263
        h = (h ^ Int32(bitPattern: UInt32(bitPattern: h) >> 13)) &* 1274126177
        return Float(UInt32(bitPattern: h ^ Int32(bitPattern: UInt32(bitPattern: h) >> 16))) / 4294967296
    }
    @inline(__always) static func vnoise(_ x: Float, _ z: Float) -> Float {
        let fx0 = floor(x), fz0 = floor(z)
        let ix = Int32(fx0), iz = Int32(fz0), fx = x - fx0, fz = z - fz0
        let ux = fx * fx * (3 - 2 * fx), uz = fz * fz * (3 - 2 * fz)
        let a = hash(ix, iz), b = hash(ix + 1, iz), c = hash(ix, iz + 1), d = hash(ix + 1, iz + 1)
        return lerpf(lerpf(a, b, ux), lerpf(c, d, ux), uz)
    }
    static func fbm(_ x: Float, _ z: Float, _ oct: Int = 7) -> Float {
        var s: Float = 0, a: Float = 0.5, f: Float = 1
        for _ in 0..<oct { s += a * vnoise(x * f, z * f); f *= 2.03; a *= 0.5 }
        return s
    }
}

// MARK: - texture container written by build.py ('MTEX': ASTC or raw, with mip chain)

enum MTex {
    static func load(_ name: String) -> MTLTexture {
        let url = World.url("\(name).mtex")
        guard let data = try? Data(contentsOf: url, options: .alwaysMapped) else { fatalError("missing world texture \(url.path)") }
        return data.withUnsafeBytes { raw -> MTLTexture in
            let b = raw.baseAddress!
            func u32(_ o: Int) -> Int { Int(b.loadUnaligned(fromByteOffset: o, as: UInt32.self)) }
            precondition(u32(0) == 0x5845544D, "bad MTEX magic in \(name)")
            let fmt = u32(4), w = u32(8), h = u32(12), mips = u32(16), bw = u32(20), bh = u32(24), flags = u32(28)
            let srgb = flags & 1 != 0, hdr = flags & 2 != 0
            let pf: MTLPixelFormat
            var bpp = 0
            switch fmt {
            case 1:
                switch (bw, bh) {
                case (4, 4): pf = hdr ? .astc_4x4_hdr : (srgb ? .astc_4x4_srgb : .astc_4x4_ldr)
                case (5, 5): pf = hdr ? .astc_5x5_hdr : (srgb ? .astc_5x5_srgb : .astc_5x5_ldr)
                case (6, 6): pf = hdr ? .astc_6x6_hdr : (srgb ? .astc_6x6_srgb : .astc_6x6_ldr)
                case (8, 8): pf = hdr ? .astc_8x8_hdr : (srgb ? .astc_8x8_srgb : .astc_8x8_ldr)
                default: fatalError("unsupported ASTC block \(bw)x\(bh)")
                }
            case 2: pf = .rg8Unorm; bpp = 2
            case 3: pf = .r8Unorm; bpp = 1
            case 4: pf = srgb ? .rgba8Unorm_srgb : .rgba8Unorm; bpp = 4
            case 5: pf = .r16Unorm; bpp = 2
            default: fatalError("unsupported MTEX format \(fmt)")
            }
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: pf, width: w, height: h, mipmapped: mips > 1)
            d.mipmapLevelCount = mips
            d.usage = [.shaderRead]; d.storageMode = .shared
            let t = GPUTex.device.makeTexture(descriptor: d)!
            var o = 32
            for m in 0..<mips {
                let mw = u32(o), mh = u32(o + 4), len = u32(o + 8); o += 12
                precondition(mw == max(1, w >> m) && mh == max(1, h >> m), "\(name).mtex: mip \(m) is \(mw)x\(mh), expected \(max(1, w >> m))x\(max(1, h >> m))")
                let bpr = fmt == 1 ? ((mw + bw - 1) / bw) * 16 : mw * bpp
                t.replace(region: MTLRegionMake2D(0, 0, mw, mh), mipmapLevel: m, slice: 0, withBytes: b + o, bytesPerRow: bpr, bytesPerImage: len)
                o += len
            }
            return t
        }
    }
}

import Foundation
import SceneKit
import AppKit
import Metal
import simd

// MARK: - deterministic RNG

struct Rng {
    var s: UInt64
    init(_ seed: UInt64) { s = seed &+ 0x9E3779B97F4A7C15 }
    mutating func next() -> UInt64 { s &+= 0x9E3779B97F4A7C15; var z = s; z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9; z = (z ^ (z >> 27)) &* 0x94D049BB133111EB; return z ^ (z >> 31) }
    mutating func f() -> Float { Float(next() >> 40) / Float(1 << 24) }
    mutating func r(_ a: Float, _ b: Float) -> Float { a + (b - a) * f() }
}

// MARK: - GPU texture helper

enum GPUTex {
    static let device = MTLCreateSystemDefaultDevice()!
    static let queue = device.makeCommandQueue()!
    static func make(_ fmt: MTLPixelFormat, _ w: Int, _ h: Int, bytes: UnsafeRawPointer, bpr: Int, mips: Bool = true) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: w, height: h, mipmapped: mips)
        d.usage = [.shaderRead]; d.storageMode = .shared
        let t = device.makeTexture(descriptor: d)!
        t.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: bytes, bytesPerRow: bpr)
        if mips, let cb = queue.makeCommandBuffer(), let bl = cb.makeBlitCommandEncoder() {
            bl.generateMipmaps(for: t); bl.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        }
        return t
    }
}

// MARK: - baked world map (height, forest, farmland, urban) + cloud cover

struct Town { var c: SIMD2<Float>; var r: Float; var a: Float }

enum WorldMap {
    static let N = 2048
    static var size: Float { Terrain.size }
    static var offX: Float { Terrain.off }
    static var offZ: Float { Terrain.z0 + Terrain.off }
    static var height = [Float](), forest = [Float](), farm = [Float](), urban = [Float]()
    static var towns: [Town] = []
    static let coverN = 512, coverSize: Float = 72000, coverOffX: Float = -36000, coverOffZ: Float = -37000
    static var cover = [Float]()
    static let cloudAlt: Float = 2100

    static func coverAt(_ x: Float, _ z: Float) -> Float { smoothf(0.50, 0.72, Terrain.fbm(x / 5200 + 11, z / 5200 - 7, 5)) }

    static func runwayDist(_ x: Float, _ z: Float) -> Float {
        max(abs(x + 60) - 260, max(Terrain.rwZ0 - 300 - z, z - Terrain.rwZ1 - 300))
    }

    static func pickTowns() {
        var rng = Rng(42)
        towns = []
        for _ in 0..<6000 where towns.count < 7 {
            let x = rng.r(-13000, 13000), z = rng.r(-14000, 12000)
            if hypot(x, z + 1000) > 13000 { continue }
            let h = Terrain.ground(x, z)
            if h < 14 || h > 160 || runwayDist(x, z) < 2200 { continue }
            let r = rng.r(380, 720)
            var ok = Terrain.normal(x, z).y > 0.975
            for k in 0..<6 where ok {
                let a = Float(k) / 6 * 2 * .pi
                let px = x + cos(a) * r * 0.7, pz = z + sin(a) * r * 0.7
                let hh = Terrain.ground(px, pz)
                ok = hh > 6 && abs(hh - h) < 35 && Terrain.normal(px, pz).y > 0.95
            }
            if !ok || towns.contains(where: { simd_distance($0.c, SIMD2(x, z)) < 3800 }) { continue }
            towns.append(Town(c: SIMD2(x, z), r: r, a: rng.r(0, .pi)))
        }
    }

    static func build() {
        pickTowns()
        let n = N * N
        height = [Float](repeating: 0, count: n); forest = height; farm = height; urban = height
        let step = size / Float(N)
        height.withUnsafeMutableBufferPointer { H in forest.withUnsafeMutableBufferPointer { Fo in farm.withUnsafeMutableBufferPointer { Fa in urban.withUnsafeMutableBufferPointer { U in
            let hp = H.baseAddress!, fo = Fo.baseAddress!, fa = Fa.baseAddress!, up = U.baseAddress!
            DispatchQueue.concurrentPerform(iterations: N) { j in
                for i in 0..<N {
                    let x = offX + (Float(i) + 0.5) * step, z = offZ + (Float(j) + 0.5) * step
                    let h = Terrain.ground(x, z), nrm = Terrain.normal(x, z)
                    var u: Float = 0, near: Float = 0
                    for t in towns {
                        let d = simd_distance(t.c, SIMD2(x, z))
                        u = max(u, 1 - smoothf(t.r * 0.8, t.r * 1.15, d))
                        near = max(near, 1 - smoothf(1500, 5000, d))
                    }
                    let rwEx = smoothf(150, 500, runwayDist(x, z))
                    let low = 1 - smoothf(120, 260, h), shore = smoothf(4, 12, h), flat = smoothf(0.94, 0.985, nrm.y)
                    let patch = smoothf(0.45, 0.58, Terrain.fbm(x / 2400 + 5, z / 2400 + 9, 4) + near * 0.15)
                    let f = smoothf(0.15, 0.45, low * shore * flat * patch * (1 - u) * rwEx * max(near, 0.3))
                    var fv = smoothf(0.40, 0.58, Terrain.fbm(x / 1300 + 40, z / 1300, 5)) * smoothf(8, 30, h) * (1 - smoothf(1150, 1500, h)) * smoothf(0.70, 0.84, nrm.y)
                    fv *= (1 - f) * (1 - u) * rwEx
                    let k = j * N + i
                    hp[k] = h; fo[k] = fv; fa[k] = f; up[k] = u
                }
            }
        } } } }
        cover = [Float](repeating: 0, count: coverN * coverN)
        cover.withUnsafeMutableBufferPointer { C in
            let cp = C.baseAddress!
            DispatchQueue.concurrentPerform(iterations: coverN) { j in
                for i in 0..<coverN {
                    let x = coverOffX + (Float(i) + 0.5) / Float(coverN) * coverSize, z = coverOffZ + (Float(j) + 0.5) / Float(coverN) * coverSize
                    cp[j * coverN + i] = coverAt(x, z)
                }
            }
        }
    }

    static func sample(_ a: [Float], _ x: Float, _ z: Float) -> Float {
        let gx = (x - offX) / size * Float(N) - 0.5, gz = (z - offZ) / size * Float(N) - 0.5
        let i = Int(floor(gx)), j = Int(floor(gz))
        if i < 0 || j < 0 || i >= N - 1 || j >= N - 1 { return 0 }
        let fx = gx - Float(i), fz = gz - Float(j)
        let a00 = a[j * N + i], a10 = a[j * N + i + 1], a01 = a[(j + 1) * N + i], a11 = a[(j + 1) * N + i + 1]
        return lerpf(lerpf(a00, a10, fx), lerpf(a01, a11, fx), fz)
    }

    static func mapTexture() -> MTLTexture {
        var px = [Float16](repeating: 0, count: N * N * 4)
        for k in 0..<(N * N) { px[k * 4] = Float16(height[k]); px[k * 4 + 1] = Float16(forest[k]); px[k * 4 + 2] = Float16(farm[k]); px[k * 4 + 3] = Float16(urban[k]) }
        return px.withUnsafeBytes { GPUTex.make(.rgba16Float, N, N, bytes: $0.baseAddress!, bpr: N * 8) }
    }
    static func coverTexture() -> MTLTexture {
        let px = cover.map { Float16($0) }
        return px.withUnsafeBytes { GPUTex.make(.r16Float, coverN, coverN, bytes: $0.baseAddress!, bpr: coverN * 2) }
    }
}

// MARK: - tileable detail texture: R grass, G rock, B pebbles/sand, A mid-scale variation & bump

enum DetailTex {
    @inline(__always) static func pnoise(_ x: Float, _ y: Float, _ p: Int) -> Float {
        let fx0 = floor(x), fy0 = floor(y), fx = x - fx0, fy = y - fy0
        let ix = Int(fx0), iy = Int(fy0)
        func h(_ a: Int, _ b: Int) -> Float { Terrain.hash(Int32(((a % p) + p) % p), Int32(((b % p) + p) % p) &+ 977) }
        let ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy)
        return lerpf(lerpf(h(ix, iy), h(ix + 1, iy), ux), lerpf(h(ix, iy + 1), h(ix + 1, iy + 1), ux), uy)
    }
    static func fbm(_ u: Float, _ v: Float, base: Int, oct: Int, ridged: Bool = false) -> Float {
        var s: Float = 0, a: Float = 0.5, p = base
        for _ in 0..<oct {
            var n = pnoise(u * Float(p), v * Float(p), p)
            if ridged { n = 1 - abs(n * 2 - 1); n *= n }
            s += a * n; a *= 0.5; p *= 2
        }
        return s
    }
    static func make() -> MTLTexture {
        let S = 1024
        var px = [UInt8](repeating: 0, count: S * S * 4)
        px.withUnsafeMutableBufferPointer { b in
            let bp = b.baseAddress!
            DispatchQueue.concurrentPerform(iterations: S) { j in
                for i in 0..<S {
                    let u = Float(i) / Float(S), v = Float(j) / Float(S)
                    let grass = fbm(u, v, base: 16, oct: 5) * 0.7 + pnoise(u * 256, v * 64, 256) * 0.3
                    let rock = fbm(u, v, base: 8, oct: 6, ridged: true)
                    let peb = smoothf(0.55, 0.8, pnoise(u * 180, v * 180, 180)) * 0.6 + fbm(u, v, base: 64, oct: 3) * 0.4
                    let mid = fbm(u, v, base: 4, oct: 5)
                    let k = (j * S + i) * 4
                    bp[k] = UInt8(clampf(grass, 0, 1) * 255); bp[k + 1] = UInt8(clampf(rock * 1.2, 0, 1) * 255)
                    bp[k + 2] = UInt8(clampf(peb, 0, 1) * 255); bp[k + 3] = UInt8(clampf(mid, 0, 1) * 255)
                }
            }
        }
        return px.withUnsafeBytes { GPUTex.make(.rgba8Unorm, S, S, bytes: $0.baseAddress!, bpr: S * 4) }
    }
}

// MARK: - merged mesh builder (one draw call per chunk) + procedural prototypes

struct Proto {
    var p: [SIMD3<Float>] = [], n: [SIMD3<Float>] = [], c: [SIMD3<Float>] = [], uv: [SIMD2<Float>] = [], idx: [UInt32] = []
    mutating func append(_ o: Proto) {
        let base = UInt32(p.count)
        p += o.p; n += o.n; c += o.c; uv += o.uv; idx += o.idx.map { $0 + base }
    }
    /// cone side (apex up); uv.y = sway weight
    static func cone(r: Float, h: Float, y0: Float, segs: Int, color: SIMD3<Float>, sway: (Float, Float), jitter: Float = 0, seed: UInt64 = 1) -> Proto {
        var m = Proto(); var rng = Rng(seed)
        let k = r / h
        for s in 0...segs {
            let a = Float(s) / Float(segs) * 2 * .pi
            let rr = r * (1 + jitter * rng.r(-1, 1))
            m.p.append(SIMD3(cos(a) * rr, y0, sin(a) * rr)); m.n.append(simd_normalize(SIMD3(cos(a), k, sin(a)))); m.c.append(color * rng.r(0.85, 1.1)); m.uv.append(SIMD2(0, sway.0))
        }
        let apex = UInt32(m.p.count)
        m.p.append(SIMD3(0, y0 + h, 0)); m.n.append(SIMD3(0, 1, 0)); m.c.append(color * 1.1); m.uv.append(SIMD2(0, sway.1))
        for s in 0..<segs { m.idx += [UInt32(s), apex, UInt32(s + 1)] }
        return m
    }
    static func cylinder(r: Float, h: Float, y0: Float, segs: Int, color: SIMD3<Float>) -> Proto {
        var m = Proto()
        for s in 0...segs {
            let a = Float(s) / Float(segs) * 2 * .pi
            for (y, w) in [(y0, Float(0)), (y0 + h, Float(0.05))] {
                m.p.append(SIMD3(cos(a) * r, y, sin(a) * r)); m.n.append(SIMD3(cos(a), 0, sin(a))); m.c.append(color); m.uv.append(SIMD2(0, w))
            }
        }
        for s in 0..<segs { let a = UInt32(s * 2); m.idx += [a, a + 1, a + 2, a + 1, a + 3, a + 2] }
        return m
    }
    /// lumpy blob (canopy / bush / rock)
    static func blob(r: SIMD3<Float>, at c0: SIMD3<Float>, lat: Int, lon: Int, color: SIMD3<Float>, sway: Float, lump: Float, seed: UInt64) -> Proto {
        var m = Proto(); var rng = Rng(seed)
        let ph = rng.r(0, 6.28)
        for i in 0...lat {
            let t = Float(i) / Float(lat) * .pi
            for j in 0...lon {
                let a = Float(j) / Float(lon) * 2 * .pi
                let d = SIMD3(sin(t) * cos(a), cos(t), sin(t) * sin(a))
                let bump = 1 + lump * (sin(a * 3 + ph) * sin(t * 2 + ph * 0.7) * 0.6 + rng.r(-0.5, 0.5))
                m.p.append(c0 + d * r * bump); m.n.append(simd_normalize(d + SIMD3(0, 0.25, 0)))
                let shade: Float = 0.75 + 0.35 * (d.y * 0.5 + 0.5)
                m.c.append(color * shade * rng.r(0.9, 1.08)); m.uv.append(SIMD2(0, sway * (0.6 + 0.4 * (d.y * 0.5 + 0.5))))
            }
        }
        for i in 0..<lat { for j in 0..<lon {
            let a = UInt32(i * (lon + 1) + j), b = a + 1, c = a + UInt32(lon + 1), d = c + 1
            m.idx += [a, c, b, b, c, d]
        } }
        return m
    }
}

final class MeshAcc {
    var m = Proto()
    var isEmpty: Bool { m.idx.isEmpty }
    func add(_ p: Proto, pos: SIMD3<Float>, yaw: Float, scale: SIMD3<Float>, tint: SIMD3<Float> = SIMD3(1, 1, 1)) {
        let base = UInt32(m.p.count)
        let cy = cos(yaw), sy = sin(yaw)
        m.p.reserveCapacity(m.p.count + p.p.count)
        for k in 0..<p.p.count {
            let v = p.p[k] * scale, nn = p.n[k]
            m.p.append(SIMD3(v.x * cy - v.z * sy, v.y, v.x * sy + v.z * cy) + pos)
            m.n.append(simd_normalize(SIMD3((nn.x * cy - nn.z * sy) / scale.x, nn.y / scale.y, (nn.x * sy + nn.z * cy) / scale.z)))
            m.c.append(p.c[k] * tint); m.uv.append(p.uv[k])
        }
        m.idx.reserveCapacity(m.idx.count + p.idx.count)
        for i in p.idx { m.idx.append(i + base) }
    }
    /// raw triangles in world space (buildings / roads)
    func quad(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, _ d: SIMD3<Float>, color: SIMD3<Float>, uv: (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>, SIMD2<Float>), faceUp: Bool = false) {
        var n = simd_normalize(simd_cross(b - a, d - a))
        let base = UInt32(m.p.count)
        let flip = faceUp && n.y < 0
        if flip { n = -n }
        m.p += [a, b, c, d]; m.n += [n, n, n, n]; m.c += [color, color, color, color]; m.uv += [uv.0, uv.1, uv.2, uv.3]
        // triangle winding must agree with the normal (counter-clockwise seen from the normal side)
        let geomN = simd_cross(c - a, b - a)
        if simd_dot(geomN, n) > 0 { m.idx += [base, base + 2, base + 1, base, base + 3, base + 2] }
        else { m.idx += [base, base + 1, base + 2, base, base + 2, base + 3] }
    }
    func tri(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>, color: SIMD3<Float>, uv: (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>)) {
        let n = simd_normalize(simd_cross(b - a, c - a))
        let base = UInt32(m.p.count)
        m.p += [a, b, c]; m.n += [n, n, n]; m.c += [color, color, color]; m.uv += [uv.0, uv.1, uv.2]
        m.idx += [base, base + 2, base + 1]
    }
    /// geometry with vertices relative to `origin` (put the node at `origin` so LOD distances work)
    func geometry(origin: SIMD3<Float>) -> SCNGeometry? {
        if isEmpty { return nil }
        let count = m.p.count
        var pf = [Float](repeating: 0, count: count * 3), nf = pf, cf = pf, uf = [Float](repeating: 0, count: count * 2)
        for i in 0..<count {
            let p = m.p[i] - origin, n = m.n[i], c = m.c[i], u = m.uv[i]
            pf[i * 3] = p.x; pf[i * 3 + 1] = p.y; pf[i * 3 + 2] = p.z
            nf[i * 3] = n.x; nf[i * 3 + 1] = n.y; nf[i * 3 + 2] = n.z
            cf[i * 3] = c.x; cf[i * 3 + 1] = c.y; cf[i * 3 + 2] = c.z
            uf[i * 2] = u.x; uf[i * 2 + 1] = u.y
        }
        let pd = pf.withUnsafeBufferPointer { Data(buffer: $0) }, nd = nf.withUnsafeBufferPointer { Data(buffer: $0) }
        let cd = cf.withUnsafeBufferPointer { Data(buffer: $0) }, ud = uf.withUnsafeBufferPointer { Data(buffer: $0) }
        func src(_ d: Data, _ s: SCNGeometrySource.Semantic, _ comps: Int) -> SCNGeometrySource {
            SCNGeometrySource(data: d, semantic: s, vectorCount: count, usesFloatComponents: true, componentsPerVector: comps, bytesPerComponent: 4, dataOffset: 0, dataStride: comps * 4)
        }
        let el = SCNGeometryElement(data: m.idx.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles, primitiveCount: m.idx.count / 3, bytesPerIndex: 4)
        return SCNGeometry(sources: [src(pd, .vertex, 3), src(nd, .normal, 3), src(cd, .color, 3), src(ud, .texcoord, 2)], elements: [el])
    }
}

// MARK: - scenery

final class Scenery {
    let root = SCNNode()
    struct Road { var pts: [SIMD3<Float>]; var cum: [Float] }
    struct Car { var road: Int; var s: Float; var v: Float; var lane: Float; let node: SCNNode }
    struct Boat { var r: Float; var a: Float; var w: Float; let node: SCNNode; let wake: SCNParticleSystem }
    var roads: [Road] = []
    var cars: [Car] = []
    var boats: [Boat] = []
    var coast: [Float] = []

    static let swayShader = """
    #pragma body
    float hgt = _geometry.texcoords[0].y;
    float4 wpos = scn_node.modelTransform * _geometry.position;
    float t = scn_frame.time;
    float s = sin(t * 1.5 + wpos.x * 0.06 + wpos.z * 0.045) + 0.45 * sin(t * 3.3 + wpos.z * 0.13 + wpos.x * 0.02);
    _geometry.position.xz += float2(s * 0.22, s * 0.11) * hgt * hgt;
    """

    func pbr(_ rough: Float, _ metal: Float = 0) -> SCNMaterial {
        let m = SCNMaterial(); m.lightingModel = .physicallyBased; m.diffuse.contents = NSColor.white
        m.roughness.contents = rough; m.metalness.contents = metal; return m
    }

    func build(scene: SCNScene) {
        scene.rootNode.addChildNode(root)
        let env = ProcessInfo.processInfo.environment
        if env["MANTIS_NO_TREES"] == nil { buildVegetationAndRocks() }
        buildSettlements()
        buildBoats()
        if env["MANTIS_BILLBOARD_CLOUDS"] != nil { buildClouds() }
    }

    // MARK: vegetation + rocks (chunked, LOD, wind)
    private func buildVegetationAndRocks() {
        let treeMat = pbr(0.9); treeMat.shaderModifiers = [.geometry: Scenery.swayShader]
        let farTreeMat = pbr(0.9)                    // no wind on distant trees: cheaper vertex work
        let rockMat = pbr(0.95)
        let barkC = SIMD3<Float>(0.22, 0.16, 0.11)
        // prototypes: HQ (near) and LQ (far)
        var conHQ = Proto.cylinder(r: 0.28, h: 3.2, y0: 0, segs: 5, color: barkC)
        for (r, h, y, s) in [(3.3, 5.5, 2.0, 0.35), (2.5, 5.0, 4.8, 0.6), (1.6, 4.4, 7.6, 0.85)] as [(Float, Float, Float, Float)] {
            conHQ.append(Proto.cone(r: r, h: h, y0: y, segs: 8, color: SIMD3(0.03, 0.06, 0.035), sway: (s * 0.6, s + 0.15), jitter: 0.12, seed: UInt64(r * 100)))
        }
        let conLQ = Proto.cone(r: 3.2, h: 12.5, y0: 0.5, segs: 5, color: SIMD3(0.03, 0.058, 0.034), sway: (0.2, 1))
        var decHQ = Proto.cylinder(r: 0.32, h: 4.2, y0: 0, segs: 5, color: barkC)
        decHQ.append(Proto.blob(r: SIMD3(3.4, 2.8, 3.4), at: SIMD3(0, 6.6, 0), lat: 4, lon: 7, color: SIMD3(0.09, 0.15, 0.045), sway: 0.9, lump: 0.22, seed: 3))
        decHQ.append(Proto.blob(r: SIMD3(2.3, 2.0, 2.3), at: SIMD3(1.4, 8.4, 0.6), lat: 3, lon: 6, color: SIMD3(0.11, 0.17, 0.05), sway: 1.1, lump: 0.2, seed: 5))
        let decLQ = Proto.blob(r: SIMD3(3.6, 3.6, 3.6), at: SIMD3(0, 6.8, 0), lat: 2, lon: 4, color: SIMD3(0.085, 0.14, 0.045), sway: 0.9, lump: 0.1, seed: 7)
        let bush = Proto.blob(r: SIMD3(1.5, 1.0, 1.5), at: SIMD3(0, 0.7, 0), lat: 3, lon: 5, color: SIMD3(0.08, 0.13, 0.045), sway: 0.35, lump: 0.25, seed: 9)
        let rocks = (0..<4).map { Proto.blob(r: SIMD3(1, 0.62, 1), at: SIMD3(0, 0.2, 0), lat: 3, lon: 5, color: SIMD3(0.42, 0.40, 0.37), sway: 0, lump: 0.35, seed: UInt64(20 + $0)) }

        let chunk: Float = 800
        struct Chunk { let hq = MeshAcc(), lq = MeshAcc(), bushes = MeshAcc(), rocks = MeshAcc() }
        var chunks: [SIMD2<Int32>: Chunk] = [:]
        func ch(_ x: Float, _ z: Float) -> Chunk {
            let k = SIMD2(Int32(floor(x / chunk)), Int32(floor(z / chunk)))
            if let c = chunks[k] { return c }; let c = Chunk(); chunks[k] = c; return c
        }
        var rng = Rng(7)
        var trees = 0, bushes = 0, nrocks = 0
        let airfield = SIMD2<Float>(-40, -1100)
        for _ in 0..<2_200_000 {
            if trees >= 120_000 && bushes >= 26_000 && nrocks >= 9000 { break }
            let wide = rng.f() < 0.3
            let R: Float = wide ? 14500 : 7500
            let a = rng.r(0, 2 * .pi), rr = R * sqrt(rng.f())
            let x = airfield.x + cos(a) * rr, z = airfield.y + sin(a) * rr
            let h = Terrain.ground(x, z)
            if h < 3 { continue }
            let fo = WorldMap.sample(WorldMap.forest, x, z), fa = WorldMap.sample(WorldMap.farm, x, z), ur = WorldMap.sample(WorldMap.urban, x, z)
            let nrm = Terrain.normal(x, z)
            let roll = rng.f()
            if nrocks < 9000 && (nrm.y < 0.86 || h > 1000) && roll < 0.08 && WorldMap.runwayDist(x, z) > 300 {
                let s = rng.r(0.8, 5.5)
                ch(x, z).rocks.add(rocks[Int(rng.next() % 4)], pos: SIMD3(x, h - 0.3 * s, z), yaw: rng.r(0, 6.28), scale: SIMD3(s, s * rng.r(0.6, 1.2), s * rng.r(0.7, 1.3)), tint: SIMD3(repeating: rng.r(0.75, 1.15)))
                nrocks += 1; continue
            }
            let lone: Float = (fa < 0.2 && ur < 0.2 && h < 900 && WorldMap.runwayDist(x, z) > 200) ? 0.012 : 0
            let p = max(powf(fo, 0.6), lone)
            if trees < 120_000 && roll < p {
                let s = rng.r(0.85, 1.65)
                let conifer = rng.f() < 0.25 + 0.65 * smoothf(150, 650, h)
                let c = ch(x, z)
                var tint = SIMD3<Float>(rng.r(0.85, 1.15), rng.r(0.88, 1.12), rng.r(0.85, 1.1))
                if !conifer && rng.f() < 0.03 { tint = rng.f() < 0.5 ? SIMD3(1.9, 1.15, 0.55) : SIMD3(1.6, 1.45, 0.6) }   // a few autumn trees
                let sc = SIMD3(s, s * rng.r(0.85, 1.25), s), yaw = rng.r(0, 6.28), pos = SIMD3(x, h - 0.3, z)
                c.hq.add(conifer ? conHQ : decHQ, pos: pos, yaw: yaw, scale: sc, tint: tint)
                c.lq.add(conifer ? conLQ : decLQ, pos: pos, yaw: yaw, scale: sc, tint: tint)
                trees += 1
            } else if bushes < 26_000 && roll < (fo > 0.05 && fo < 0.6 ? 0.25 : (lone > 0 ? 0.02 : 0)) {
                let s = rng.r(0.6, 1.6)
                ch(x, z).bushes.add(bush, pos: SIMD3(x, h - 0.2, z), yaw: rng.r(0, 6.28), scale: SIMD3(s, s * rng.r(0.7, 1.2), s), tint: SIMD3(rng.r(0.85, 1.15), rng.r(0.9, 1.1), rng.r(0.85, 1.1)))
                bushes += 1
            }
        }
        for (k, c) in chunks {
            let o = SIMD3<Float>((Float(k.x) + 0.5) * chunk, Terrain.ground((Float(k.x) + 0.5) * chunk, (Float(k.y) + 0.5) * chunk), (Float(k.y) + 0.5) * chunk)
            if let g = c.hq.geometry(origin: o) {
                g.materials = [treeMat]
                let lq = c.lq.geometry(origin: o); lq?.materials = [farTreeMat]
                g.levelsOfDetail = [SCNLevelOfDetail(geometry: lq, worldSpaceDistance: 1150), SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 7500)]
                let n = SCNNode(geometry: g); n.simdPosition = o; n.castsShadow = false; root.addChildNode(n)
            }
            if let g = c.bushes.geometry(origin: o) {
                g.materials = [treeMat]; g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 850)]
                let n = SCNNode(geometry: g); n.simdPosition = o; n.castsShadow = false; root.addChildNode(n)
            }
            if let g = c.rocks.geometry(origin: o) {
                g.materials = [rockMat]; g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 4000)]
                let n = SCNNode(geometry: g); n.simdPosition = o; n.castsShadow = false; root.addChildNode(n)
            }
        }
        print("vegetation: \(trees) trees, \(bushes) bushes, \(nrocks) rocks in \(chunks.count) chunks")
    }

    // MARK: settlements: towns, roads, cars
    static func facade() -> NSImage {
        Tex.image(256, 128) { g in      // 6 m wide x 3 m tall tile: wall + two windows
            g.setFillColor(CGColor(gray: 0.93, alpha: 1)); g.fill(CGRect(x: 0, y: 0, width: 256, height: 128))
            var rng = Rng(3)
            for _ in 0..<900 { g.setFillColor(CGColor(gray: CGFloat(rng.r(0.6, 1)), alpha: 0.06)); g.fill(CGRect(x: CGFloat(rng.r(0, 256)), y: CGFloat(rng.r(0, 128)), width: 3, height: 3)) }
            for wx in [44, 156] {
                g.setFillColor(CGColor(gray: 0.98, alpha: 1)); g.fill(CGRect(x: wx - 4, y: 34, width: 64, height: 66))
                g.setFillColor(CGColor(red: 0.16, green: 0.2, blue: 0.25, alpha: 1)); g.fill(CGRect(x: wx, y: 38, width: 56, height: 58))
                g.setFillColor(CGColor(red: 0.35, green: 0.42, blue: 0.5, alpha: 0.7)); g.fill(CGRect(x: wx, y: 70, width: 56, height: 26))
                g.setFillColor(CGColor(gray: 0.95, alpha: 1)); g.fill(CGRect(x: wx + 26, y: 38, width: 4, height: 58)); g.fill(CGRect(x: wx, y: 64, width: 56, height: 3))
            }
            g.setFillColor(CGColor(gray: 0.7, alpha: 1)); g.fill(CGRect(x: 0, y: 0, width: 256, height: 3))
        }
    }
    static func roofTex() -> NSImage {
        Tex.image(128, 128) { g in
            g.setFillColor(CGColor(gray: 1, alpha: 1)); g.fill(CGRect(x: 0, y: 0, width: 128, height: 128))
            for r in 0..<8 {
                g.setFillColor(CGColor(gray: 0.62, alpha: 1)); g.fill(CGRect(x: 0, y: r * 16, width: 128, height: 3))
                for c in 0..<8 { g.setFillColor(CGColor(gray: 0.78, alpha: 0.6)); g.fill(CGRect(x: c * 16 + (r % 2) * 8, y: r * 16, width: 2, height: 16)) }
            }
        }
    }
    static func roadTex(center: Bool) -> NSImage {
        Tex.image(64, 512) { g in
            g.setFillColor(CGColor(red: 0.2, green: 0.2, blue: 0.21, alpha: 1)); g.fill(CGRect(x: 0, y: 0, width: 64, height: 512))
            var rng = Rng(11)
            for _ in 0..<3000 { g.setFillColor(CGColor(gray: CGFloat(rng.r(0, 1)), alpha: 0.07)); g.fill(CGRect(x: CGFloat(rng.r(0, 64)), y: CGFloat(rng.r(0, 512)), width: 1.5, height: 1.5)) }
            g.setFillColor(CGColor(gray: 0.85, alpha: 0.9)); g.fill(CGRect(x: 3, y: 0, width: 2, height: 512)); g.fill(CGRect(x: 59, y: 0, width: 2, height: 512))
            if center { g.setFillColor(CGColor(gray: 0.9, alpha: 0.9)); g.fill(CGRect(x: 31, y: 0, width: 2, height: 250)) }
        }
    }

    private func path(_ a: SIMD2<Float>, _ b: SIMD2<Float>) -> [SIMD2<Float>] {
        var pts = [a], p = a, dir = simd_normalize(b - a)
        for _ in 0..<3000 {
            if simd_distance(p, b) < 70 { pts.append(b); break }
            let toB = simd_normalize(b - p)
            var best = p + toB * 40, bestC = Float.infinity, bestD = toB
            for k in -6...6 {
                let ang = Float(k) * 8 * DEG
                let d = SIMD2(toB.x * cos(ang) - toB.y * sin(ang), toB.x * sin(ang) + toB.y * cos(ang))
                let q = p + d * 40
                let h0 = Terrain.ground(p.x, p.y), h1 = Terrain.ground(q.x, q.y)
                let c = abs(h1 - h0) / 40 * 10 + (1 - simd_dot(d, toB)) * 1.4 + (h1 < 3 ? 80 : 0) + (1 - simd_dot(d, dir)) * 0.8
                if c < bestC { bestC = c; best = q; bestD = d }
            }
            p = best; dir = bestD; pts.append(p)
        }
        for _ in 0..<3 {   // Chaikin smoothing
            var s = [pts[0]]
            for i in 0..<(pts.count - 1) { s.append(pts[i] * 0.75 + pts[i + 1] * 0.25); s.append(pts[i] * 0.25 + pts[i + 1] * 0.75) }
            s.append(pts.last!); pts = s
        }
        return pts
    }
    private func resample(_ pts: [SIMD2<Float>], step: Float) -> [SIMD2<Float>] {
        var out = [pts[0]], acc: Float = 0
        for i in 1..<pts.count {
            var a = pts[i - 1]; let b = pts[i]; var seg = simd_distance(a, b)
            while acc + seg >= step { let t = (step - acc) / seg; a = a + (b - a) * t; out.append(a); seg = simd_distance(a, b); acc = 0 }
            acc += seg
        }
        return out
    }
    private func ribbon(_ pts: [SIMD2<Float>], width: Float, into acc: MeshAcc) -> Road {
        var cum: [Float] = [0], p3: [SIMD3<Float>] = []
        for i in 0..<pts.count {
            let t = simd_normalize(pts[min(i + 1, pts.count - 1)] - pts[max(i - 1, 0)])
            let s = SIMD2(-t.y, t.x) * (width / 2)
            if i > 0 { cum.append(cum[i - 1] + simd_distance(pts[i], pts[i - 1])) }
            p3.append(SIMD3(pts[i].x, Terrain.surface(pts[i].x, pts[i].y), pts[i].y))
            if i == 0 { continue }
            let ps = pts[i - 1], pe = pts[i]
            let tp = simd_normalize(pts[i] - pts[max(i - 2, 0)]), sp = SIMD2(-tp.y, tp.x) * (width / 2)
            func v(_ q: SIMD2<Float>) -> SIMD3<Float> { SIMD3(q.x, max(Terrain.ground(q.x, q.y), 0.3) + 0.22, q.y) }
            let a = v(ps + sp), b = v(ps - sp), c = v(pe - s), d = v(pe + s)
            let v0 = cum[i - 1] / 12, v1 = cum[i] / 12
            acc.quad(a, d, c, b, color: SIMD3(1, 1, 1), uv: (SIMD2(0, v0), SIMD2(0, v1), SIMD2(1, v1), SIMD2(1, v0)), faceUp: true)
        }
        return Road(pts: p3, cum: cum)
    }

    private func buildSettlements() {
        let wallMat = pbr(0.85); wallMat.diffuse.contents = Scenery.facade(); wallMat.diffuse.wrapS = .repeat; wallMat.diffuse.wrapT = .repeat
        wallMat.diffuse.mipFilter = .linear
        let roofMat = pbr(0.75); roofMat.diffuse.contents = Scenery.roofTex(); roofMat.diffuse.wrapS = .repeat; roofMat.diffuse.wrapT = .repeat; roofMat.diffuse.mipFilter = .linear
        let flatMat = pbr(0.9)
        let roadMat = pbr(0.85); roadMat.diffuse.contents = Scenery.roadTex(center: true); roadMat.diffuse.wrapT = .repeat; roadMat.diffuse.mipFilter = .linear; roadMat.diffuse.maxAnisotropy = 16
        let streetMat = pbr(0.85); streetMat.diffuse.contents = Scenery.roadTex(center: false); streetMat.diffuse.wrapT = .repeat; streetMat.diffuse.mipFilter = .linear; streetMat.diffuse.maxAnisotropy = 16
        for m in [roadMat, streetMat] { m.readsFromDepthBuffer = true }
        var rng = Rng(99)
        let walls: [SIMD3<Float>] = [SIMD3(1, 1, 1), SIMD3(1, 0.96, 0.86), SIMD3(0.98, 0.9, 0.78), SIMD3(0.9, 0.93, 0.96), SIMD3(0.96, 0.86, 0.8), SIMD3(0.85, 0.85, 0.82)]
        let roofs: [SIMD3<Float>] = [SIMD3(0.62, 0.27, 0.17), SIMD3(0.55, 0.24, 0.15), SIMD3(0.35, 0.33, 0.33), SIMD3(0.45, 0.25, 0.18), SIMD3(0.28, 0.28, 0.3)]

        func building(_ acW: MeshAcc, _ acR: MeshAcc, _ acF: MeshAcc, c: SIMD2<Float>, ang: Float, w: Float, d: Float, eave: Float, pitch: Float, wall: SIMD3<Float>, roof: SIMD3<Float>, flat: Bool) {
            let ax = SIMD2(cos(ang), sin(ang)), ay = SIMD2(-sin(ang), cos(ang))
            let hw: SIMD2<Float> = ax * (w / 2), hd: SIMD2<Float> = ay * (d / 2)
            let corners: [SIMD2<Float>] = [c - hw - hd, c + hw - hd, c + hw + hd, c - hw + hd]
            let hs = corners.map { Terrain.ground($0.x, $0.y) }
            let base = hs.min()! - 1.5, floorY = hs.max()!, top = floorY + eave
            for k in 0..<4 {
                let a = corners[k], b = corners[(k + 1) % 4]
                let lu: Float = simd_distance(a, b) / 6, vh: Float = (top - base) / 3
                let uvq: (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>, SIMD2<Float>) = (SIMD2(0, vh), SIMD2(lu, vh), SIMD2(lu, 0), SIMD2(0, 0))
                acW.quad(SIMD3(a.x, base, a.y), SIMD3(b.x, base, b.y), SIMD3(b.x, top, b.y), SIMD3(a.x, top, a.y), color: wall, uv: uvq)
            }
            if flat {
                acF.quad(SIMD3(corners[0].x, top, corners[0].y), SIMD3(corners[3].x, top, corners[3].y), SIMD3(corners[2].x, top, corners[2].y), SIMD3(corners[1].x, top, corners[1].y),
                         color: SIMD3(0.42, 0.41, 0.4), uv: (.zero, .zero, .zero, .zero), faceUp: true)
                return
            }
            let o: Float = 0.45, ridgeH = top + (d / 2) * tan(pitch)
            let r0 = c - ax * (w / 2 + o), r1 = c + ax * (w / 2 + o)
            let ow: SIMD2<Float> = ax * (w / 2 + o), od: SIMD2<Float> = ay * (d / 2 + o)
            let e: [SIMD2<Float>] = [c - ow - od, c + ow - od, c + ow + od, c - ow + od]
            let ey = top - o * tan(pitch)
            let sl: Float = (d / 2 + o) / cos(pitch) / 2, ru: Float = (w + 2 * o) / 2
            let ruv: (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>, SIMD2<Float>) = (SIMD2(0, sl), SIMD2(ru, sl), SIMD2(ru, 0), SIMD2(0, 0))
            acR.quad(SIMD3(e[0].x, ey, e[0].y), SIMD3(e[1].x, ey, e[1].y), SIMD3(r1.x, ridgeH, r1.y), SIMD3(r0.x, ridgeH, r0.y), color: roof, uv: ruv, faceUp: true)
            acR.quad(SIMD3(e[2].x, ey, e[2].y), SIMD3(e[3].x, ey, e[3].y), SIMD3(r0.x, ridgeH, r0.y), SIMD3(r1.x, ridgeH, r1.y), color: roof, uv: ruv, faceUp: true)
            let g0 = c - ax * w / 2, g1 = c + ax * w / 2
            let tuv: (SIMD2<Float>, SIMD2<Float>, SIMD2<Float>) = (SIMD2(0, 0.95), SIMD2(d / 6, 0.95), SIMD2(d / 12, 0.6))
            acW.tri(SIMD3(corners[0].x, top, corners[0].y), SIMD3(corners[3].x, top, corners[3].y), SIMD3(g0.x, ridgeH, g0.y), color: wall, uv: tuv)
            acW.tri(SIMD3(corners[2].x, top, corners[2].y), SIMD3(corners[1].x, top, corners[1].y), SIMD3(g1.x, ridgeH, g1.y), color: wall, uv: tuv)
        }
        func addNode(_ acc: MeshAcc, _ mat: SCNMaterial, _ o: SIMD3<Float>, lod: Float) {
            guard let g = acc.geometry(origin: o) else { return }
            g.materials = [mat]; g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: CGFloat(lod))]
            let n = SCNNode(geometry: g); n.simdPosition = o; n.castsShadow = true; root.addChildNode(n)
        }

        // towns
        let treeMat = pbr(0.9); treeMat.shaderModifiers = [.geometry: Scenery.swayShader]
        var gardenTree = Proto.cylinder(r: 0.3, h: 3.5, y0: 0, segs: 5, color: SIMD3(0.22, 0.16, 0.11))
        gardenTree.append(Proto.blob(r: SIMD3(3.2, 2.7, 3.2), at: SIMD3(0, 5.6, 0), lat: 4, lon: 7, color: SIMD3(0.17, 0.27, 0.08), sway: 0.9, lump: 0.22, seed: 41))
        var gardenCon = Proto.cylinder(r: 0.25, h: 2.5, y0: 0, segs: 5, color: SIMD3(0.22, 0.16, 0.11))
        gardenCon.append(Proto.cone(r: 2.2, h: 8, y0: 1.5, segs: 7, color: SIMD3(0.08, 0.15, 0.07), sway: (0.3, 1)))
        for t in WorldMap.towns {
            let acW = MeshAcc(), acR = MeshAcc(), acF = MeshAcc(), acS = MeshAcc(), gardens = MeshAcc()
            let ax = SIMD2(cos(t.a), sin(t.a)), ay = SIMD2(-sin(t.a), cos(t.a))
            let sp: Float = 72
            let nLines = Int(t.r / sp)
            for k in -nLines...nLines {           // street grid clipped to the town circle
                for dirn in 0..<2 {
                    let off = Float(k) * sp
                    let half = sqrt(max(t.r * t.r * 0.9 - off * off, 0))
                    if half < 40 { continue }
                    let A = dirn == 0 ? ax : ay, B = dirn == 0 ? ay : ax
                    let p0 = t.c + B * off - A * half, p1 = t.c + B * off + A * half
                    let sp = resample([p0, p1], step: 6).filter { Terrain.ground($0.x, $0.y) > 2.5 }
                    if sp.count > 2 { _ = ribbon(sp, width: 6.5, into: acS) }
                    // buildings along both sides
                    var s: Float = -half + 10
                    while s < half - 10 {
                        for side: Float in [-1, 1] {
                            let along = t.c + B * off + A * s
                            let distC = simd_distance(along, t.c) / t.r
                            if rng.f() > 0.85 - distC * 0.6 { continue }
                            let central = distC < 0.35 && rng.f() < 0.35
                            let w = central ? rng.r(14, 22) : rng.r(8, 13), d = central ? rng.r(12, 16) : rng.r(7, 10)
                            let c = along + B * side * (6.5 / 2 + 4 + d / 2)
                            if Terrain.ground(c.x, c.y) < 3.5 || abs(Terrain.ground(c.x, c.y) - Terrain.ground(along.x, along.y)) > 6 { continue }
                            if !central && rng.f() < 0.55 {          // garden tree behind the house
                                let gpos = c + B * side * (d / 2 + rng.r(4, 9)) + A * rng.r(-5, 5)
                                let gh = Terrain.ground(gpos.x, gpos.y)
                                if gh > 3 { let sc = rng.r(0.45, 0.8); gardens.add(rng.f() < 0.7 ? gardenTree : gardenCon, pos: SIMD3(gpos.x, gh - 0.2, gpos.y), yaw: rng.r(0, 6.28), scale: SIMD3(sc, sc * rng.r(0.8, 1.2), sc), tint: SIMD3(rng.r(0.85, 1.15), rng.r(0.9, 1.1), rng.r(0.85, 1.1))) }
                            }
                            let ang = t.a + (dirn == 0 ? 0 : .pi / 2) + rng.r(-0.04, 0.04)
                            building(acW, acR, acF, c: c, ang: ang, w: w, d: d, eave: central ? rng.r(8, 14) : rng.r(3.2, 6.4), pitch: rng.r(28, 40) * DEG,
                                     wall: walls[Int(rng.next() % UInt64(walls.count))], roof: roofs[Int(rng.next() % UInt64(roofs.count))], flat: central && rng.f() < 0.6)
                        }
                        s += rng.r(15, 22)
                    }
                }
            }
            // church with tower in the centre
            let cc = t.c + ax * 20 + ay * 20
            building(acW, acR, acF, c: cc, ang: t.a, w: 26, d: 12, eave: 9, pitch: 42 * DEG, wall: SIMD3(0.95, 0.92, 0.85), roof: SIMD3(0.4, 0.38, 0.38), flat: false)
            building(acW, acR, acF, c: cc - ax * 15, ang: t.a, w: 6, d: 6, eave: 24, pitch: 62 * DEG, wall: SIMD3(0.95, 0.92, 0.85), roof: SIMD3(0.3, 0.3, 0.32), flat: false)
            let o = SIMD3(t.c.x, Terrain.ground(t.c.x, t.c.y), t.c.y)
            addNode(acW, wallMat, o, lod: 12000); addNode(acR, roofMat, o, lod: 12000); addNode(acF, flatMat, o, lod: 12000)
            if let g = gardens.geometry(origin: o) { g.materials = [treeMat]; g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 4500)]
                let n = SCNNode(geometry: g); n.simdPosition = o; n.castsShadow = true; root.addChildNode(n) }
            if let g = acS.geometry(origin: o + SIMD3(0, 0, 0)) { g.materials = [streetMat]; g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 5000)]
                let n = SCNNode(geometry: g); n.simdPosition = o; n.castsShadow = false; root.addChildNode(n) }
        }

        // main roads: airfield gate → each town, and each town → its nearest neighbour
        let gate = SIMD2<Float>(-260, 340)
        var links: [(SIMD2<Float>, SIMD2<Float>)] = WorldMap.towns.map { (gate, $0.c) }
        for (i, t) in WorldMap.towns.enumerated() {
            if let j = WorldMap.towns.indices.filter({ $0 != i }).min(by: { simd_distance(WorldMap.towns[$0].c, t.c) < simd_distance(WorldMap.towns[$1].c, t.c) }), j > i {
                links.append((t.c, WorldMap.towns[j].c))
            }
        }
        for (a, b) in links {
            let pts = resample(path(a, b), step: 5)
            if pts.count < 4 { continue }
            let chunks = stride(from: 0, to: pts.count - 1, by: 300).map { Array(pts[$0...min($0 + 300, pts.count - 1)]) }
            var full: [SIMD3<Float>] = [], cum: [Float] = []
            for part in chunks {
                let acc = MeshAcc()
                let road = ribbon(part, width: 8, into: acc)
                let mid = part[part.count / 2], o = SIMD3(mid.x, Terrain.ground(mid.x, mid.y), mid.y)
                if let g = acc.geometry(origin: o) { g.materials = [roadMat]; g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 6000)]
                    let n = SCNNode(geometry: g); n.simdPosition = o; n.castsShadow = false; root.addChildNode(n) }
                let base = cum.last ?? 0
                full += road.pts; cum += road.cum.map { $0 + base }
            }
            roads.append(Road(pts: full, cum: cum))
        }

        // cars on the main roads
        let carColors: [NSColor] = [.white, .black, .systemRed, .systemBlue, .gray, .lightGray, .systemYellow, .darkGray, .systemGreen]
        for i in 0..<60 where !roads.isEmpty {
            let ri = i % roads.count
            guard let L = roads[ri].cum.last, L > 100 else { continue }
            let body = SCNBox(width: 1.8, height: 1.05, length: 4.3, chamferRadius: 0.35)
            let m = pbr(0.3, 0.6); m.diffuse.contents = carColors[i % carColors.count]; m.clearCoat.contents = 0.8
            body.materials = [m]
            let cabin = SCNBox(width: 1.62, height: 0.7, length: 2.2, chamferRadius: 0.3)
            let g = pbr(0.05, 0.9); g.diffuse.contents = NSColor(calibratedRed: 0.08, green: 0.1, blue: 0.13, alpha: 1); cabin.materials = [g]
            let car = SCNNode(); let bn = SCNNode(geometry: body); bn.simdPosition = SIMD3(0, 0.75, 0); car.addChildNode(bn)
            let cn = SCNNode(geometry: cabin); cn.simdPosition = SIMD3(0, 1.55, 0.2); car.addChildNode(cn)
            let flat = car.flattenedClone()
            root.addChildNode(flat)
            let fwd = rng.f() < 0.5
            cars.append(Car(road: ri, s: rng.r(0, L), v: (fwd ? 1 : -1) * rng.r(13, 24), lane: fwd ? 2.0 : -2.0, node: flat))
        }
        print("settlements: \(WorldMap.towns.count) towns, \(roads.count) roads, \(cars.count) cars")
    }

    private func roadPoint(_ r: Road, _ s: Float) -> (SIMD3<Float>, SIMD3<Float>) {
        var lo = 0, hi = r.cum.count - 1
        while hi - lo > 1 { let mid = (lo + hi) / 2; if r.cum[mid] < s { lo = mid } else { hi = mid } }
        let t = (s - r.cum[lo]) / max(r.cum[hi] - r.cum[lo], 0.001)
        let p = r.pts[lo] + (r.pts[hi] - r.pts[lo]) * t
        return (p, simd_normalize(r.pts[hi] - r.pts[lo] + SIMD3(0, 0.0001, 0)))
    }

    // MARK: boats along the coast
    private func buildBoats() {
        var rng = Rng(5)
        for _ in 0..<16 {
            let a0 = rng.r(0, 2 * .pi)
            var r: Float = 9000
            while r < 22000 { if Terrain.ground(cos(a0) * r, -1000 + sin(a0) * r) < -10 { break }; r += 60 }
            r += rng.r(250, 900)
            let boat = SCNNode()
            let L = rng.r(9, 22)
            let hull = SCNBox(width: CGFloat(L * 0.32), height: CGFloat(L * 0.12), length: CGFloat(L), chamferRadius: CGFloat(L * 0.08))
            let hm = pbr(0.35, 0.1); hm.diffuse.contents = rng.f() < 0.5 ? NSColor(white: 0.95, alpha: 1) : NSColor(calibratedRed: 0.15, green: 0.22, blue: 0.4, alpha: 1); hull.materials = [hm]
            let hn = SCNNode(geometry: hull); hn.simdPosition = SIMD3(0, L * 0.03, 0); boat.addChildNode(hn)
            let cab = SCNBox(width: CGFloat(L * 0.22), height: CGFloat(L * 0.12), length: CGFloat(L * 0.3), chamferRadius: 0.2)
            let cm = pbr(0.4); cm.diffuse.contents = NSColor(white: 0.97, alpha: 1); cab.materials = [cm]
            let cn = SCNNode(geometry: cab); cn.simdPosition = SIMD3(0, L * 0.14, L * 0.08); boat.addChildNode(cn)
            let flat = boat.flattenedClone()
            let wake = SCNParticleSystem()
            wake.particleImage = Tex.soft; wake.birthRate = 30; wake.particleLifeSpan = 9; wake.particleSize = CGFloat(L * 0.25)
            wake.particleColor = NSColor(white: 1, alpha: 0.5); wake.isLocal = false; wake.blendMode = .alpha; wake.isLightingEnabled = false
            wake.emitterShape = SCNBox(width: CGFloat(L * 0.3), height: 0.1, length: 0.5, chamferRadius: 0)
            let sz = CAKeyframeAnimation(); sz.values = [1.0, 7.0]; sz.keyTimes = [0, 1]
            let op = CAKeyframeAnimation(); op.values = [0.0, 0.55, 0.0]; op.keyTimes = [0, 0.05, 1]
            wake.propertyControllers = [.size: SCNParticlePropertyController(animation: sz), .opacity: SCNParticlePropertyController(animation: op)]
            let we = SCNNode(); we.simdPosition = SIMD3(0, 0.1, L * 0.5); flat.addChildNode(we); we.addParticleSystem(wake)
            root.addChildNode(flat)
            boats.append(Boat(r: r, a: a0, w: (rng.f() < 0.5 ? 1 : -1) * rng.r(4, 8) / r, node: flat, wake: wake))
        }
    }

    // MARK: cumulus: GPU-billboarded puffs, placed where the cloud-cover map is dense (matches the ground shadows)
    static let billboard = """
    #pragma body
    float4 vp = scn_node.modelViewTransform * _geometry.position;
    vp.xy += _geometry.texcoords[1];
    _geometry.position = scn_node.inverseModelViewTransform * vp;
    """
    private func buildClouds() {
        let puffTex = Tex.image(256, 256) { c in
            var rng = Rng(77)
            for _ in 0..<34 {
                let x = CGFloat(rng.r(50, 206)), y = CGFloat(rng.r(70, 190)), r = CGFloat(rng.r(26, 66))
                let shade = 0.68 + 0.32 * (y - 60) / 140
                let g = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: [CGColor(gray: shade, alpha: 0.42), CGColor(gray: shade, alpha: 0)] as CFArray, locations: [0, 1])!
                c.drawRadialGradient(g, startCenter: CGPoint(x: x, y: y), startRadius: 0, endCenter: CGPoint(x: x, y: y), endRadius: r, options: [])
            }
        }
        let mat = SCNMaterial(); mat.lightingModel = .constant
        mat.diffuse.contents = puffTex; mat.diffuse.mipFilter = .linear
        mat.writesToDepthBuffer = false; mat.blendMode = .alpha; mat.isDoubleSided = true
        mat.shaderModifiers = [.geometry: Scenery.billboard]
        var rng = Rng(31)
        var count = 0
        let groups = 8
        var accs = (0..<groups).map { _ in (p: [SIMD3<Float>](), c: [SIMD3<Float>](), uv0: [SIMD2<Float>](), uv1: [SIMD2<Float>](), idx: [UInt32]()) }
        var gx: Float = -32000
        while gx < 32000 {
            var gz: Float = -33000
            while gz < 31000 {
                let x = gx + rng.r(-500, 500), z = gz + rng.r(-500, 500)
                let cov = WorldMap.coverAt(x, z)
                if cov > 0.55 && rng.f() < cov {
                    let size = rng.r(500, 1100) * (0.6 + cov * 0.6)
                    let k = Int(rng.next() % UInt64(groups))
                    for _ in 0..<Int(rng.r(7, 15)) {
                        let u = rng.r(-1, 1), v = rng.r(-1, 1)
                        let hgt = (1 - (u * u + v * v) * 0.5) * rng.r(0.1, 0.65)
                        let center = SIMD3(x + u * size * 0.9, WorldMap.cloudAlt + 60 + hgt * size * 0.7, z + v * size * 0.6)
                        let s = rng.r(240, 520) * (0.55 + 0.45 * (1 - hgt))
                        let shade = 0.82 + 0.18 * hgt / 0.65
                        let base = UInt32(accs[k].p.count)
                        for (cx, cy) in [(-1, -1), (1, -1), (1, 1), (-1, 1)] as [(Float, Float)] {
                            accs[k].p.append(center); accs[k].c.append(SIMD3(repeating: shade))
                            accs[k].uv0.append(SIMD2((cx + 1) / 2, 1 - (cy + 1) / 2)); accs[k].uv1.append(SIMD2(cx * s * 1.5, cy * s))
                        }
                        accs[k].idx += [base, base + 1, base + 2, base, base + 2, base + 3]
                        count += 1
                    }
                }
                gz += 1400
            }
            gx += 1400
        }
        for a in accs where !a.idx.isEmpty {
            let n = a.p.count
            func src(_ arr: [Float], _ s: SCNGeometrySource.Semantic, _ comps: Int) -> SCNGeometrySource {
                SCNGeometrySource(data: arr.withUnsafeBufferPointer { Data(buffer: $0) }, semantic: s, vectorCount: n, usesFloatComponents: true, componentsPerVector: comps, bytesPerComponent: 4, dataOffset: 0, dataStride: comps * 4)
            }
            let el = SCNGeometryElement(data: a.idx.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles, primitiveCount: a.idx.count / 3, bytesPerIndex: 4)
            let g = SCNGeometry(sources: [src(a.p.flatMap { [$0.x, $0.y, $0.z] }, .vertex, 3), src(a.p.map { _ in [Float(0), 0, 1] }.flatMap { $0 }, .normal, 3),
                                          src(a.c.flatMap { [$0.x, $0.y, $0.z] }, .color, 3), src(a.uv0.flatMap { [$0.x, $0.y] }, .texcoord, 2),
                                          src(a.uv1.flatMap { [$0.x, $0.y] }, .texcoord, 2)], elements: [el])
            g.materials = [mat]
            let node = SCNNode(geometry: g); node.castsShadow = false; node.renderingOrder = 10
            root.addChildNode(node)
        }
        print("clouds: \(count) puffs")
    }

    // MARK: per frame
    func update(dt: Float) {
        for i in cars.indices {
            var c = cars[i]; let r = roads[c.road]; let L = r.cum.last!
            c.s += c.v * dt
            if c.s > L - 5 || c.s < 5 { c.v = -c.v; c.lane = -c.lane; c.s = clampf(c.s, 5, L - 5) }
            let (p, t) = roadPoint(r, c.s)
            let dir = c.v > 0 ? t : -t
            let side = simd_normalize(SIMD3(-dir.z, 0, dir.x))
            var pos = p + side * c.lane * (c.v > 0 ? 1 : 1) * 0 + side * 2.0
            pos.y = max(Terrain.ground(pos.x, pos.z), 0.3) + 0.22
            c.node.simdPosition = pos
            c.node.simdOrientation = simd_quatf(from: SIMD3(0, 0, -1), to: simd_normalize(SIMD3(dir.x, 0, dir.z)))
            cars[i] = c
        }
        for i in boats.indices {
            var b = boats[i]
            b.a += b.w * dt
            let p = SIMD3(cos(b.a) * b.r, 0.05, -1000 + sin(b.a) * b.r)
            let tng = SIMD3(-sin(b.a), 0, cos(b.a)) * (b.w > 0 ? 1 : -1)
            b.node.simdPosition = p
            b.node.simdOrientation = simd_quatf(from: SIMD3(0, 0, -1), to: tng)
            boats[i] = b
        }
    }
}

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

// MARK: - scenery (vegetation, buildings: see Vegetation.swift / Buildings.swift)

final class Scenery {
    let root = SCNNode()

    let vegetation = Vegetation()
    let buildings = Buildings()

    func build(scene: SCNScene, terrain: TerrainRenderer, sun: SIMD3<Float>, cloudTex: MTLTexture) {
        scene.rootNode.addChildNode(root)
        vegetation.build(terrain: terrain, sun: sun, cloudTex: cloudTex)
        root.addChildNode(vegetation.root)
        buildings.build(terrain: terrain, sun: sun, cloudTex: cloudTex)
        root.addChildNode(buildings.root)
    }

    func update(dt: Float, camera: SIMD3<Float>) {
        vegetation.update(camera: camera)
    }
}

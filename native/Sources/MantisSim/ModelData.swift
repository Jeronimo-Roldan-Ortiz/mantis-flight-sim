import Foundation
import SceneKit
import simd

// MARK: - File formats written by tools/export_native.py and the livery exporter

struct PartInfo: Decodable {
    let name: String, type: String, mat: String, side: String
    let control: String?
    let hinge: [Float]?
    let store: String?
    let origin: [Float]?
    let deploy: Bool?
    let pivot: [Float]?
    let folded: Bool?
    let `internal`: Bool?
    let bayDoor: String?
    let gearDoor: String?
    let vOffset: Int, vCount: Int, iOffset: Int, iCount: Int
}
struct GearHinge: Decodable { let pivot: [Float]; let axis: [Float]; let angle: Float }
struct GearWheel: Decodable { let center: [Float]; let radius: Float; let width: Float }
struct GearMesh: Decodable { let name: String; let mat: String; let wheel: Bool; let vOffset: Int, vCount: Int, iOffset: Int, iCount: Int }
struct GearInfo: Decodable {
    let name: String, side: String
    let deployed: [Float], stowed: [Float], contact: [Float]
    let hinge: GearHinge, wheel: GearWheel, meshes: [GearMesh]
}
struct ModelFile: Decodable { let parts: [PartInfo]; let gear: [GearInfo] }
struct Bay: Decodable { let name: String; let side: String; let nose: Bool; let x0: Float, x1: Float, z0: Float, z1: Float; let piv: [Float] }
struct LiveryBounds: Decodable { let x0: Float, x1: Float, z0: Float, z1: Float, y0: Float, y1: Float }
struct LiveryMeta: Decodable { let LV: LiveryBounds; let BAYS: [Bay] }

extension Array where Element == Float {
    var v3: SIMD3<Float> { SIMD3(self[0], self[1], self[2]) }
    /// column-major 4x4 (three.js / numpy .T order)
    var m4: simd_float4x4 {
        simd_float4x4(columns: (SIMD4(self[0], self[1], self[2], self[3]), SIMD4(self[4], self[5], self[6], self[7]),
                                SIMD4(self[8], self[9], self[10], self[11]), SIMD4(self[12], self[13], self[14], self[15])))
    }
}

enum Res {
    static let base: URL = {
        if let env = ProcessInfo.processInfo.environment["MANTIS_RESOURCES"] { return URL(fileURLWithPath: env) }
        return Bundle.main.resourceURL ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }()
    static func url(_ name: String) -> URL { base.appendingPathComponent(name) }
}

final class ModelStore {
    let model: ModelFile
    let livery: LiveryMeta
    let bin: Data

    init() throws {
        bin = try Data(contentsOf: Res.url("mantis.bin"))
        model = try JSONDecoder().decode(ModelFile.self, from: Data(contentsOf: Res.url("mantis.json")))
        livery = try JSONDecoder().decode(LiveryMeta.self, from: Data(contentsOf: Res.url("livery_meta.json")))
    }

    func positions(_ vOffset: Int, _ vCount: Int) -> [SIMD3<Float>] {
        bin.withUnsafeBytes { raw -> [SIMD3<Float>] in
            let p = raw.baseAddress!.advanced(by: vOffset).assumingMemoryBound(to: Float.self)
            return (0..<vCount).map { SIMD3(p[$0 * 3], p[$0 * 3 + 1], p[$0 * 3 + 2]) }
        }
    }
    func indices(_ iOffset: Int, _ iCount: Int) -> [UInt32] {
        bin.withUnsafeBytes { raw -> [UInt32] in
            let p = raw.baseAddress!.advanced(by: iOffset).assumingMemoryBound(to: UInt32.self)
            return Array(UnsafeBufferPointer(start: p, count: iCount))
        }
    }
}

// MARK: - Geometry with crease-aware normals

enum MeshBuilder {
    /// Builds an SCNGeometry; normals are averaged only across faces within `crease` degrees,
    /// so chines, trailing edges and caps stay sharp while curved skin stays smooth.
    static func geometry(positions src: [SIMD3<Float>], indices idx: [UInt32], crease: Float = 35,
                         translate: SIMD3<Float> = .zero) -> SCNGeometry {
        let pos = translate == .zero ? src : src.map { $0 - translate }
        let nt = idx.count / 3, nv = pos.count
        var fn = [SIMD3<Float>](repeating: .zero, count: nt)
        var un = [SIMD3<Float>](repeating: .zero, count: nt)
        var deg = [Int32](repeating: 0, count: nv + 1)
        for t in 0..<nt {
            let a = Int(idx[t * 3]), b = Int(idx[t * 3 + 1]), c = Int(idx[t * 3 + 2])
            let n = simd_cross(pos[b] - pos[a], pos[c] - pos[a])
            fn[t] = n
            let l = simd_length(n)
            un[t] = l > 1e-14 ? n / l : .zero
            deg[a] += 1; deg[b] += 1; deg[c] += 1
        }
        var start = [Int32](repeating: 0, count: nv + 1)
        for v in 0..<nv { start[v + 1] = start[v] + deg[v] }
        var fill = start
        var faces = [Int32](repeating: 0, count: Int(start[nv]))
        for t in 0..<nt { for k in 0..<3 { let v = Int(idx[t * 3 + k]); faces[Int(fill[v])] = Int32(t); fill[v] += 1 } }

        let cosC = cos(crease * .pi / 180)
        struct Key: Hashable { let v: Int32; let x: Int16; let y: Int16; let z: Int16 }
        var map = [Key: UInt32](minimumCapacity: nt * 2)
        var verts = [Float](); verts.reserveCapacity(nt * 3 * 6)
        var outIdx = [UInt32](repeating: 0, count: nt * 3)
        for t in 0..<nt {
            for k in 0..<3 {
                let v = Int(idx[t * 3 + k])
                var n = SIMD3<Float>.zero
                let ut = un[t]
                for j in Int(start[v])..<Int(start[v + 1]) {
                    let g = Int(faces[j])
                    if ut == .zero || simd_dot(ut, un[g]) >= cosC { n += fn[g] }
                }
                var l = simd_length(n)
                if l < 1e-14 { for j in Int(start[v])..<Int(start[v + 1]) { n += fn[Int(faces[j])] }; l = simd_length(n) }
                n = l > 1e-14 ? n / l : SIMD3(0, 1, 0)
                let key = Key(v: Int32(v), x: Int16(n.x * 2000), y: Int16(n.y * 2000), z: Int16(n.z * 2000))
                if let e = map[key] { outIdx[t * 3 + k] = e; continue }
                let ni = UInt32(verts.count / 6)
                let p = pos[v]
                verts += [p.x, p.y, p.z, n.x, n.y, n.z]
                map[key] = ni
                outIdx[t * 3 + k] = ni
            }
        }
        let vdata = verts.withUnsafeBufferPointer { Data(buffer: $0) }
        let count = verts.count / 6
        let vs = SCNGeometrySource(data: vdata, semantic: .vertex, vectorCount: count, usesFloatComponents: true,
                                   componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 24)
        let ns = SCNGeometrySource(data: vdata, semantic: .normal, vectorCount: count, usesFloatComponents: true,
                                   componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 12, dataStride: 24)
        let el = SCNGeometryElement(data: outIdx.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles,
                                    primitiveCount: nt, bytesPerIndex: 4)
        // texture coordinates (plan-view x,z): SceneKit skips textured materials on geometry without UVs
        var uv = [Float](repeating: 0, count: count * 2)
        for i in 0..<count { uv[i * 2] = verts[i * 6]; uv[i * 2 + 1] = verts[i * 6 + 2] }
        let ts = SCNGeometrySource(data: uv.withUnsafeBufferPointer { Data(buffer: $0) }, semantic: .texcoord, vectorCount: count,
                                   usesFloatComponents: true, componentsPerVector: 2, bytesPerComponent: 4, dataOffset: 0, dataStride: 8)
        return SCNGeometry(sources: [vs, ns, ts], elements: [el])
    }

    /// Plain grid → geometry with given per-vertex normals (used for terrain / doors).
    static func geometry(verts: [SIMD3<Float>], normals: [SIMD3<Float>], indices: [UInt32], colors: [SIMD3<Float>]? = nil, uvs: [SIMD2<Float>]? = nil) -> SCNGeometry {
        var srcs: [SCNGeometrySource] = []
        if let uvs {
            var uf = [Float](repeating: 0, count: uvs.count * 2); for i in 0..<uvs.count { uf[i * 2] = uvs[i].x; uf[i * 2 + 1] = uvs[i].y }
            let ud = uf.withUnsafeBufferPointer { Data(buffer: $0) }
            srcs.append(SCNGeometrySource(data: ud, semantic: .texcoord, vectorCount: uvs.count, usesFloatComponents: true,
                                          componentsPerVector: 2, bytesPerComponent: 4, dataOffset: 0, dataStride: 8))
        }
        func pack(_ a: [SIMD3<Float>]) -> Data { var f = [Float](repeating: 0, count: a.count * 3); for i in 0..<a.count { f[i * 3] = a[i].x; f[i * 3 + 1] = a[i].y; f[i * 3 + 2] = a[i].z }; return f.withUnsafeBufferPointer { Data(buffer: $0) } }
        let pd = pack(verts), nd = pack(normals)
        srcs.append(SCNGeometrySource(data: pd, semantic: .vertex, vectorCount: verts.count, usesFloatComponents: true,
                                      componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 12))
        srcs.append(SCNGeometrySource(data: nd, semantic: .normal, vectorCount: verts.count, usesFloatComponents: true,
                                      componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 12))
        if let colors {
            let cd = colors.flatMap { [$0.x, $0.y, $0.z] }.withUnsafeBufferPointer { Data(buffer: $0) }
            srcs.append(SCNGeometrySource(data: cd, semantic: .color, vectorCount: colors.count, usesFloatComponents: true,
                                          componentsPerVector: 3, bytesPerComponent: 4, dataOffset: 0, dataStride: 12))
        }
        let el = SCNGeometryElement(data: indices.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles,
                                    primitiveCount: indices.count / 3, bytesPerIndex: 4)
        return SCNGeometry(sources: srcs, elements: [el])
    }
}

// MARK: - small math helpers

@inline(__always) func clampf(_ x: Float, _ a: Float, _ b: Float) -> Float { max(a, min(b, x)) }
@inline(__always) func lerpf(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
@inline(__always) func smoothf(_ e0: Float, _ e1: Float, _ x: Float) -> Float {
    let t = clampf((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)
}
let DEG: Float = .pi / 180
let KT: Float = 1.94384
let FTM: Float = 3.28084

extension simd_float4x4 {
    static func translation(_ t: SIMD3<Float>) -> simd_float4x4 {
        var m = matrix_identity_float4x4; m.columns.3 = SIMD4(t, 1); return m
    }
    static func rotation(axis: SIMD3<Float>, angle: Float) -> simd_float4x4 {
        simd_float4x4(simd_quatf(angle: angle, axis: simd_normalize(axis)))
    }
}

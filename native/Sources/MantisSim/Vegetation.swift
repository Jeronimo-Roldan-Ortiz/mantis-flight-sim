import Foundation
import SceneKit
import Metal
import simd

/// Trees where the lidar vegetation-height model says trees stand, as camera-facing impostors baked in Blender from
/// scanned tree models (8 azimuths x 4 elevations, colour + normals), streamed in 256 m chunks around the camera.
struct TreeAtlas: Decodable {
    let id: String, kind: String
    let height: Float, diameter: Float, centerY: Float
    let az: Int, els: [Float], avg: [Float]
}

final class Vegetation {
    let root = SCNNode()
    static let enabled = ProcessInfo.processInfo.environment["MANTIS_NO_TREES"] == nil
    static var synchronous = false                       // headless stills: build everything before the frame is rendered
    static let chunk: Float = 256
    static let radius: Float = Float(ProcessInfo.processInfo.environment["MANTIS_TREE_RADIUS"] ?? "") ?? 3400
    private var atlases: [TreeAtlas] = []
    private var materials: [SCNMaterial] = []
    private var conifers: [Int] = [], broadleaves: [Int] = []
    private var vegB: ByteLevel?, vegC: ByteLevel?
    private var loaded: [SIMD2<Int32>: [SCNNode]] = [:]
    private var pending = Set<SIMD2<Int32>>()
    private var ready: [(SIMD2<Int32>, [SCNNode])] = []
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "mantis.vegetation", qos: .userInitiated, attributes: .concurrent)
    private var lastCenter = SIMD2<Int32>(Int32.max, Int32.max)
    private(set) var treeCount = 0

    // MARK: shaders

    static func geometryShader(_ a: TreeAtlas, meta m: WorldMeta, sun: SIMD3<Float>) -> String {
        let oC = m.ortho["C"]!, lC = m.light["C"]!, nC = m.normal["C"]!
        let avg = SIMD3<Float>(a.avg[0], a.avg[1], a.avg[2])
        return """
        #pragma arguments
        texture2d<float> tintTex;
        texture2d<float> lightTex;
        texture2d<float> nrmTex;
        texture2d<float> cloudMap;
        float cloudSize;
        float cloudOffX;
        float cloudOffZ;
        float cloudAlt;
        #pragma varyings
        float4 frameA;
        float4 treeTint;
        float4 treeLight;
        #pragma body
        constexpr sampler vs(filter::linear, mip_filter::linear, address::clamp_to_edge);
        float3 prm = _geometry.normal;
        float2 cuv = _geometry.texcoords[0];
        float3 base = (scn_node.modelTransform * float4(_geometry.position.xyz, 1.0)).xyz;
        float3 camW = scn_frame.inverseViewTransform[3].xyz;
        float size = prm.x;
        float3 ctr = base + float3(0.0, size * \(TerrainRenderer.f(a.centerY / a.diameter)), 0.0);
        float3 v = camW - ctr;
        float dist = length(v);
        v /= dist;
        float hd = length(camW.xz - base.xz);
        float fade = 1.0 - smoothstep(\(TerrainRenderer.f(radius * 0.84)), \(TerrainRenderer.f(radius * 0.98)), hd);
        float elev = asin(clamp(v.y, -1.0, 1.0)) * 57.29578;
        float fa = fract((atan2(v.x, v.z) - prm.y) * 0.15915494) * 8.0;
        float a0 = floor(fa);
        float row = clamp(floor((elev - 8.0) / 24.0 + 0.5), 0.0, 3.0);
        float3 right = normalize(cross(float3(0.0, 1.0, 0.0), v) + float3(1e-4, 0.0, 0.0));
        float3 up2 = normalize(cross(v, right));
        float sway = sin(scn_frame.time * 1.3 + prm.z * 40.0 + base.x * 0.05) * 0.012 * size * cuv.y * cuv.y;
        float3 wpos = ctr + (right * (cuv.x - 0.5) + up2 * (cuv.y - 0.5)) * size * fade + right * sway;
        wpos += v * size * 0.28 * max(v.y, 0.0);            // lift the card off the ground when seen from above
        float2 dxz = wpos.xz - camW.xz;
        wpos.y -= dot(dxz, dxz) * \(String(format: "%.4e", 0.5 / TerrainRenderer.earthR));
        _geometry.position = float4((scn_node.inverseModelTransform * float4(wpos, 1.0)).xyz, 1.0);
        _geometry.normal = v;
        out.frameA = float4(a0, fmod(a0 + 1.0, 8.0), fa - a0, row);

        // per tree: colour from the aerial photo where it stands (its baked shading divided out), terrain and cloud shadow
        float2 P = base.xz;
        float3 sunW = \(Atmosphere.v3(sun));
        float3 photo = tintTex.sample(vs, (P - \(TerrainRenderer.v2(oC))) / \(TerrainRenderer.f(oC.size)), level(2.0)).rgb;
        float2 lit = lightTex.sample(vs, (P - \(TerrainRenderer.v2(lC))) / \(TerrainRenderer.f(lC.size)), level(0.0)).rg;
        float2 nxz = nrmTex.sample(vs, (P - \(TerrainRenderer.v2(nC))) / \(TerrainRenderer.f(nC.size)), level(2.0)).ra * 2.0 - 1.0;
        float3 gn = float3(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.01)), nxz.y);
        float shP = (0.26 + 0.74 * saturate(dot(gn, sunW)) * lit.r) / (0.26 + 0.74 * sunW.y);
        float3 tint = photo * (\(TerrainRenderer.f(TerrainRenderer.albedoScale)) + \(TerrainRenderer.f(TerrainRenderer.albedoShoulder)) * photo) * 1.7 / pow(clamp(shP, 0.30, 1.35), \(TerrainRenderer.f(TerrainRenderer.delight)));
        tint = mix(float3(dot(tint, float3(0.3, 0.59, 0.11))), tint, \(TerrainRenderer.f(TerrainRenderer.saturation)));
        float3 mult = mix(\(Atmosphere.v3(avg)) * 0.9, tint, 0.82) / \(Atmosphere.v3(avg)) * (0.86 + 0.28 * fract(prm.z * 7.31));
        float2 cp = P + sunW.xz * (max(cloudAlt - base.y, 0.0) / max(sunW.y, 0.1));
        float cover = cloudMap.sample(vs, (cp - float2(cloudOffX, cloudOffZ)) / cloudSize, level(0.0)).r;
        out.treeTint = float4(mult, prm.y);
        out.treeLight = float4(lit.r * (1.0 - 0.6 * smoothstep(0.4, 0.75, cover)), lit.g, 0.0, 0.0);
        """
    }

    static func surfaceShader(_ a: TreeAtlas, sun: SIMD3<Float>) -> String {
        let lsky = SIMD3<Float>(Sky.meta.skyE[0], Sky.meta.skyE[1], Sky.meta.skyE[2]) * Sky.exposure / .pi
        return """
        #pragma arguments
        texture2d<float> atlasC;
        texture2d<float> atlasN;
        #pragma body
        constexpr sampler ts(filter::linear, mip_filter::linear, address::clamp_to_edge);
        float2 fuv = float2(_surface.diffuseTexcoord.x, 1.0 - _surface.diffuseTexcoord.y);
        float4 fr = in.frameA;
        float2 sc = float2(0.125, 0.25);
        float2 gx = dfdx(fuv) * sc, gy = dfdy(fuv) * sc;
        float2 uv0 = (float2(fr.x, fr.w) + fuv) * sc, uv1 = (float2(fr.y, fr.w) + fuv) * sc;
        float4 c = mix(atlasC.sample(ts, uv0, gradient2d(gx, gy)), atlasC.sample(ts, uv1, gradient2d(gx, gy)), fr.z);
        if (c.a < 0.4) discard_fragment();
        float3 n = mix(atlasN.sample(ts, uv0, gradient2d(gx, gy)).rgb, atlasN.sample(ts, uv1, gradient2d(gx, gy)).rgb, fr.z) * 2.0 - 1.0;
        float cy = cos(in.treeTint.w), sy = sin(in.treeTint.w);
        float3 wn = normalize(float3(n.x * cy + n.z * sy, n.y + 0.25, -n.x * sy + n.z * cy));
        float3 alb = c.rgb * in.treeTint.rgb;
        float3 sunW = \(Atmosphere.v3(sun));
        float sunVis = in.treeLight.x;
        float ndl = saturate(dot(wn, sunW));
        float direct = ndl * 3.2, ambient = 0.9 * in.treeLight.y;
        alb *= mix(float3(0.78, 0.86, 1.0) * (ambient / (ambient + direct + 1e-3)), float3(1.0), sunVis);
        _surface.diffuse = float4(alb, 1.0);
        _surface.roughness = 0.82;
        _surface.metalness = 0.0;
        _surface.ambientOcclusion = in.treeLight.y;
        // light shining through the foliage on the far side of the sun
        _surface.emission = float4(alb * (saturate(dot(-wn, sunW)) * 0.5 * sunVis + \(Atmosphere.v3(lsky)) * (\(TerrainRenderer.f(TerrainRenderer.bounce)) * in.treeLight.y)), 1.0);
        _surface.normal = normalize((scn_frame.viewTransform * float4(wn, 0.0)).xyz);
        """
    }

    // MARK: build

    func build(terrain: TerrainRenderer, sun: SIMD3<Float>, cloudTex: MTLTexture) {
        guard ProcessInfo.processInfo.environment["MANTIS_NO_TREES"] == nil,
              let data = try? Data(contentsOf: World.url("trees.json")),
              let list = try? JSONDecoder().decode([TreeAtlas].self, from: data), !list.isEmpty else { print("vegetation: no tree atlases"); return }
        atlases = list
        let meta = Terrain.meta
        vegB = try? ByteLevel("vegB", meta.veg["B"]!); vegC = try? ByteLevel("vegC", meta.veg["C"]!)
        func tp(_ t: MTLTexture) -> SCNMaterialProperty { let p = SCNMaterialProperty(contents: t); p.mipFilter = .linear; return p }
        for (i, a) in atlases.enumerated() {
            let m = SCNMaterial()
            m.lightingModel = .physicallyBased
            m.diffuse.contents = NSColor.white
            m.isDoubleSided = true
            m.shaderModifiers = [.geometry: Vegetation.geometryShader(a, meta: meta, sun: sun), .surface: Vegetation.surfaceShader(a, sun: sun)]
            m.setValue(tp(MTex.load("tree_\(a.id)_c")), forKey: "atlasC")
            m.setValue(tp(MTex.load("tree_\(a.id)_n")), forKey: "atlasN")
            m.setValue(tp(terrain.textures["oC"]!), forKey: "tintTex")
            m.setValue(tp(terrain.textures["lightC"]!), forKey: "lightTex")
            m.setValue(tp(terrain.textures["nC"]!), forKey: "nrmTex")
            m.setValue(tp(cloudTex), forKey: "cloudMap")
            for (k, v) in [("cloudSize", CloudCover.size), ("cloudOffX", CloudCover.offX), ("cloudOffZ", CloudCover.offZ), ("cloudAlt", CloudCover.shadowAlt)] { m.setValue(NSNumber(value: v), forKey: k) }
            materials.append(m)
            if a.kind == "conifer" { conifers.append(i) } else { broadleaves.append(i) }
        }
        if conifers.isEmpty { conifers = broadleaves }
        if broadleaves.isEmpty { broadleaves = conifers }
        Atmosphere.apply(materials: materials)
    }

    private func vegHeight(_ x: Float, _ z: Float) -> Float {
        if let v = vegB?.at(x, z) { return Float(v) * 0.25 }
        if let v = vegC?.at(x, z) { return Float(v) * 0.25 }
        return 0
    }

    /// all trees of one chunk as two merged meshes per atlas (full density / thinned for the distance)
    private func buildChunk(_ k: SIMD2<Int32>) -> [SCNNode] {
        let C = Vegetation.chunk
        let x0 = Float(k.x) * C, z0 = Float(k.y) * C
        let origin = SIMD3<Float>(x0 + C / 2, 0, z0 + C / 2)
        var rng = Rng(UInt64(bitPattern: Int64(k.x) &* 73856093 ^ Int64(k.y) &* 19349663))
        struct Acc { var pos = [Float](), uv = [Float](), prm = [Float](), idx = [UInt16](), idxFar = [UInt16](), n = 0 }
        var acc = [Acc](repeating: Acc(), count: atlases.count)
        let cell: Float = 4, n = Int(C / cell)
        var ymin = Float.greatestFiniteMagnitude, ymax = -Float.greatestFiniteMagnitude
        for j in 0..<n { for i in 0..<n {
            let x = x0 + (Float(i) + rng.f()) * cell, z = z0 + (Float(j) + rng.f()) * cell
            let r1 = rng.f(), r2 = rng.f(), r3 = rng.f(), r4 = rng.f()
            let vh = vegHeight(x, z)
            if vh < 3.5 { continue }
            let y = Terrain.ground(x, z)
            // species by altitude: broadleaves in the valleys, spruce and fir above
            let leafShare: Float = y < 800 ? 0.62 : (y < 1300 ? 0.36 : (y < 1600 ? 0.12 : 0.03))
            let leaf = r1 < (vh < 8 ? max(leafShare, 0.5) : leafShare)
            // the height model comes in classes: spread the tree heights inside the class
            var h: Float
            switch vh {
            case ..<5: h = 4 + 3 * r2
            case ..<12: h = 6.5 + 8 * r2
            case ..<20: h = 14 + 6.5 * r2
            case ..<30: h = 19 + 10 * r2
            case ..<40: h = 27 + 10 * r2
            default: h = 34 + 10 * r2
            }
            if leaf { h = min(h, 24) * 0.9 }
            let crown = h * (leaf ? 0.62 : 0.34)
            if r3 > cell * cell / (crown * crown * 0.3) { continue }
            let list = leaf ? broadleaves : conifers
            let ai = list[Int(r4 * Float(list.count)) % list.count]
            let a = atlases[ai]
            if acc[ai].n >= 16000 { continue }
            let size = a.diameter * h / a.height * (leaf ? 1.0 : 1.12)
            let yaw = rng.f() * 2 * .pi, seed = rng.f()
            let p = SIMD3<Float>(x, y - 0.15, z) - origin
            let b = UInt16(acc[ai].n * 4)
            for (u, v) in [(Float(0), Float(0)), (1, 0), (1, 1), (0, 1)] {
                acc[ai].pos += [p.x, p.y, p.z]; acc[ai].uv += [u, v]; acc[ai].prm += [size, yaw, seed]
            }
            acc[ai].idx += [b, b + 1, b + 2, b, b + 2, b + 3]
            if acc[ai].n % 2 == 0 { acc[ai].idxFar += [b, b + 1, b + 2, b, b + 2, b + 3] }
            acc[ai].n += 1
            ymin = min(ymin, y); ymax = max(ymax, y + h)
        } }
        var nodes: [SCNNode] = []
        for (ai, a) in acc.enumerated() where a.n > 0 {
            let count = a.n * 4
            func src(_ d: [Float], _ s: SCNGeometrySource.Semantic, _ comps: Int) -> SCNGeometrySource {
                SCNGeometrySource(data: d.withUnsafeBufferPointer { Data(buffer: $0) }, semantic: s, vectorCount: count, usesFloatComponents: true,
                                  componentsPerVector: comps, bytesPerComponent: 4, dataOffset: 0, dataStride: comps * 4)
            }
            let sources = [src(a.pos, .vertex, 3), src(a.prm, .normal, 3), src(a.uv, .texcoord, 2)]
            func geo(_ idx: [UInt16]) -> SCNGeometry {
                let g = SCNGeometry(sources: sources, elements: [SCNGeometryElement(data: idx.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles,
                                                                                    primitiveCount: idx.count / 3, bytesPerIndex: 2)])
                g.materials = [materials[ai]]
                return g
            }
            let g = geo(a.idx)
            if !a.idxFar.isEmpty { g.levelsOfDetail = [SCNLevelOfDetail(geometry: geo(a.idxFar), worldSpaceDistance: 1900)] }
            let node = SCNNode(geometry: g)
            node.simdPosition = origin
            node.boundingBox = (SCNVector3(-C / 2 - 20, ymin - 5, -C / 2 - 20), SCNVector3(C / 2 + 20, ymax + 25, C / 2 + 20))
            node.castsShadow = false
            nodes.append(node)
        }
        let total = acc.reduce(0) { $0 + $1.n }
        lock.lock(); treeCount += total; lock.unlock()
        return nodes
    }

    // MARK: streaming

    func update(camera: SIMD3<Float>) {
        guard !materials.isEmpty else { return }
        let C = Vegetation.chunk, R = Vegetation.radius
        // attach finished chunks
        // a few per frame: uploading hundreds of meshes at once would stall the frame
        lock.lock(); let take = min(ready.count, 10); let done = Array(ready.prefix(take)); ready.removeFirst(take); lock.unlock()
        for (k, nodes) in done {
            pending.remove(k)
            loaded[k] = nodes
            nodes.forEach { root.addChildNode($0) }
        }
        let ck = SIMD2(Int32(floor(camera.x / C)), Int32(floor(camera.z / C)))
        if ck == lastCenter && !Vegetation.synchronous { return }
        lastCenter = ck
        let span = Int32(ceil(R / C)) + 1
        var want: [(SIMD2<Int32>, Float)] = []
        for dz in -span...span { for dx in -span...span {
            let k = SIMD2(ck.x + dx, ck.y + dz)
            let cx = (Float(k.x) + 0.5) * C - camera.x, cz = (Float(k.y) + 0.5) * C - camera.z
            let d = hypot(cx, cz)
            if d < R + C * 0.75 && loaded[k] == nil && !pending.contains(k) { want.append((k, d)) }
        } }
        // drop chunks that are well outside
        for (k, nodes) in loaded {
            let cx = (Float(k.x) + 0.5) * C - camera.x, cz = (Float(k.y) + 0.5) * C - camera.z
            if hypot(cx, cz) > R + C * 2.5 { nodes.forEach { $0.removeFromParentNode() }; loaded[k] = nil }
        }
        want.sort { $0.1 < $1.1 }
        if Vegetation.synchronous {
            var out = [[SCNNode]](repeating: [], count: want.count)
            out.withUnsafeMutableBufferPointer { buf in
                let p = buf.baseAddress!
                DispatchQueue.concurrentPerform(iterations: want.count) { i in p[i] = self.buildChunk(want[i].0) }
            }
            for (i, w) in want.enumerated() { loaded[w.0] = out[i]; out[i].forEach { root.addChildNode($0) } }
        } else {
            for (k, _) in want {
                pending.insert(k)
                queue.async { [weak self] in
                    guard let self else { return }
                    let nodes = self.buildChunk(k)
                    self.lock.lock(); self.ready.append((k, nodes)); self.lock.unlock()
                }
            }
        }
    }
}

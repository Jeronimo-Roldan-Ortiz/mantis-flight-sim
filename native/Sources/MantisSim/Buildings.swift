import Foundation
import SceneKit
import Metal
import simd

/// Houses built by tools/world/buildings.py from OpenStreetMap footprints: walls with procedural windows and shutters,
/// roofs coloured from the aerial photo. Chunked meshes (1280 m), culled beyond 14 km where the photo alone carries them.
final class Buildings {
    let root = SCNNode()
    struct Part: Decodable { let verts: Int, indices: Int, offset: Int; let ymin: Float, ymax: Float }
    struct Chunk: Decodable { let x: Float, z: Float; let walls: Part?, roofs: Part? }
    struct Head: Decodable { let chunk: Float; let chunks: [Chunk] }

    /// shared by everything that stands on the terrain: earth-curvature drop to stay glued to the displaced ground
    static var curvature: String { """
    float3 bw = (scn_node.modelTransform * float4(_geometry.position.xyz, 1.0)).xyz;
    float2 bd = bw.xz - scn_frame.inverseViewTransform[3].xz;
    _geometry.position.y -= dot(bd, bd) * \(String(format: "%.4e", 0.5 / TerrainRenderer.earthR));
    """ }

    static var geometryShader: String { """
    #pragma varyings
    float3 vcol;
    #pragma body
    out.vcol = _geometry.color.rgb;
    \(curvature)
    """ }

    /// baked terrain shadow + cloud shadow at world position `wp` (needs lightTex, cloudMap and the cloud* uniforms) -> multiplies `alb`
    static func groundLight(meta m: WorldMeta, sun: SIMD3<Float>) -> String {
        let lC = m.light["C"]!
        return """
        float2 lit = lightTex.sample(ls, (wp.xz - \(TerrainRenderer.v2(lC))) / \(TerrainRenderer.f(lC.size)), level(0.0)).rg;
        float3 sunW = \(Atmosphere.v3(sun));
        float2 cp = wp.xz + sunW.xz * (max(cloudAlt - wp.y, 0.0) / max(sunW.y, 0.1));
        float cover = cloudMap.sample(ls, (cp - float2(cloudOffX, cloudOffZ)) / cloudSize, level(0.0)).r;
        float sunVis = lit.r * (1.0 - 0.6 * smoothstep(0.4, 0.75, cover));
        float ndl = saturate(dot(wnrm, sunW));
        float direct = ndl * 3.2, ambient = 0.9 * lit.g;
        alb *= mix(float3(0.78, 0.86, 1.0) * (ambient / (ambient + direct + 1e-3)), float3(1.0), sunVis);
        """
    }
    static let lightArgs = """
    texture2d<float> lightTex;
    texture2d<float> cloudMap;
    float cloudSize;
    float cloudOffX;
    float cloudOffZ;
    float cloudAlt;
    """

    static func roofShader(meta m: WorldMeta, sun: SIMD3<Float>) -> String { """
    #pragma arguments
    \(lightArgs)
    #pragma body
    constexpr sampler ls(filter::linear, mip_filter::linear, address::clamp_to_edge);
    float3 wp = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
    float3 wnrm = normalize((scn_frame.inverseViewTransform * float4(_surface.normal, 0.0)).xyz);
    float3 ph = pow(max(in.vcol, float3(0.0)), float3(2.2));
    float3 alb = ph * (\(TerrainRenderer.f(TerrainRenderer.albedoScale)) + \(TerrainRenderer.f(TerrainRenderer.albedoShoulder)) * ph) * 1.25;
    float2 uv = _surface.diffuseTexcoord;
    // rows of roof tiles / sheet seams, softened where they get smaller than a pixel
    float fw = fwidth(uv.y) * 6.0;
    float rows = mix(0.5, smoothstep(0.0, 0.35, abs(fract(uv.y / 0.36) - 0.5) * 2.0), saturate(1.0 - fw));
    alb *= 0.82 + 0.24 * rows;
    \(groundLight(meta: m, sun: sun))
    _surface.diffuse = float4(alb, 1.0);
    _surface.roughness = 0.72;
    _surface.metalness = 0.0;
    _surface.ambientOcclusion = lit.g;
    """ }

    static func wallShader(meta m: WorldMeta, sun: SIMD3<Float>) -> String { """
    #pragma arguments
    \(lightArgs)
    #pragma body
    constexpr sampler ls(filter::linear, mip_filter::linear, address::clamp_to_edge);
    float3 wp = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
    float3 wnrm = normalize((scn_frame.inverseViewTransform * float4(_surface.normal, 0.0)).xyz);
    float3 alb = in.vcol;
    float2 uv = _surface.diffuseTexcoord;                       // metres along the wall / above its foot
    // windows with shutters, one bay every 3.4 m, one row per storey
    float2 cell = float2(uv.x / 3.4, (uv.y - 1.2) / 2.8);
    float2 f = fract(cell) - 0.5;
    float2 aa = fwidth(cell) * 1.2 + 0.004;
    float storey = step(0.0, cell.y);
    float win = (1.0 - smoothstep(0.15 - aa.x, 0.15 + aa.x, abs(f.x))) * (1.0 - smoothstep(0.22 - aa.y, 0.22 + aa.y, abs(f.y + 0.02))) * storey;
    float shut = (1.0 - smoothstep(0.29 - aa.x, 0.29 + aa.x, abs(f.x))) * (1.0 - smoothstep(0.23 - aa.y, 0.23 + aa.y, abs(f.y + 0.02))) * storey;
    float frame = (1.0 - smoothstep(0.012, 0.012 + aa.x, abs(f.x))) * win + (1.0 - smoothstep(0.012, 0.012 + aa.y, abs(f.y + 0.02))) * win;
    float keep = saturate(1.0 - max(aa.x, aa.y) * 3.0);        // fade the pattern out in the distance instead of letting it shimmer
    float tone = fract(alb.r * 91.7 + alb.g * 37.3);
    float3 shutCol = tone < 0.4 ? float3(0.06, 0.13, 0.07) : (tone < 0.7 ? float3(0.16, 0.08, 0.05) : float3(0.30, 0.07, 0.05));
    alb *= 0.9 + 0.2 * fract(sin(dot(floor(uv * float2(0.6, 4.0)), float2(12.9898, 78.233))) * 43758.5453) * keep;      // boards / plaster patches
    alb = mix(alb, shutCol, (shut - win) * keep);
    alb = mix(alb, float3(0.035, 0.045, 0.055), win * keep);
    alb = mix(alb, float3(0.75, 0.74, 0.70), saturate(frame) * keep);
    \(groundLight(meta: m, sun: sun))
    _surface.diffuse = float4(alb, 1.0);
    _surface.roughness = mix(0.86, 0.07, win * keep * (1.0 - saturate(frame)));
    _surface.metalness = 0.0;
    _surface.ambientOcclusion = lit.g * mix(0.75, 1.0, smoothstep(0.0, 3.0, uv.y));
    """ }

    func build(terrain: TerrainRenderer, sun: SIMD3<Float>, cloudTex: MTLTexture) {
        guard ProcessInfo.processInfo.environment["MANTIS_NO_BUILDINGS"] == nil,
              let data = try? Data(contentsOf: World.url("buildings.bin"), options: .alwaysMapped), data.count > 8 else { print("buildings: none"); return }
        let headLen = Int(data.withUnsafeBytes { $0.loadUnaligned(as: UInt32.self) })
        guard let head = try? JSONDecoder().decode(Head.self, from: data.subdata(in: 4..<(4 + headLen))) else { print("buildings: bad header"); return }
        let blob = 4 + headLen
        let meta = Terrain.meta
        func tp(_ t: MTLTexture) -> SCNMaterialProperty { let p = SCNMaterialProperty(contents: t); p.mipFilter = .linear; return p }
        func material(_ surface: String) -> SCNMaterial {
            let m = SCNMaterial()
            m.lightingModel = .physicallyBased
            m.diffuse.contents = NSColor.white
            m.isDoubleSided = true
            m.shaderModifiers = [.geometry: Buildings.geometryShader, .surface: surface]
            m.setValue(tp(terrain.textures["lightC"]!), forKey: "lightTex")
            m.setValue(tp(cloudTex), forKey: "cloudMap")
            for (k, v) in [("cloudSize", CloudCover.size), ("cloudOffX", CloudCover.offX), ("cloudOffZ", CloudCover.offZ), ("cloudAlt", CloudCover.shadowAlt)] { m.setValue(NSNumber(value: v), forKey: k) }
            return m
        }
        let wallMat = material(Buildings.wallShader(meta: meta, sun: sun)), roofMat = material(Buildings.roofShader(meta: meta, sun: sun))
        Atmosphere.apply(materials: [wallMat, roofMat])
        var tris = 0
        for c in head.chunks {
            for (part, mat) in [(c.walls, wallMat), (c.roofs, roofMat)] {
                guard let p = part else { continue }
                var o = blob + p.offset
                func take(_ bytes: Int) -> Data { let d = data.subdata(in: o..<(o + bytes)); o += bytes; return d }
                func src(_ d: Data, _ s: SCNGeometrySource.Semantic, _ comps: Int) -> SCNGeometrySource {
                    SCNGeometrySource(data: d, semantic: s, vectorCount: p.verts, usesFloatComponents: true, componentsPerVector: comps, bytesPerComponent: 4, dataOffset: 0, dataStride: comps * 4)
                }
                let sources = [src(take(p.verts * 12), .vertex, 3), src(take(p.verts * 12), .normal, 3), src(take(p.verts * 12), .color, 3), src(take(p.verts * 8), .texcoord, 2)]
                let el = SCNGeometryElement(data: take(p.indices * 4), primitiveType: .triangles, primitiveCount: p.indices / 3, bytesPerIndex: 4)
                let g = SCNGeometry(sources: sources, elements: [el])
                g.materials = [mat]
                g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 14000)]
                let n = SCNNode(geometry: g)
                n.simdPosition = SIMD3(c.x, 0, c.z)
                n.castsShadow = false          // their shadows are in the aerial photo already, cast by nearly the same sun
                root.addChildNode(n)
                tris += p.indices / 3
            }
        }
        print("buildings: \(head.chunks.count) chunks, \(tris) triangles")
    }
}

import Foundation
import SceneKit
import Metal
import simd

/// Renders the real terrain: three nested height grids (10 m / 40 m / 128 m nodes) drawn as flat chunk grids that are
/// displaced on the GPU, shaded from nested orthophoto levels (0.25 m … 128 m per pixel), lidar normal maps and a
/// baked sun-shadow / sky-visibility map.
final class TerrainRenderer {
    let root = SCNNode()
    var textures: [String: MTLTexture] = [:]
    private(set) var materials: [SCNMaterial] = []

    static let albedoScale: Float = Float(ProcessInfo.processInfo.environment["MANTIS_ALBEDO"] ?? "") ?? 0.42
    static let albedoShoulder: Float = 0.30
    static let bounce: Float = Float(ProcessInfo.processInfo.environment["MANTIS_BOUNCE"] ?? "") ?? 0.45
    static let delight: Float = Float(ProcessInfo.processInfo.environment["MANTIS_DELIGHT"] ?? "") ?? 0.8
    static let saturation: Float = Float(ProcessInfo.processInfo.environment["MANTIS_SAT_GROUND"] ?? "") ?? 0.86
    static let orthoOrder = ["A", "B", "F", "G", "C", "D"]
    static let earthR: Float = 7.4e6          // effective earth radius incl. standard refraction (distant terrain sinks below the horizon)

    static func f(_ v: Float) -> String { String(format: "%.4f", v) }
    static func v2(_ e: Extent) -> String { "float2(\(f(e.x)), \(f(e.z)))" }

    // MARK: flat grid geometry shared by every chunk of a level (unit square, displaced in the vertex stage)

    static func grid(cells: Int) -> SCNGeometry {
        let m = cells + 1
        var pos = [Float](), uv = [Float](), idx = [UInt16]()
        pos.reserveCapacity((m * m + 4 * m) * 3)
        for j in 0..<m { for i in 0..<m {
            pos += [Float(i) / Float(cells), 0, Float(j) / Float(cells)]; uv += [0, 0]
        } }
        for j in 0..<cells { for i in 0..<cells {
            let a = UInt16(j * m + i), b = a + 1, c = a + UInt16(m), d = c + 1
            idx += [a, c, b, b, c, d]
        } }
        // skirt: a second ring of border vertices pushed down in the shader, hides cracks between levels of detail
        let ring: [Int] = (0..<m).map { $0 } + (0..<m).map { $0 * m + m - 1 } + (0..<m).reversed().map { (m - 1) * m + $0 } + (0..<m).reversed().map { $0 * m }
        let base = pos.count / 3
        for (k, vi) in ring.enumerated() {
            pos += [pos[vi * 3], 0, pos[vi * 3 + 2]]; uv += [1, 0]
            if k > 0 {
                let a = UInt16(ring[k - 1]), b = UInt16(vi), c = UInt16(base + k - 1), d = UInt16(base + k)
                idx += [a, b, c, b, d, c, a, c, b, b, c, d]
            }
        }
        let count = pos.count / 3
        let nrm = [Float](repeating: 0, count: count * 3).enumerated().map { $0.offset % 3 == 1 ? Float(1) : Float(0) }
        func src(_ a: [Float], _ s: SCNGeometrySource.Semantic, _ comps: Int) -> SCNGeometrySource {
            SCNGeometrySource(data: a.withUnsafeBufferPointer { Data(buffer: $0) }, semantic: s, vectorCount: count, usesFloatComponents: true,
                              componentsPerVector: comps, bytesPerComponent: 4, dataOffset: 0, dataStride: comps * 4)
        }
        let el = SCNGeometryElement(data: idx.withUnsafeBufferPointer { Data(buffer: $0) }, primitiveType: .triangles, primitiveCount: idx.count / 3, bytesPerIndex: 2)
        return SCNGeometry(sources: [src(pos, .vertex, 3), src(nrm, .normal, 3), src(uv, .texcoord, 2)], elements: [el])
    }

    // MARK: shaders

    /// vertex stage: read the height at this node, drop it by the earth's curvature, pull skirt vertices down
    static func geometryShader(_ h: Extent) -> String { """
    #pragma arguments
    texture2d<float> hTex;
    #pragma body
    float4 wp4 = scn_node.modelTransform * float4(_geometry.position.xyz, 1.0);
    float2 gn = (wp4.xz - \(v2(h))) / \(f(h.cell!));
    float nmax = \(f(Float(h.n! - 1)));
    uint2 gi = uint2(clamp(gn + 0.5, float2(0.0), float2(nmax)));
    float hgt = hTex.read(gi).r * 6553.5;
    float3 camW = scn_frame.inverseViewTransform[3].xyz;
    float2 dxz = wp4.xz - camW.xz;
    hgt -= dot(dxz, dxz) * \(String(format: "%.4e", 0.5 / earthR));
    hgt -= _geometry.texcoords[0].x * \(f(h.cell! * 6.0));
    _geometry.position.y = hgt;
    """ }

    static func surfaceShader(meta m: WorldMeta, sun: SIMD3<Float>) -> String {
        let oC = m.ortho["C"]!, oE = m.ortho["E"]!
        // nested photo levels, finest first (F and G are extra 1 m regions: Jungfrau and Interlaken)
        var orthoArgs = "texture2d<float> oE;", orthoCode = "float4 col = float4(0.0);\nfloat rem = 1.0, w = 0.0;\n"
        for k in TerrainRenderer.orthoOrder {
            guard let e = m.ortho[k] else { continue }
            orthoArgs += "\ntexture2d<float> o\(k);"
            orthoCode += "float2 u\(k) = (P - \(v2(e))) / \(f(e.size));\n"
            orthoCode += "if (rem > 0.0) { w = rem * lvlW(u\(k), 0.04); if (w > 0.0) { col += o\(k).sample(an, u\(k), gradient2d(Px / \(f(e.size)), Py / \(f(e.size)))) * w; rem -= w; } }\n"
        }
        orthoCode += "float2 uE = (P - \(v2(oE))) / \(f(oE.size));\nif (rem > 0.0) { col += oE.sample(an, uE, gradient2d(Px / \(f(oE.size)), Py / \(f(oE.size)))) * rem; }"
        let nB = m.normal["B"]!, nC = m.normal["C"]!, nD = m.normal["D"]!, nE = m.normal["E"]!
        let lC = m.light["C"]!, lD = m.light["D"]!
        let vB = m.veg["B"]!, vC = m.veg["C"]!, hC = m.height["C"]!
        let rwE = "float2(\(f(Terrain.rwE.x)), \(f(Terrain.rwE.z)))", rwDir = "float2(\(f(Terrain.rwDir.x)), \(f(Terrain.rwDir.z)))"
        let rwRight = "float2(\(f(Terrain.rwRight.x)), \(f(Terrain.rwRight.z)))"
        let rwLen = Terrain.rwLen, rwPad = m.runway.padAlong ?? 40, rwHalf = m.runway.halfAcross ?? 32
        let lsun = Sky.sunE * Sky.exposure / .pi                                   // radiance of a white surface facing the sun
        let lsky = SIMD3<Float>(Sky.meta.skyE[0], Sky.meta.skyE[1], Sky.meta.skyE[2]) * Sky.exposure / .pi
        var debugTail = ""
        switch ProcessInfo.processInfo.environment["MANTIS_TDEBUG"] ?? "" {
        case "lit": debugTail = "_surface.diffuse = float4(0,0,0,1); _surface.emission = float4(lit.r, lit.g, cshade, 1.0);"
        case "normal": debugTail = "_surface.diffuse = float4(0,0,0,1); _surface.emission = float4(wn * 0.5 + 0.5, 1.0);"
        case "ortho": debugTail = "_surface.diffuse = float4(0,0,0,1); _surface.emission = float4(col.rgb, 1.0);"
        case "veg": debugTail = "_surface.diffuse = float4(0,0,0,1); _surface.emission = float4(veg * 4.0, water, 0.0, 1.0);"
        default: break
        }
        return """
        float lvlW(float2 uv, float m) { float2 d = min(uv, 1.0 - uv); return saturate(min(d.x, d.y) / m); }
        #pragma arguments
        \(orthoArgs)
        texture2d<float> nB;
        texture2d<float> nC;
        texture2d<float> nD;
        texture2d<float> nE;
        texture2d<float> lC;
        texture2d<float> lD;
        texture2d<float> vB;
        texture2d<float> vC;
        texture2d<float> cloudMap;
        texture2d<float> skyTex;
        texture2d<float> waveTex;
        texture2d<float> hRef;
        texture2d<float> dGrass;
        texture2d<float> dForest;
        texture2d<float> dRock;
        texture2d<float> dGravel;
        texture2d<float> dSnow;
        texture2d<float> rwTex;
        float cloudSize;
        float cloudOffX;
        float cloudOffZ;
        float cloudAlt;
        #pragma body
        constexpr sampler an(filter::linear, mip_filter::linear, address::clamp_to_edge, max_anisotropy(8));
        constexpr sampler ln(filter::linear, mip_filter::linear, address::clamp_to_edge);
        float3 wp = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
        float dist = length(_surface.position);
        float2 P = wp.xz, Px = dfdx(wp.xz), Py = dfdy(wp.xz);
        float alt = wp.y + dist * dist * \(String(format: "%.4e", 0.5 / earthR));

        // ---- orthophoto: finest level that covers this point, cross-faded at the edge of each level
        \(orthoCode)

        // ---- terrain normal from the lidar normal maps
        float2 vnB = (P - \(v2(nB))) / \(f(nB.size)), vnC = (P - \(v2(nC))) / \(f(nC.size)), vnD = (P - \(v2(nD))) / \(f(nD.size)), vnE = (P - \(v2(nE))) / \(f(nE.size));
        float2 nxz = float2(0.0);
        rem = 1.0; w = lvlW(vnB, 0.04);
        if (w > 0.0) { nxz += (nB.sample(an, vnB, gradient2d(Px / \(f(nB.size)), Py / \(f(nB.size)))).ra * 2.0 - 1.0) * w; rem -= w; }
        if (rem > 0.0) { w = rem * lvlW(vnC, 0.04); if (w > 0.0) { nxz += (nC.sample(an, vnC, gradient2d(Px / \(f(nC.size)), Py / \(f(nC.size)))).ra * 2.0 - 1.0) * w; rem -= w; } }
        if (rem > 0.0) { w = rem * lvlW(vnD, 0.04); if (w > 0.0) { nxz += (nD.sample(an, vnD, gradient2d(Px / \(f(nD.size)), Py / \(f(nD.size)))).ra * 2.0 - 1.0) * w; rem -= w; } }
        if (rem > 0.0) { nxz += (nE.sample(an, vnE, gradient2d(Px / \(f(nE.size)), Py / \(f(nE.size)))).ra * 2.0 - 1.0) * rem; }
        float3 wn = float3(nxz.x, sqrt(max(1.0 - dot(nxz, nxz), 0.0004)), nxz.y);

        // ---- baked terrain shadow (r) and sky visibility (g) for the fixed sun
        float2 ulC = (P - \(v2(lC))) / \(f(lC.size)), ulD = (P - \(v2(lD))) / \(f(lD.size));
        float2 lit = float2(1.0);
        w = lvlW(ulC, 0.03);
        if (w > 0.0) lit = mix(lit, lC.sample(ln, ulC, gradient2d(Px / \(f(lC.size)), Py / \(f(lC.size)))).rg, w);
        if (w < 1.0) { float w2 = (1.0 - w) * lvlW(ulD, 0.03); if (w2 > 0.0) lit = mix(lit, lD.sample(ln, ulD, gradient2d(Px / \(f(lD.size)), Py / \(f(lD.size)))).rg, w2 / max(1.0 - w + w2 * 0.0, 1e-3)); }

        // ---- vegetation height (0..1 = 0..64 m)
        float2 uvB = (P - \(v2(vB))) / \(f(vB.size)), uvC = (P - \(v2(vC))) / \(f(vC.size));
        float veg = 0.0;
        w = lvlW(uvB, 0.04);
        if (w > 0.0) veg += vB.sample(ln, uvB, gradient2d(Px / \(f(vB.size)), Py / \(f(vB.size)))).r * w;
        if (w < 1.0 && lvlW(uvC, 0.02) > 0.0) veg += vC.sample(ln, uvC, gradient2d(Px / \(f(vC.size)), Py / \(f(vC.size)))).r * (1.0 - w);

        float water = smoothstep(0.4, 0.6, col.a);
        // the orthophotos are exposed about 1.3 stops above true surface reflectance (meadow green would be 0.3): bring them back
        // to albedo, with a soft shoulder so paint, roofs and snow stay bright
        float3 alb = col.rgb * (\(f(TerrainRenderer.albedoScale)) + \(f(TerrainRenderer.albedoShoulder)) * col.rgb);
        // the photos were flown with the sun close to where the scene's sun stands: take most of their own shading out again, so
        // slopes and valleys in shade are not darkened twice (and the scene's light, not the photo's, models the relief)
        float3 sunW = \(Atmosphere.v3(sun));
        float shP = (0.26 + 0.74 * saturate(dot(wn, sunW)) * lit.r) / (0.26 + 0.74 * sunW.y);
        alb = min(alb / pow(clamp(shP, 0.30, 1.35), \(f(TerrainRenderer.delight))), float3(0.92));

        // ---- runway: pavement from the 0.25 m photo resampled along the axis, the real markings redrawn with crisp edges
        float2 rq = P - \(rwE);
        float rs = dot(rq, \(rwDir)), rd = dot(rq, \(rwRight));
        float rwIn = (1.0 - smoothstep(\(f(rwHalf - 3)), \(f(rwHalf - 0.5)), abs(rd))) * smoothstep(\(f(-rwPad + 0.5)), \(f(-rwPad + 4)), rs) * (1.0 - smoothstep(\(f(rwLen + rwPad - 4)), \(f(rwLen + rwPad - 0.5)), rs));
        if (rwIn > 0.0) {
            float2 rsc = float2(\(f(1 / (rwLen + 2 * rwPad))), \(f(1 / (2 * rwHalf))));
            float2 ruv = float2(rs + \(f(rwPad)), rd + \(f(rwHalf))) * rsc;
            float2 rgx = float2(dot(Px, \(rwDir)), dot(Px, \(rwRight))) * rsc, rgy = float2(dot(Py, \(rwDir)), dot(Py, \(rwRight))) * rsc;
            float4 rw = rwTex.sample(an, ruv, gradient2d(rgx, rgy));
            float3 pav = rw.rgb * (\(f(TerrainRenderer.albedoScale)) + \(f(TerrainRenderer.albedoShoulder)) * rw.rgb);
            float paint = smoothstep(0.38, 0.62, rw.a);
            alb = mix(alb, mix(pav, float3(0.70, 0.70, 0.67), paint), rwIn);
        }

        // ---- what is this ground? (photo colour, slope, canopy height, altitude) -> scanned surface detail near the camera
        float lumP = dot(col.rgb, float3(0.3, 0.59, 0.11));
        float mxc = max(col.r, max(col.g, col.b)), mnc = min(col.r, min(col.g, col.b));
        float sat = (mxc - mnc) / (mxc + 0.02);
        alb = mix(float3(dot(alb, float3(0.3, 0.59, 0.11))), alb, \(f(TerrainRenderer.saturation)));
        float slope = 1.0 - wn.y;
        float green = saturate((col.g - max(col.r, col.b)) * 8.0 + 0.25);
        float wSnow = smoothstep(0.50, 0.78, lumP) * (1.0 - smoothstep(0.08, 0.22, sat)) * smoothstep(1900.0, 2500.0, alt);
        float wRock = smoothstep(0.28, 0.52, slope) * (1.0 - wSnow);
        float wForest = smoothstep(0.045, 0.10, veg) * (1.0 - wRock);
        float wGrass = green * (1.0 - wForest) * (1.0 - wRock) * (1.0 - wSnow);
        float wGravel = saturate(1.0 - wGrass - wForest - wRock - wSnow);
        float nearD = 1.0 - smoothstep(90.0, 800.0, dist), midD = 1.0 - smoothstep(900.0, 5000.0, dist);
        if (midD > 0.0 && water < 0.99) {
            constexpr sampler dr(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(8));
            float dl = 0.0;
            float2 dn = float2(0.0);
            if (wGrass > 0.02) {
                float4 a = dGrass.sample(dr, P / 2.7), b = dGrass.sample(dr, P / 37.0);
                dl += wGrass * mix(1.0, a.r * 2.0, 0.75 * nearD) * mix(1.0, b.r * 2.0, 0.35 * midD);
                dn += wGrass * ((a.gb * 2.0 - 1.0) * 0.55 * nearD + (b.gb * 2.0 - 1.0) * 0.18 * midD);
            }
            if (wForest > 0.02) {
                float4 a = dForest.sample(dr, P / 3.3), b = dForest.sample(dr, P / 29.0);
                dl += wForest * mix(1.0, a.r * 2.0, 0.8 * nearD) * mix(1.0, b.r * 2.0, 0.4 * midD);
                dn += wForest * ((a.gb * 2.0 - 1.0) * 0.6 * nearD + (b.gb * 2.0 - 1.0) * 0.25 * midD);
            }
            if (wGravel > 0.02) {
                float4 a = dGravel.sample(dr, P / 2.2), b = dGravel.sample(dr, P / 23.0);
                dl += wGravel * mix(1.0, a.r * 2.0, 0.55 * nearD) * mix(1.0, b.r * 2.0, 0.2 * midD);
                dn += wGravel * (a.gb * 2.0 - 1.0) * 0.3 * nearD;
            }
            if (wSnow > 0.02) {
                float4 a = dSnow.sample(dr, P / 4.0), b = dSnow.sample(dr, P / 47.0);
                dl += wSnow * mix(1.0, a.r * 2.0, 0.5 * nearD) * mix(1.0, b.r * 2.0, 0.3 * midD);
                dn += wSnow * ((a.gb * 2.0 - 1.0) * 0.35 * nearD + (b.gb * 2.0 - 1.0) * 0.2 * midD);
            }
            if (wRock > 0.02) {
                // cliffs: tri-planar rock; where the slope is so steep that the vertical photo is smeared, the rock replaces it
                float3 tw = pow(abs(wn), float3(4.0));
                tw /= (tw.x + tw.y + tw.z);
                float3 q = float3(P.x, alt, P.y);
                float r1 = dRock.sample(dr, q.zy / 6.5).r * tw.x + dRock.sample(dr, q.xz / 6.5).r * tw.y + dRock.sample(dr, q.xy / 6.5).r * tw.z;
                float r2 = dRock.sample(dr, q.zy / 61.0).r * tw.x + dRock.sample(dr, q.xz / 61.0).r * tw.y + dRock.sample(dr, q.xy / 61.0).r * tw.z;
                float rl = mix(1.0, r1 * 2.0, 0.8 * nearD) * mix(1.0, r2 * 2.0, 0.55 * midD);
                dl += wRock * rl;
                float steep = smoothstep(0.42, 0.70, slope) * midD;
                if (steep > 0.0 && uC.x > 0.0 && uC.y > 0.0 && uC.x < 1.0 && uC.y < 1.0) {
                    float3 lp = oC.sample(ln, uC, level(4.0)).rgb;
                    lp = lp * (\(f(TerrainRenderer.albedoScale)) + \(f(TerrainRenderer.albedoShoulder)) * lp);
                    alb = mix(alb, mix(float3(dot(lp, float3(0.3, 0.59, 0.11))), lp, 0.7), steep * 0.85);
                }
            }
            alb *= clamp(dl + (1.0 - (wGrass + wForest + wGravel + wSnow + wRock)), 0.35, 1.9);
            wn = normalize(wn + float3(dn.x, 0.0, -dn.y) * 0.9);
        }

        // ---- under the 3D trees the photo of the canopy becomes forest floor (the trees themselves carry the canopy colour)
        float treeZone = 1.0 - smoothstep(\(f(Vegetation.radius * 0.80)), \(f(Vegetation.radius * 0.96)), length(P - scn_frame.inverseViewTransform[3].xz));
        alb *= mix(float3(1.0), float3(0.42, 0.40, 0.34), smoothstep(0.045, 0.10, veg) * treeZone * \(f(Vegetation.enabled ? 1 : 0)));

        // ---- cloud shadows (same coverage map that the volumetric clouds are marched through)
        float tsun = max(cloudAlt - alt, 0.0) / max(sunW.y, 0.1);
        float2 cp = P + sunW.xz * tsun;
        float cover = cloudMap.sample(ln, (cp - float2(cloudOffX, cloudOffZ)) / cloudSize, level(0.0)).r;
        float cshade = 1.0 - 0.6 * smoothstep(0.4, 0.75, cover);

        float sunVis = lit.r * cshade;
        // SceneKit lights the surface with sun + sky; fold the baked shadow into the albedo (shadowed ground keeps the blue sky light)
        float ndl = saturate(dot(wn, sunW));
        float direct = ndl * 3.2, ambient = 0.9 * lit.g;
        float3 shade = mix(float3(0.78, 0.86, 1.0) * (ambient / (ambient + direct + 1e-3)), float3(1.0), sunVis);
        alb *= mix(shade, float3(1.0), 0.0);

        // ---- lakes: wind waves with calm slicks, Fresnel reflection of the photographed sky and of the mountains (traced through
        //      the height grid), water colour from the aerial photo, sun glitter from the scene's sun
        float3 emis = float3(0.0);
        float rough = 0.92;
        if (water > 0.01) {
            constexpr sampler rp(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(4));
            constexpr sampler sk(filter::linear, mip_filter::linear, s_address::repeat, t_address::clamp_to_edge);
            float3 w0 = float3(P.x, alt, P.y);
            float3 camT = scn_frame.inverseViewTransform[3].xyz;
            float3 V = normalize(float3(camT.x, camT.y, camT.z) - float3(P.x, wp.y, P.y));
            float tm = scn_frame.time;
            float2 s1 = waveTex.sample(rp, P / 19.0 + float2(0.034, 0.013) * tm).rg * 2.0 - 1.0;
            float2 s2 = waveTex.sample(rp, P / 83.0 + float2(-0.012, 0.018) * tm).rg * 2.0 - 1.0;
            float2 s3 = waveTex.sample(rp, P / 410.0 + float2(0.004, 0.002) * tm).rg * 2.0 - 1.0;
            float gust = waveTex.sample(rp, P / 3100.0 + float2(0.0006, 0.0003) * tm).b;
            float chop = mix(0.22, 1.0, smoothstep(0.38, 0.62, gust));
            float nearW = 1.0 - smoothstep(150.0, 2200.0, dist);
            float2 slope = (s1 * 0.085 * nearW + s2 * 0.06 * (0.35 + 0.65 * nearW) + s3 * 0.035) * chop;
            float3 nW = normalize(float3(-slope.x, 1.0, -slope.y));
            float calm = 0.08 + 0.32 * (1.0 - smoothstep(120.0, 2600.0, dist));           // far water mirrors smoothly
            float3 nM = normalize(float3(-slope.x * calm, 1.0, -slope.y * calm));
            float3 R = reflect(-V, nM);
            R.y = abs(R.y) + 0.012;
            R = normalize(R);
            float fres = 0.02 + 0.98 * pow(1.0 - saturate(dot(nW, V)), 5.0);
            float2 suv = float2(atan2(R.x, -R.z) * 0.15915494 + 0.5, 0.5 - asin(R.y) * 0.31830989);
            float3 refl = skyTex.sample(sk, suv, level(3.2 + 1.8 * chop + 1.5 * smoothstep(500.0, 6000.0, dist))).rgb * \(f(Sky.exposure));
            // mountains mirrored in the lake: march the reflected ray over the height grid
            float tt = 24.0, tp = 0.0;
            for (int i = 0; i < 22; i++) {
                float3 q = w0 + R * tt;
                float2 hu = (q.xz - \(v2(hC))) / \(f(hC.size));
                if (hu.x < 0.0 || hu.y < 0.0 || hu.x > 1.0 || hu.y > 1.0) break;
                float hq = hRef.sample(ln, hu, level(0.0)).r * 6553.5;
                if (hq > q.y) {
                    // refine the hit between the last two steps, otherwise the skyline echoes across the water
                    float ta = tp, tb = tt;
                    for (int k = 0; k < 5; k++) {
                        float tmid = 0.5 * (ta + tb);
                        float3 qm = w0 + R * tmid;
                        float hm = hRef.sample(ln, (qm.xz - \(v2(hC))) / \(f(hC.size)), level(0.0)).r * 6553.5;
                        if (hm > qm.y) tb = tmid; else ta = tmid;
                    }
                    q = w0 + R * tb;
                    float2 uq = (q.xz - \(v2(oC))) / \(f(oC.size));
                    float3 ph = oC.sample(ln, uq, level(3.0)).rgb;
                    float lq = lC.sample(ln, (q.xz - \(v2(lC))) / \(f(lC.size)), level(1.0)).r;
                    float3 hc = ph * (\(f(TerrainRenderer.albedoScale)) + \(f(TerrainRenderer.albedoShoulder)) * ph) * (\(Atmosphere.v3(lsun)) * 0.62 * lq + \(Atmosphere.v3(lsky)));
                    refl = mix(refl, hc, exp(-tb * 3.2e-5) * 0.92);
                    break;
                }
                tp = tt;
                tt *= 1.3;
            }
            float3 pw = uC.x > 0.0 && uC.y > 0.0 && uC.x < 1.0 && uC.y < 1.0 ? oC.sample(ln, uC, level(3.0)).rgb : col.rgb;
            float3 body = pw * (\(f(TerrainRenderer.albedoScale)) + \(f(TerrainRenderer.albedoShoulder)) * pw) * (\(Atmosphere.v3(lsun)) * sunW.y * sunVis + \(Atmosphere.v3(lsky)) * 1.15);
            emis = mix(body, refl, fres) * water;
            alb *= 1.0 - water;
            wn = normalize(mix(wn, nW, water));
            rough = mix(rough, mix(mix(0.10, 0.30, smoothstep(300.0, 9000.0, dist)), 1.0, 1.0 - sunVis), water);
        }

        // light bounced off the sunlit slopes around: keeps shaded faces from going flat black
        emis += alb * \(Atmosphere.v3(lsky)) * (\(f(TerrainRenderer.bounce)) * lit.g);
        _surface.diffuse = float4(alb, 1.0);
        _surface.emission = float4(emis, 1.0);
        _surface.roughness = rough;
        _surface.metalness = 0.0;
        _surface.ambientOcclusion = lit.g * (1.0 - water);
        _surface.normal = normalize((scn_frame.viewTransform * float4(wn, 0.0)).xyz);
        \(debugTail)
        """
    }

    // MARK: build

    func build(sun: SIMD3<Float>, cloudTex: MTLTexture) {
        let meta = Terrain.meta
        let t0 = Date()
        let orthoNames = (TerrainRenderer.orthoOrder + ["E"]).filter { meta.ortho[$0] != nil }.map { "o\($0)" }
        for n in orthoNames + ["nB", "nC", "nD", "nE", "lightC", "lightD", "vegB", "vegC", "sky", "waves",
                  "detail_grass", "detail_forest", "detail_rock", "detail_gravel", "detail_snow", "runway"] { textures[n] = MTex.load(n) }
        let hRef = Terrain.hC.texture()
        print("terrain textures \(String(format: "%.2f", Date().timeIntervalSince(t0))) s")
        let surface = TerrainRenderer.surfaceShader(meta: meta, sun: sun)
        func tp(_ t: MTLTexture) -> SCNMaterialProperty { let p = SCNMaterialProperty(contents: t); p.mipFilter = .linear; return p }
        func material(_ level: HeightLevel) -> SCNMaterial {
            let mat = SCNMaterial()
            mat.lightingModel = .physicallyBased
            mat.diffuse.contents = NSColor.white
            mat.metalness.contents = 0.0
            mat.shaderModifiers = [.geometry: TerrainRenderer.geometryShader(level.ext), .surface: surface]
            mat.setValue(tp(level.texture()), forKey: "hTex")
            for n in orthoNames { mat.setValue(tp(textures[n]!), forKey: n) }
            for (k, n) in [("nB", "nB"), ("nC", "nC"), ("nD", "nD"), ("nE", "nE"),
                           ("lC", "lightC"), ("lD", "lightD"), ("vB", "vegB"), ("vC", "vegC")] { mat.setValue(tp(textures[n]!), forKey: k) }
            mat.setValue(tp(cloudTex), forKey: "cloudMap")
            mat.setValue(tp(textures["sky"]!), forKey: "skyTex")
            let wv = tp(textures["waves"]!); wv.wrapS = .repeat; wv.wrapT = .repeat
            mat.setValue(wv, forKey: "waveTex")
            mat.setValue(tp(hRef), forKey: "hRef")
            let rwp = tp(textures["runway"]!); rwp.maxAnisotropy = 16
            mat.setValue(rwp, forKey: "rwTex")
            for (k, n) in [("dGrass", "detail_grass"), ("dForest", "detail_forest"), ("dRock", "detail_rock"), ("dGravel", "detail_gravel"), ("dSnow", "detail_snow")] {
                let d = tp(textures[n]!); d.wrapS = .repeat; d.wrapT = .repeat; d.maxAnisotropy = 8
                mat.setValue(d, forKey: k)
            }
            for (k, v) in [("cloudSize", CloudCover.size), ("cloudOffX", CloudCover.offX), ("cloudOffZ", CloudCover.offZ), ("cloudAlt", CloudCover.shadowAlt)] { mat.setValue(NSNumber(value: v), forKey: k) }
            materials.append(mat)
            return mat
        }
        // (level, chunks per side, index range of the hole that the finer level fills, LOD distances)
        let levels: [(HeightLevel, Range<Int>?, [CGFloat])] = [
            (Terrain.hC, nil, [3600, 7200, 14500, 29000]),
            (Terrain.hD, 12..<20, [15000, 30000, 60000, 120000]),
            (Terrain.hE, 11..<21, [50000, 100000, 200000, 330000]),
        ]
        var count = 0
        for (lv, hole, lodDist) in levels {
            let mat = material(lv)
            let geos = [128, 64, 32, 16, 8].map { c -> SCNGeometry in let g = TerrainRenderer.grid(cells: c); g.materials = [mat]; return g }
            geos[0].levelsOfDetail = (1..<5).map { SCNLevelOfDetail(geometry: geos[$0], worldSpaceDistance: lodDist[$0 - 1]) }
            let chunks = (lv.n - 1) / 128, size = lv.cell * 128
            for cj in 0..<chunks { for ci in 0..<chunks {
                if let hole, hole.contains(ci), hole.contains(cj) { continue }
                let node = SCNNode(geometry: geos[0])
                node.simdPosition = SIMD3(lv.ext.x + Float(ci) * size, 0, lv.ext.z + Float(cj) * size)
                node.simdScale = SIMD3(size, 1, size)
                let (lo, hi) = lv.range(i0: ci * 128, j0: cj * 128, count: 128)
                node.boundingBox = (SCNVector3(0, CGFloat(lo - lv.cell * 6 - 6000), 0), SCNVector3(1, CGFloat(hi + 5), 1))
                node.castsShadow = false
                root.addChildNode(node)
                count += 1
            } }
        }
        print("terrain: \(count) chunks")
    }
}

/// cloud coverage map shared by the volumetric clouds and the cloud shadows on the ground
enum CloudCover {
    static let n = 512
    static let size: Float = 120000, offX: Float = -66000, offZ: Float = -54000
    static var shadowAlt: Float { VolumeClouds.base + VolumeClouds.thick * 0.1 }
    static var cover = [Float]()
    static func at(_ x: Float, _ z: Float) -> Float { smoothf(0.52, 0.74, Terrain.fbm(x / 5200 + 11, z / 5200 - 7, 5)) }
    static func texture() -> MTLTexture {
        cover = [Float](repeating: 0, count: n * n)
        cover.withUnsafeMutableBufferPointer { C in
            let cp = C.baseAddress!
            DispatchQueue.concurrentPerform(iterations: n) { j in
                for i in 0..<n { cp[j * n + i] = at(offX + (Float(i) + 0.5) / Float(n) * size, offZ + (Float(j) + 0.5) / Float(n) * size) }
            }
        }
        let px = cover.map { Float16($0) }
        return px.withUnsafeBytes { GPUTex.make(.r16Float, n, n, bytes: $0.baseAddress!, bpr: n * 2) }
    }
}

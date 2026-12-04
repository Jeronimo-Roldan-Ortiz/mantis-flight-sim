import Foundation
import SceneKit
import AppKit
import simd
import Metal

// MARK: - Terrain function (same island & runway layout as the web sim, finer and with more octaves)

enum Terrain {
    static let runwayElev: Float = 22
    static let rwHalfW: Float = 23, rwZ0: Float = -2600, rwZ1: Float = 400
    static let size: Float = 44000, n = 1408, z0: Float = -1000
    static var step: Float { size / Float(n) }
    static var off: Float { -size / 2 }
    static var heights = [Float]()

    @inline(__always) static func hash(_ ix: Int32, _ iz: Int32) -> Float {
        var h = ix &* 374761393 &+ iz &* 668265263
        h = (h ^ Int32(bitPattern: UInt32(bitPattern: h) >> 13)) &* 1274126177
        return Float(UInt32(bitPattern: h ^ Int32(bitPattern: UInt32(bitPattern: h) >> 16))) / 4294967295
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
    static func ridge(_ x: Float, _ z: Float) -> Float {
        var s: Float = 0, a: Float = 0.5, f: Float = 1
        for _ in 0..<7 { let n = 1 - abs(vnoise(x * f, z * f) * 2 - 1); s += a * n * n; f *= 2.1; a *= 0.5 }
        return s
    }
    static func raw(_ x: Float, _ z: Float) -> Float {
        let r = hypot(x, z + 1000)
        let island = 1 - smoothf(14000, 19500, r)
        let hills = (fbm(x / 2600, z / 2600) - 0.42) * 520
        let mtn = pow(ridge(x / 7000 + 3.1, z / 7000 - 1.7), 1.6) * 2600 * smoothf(3500, 11000, r)
        let dx = max(0, abs(x) - 180), dz = max(0, max(rwZ0 - 400 - z, z - rwZ1 - 400))
        let flat = smoothf(0, 1800, hypot(dx, dz))
        return lerpf(-60, runwayElev + (hills + mtn) * flat, island)
    }
    static func build() {
        let W = n + 1
        heights = [Float](repeating: 0, count: W * W)
        heights.withUnsafeMutableBufferPointer { hp in
            let base = hp.baseAddress!
            DispatchQueue.concurrentPerform(iterations: W) { j in
                for i in 0..<W { base[j * W + i] = raw(off + Float(i) * step, z0 + off + Float(j) * step) }
            }
        }
    }
    static func ground(_ x: Float, _ z: Float) -> Float {
        let gx = (x - off) / step, gz = (z - z0 - off) / step
        if gx < 0 || gz < 0 || gx >= Float(n) || gz >= Float(n) { return -60 }
        let i = Int(gx), j = Int(gz), fx = gx - Float(i), fz = gz - Float(j), W = n + 1
        let a = heights[j * W + i], b = heights[j * W + i + 1], c = heights[(j + 1) * W + i], d = heights[(j + 1) * W + i + 1]
        if fx + fz < 1 { return a + (b - a) * fx + (c - a) * fz }
        return d + (c - d) * (1 - fx) + (b - d) * (1 - fz)
    }
    static func surface(_ x: Float, _ z: Float) -> Float { max(ground(x, z), 0) }
    static func normal(_ x: Float, _ z: Float) -> SIMD3<Float> {
        let e: Float = step
        return simd_normalize(SIMD3(ground(x - e, z) - ground(x + e, z), 2 * e, ground(x, z - e) - ground(x, z + e)))
    }
}

// MARK: - shader sources

enum Shaders {
    static let noise = """
    float mhash(float2 p) {
        int2 q = int2(floor(p));
        uint h = uint(q.x) * 1597334677u ^ uint(q.y) * 3812015801u;
        h = (h ^ (h >> 15)) * 2246822519u; h ^= h >> 13;
        return float(h) * (1.0 / 4294967295.0);
    }
    float mnoise(float2 p) {
        float2 f = fract(p); float2 u = f * f * (3.0 - 2.0 * f);
        float a = mhash(p), b = mhash(p + float2(1, 0)), c = mhash(p + float2(0, 1)), d = mhash(p + float2(1, 1));
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
    }
    float mfbm(float2 p, int oct) {
        float s = 0.0, a = 0.5;
        for (int i = 0; i < oct; i++) { s += a * mnoise(p); p = p * 2.03 + float2(17.3, 9.1); a *= 0.5; }
        return s;
    }
    """

    /// terrain: baked world map (height / forest / farmland / urban) + tiled detail texture + cloud shadows
    static let terrain = """
    float fhash(float2 p) {
        int2 q = int2(floor(p));
        uint h = uint(q.x) * 1597334677u ^ uint(q.y) * 3812015801u;
        h = (h ^ (h >> 15)) * 2246822519u; h ^= h >> 13;
        return float(h) * (1.0 / 4294967295.0);
    }
    #pragma arguments
    texture2d<float> worldMap;
    texture2d<float> cloudMap;
    texture2d<float> detailTex;
    float mapSize;
    float mapOffX;
    float mapOffZ;
    float cloudSize;
    float cloudOffX;
    float cloudOffZ;
    float cloudAlt;
    float sunX;
    float sunY;
    float sunZ;
    #pragma body
    constexpr sampler ms(filter::linear, mip_filter::linear, address::clamp_to_edge);
    constexpr sampler rs(filter::linear, mip_filter::linear, address::repeat, max_anisotropy(16));
    float3 wp = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
    float3 wn = normalize((scn_frame.inverseViewTransform * float4(_surface.normal, 0.0)).xyz);
    float d = length(_surface.position);
    float near = 1.0 - smoothstep(60.0, 1500.0, d);
    float4 M = worldMap.sample(ms, (wp.xz - float2(mapOffX, mapOffZ)) / mapSize);
    float forest = M.g, farm = M.b, urban = M.a;
    float4 D0 = detailTex.sample(rs, wp.xz / 1.9);
    float4 D1 = detailTex.sample(rs, wp.xz / 7.3);
    float4 D2 = detailTex.sample(rs, wp.xz / 57.0);
    float4 D3 = detailTex.sample(rs, wp.xz / 460.0);
    float slope = 1.0 - wn.y, h = wp.y, var = D3.a;
    // natural grassland
    float3 grass = mix(float3(0.10, 0.16, 0.055), float3(0.17, 0.22, 0.08), 0.3 + 0.4 * D2.r);
    grass = mix(grass, float3(0.24, 0.24, 0.12), smoothstep(0.3, 1.0, var) * 0.22);
    grass = mix(grass, float3(0.08, 0.13, 0.05), smoothstep(0.3, 0.9, D3.r) * 0.18);
    grass = mix(grass, grass * float3(1.15, 1.05, 0.85), smoothstep(200.0, 900.0, h) * 0.5);   // drier alpine meadow
    grass *= (0.86 + 0.28 * D1.r) * mix(1.0, 0.82 + 0.36 * D0.r, near);
    // forest canopy (what a forest looks like from a distance; trees sit on top up close)
    float3 canopy = mix(float3(0.022, 0.045, 0.02), float3(0.05, 0.08, 0.03), D2.a) * (0.65 + 0.7 * D1.r) * (0.8 + 0.4 * D0.r);
    float3 c = mix(grass, canopy, smoothstep(0.08, 0.45, forest));
    // farmland: rotated field grid, per-field crops, furrows, hedgerows
    if (farm > 0.02) {
        // warped field grid: gently curving boundaries, no seams
        float4 W = detailTex.sample(rs, wp.xz / 9000.0);
        float2 p = float2x2(float2(0.94, -0.34), float2(0.34, 0.94)) * wp.xz + (W.ra - 0.5) * 900.0;
        float2 fs = float2(190.0, 115.0);
        float2 fid = floor(p / fs), fl = fract(p / fs);
        float k = fhash(fid + 7.3);
        float3 crop = k < 0.24 ? grass * 1.05
                    : k < 0.40 ? float3(0.15, 0.22, 0.06) : k < 0.53 ? float3(0.40, 0.35, 0.18) : k < 0.66 ? float3(0.22, 0.27, 0.09)
                    : k < 0.80 ? float3(0.25, 0.19, 0.12) : k < 0.91 ? float3(0.30, 0.31, 0.14) : float3(0.19, 0.25, 0.10);
        float furrow = 0.82 + 0.18 * sin(p.x * 2.2 + k * 19.0);
        crop *= mix(1.0, furrow, near * 0.9) * (0.82 + 0.36 * D2.r) * (0.9 + 0.2 * D1.b);
        float edge = min(min(fl.x, 1.0 - fl.x) * fs.x, min(fl.y, 1.0 - fl.y) * fs.y);
        float hedge = (1.0 - smoothstep(1.2, 4.5, edge)) * step(0.35, fhash(fid + 1.7));
        crop = mix(crop, float3(0.05, 0.09, 0.035) * (0.8 + 0.4 * D0.r), hedge);
        crop = mix(crop, grass, smoothstep(2500.0, 14000.0, d) * 0.55);      // contrast fades with distance
        c = mix(c, crop, smoothstep(0.25, 0.65, farm));
    }
    // towns: packed earth / paving between buildings
    float3 yard = mix(grass * 1.1, float3(0.33, 0.31, 0.27) * (0.8 + 0.4 * D1.g), smoothstep(0.45, 0.6, D1.b) * 0.7);
    c = mix(c, yard, smoothstep(0.3, 0.85, urban) * 0.9 * step(3.5, h));
    // airfield: mowed grass with stripes
    float2 rw = abs(wp.xz - float2(-60.0, -1100.0));
    float af = (1.0 - smoothstep(-40.0, 120.0, max(rw.x - 230.0, rw.y - 1820.0) + (D2.r - 0.5) * 120.0)) * 0.85;
    float3 mow = mix(float3(0.11, 0.18, 0.06), float3(0.14, 0.21, 0.07), step(0.5, fract(wp.x / 12.0))) * (0.88 + 0.24 * D1.r);
    c = mix(c, mow, af);
    // rock with strata, scree
    float3 aw = pow(abs(wn), float3(4.0)); aw /= (aw.x + aw.y + aw.z);
    float rT = detailTex.sample(rs, wp.zy / 57.0).g * aw.x + D2.g * aw.y + detailTex.sample(rs, wp.xy / 57.0).g * aw.z;
    float rF = detailTex.sample(rs, wp.zy / 7.3).g * aw.x + D1.g * aw.y + detailTex.sample(rs, wp.xy / 7.3).g * aw.z;
    float strata = 0.5 + 0.5 * sin(wp.y * 0.85 + rT * 7.0 + wp.x * 0.004);
    float3 rock = mix(float3(0.27, 0.26, 0.24), float3(0.46, 0.43, 0.39), rT) * (0.9 + 0.2 * strata * mix(0.25, 1.0, near) * rF) * (0.75 + 0.5 * rF) * mix(1.0, 0.8 + 0.4 * D0.g, near);
    float rockW = max(smoothstep(0.17, 0.36, slope + (D2.r - 0.5) * 0.22), smoothstep(950.0, 1500.0, h + var * 260.0));
    c = mix(c, rock, rockW);
    // snow (holds on gentle slopes)
    float snowW = smoothstep(1550.0, 2000.0, h + (var - 0.5) * 450.0) * (1.0 - smoothstep(0.45, 0.72, slope));
    c = mix(c, float3(0.86, 0.88, 0.92) * (0.92 + 0.08 * D1.r), snowW);
    // beaches and wet sand
    float beach = (1.0 - smoothstep(1.5, 7.0, h + (D2.r - 0.5) * 4.0)) * (1.0 - urban);
    float3 sand = mix(float3(0.50, 0.45, 0.34), float3(0.70, 0.64, 0.49), smoothstep(0.3, 2.5, h)) * (0.9 + 0.2 * D0.b);
    c = mix(c, sand, beach);
    // cloud shadows: project along the sun onto the cloud layer
    float tsun = max(cloudAlt - wp.y, 0.0) / max(sunY, 0.1);
    float2 cp = wp.xz + float2(sunX, sunZ) * tsun;
    float cover = cloudMap.sample(ms, (cp - float2(cloudOffX, cloudOffZ)) / cloudSize).r;
    float cshade = 1.0 - 0.55 * smoothstep(0.4, 0.75, cover);
    _surface.diffuse = float4(c * cshade, 1.0);
    _surface.roughness = mix(0.95, 0.6, snowW);
    _surface.ambientOcclusion = mix(1.0, 0.75, smoothstep(0.2, 0.7, forest));
    // detail normals from the tiled texture (fade with distance)
    float e1 = 1.0 / 1024.0;
    float2 u1 = wp.xz / 7.3, u2 = wp.xz / 57.0;
    float2 g1 = float2(detailTex.sample(rs, u1 + float2(e1, 0)).a - D1.a, detailTex.sample(rs, u1 + float2(0, e1)).a - D1.a) * 1024.0 / 7.3;
    float2 g2 = float2(detailTex.sample(rs, u2 + float2(e1, 0)).g - D2.g, detailTex.sample(rs, u2 + float2(0, e1)).g - D2.g) * 1024.0 / 57.0;
    float2 g = g1 * (0.10 + 0.25 * rockW) * near + g2 * (0.6 + 2.4 * rockW);
    float3 nn = normalize(wn - float3(g.x, 0.0, g.y));
    _surface.normal = normalize((scn_frame.viewTransform * float4(nn, 0.0)).xyz);
    """

    /// ocean: waves, depth colour from the baked height map, shoreline foam
    static let ocean = noise + "\n" + """
    #pragma arguments
    texture2d<float> worldMap;
    float mapSize;
    float mapOffX;
    float mapOffZ;
    #pragma body
    constexpr sampler ms(filter::linear, mip_filter::linear, address::clamp_to_edge);
    float3 wp = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
    float t = scn_frame.time;
    float2 p = wp.xz;
    float2 g = float2(0.0);
    float2 dirs[7] = { float2(1, 0.2), float2(0.6, 0.8), float2(-0.4, 1.0), float2(0.9, -0.5), float2(-0.8, -0.3), float2(0.2, -1.0), float2(0.7, 0.7) };
    float lens[7] = { 71.0, 41.0, 23.0, 13.0, 7.7, 4.1, 2.3 };
    for (int i = 0; i < 7; i++) {
        float2 dd = normalize(dirs[i]);
        float k = 6.2831 / lens[i];
        float w = sqrt(9.81 * k);
        float amp = 0.03 * lens[i] / 6.0;
        g += dd * (amp * k * cos(dot(dd, p) * k - w * t));
    }
    float d = length(_surface.position);
    g *= mix(1.0, 0.3, smoothstep(300.0, 7000.0, d));
    float hb = worldMap.sample(ms, (wp.xz - float2(mapOffX, mapOffZ)) / mapSize).r;
    float depth = max(-hb, 0.0);
    float3 deep = float3(0.008, 0.04, 0.07), mid = float3(0.018, 0.10, 0.12), shallow = float3(0.05, 0.22, 0.21);
    float3 col = mix(shallow, mid, smoothstep(0.5, 6.0, depth));
    col = mix(col, deep, smoothstep(6.0, 40.0, depth));
    float n = mnoise(wp.xz / 3.0 + float2(t * 0.35, t * 0.2)) * 0.6 + mnoise(wp.xz / 11.0 - float2(t * 0.15, 0.0)) * 0.4;
    float band = 0.5 + 0.5 * sin(depth * 2.6 - t * 1.4);
    float foam = (1.0 - smoothstep(0.0, 2.2, depth)) * smoothstep(0.35, 0.7, n * 0.7 + band * 0.45);
    foam = max(foam, (1.0 - smoothstep(0.0, 0.5, depth)) * 0.8);
    col = mix(col, float3(0.85, 0.88, 0.9), foam);
    g *= 1.0 - foam;
    float3 nrm = normalize(float3(-g.x, 1.0, -g.y));
    _surface.normal = normalize((scn_frame.viewTransform * float4(nrm, 0.0)).xyz);
    _surface.diffuse = float4(col, 1.0);
    _surface.roughness = mix(0.04, 0.7, foam);
    """

    /// aircraft livery: tri-planar lookup of the painted 3-view + height maps for engraved panel lines / rivets.
    static let livery = """
    #pragma arguments
    texture2d<float> lvTop;
    texture2d<float> lvSide;
    texture2d<float> lvBot;
    texture2d<float> lvTopH;
    texture2d<float> lvSideH;
    texture2d<float> lvBotH;
    float lvMinX;
    float lvMinY;
    float lvMinZ;
    float lvSizeX;
    float lvSizeY;
    float lvSizeZ;
    float lvOffX;
    float lvOffY;
    float lvOffZ;
    float bump;
    #pragma body
    float3 lvMin = float3(lvMinX, lvMinY, lvMinZ), lvSize = float3(lvSizeX, lvSizeY, lvSizeZ), lvOffset = float3(lvOffX, lvOffY, lvOffZ);
    constexpr sampler ls(filter::linear, mip_filter::linear, address::clamp_to_edge, max_anisotropy(16));
    float3 mp = (scn_node.inverseModelViewTransform * float4(_surface.position, 1.0)).xyz + lvOffset;
    float3 mn = normalize((scn_node.inverseModelViewTransform * float4(_surface.normal, 0.0)).xyz);
    float3 wv = pow(abs(mn), float3(8.0));
    float wTop = mn.y > 0.0 ? wv.y : 0.0, wBot = mn.y < 0.0 ? wv.y : 0.0, wSide = wv.x + wv.z;
    float wsum = wTop + wBot + wSide + 1e-5;
    wTop /= wsum; wBot /= wsum; wSide /= wsum;
    float2 uvP = float2((mp.x - lvMin.x) / lvSize.x, (mp.z - lvMin.z) / lvSize.z);
    float2 uvS = float2((mp.z - lvMin.z) / lvSize.z, (mp.y - lvMin.y) / lvSize.y);
    float3 col = lvTop.sample(ls, uvP).rgb * wTop + lvBot.sample(ls, uvP).rgb * wBot + lvSide.sample(ls, uvS).rgb * wSide;
    // height gradients (one texel) for the engraved lines
    float2 tT = 1.0 / float2(lvTopH.get_width(), lvTopH.get_height());
    float2 tS = 1.0 / float2(lvSideH.get_width(), lvSideH.get_height());
    float2 tB = 1.0 / float2(lvBotH.get_width(), lvBotH.get_height());
    float hT = lvTopH.sample(ls, uvP).r, hS = lvSideH.sample(ls, uvS).r, hB = lvBotH.sample(ls, uvP).r;
    float2 gT = float2(lvTopH.sample(ls, uvP + float2(tT.x, 0)).r - lvTopH.sample(ls, uvP - float2(tT.x, 0)).r,
                       lvTopH.sample(ls, uvP + float2(0, tT.y)).r - lvTopH.sample(ls, uvP - float2(0, tT.y)).r);
    float2 gB = float2(lvBotH.sample(ls, uvP + float2(tB.x, 0)).r - lvBotH.sample(ls, uvP - float2(tB.x, 0)).r,
                       lvBotH.sample(ls, uvP + float2(0, tB.y)).r - lvBotH.sample(ls, uvP - float2(0, tB.y)).r);
    float2 gS = float2(lvSideH.sample(ls, uvS + float2(tS.x, 0)).r - lvSideH.sample(ls, uvS - float2(tS.x, 0)).r,
                       lvSideH.sample(ls, uvS + float2(0, tS.y)).r - lvSideH.sample(ls, uvS - float2(0, tS.y)).r);
    // to model-space gradient (per metre)
    float3 grad = float3(gT.x / (2.0 * tT.x * lvSize.x), 0.0, gT.y / (2.0 * tT.y * lvSize.z)) * wTop
                + float3(gB.x / (2.0 * tB.x * lvSize.x), 0.0, gB.y / (2.0 * tB.y * lvSize.z)) * wBot
                + float3(0.0, gS.y / (2.0 * tS.y * lvSize.y), gS.x / (2.0 * tS.x * lvSize.z)) * wSide;
    grad -= dot(grad, mn) * mn;
    float3 bn = normalize(mn - grad * bump);
    _surface.normal = normalize((scn_node.modelViewTransform * float4(bn, 0.0)).xyz);
    float hh = hT * wTop + hB * wBot + hS * wSide;          // 0.5 = skin, darker = groove / well
    float cav = smoothstep(0.15, 0.5, hh);
    _surface.diffuse = float4(col * 1.22 * mix(0.55, 1.0, cav), 1.0);
    float lum = dot(col, float3(0.299, 0.587, 0.114));
    _surface.roughness = clamp(0.52 + (0.42 - lum) * 0.6 + (1.0 - cav) * 0.25, 0.25, 0.95);
    _surface.metalness = 0.12;
    _surface.ambientOcclusion = mix(0.45, 1.0, cav);
    """
}

// MARK: - texture generators

enum Tex {
    static func image(_ w: Int, _ h: Int, _ draw: (CGContext) -> Void) -> NSImage {
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: cs,
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        draw(ctx)
        return NSImage(cgImage: ctx.makeImage()!, size: NSSize(width: w, height: h))
    }
    static func radial(_ size: Int, _ stops: [(CGFloat, CGColor)]) -> NSImage {
        image(size, size) { c in
            let g = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: stops.map { $0.1 } as CFArray,
                               locations: stops.map { $0.0 })!
            let m = CGFloat(size) / 2
            c.drawRadialGradient(g, startCenter: CGPoint(x: m, y: m), startRadius: 0, endCenter: CGPoint(x: m, y: m), endRadius: m, options: [])
        }
    }
    static var soft: NSImage = radial(128, [(0, CGColor(gray: 1, alpha: 0.9)), (0.55, CGColor(gray: 1, alpha: 0.3)), (1, CGColor(gray: 1, alpha: 0))])
    static var glow: NSImage = radial(128, [(0, CGColor(red: 1, green: 0.93, blue: 0.8, alpha: 1)), (0.3, CGColor(red: 1, green: 0.55, blue: 0.2, alpha: 0.55)), (1, CGColor(red: 1, green: 0.3, blue: 0.1, alpha: 0))])

    /// cloud puff: soft blob, lit from above
    static var cloud: NSImage = image(256, 256) { c in
        var rng = SystemRandomNumberGenerator()
        for _ in 0..<26 {
            let x = CGFloat.random(in: 60...196, using: &rng), y = CGFloat.random(in: 70...170, using: &rng), r = CGFloat.random(in: 30...70, using: &rng)
            let shade = 0.78 + 0.22 * (y - 60) / 120
            let g = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB),
                               colors: [CGColor(gray: shade, alpha: 0.5), CGColor(gray: shade, alpha: 0)] as CFArray, locations: [0, 1])!
            c.drawRadialGradient(g, startCenter: CGPoint(x: x, y: y), startRadius: 0, endCenter: CGPoint(x: x, y: y), endRadius: r, options: [])
        }
    }

    /// equirectangular sky (background + image-based lighting)
    static func sky(sun: SIMD3<Float>, w: Int = 2048, h: Int = 1024) -> NSImage {
        var px = [UInt8](repeating: 255, count: w * h * 4)
        let zen = SIMD3<Float>(0.16, 0.34, 0.72), hor = SIMD3<Float>(0.72, 0.81, 0.90), gnd = SIMD3<Float>(0.30, 0.33, 0.30)
        DispatchQueue.concurrentPerform(iterations: h) { j in
            let theta = Float(j) / Float(h) * .pi
            for i in 0..<w {
                let phi = Float(i) / Float(w) * 2 * .pi
                let d = SIMD3<Float>(sin(theta) * sin(phi), cos(theta), -sin(theta) * cos(phi))
                var c: SIMD3<Float>
                if d.y >= 0 {
                    let t = pow(1 - d.y, 3.5)
                    c = simd_mix(zen, hor, SIMD3(repeating: t))
                } else {
                    c = simd_mix(hor * 0.85, gnd, SIMD3(repeating: smoothf(0, 0.25, -d.y)))
                }
                let ca = max(simd_dot(d, sun), 0)
                if d.y > 0.02 {           // high cirrus streaks
                    let px = d.x / (d.y + 0.15), pz = d.z / (d.y + 0.15)
                    let ci = smoothf(0.52, 0.8, Terrain.fbm(px * 2.2 + 3, pz * 9 + 1, 5)) * smoothf(0.02, 0.25, d.y) * (1 - smoothf(0.5, 0.95, d.y))
                    c = simd_mix(c, SIMD3(0.93, 0.95, 0.98), SIMD3(repeating: ci * 0.55))
                }
                c = simd_mix(c, SIMD3(0.86, 0.85, 0.82), SIMD3(repeating: pow(1 - abs(d.y), 14) * 0.35))     // horizon haze
                c += SIMD3<Float>(1.0, 0.83, 0.58) * (pow(ca, 900) * 4 + pow(ca, 60) * 0.35 + pow(ca, 6) * 0.1)
                c = simd_clamp(c, .zero, SIMD3(repeating: 1))
                let k = (j * w + i) * 4
                px.withUnsafeMutableBufferPointer { b in
                    b[k] = UInt8(pow(c.x, 1 / 2.2) * 255); b[k + 1] = UInt8(pow(c.y, 1 / 2.2) * 255); b[k + 2] = UInt8(pow(c.z, 1 / 2.2) * 255)
                }
            }
        }
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        return NSImage(cgImage: ctx.makeImage()!, size: NSSize(width: w, height: h))
    }

    /// runway markings
    static func runway(len: Float) -> NSImage {
        let cw = 512, ch = 8192
        return image(cw, ch) { g in
            g.setFillColor(CGColor(red: 0.21, green: 0.215, blue: 0.225, alpha: 1)); g.fill(CGRect(x: 0, y: 0, width: cw, height: ch))
            var rng = SystemRandomNumberGenerator()
            for _ in 0..<60000 {
                let v = CGFloat.random(in: 0...1, using: &rng)
                g.setFillColor(CGColor(gray: v, alpha: 0.05)); g.fill(CGRect(x: .random(in: 0...CGFloat(cw), using: &rng), y: .random(in: 0...CGFloat(ch), using: &rng), width: 2, height: 3))
            }
            for _ in 0..<500 {    // tyre marks near both ends
                let y = CGFloat.random(in: 0...1, using: &rng) < 0.5 ? CGFloat.random(in: 300...1500, using: &rng) : CGFloat(ch) - CGFloat.random(in: 300...1500, using: &rng)
                g.setFillColor(CGColor(gray: 0.05, alpha: 0.08)); g.fill(CGRect(x: CGFloat(cw) / 2 + .random(in: -60...60, using: &rng), y: y, width: 8, height: .random(in: 40...300, using: &rng)))
            }
            let pxm = CGFloat(ch) / CGFloat(len), mx = CGFloat(cw) / 46
            g.setFillColor(CGColor(gray: 0.92, alpha: 1))
            g.fill(CGRect(x: 0.6 * mx, y: 0, width: 0.9 * mx, height: CGFloat(ch))); g.fill(CGRect(x: CGFloat(cw) - 1.5 * mx, y: 0, width: 0.9 * mx, height: CGFloat(ch)))
            var z: CGFloat = 70
            while z < CGFloat(len) - 70 { g.fill(CGRect(x: CGFloat(cw) / 2 - 0.45 * mx, y: (z) * pxm, width: 0.9 * mx, height: 30 * pxm)); z += 50 }
            for end in [0, 1] {
                for s in [-1, 1] { for b in 0..<4 {
                    let x = CGFloat(cw) / 2 + CGFloat(s) * (3 + CGFloat(b) * 4.2) * mx - (s < 0 ? 1.8 * mx : 0)
                    let y = end == 1 ? 6 * pxm : CGFloat(ch) - 36 * pxm
                    g.fill(CGRect(x: x, y: y, width: 1.8 * mx, height: 30 * pxm))
                } }
                let ya = end == 1 ? 300 * pxm : CGFloat(ch) - 345 * pxm
                for s in [-1, 1] { g.fill(CGRect(x: CGFloat(cw) / 2 + CGFloat(s) * 7 * mx - (s < 0 ? 4 * mx : 0), y: ya, width: 4 * mx, height: 45 * pxm)) }
            }
        }
    }
}

// MARK: - world scene

final class World {
    let root = SCNNode()
    let sun = SCNNode()
    let sunDir = simd_normalize(SIMD3<Float>(0.60, 0.43, -0.67))
    let scenery = Scenery()
    var mapTex: MTLTexture!, cloudTex: MTLTexture!, detailTex: MTLTexture!
    var clouds: VolumeClouds!

    func build(scene: SCNScene) {
        var t0 = Date()
        Terrain.build(); print("terrain \(Date().timeIntervalSince(t0))"); t0 = Date()
        WorldMap.build()
        mapTex = WorldMap.mapTexture(); cloudTex = WorldMap.coverTexture(); detailTex = DetailTex.make(); print("worldmap \(Date().timeIntervalSince(t0))")
        scene.rootNode.addChildNode(root)
        // sky + image based lighting
        let sky = Tex.sky(sun: sunDir)
        scene.background.contents = sky
        scene.lightingEnvironment.contents = sky
        scene.lightingEnvironment.intensity = 1.25
        scene.fogStartDistance = 3500
        scene.fogEndDistance = 52000
        scene.fogDensityExponent = 1.4
        scene.fogColor = NSColor(calibratedRed: 0.72, green: 0.78, blue: 0.85, alpha: 1)

        let l = SCNLight()
        l.type = .directional
        l.intensity = 2500
        l.color = NSColor(calibratedRed: 1.0, green: 0.91, blue: 0.79, alpha: 1)
        l.castsShadow = true
        l.shadowMapSize = CGSize(width: 4096, height: 4096)
        l.shadowCascadeCount = 3
        l.shadowCascadeSplittingFactor = 0.18
        l.maximumShadowDistance = 900
        l.shadowSampleCount = 8
        l.shadowRadius = 2.5
        l.shadowBias = 1.0
        l.automaticallyAdjustsShadowProjection = true
        l.forcesBackFaceCasters = true
        l.shadowColor = NSColor(white: 0, alpha: 0.72)
        sun.light = l
        sun.simdOrientation = simd_quatf(from: SIMD3(0, 0, -1), to: -sunDir)
        scene.rootNode.addChildNode(sun)

        t0 = Date(); buildTerrain(); print("terrain mesh \(Date().timeIntervalSince(t0))")
        buildOcean()
        buildAirfield()
        t0 = Date(); scenery.build(scene: scene); print("scenery \(Date().timeIntervalSince(t0))")
        clouds = VolumeClouds(cloudMap: cloudTex, detail: detailTex)
        if ProcessInfo.processInfo.environment["MANTIS_NO_VOLCLOUDS"] == nil { root.addChildNode(clouds.front) }
        Atmosphere.sun = sunDir
        if ProcessInfo.processInfo.environment["MANTIS_NO_ATMO"] == nil { Atmosphere.apply(to: root); Atmosphere.apply(to: scenery.root) }
        scene.fogEndDistance = 0
    }

    private func buildTerrain() {
        let mat = SCNMaterial()
        mat.lightingModel = .physicallyBased
        mat.diffuse.contents = NSColor.white
        mat.metalness.contents = 0.0
        mat.shaderModifiers = [.surface: Shaders.terrain]
        func tp(_ t: MTLTexture) -> SCNMaterialProperty { let p = SCNMaterialProperty(contents: t); p.mipFilter = .linear; return p }
        mat.setValue(tp(mapTex), forKey: "worldMap")
        mat.setValue(tp(cloudTex), forKey: "cloudMap")
        mat.setValue(tp(detailTex), forKey: "detailTex")
        for (k, v) in [("mapSize", WorldMap.size), ("mapOffX", WorldMap.offX), ("mapOffZ", WorldMap.offZ), ("cloudSize", WorldMap.coverSize),
                       ("cloudOffX", WorldMap.coverOffX), ("cloudOffZ", WorldMap.coverOffZ), ("cloudAlt", WorldMap.cloudAlt),
                       ("sunX", sunDir.x), ("sunY", sunDir.y), ("sunZ", sunDir.z)] { mat.setValue(NSNumber(value: v), forKey: k) }
        let C = 64, chunks = Terrain.n / C, W = Terrain.n + 1
        for cj in 0..<chunks { for ci in 0..<chunks {
            var lods: [SCNGeometry] = []
            for stride in [1, 2, 4, 8] {
                let m = C / stride + 1
                var verts = [SIMD3<Float>](), norms = [SIMD3<Float>](), idx = [UInt32](), uvs = [SIMD2<Float>]()
                let cx = Terrain.off + (Float(ci * C) + Float(C) / 2) * Terrain.step, cz = Terrain.z0 + Terrain.off + (Float(cj * C) + Float(C) / 2) * Terrain.step
                let origin = SIMD3<Float>(cx, 0, cz)
                verts.reserveCapacity(m * m + 4 * m)
                for j in 0..<m { for i in 0..<m {
                    let gi = ci * C + i * stride, gj = cj * C + j * stride
                    let x = Terrain.off + Float(gi) * Terrain.step, z = Terrain.z0 + Terrain.off + Float(gj) * Terrain.step
                    verts.append(SIMD3(x, Terrain.heights[gj * W + gi], z) - origin)
                    norms.append(Terrain.normal(x, z))
                    uvs.append(SIMD2(Float(gi) / Float(W - 1), Float(gj) / Float(W - 1)))
                } }
                for j in 0..<(m - 1) { for i in 0..<(m - 1) {
                    let a = UInt32(j * m + i), b = a + 1, c = a + UInt32(m), d = c + 1
                    idx += [a, c, b, b, c, d]
                } }
                // skirts hide cracks between neighbouring LODs
                let ring: [Int] = (0..<m).map { $0 } + (0..<m).map { ($0) * m + m - 1 } + (0..<m).reversed().map { (m - 1) * m + $0 } + (0..<m).reversed().map { $0 * m }
                let base = UInt32(verts.count)
                for (k, vi) in ring.enumerated() {
                    var p = verts[vi]; p.y -= 45; verts.append(p); norms.append(norms[vi]); uvs.append(uvs[vi])
                    if k > 0 {
                        let a = UInt32(ring[k - 1]), b = UInt32(vi), c = base + UInt32(k - 1), d = base + UInt32(k)
                        idx += [a, b, c, b, d, c, a, c, b, b, c, d]
                    }
                }
                lods.append(MeshBuilder.geometry(verts: verts, normals: norms, indices: idx, uvs: uvs))
            }
            let g = lods[0]
            g.materials = [mat]
            for l in lods { l.materials = [mat] }
            g.levelsOfDetail = [SCNLevelOfDetail(geometry: lods[1], worldSpaceDistance: 2600),
                                SCNLevelOfDetail(geometry: lods[2], worldSpaceDistance: 6500),
                                SCNLevelOfDetail(geometry: lods[3], worldSpaceDistance: 15000)]
            let node = SCNNode(geometry: g)
            node.simdPosition = SIMD3(Terrain.off + (Float(ci * C) + Float(C) / 2) * Terrain.step, 0, Terrain.z0 + Terrain.off + (Float(cj * C) + Float(C) / 2) * Terrain.step)
            node.castsShadow = false
            root.addChildNode(node)
        } }
    }

    private func buildOcean() {
        let plane = SCNPlane(width: 400000, height: 400000)
        plane.widthSegmentCount = 1; plane.heightSegmentCount = 1
        let m = SCNMaterial()
        m.lightingModel = .physicallyBased
        m.diffuse.contents = NSColor(calibratedRed: 0.02, green: 0.09, blue: 0.13, alpha: 1)
        m.roughness.contents = 0.05
        m.metalness.contents = 0.0
        m.shaderModifiers = [.surface: Shaders.ocean]
        let mp = SCNMaterialProperty(contents: mapTex as Any); mp.mipFilter = .linear
        m.setValue(mp, forKey: "worldMap")
        for (k, v) in [("mapSize", WorldMap.size), ("mapOffX", WorldMap.offX), ("mapOffZ", WorldMap.offZ)] { m.setValue(NSNumber(value: v), forKey: k) }
        plane.materials = [m]
        let n = SCNNode(geometry: plane)
        n.eulerAngles.x = -.pi / 2
        n.castsShadow = false
        root.addChildNode(n)
    }

    private func pbr(_ c: NSColor, rough: Float, metal: Float = 0) -> SCNMaterial {
        let m = SCNMaterial(); m.lightingModel = .physicallyBased
        m.diffuse.contents = c; m.roughness.contents = rough; m.metalness.contents = metal
        return m
    }

    private func buildAirfield() {
        let E = Terrain.runwayElev, len = Terrain.rwZ1 - Terrain.rwZ0
        let rw = SCNPlane(width: CGFloat(Terrain.rwHalfW * 2), height: CGFloat(len))
        let rm = pbr(.white, rough: 0.88)
        rm.diffuse.contents = Tex.runway(len: len)
        rm.diffuse.mipFilter = .linear; rm.diffuse.maxAnisotropy = 16
        rw.materials = [rm]
        let rn = SCNNode(geometry: rw); rn.eulerAngles.x = -.pi / 2
        rn.simdPosition = SIMD3(0, E + 0.06, (Terrain.rwZ0 + Terrain.rwZ1) / 2); rn.castsShadow = false
        root.addChildNode(rn)
        for (w, h, x, z, c) in [(220.0, 260.0, -150.0, 120.0, 0.34), (20.0, Double(len - 200), -90.0, Double((Terrain.rwZ0 + Terrain.rwZ1) / 2), 0.29),
                                (60.0, 20.0, -55.0, 300.0, 0.29), (60.0, 20.0, -55.0, -2400.0, 0.29)] {
            let p = SCNPlane(width: w, height: h); p.materials = [pbr(NSColor(white: c, alpha: 1), rough: 0.92)]
            let n = SCNNode(geometry: p); n.eulerAngles.x = -.pi / 2; n.simdPosition = SIMD3(Float(x), E + 0.04, Float(z)); n.castsShadow = false
            root.addChildNode(n)
        }
        let metal = pbr(NSColor(calibratedRed: 0.55, green: 0.57, blue: 0.6, alpha: 1), rough: 0.45, metal: 0.7)
        for i in 0..<4 {
            let c = SCNCylinder(radius: 16, height: 38); c.radialSegmentCount = 48; c.materials = [metal]
            let n = SCNNode(geometry: c); n.eulerAngles.x = .pi / 2; n.simdPosition = SIMD3(-232, E, 20 + Float(i) * 48)
            root.addChildNode(n)
            let door = SCNNode(geometry: SCNPlane(width: 22, height: 13)); door.geometry?.materials = [pbr(NSColor(white: 0.08, alpha: 1), rough: 0.8)]
            door.simdPosition = SIMD3(-232 + 16.05, E + 6.5, 20 + Float(i) * 48); door.eulerAngles.y = .pi / 2
            root.addChildNode(door)
        }
        let tower = SCNNode(geometry: SCNBox(width: 8, height: 26, length: 8, chamferRadius: 0.3)); tower.geometry?.materials = [pbr(NSColor(white: 0.75, alpha: 1), rough: 0.7)]
        tower.simdPosition = SIMD3(-120, E + 13, 260); root.addChildNode(tower)
        let cab = SCNNode(geometry: SCNBox(width: 12, height: 5, length: 12, chamferRadius: 0.2)); cab.geometry?.materials = [pbr(NSColor(calibratedRed: 0.1, green: 0.16, blue: 0.22, alpha: 1), rough: 0.05, metal: 0.9)]
        cab.simdPosition = SIMD3(-120, E + 28.5, 260); root.addChildNode(cab)
        // edge + threshold lights
        let lights = SCNNode()
        let lw = SCNSphere(radius: 0.35); lw.segmentCount = 8
        let lm = SCNMaterial(); lm.lightingModel = .constant; lm.diffuse.contents = NSColor(calibratedRed: 1, green: 0.96, blue: 0.85, alpha: 1); lm.emission.contents = NSColor(calibratedRed: 1, green: 0.9, blue: 0.7, alpha: 1)
        lw.materials = [lm]
        var z = Terrain.rwZ0
        while z <= Terrain.rwZ1 { for s: Float in [-1, 1] { let n = SCNNode(geometry: lw); n.simdPosition = SIMD3(s * (Terrain.rwHalfW + 1.5), E + 0.4, z); lights.addChildNode(n) }; z += 60 }
        root.addChildNode(lights.flattenedClone())
        // taxiway centre line + hold-short bars
        let yellow = SCNMaterial(); yellow.lightingModel = .physicallyBased; yellow.diffuse.contents = NSColor(calibratedRed: 0.85, green: 0.65, blue: 0.1, alpha: 1); yellow.roughness.contents = 0.8
        let tl = SCNPlane(width: 0.4, height: CGFloat(len - 220)); tl.materials = [yellow]
        let tn = SCNNode(geometry: tl); tn.eulerAngles.x = -.pi / 2; tn.simdPosition = SIMD3(-90, E + 0.05, (Terrain.rwZ0 + Terrain.rwZ1) / 2); root.addChildNode(tn)
        for z in [Float(300), -2400] { for dx: Float in [-1.2, 0, 1.2] {
            let b = SCNNode(geometry: SCNPlane(width: 0.35, height: 18)); b.geometry?.materials = [yellow]
            b.eulerAngles = SCNVector3(-Float.pi / 2, Float.pi / 2, 0); b.simdPosition = SIMD3(-40 + dx, E + 0.05, z); root.addChildNode(b)
        } }
        // fuel farm
        let white = pbr(NSColor(white: 0.9, alpha: 1), rough: 0.4, metal: 0.3)
        for (i, x) in [-300, -322, -344].enumerated() {
            let t = SCNCylinder(radius: 8, height: 10); t.radialSegmentCount = 40; t.materials = [white]
            let n = SCNNode(geometry: t); n.simdPosition = SIMD3(Float(x), E + 5, 420 + Float(i % 2) * 4); root.addChildNode(n)
        }
        // radar on a lattice tower
        let mast = SCNNode(geometry: SCNBox(width: 3, height: 18, length: 3, chamferRadius: 0)); mast.geometry?.materials = [pbr(NSColor(white: 0.55, alpha: 1), rough: 0.6, metal: 0.7)]
        mast.simdPosition = SIMD3(-260, E + 9, -700); root.addChildNode(mast)
        let dome = SCNNode(geometry: SCNSphere(radius: 5)); dome.geometry?.materials = [white]; dome.simdPosition = SIMD3(-260, E + 21, -700); root.addChildNode(dome)
        // windsock
        let pole = SCNNode(geometry: SCNCylinder(radius: 0.08, height: 7)); pole.geometry?.materials = [white]; pole.simdPosition = SIMD3(45, E + 3.5, 150); root.addChildNode(pole)
        let sockM = SCNMaterial(); sockM.lightingModel = .physicallyBased; sockM.diffuse.contents = NSColor(calibratedRed: 1, green: 0.4, blue: 0.05, alpha: 1)
        let sock = SCNNode(geometry: SCNCone(topRadius: 0.25, bottomRadius: 0.55, height: 3.2)); sock.geometry?.materials = [sockM]
        sock.eulerAngles = SCNVector3(0, 0, -Float.pi / 2 + 0.15); sock.simdPosition = SIMD3(46.6, E + 6.8, 150); root.addChildNode(sock)
        // apron floodlight masts + parked service vehicles
        let lamp = SCNMaterial(); lamp.lightingModel = .constant; lamp.emission.contents = NSColor(white: 1, alpha: 1)
        for k in 0..<4 {
            let m = SCNNode(geometry: SCNCylinder(radius: 0.25, height: 20)); m.geometry?.materials = [pbr(NSColor(white: 0.6, alpha: 1), rough: 0.5, metal: 0.8)]
            m.simdPosition = SIMD3(-260 + Float(k % 2) * 220, E + 10, Float(k / 2) * 250 - 5); root.addChildNode(m)
            let head = SCNNode(geometry: SCNBox(width: 2.5, height: 0.6, length: 1.2, chamferRadius: 0.1)); head.geometry?.materials = [lamp]
            head.simdPosition = m.simdPosition + SIMD3(0, 10.2, 0); root.addChildNode(head)
        }
        let truckC: [NSColor] = [NSColor(calibratedRed: 0.9, green: 0.75, blue: 0.1, alpha: 1), .white, NSColor(calibratedRed: 0.8, green: 0.2, blue: 0.1, alpha: 1)]
        for k in 0..<5 {
            let tr = SCNNode()
            let cab = SCNNode(geometry: SCNBox(width: 2.4, height: 2.4, length: 2.2, chamferRadius: 0.2)); cab.geometry?.materials = [pbr(truckC[k % 3], rough: 0.4, metal: 0.3)]; cab.simdPosition = SIMD3(0, 1.4, -3); tr.addChildNode(cab)
            let box = SCNNode(geometry: SCNCylinder(radius: 1.2, height: 5.5)); box.geometry?.materials = [white]; box.eulerAngles.x = .pi / 2; box.simdPosition = SIMD3(0, 1.6, 1); tr.addChildNode(box)
            tr.simdPosition = SIMD3(-185 + Float(k) * 14, E, 205); tr.simdEulerAngles.y = 0.2 * Float(k)
            root.addChildNode(tr.flattenedClone())
        }
    }

    private func treeGeometry(_ tint: Float) -> SCNNode {
        let tree = SCNNode()
        let leaf = SCNMaterial(); leaf.lightingModel = .physicallyBased; leaf.roughness.contents = 0.95
        leaf.diffuse.contents = NSColor(calibratedRed: CGFloat(0.12 + 0.05 * tint), green: CGFloat(0.22 + 0.06 * tint), blue: CGFloat(0.09 + 0.02 * tint), alpha: 1)
        let bark = SCNMaterial(); bark.lightingModel = .physicallyBased; bark.diffuse.contents = NSColor(calibratedRed: 0.25, green: 0.18, blue: 0.12, alpha: 1)
        let trunk = SCNCylinder(radius: 0.35, height: 3); trunk.radialSegmentCount = 6; trunk.materials = [bark]
        let tn = SCNNode(geometry: trunk); tn.simdPosition = SIMD3(0, 1.5, 0); tree.addChildNode(tn)
        for (r, h, y) in [(3.6, 7.0, 5.0), (2.7, 6.0, 8.2), (1.7, 4.4, 11.0)] {
            let c = SCNCone(topRadius: 0, bottomRadius: CGFloat(r), height: CGFloat(h)); c.radialSegmentCount = 9; c.materials = [leaf]
            let n = SCNNode(geometry: c); n.simdPosition = SIMD3(0, Float(y), 0); tree.addChildNode(n)
        }
        return tree.flattenedClone()
    }

    private func buildForest() {
        let protos = (0..<3).map { treeGeometry(Float($0) / 2) }
        let chunk: Float = 2000, R: Float = 9000
        var buckets: [SIMD2<Int32>: SCNNode] = [:]
        var rng = SystemRandomNumberGenerator()
        var placed = 0
        for _ in 0..<160_000 {
            if placed > 36_000 { break }
            let x = Float.random(in: -R...R, using: &rng), z = -1000 + Float.random(in: -R...R, using: &rng)
            if abs(x) < 330 && z > Terrain.rwZ0 - 700 && z < Terrain.rwZ1 + 700 { continue }
            if Terrain.fbm(x / 900 + 40, z / 900, 3) < 0.47 { continue }
            let h = Terrain.ground(x, z)
            if h < 12 || h > 1050 || Terrain.normal(x, z).y < 0.86 { continue }
            let key = SIMD2(Int32(floor(x / chunk)), Int32(floor(z / chunk)))
            let parent = buckets[key] ?? { let n = SCNNode(); buckets[key] = n; return n }()
            let t = protos[placed % 3].clone()
            let s = Float.random(in: 0.65...1.45, using: &rng)
            t.simdScale = SIMD3(s, s * Float.random(in: 0.85...1.3, using: &rng), s)
            t.simdPosition = SIMD3(x, h - 0.4, z)
            t.simdEulerAngles.y = Float.random(in: 0...6.28, using: &rng)
            parent.addChildNode(t)
            placed += 1
        }
        for (_, n) in buckets {
            let flat = n.flattenedClone()
            if let g = flat.geometry {
                g.levelsOfDetail = [SCNLevelOfDetail(geometry: nil, worldSpaceDistance: 7500)]
            }
            flat.castsShadow = false
            root.addChildNode(flat)
        }
    }

    private func buildClouds() {
        let mats = [1.0, 0.95, 0.9].map { (v: Double) -> SCNMaterial in
            let m = SCNMaterial(); m.lightingModel = .constant
            m.diffuse.contents = Tex.cloud; m.multiply.contents = NSColor(white: CGFloat(v), alpha: 1)
            m.writesToDepthBuffer = false; m.blendMode = .alpha; m.isDoubleSided = true
            return m
        }
        var rng = SystemRandomNumberGenerator()
        let clouds = SCNNode()
        for c in 0..<110 {
            let cx = Float.random(in: -26000...26000, using: &rng), cz = -1000 + Float.random(in: -26000...26000, using: &rng)
            let cy = Float.random(in: 1500...3200, using: &rng)
            for i in 0..<Int.random(in: 6...14, using: &rng) {
                let s = Float.random(in: 280...700, using: &rng)
                let p = SCNPlane(width: CGFloat(s * 1.7), height: CGFloat(s)); p.materials = [mats[(c + i) % 3]]
                let n = SCNNode(geometry: p)
                n.simdPosition = SIMD3(cx + .random(in: -900...900, using: &rng), cy + .random(in: -80...200, using: &rng), cz + .random(in: -700...700, using: &rng))
                n.constraints = [SCNBillboardConstraint()]
                n.castsShadow = false
                n.renderingOrder = 10
                clouds.addChildNode(n)
            }
        }
        root.addChildNode(clouds)
    }
}

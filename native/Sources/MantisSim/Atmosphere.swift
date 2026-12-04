import Foundation
import SceneKit
import simd

/// Physically-motivated atmosphere applied per pixel to every world material (replaces SceneKit's flat fog):
/// exponential height fog (denser in valleys), wavelength-dependent extinction (distant terrain turns blue),
/// and forward Mie scattering that warms the haze toward the sun.
enum Atmosphere {
    static var sun = simd_normalize(SIMD3<Float>(0.60, 0.43, -0.67))

    static func f(_ v: Float) -> String { String(format: "%.5f", v) }
    static func v3(_ v: SIMD3<Float>) -> String { "float3(\(f(v.x)), \(f(v.y)), \(f(v.z)))" }

    /// shared haze maths: given camera, world position → (transmittance, in-scattered light).
    /// Two exponential layers: Rayleigh (8 km scale height, blue) and valley haze (1.2 km, takes the colour the photographed
    /// sky has at the horizon in that direction, so distant mountains melt into the real sky).
    static var hazeFunc: String { Sky.horizonFunc + """

    float3 atmoHaze(float3 cam, float3 wpos, thread float3 &T) {
        float3 rd = wpos - cam;
        float dist = max(length(rd), 0.01);
        rd /= dist;
        float h0 = max(cam.y, 0.0), h1 = max(wpos.y, 0.0), dh = h1 - h0;
        const float HR = 8000.0, HM = 1250.0;
        float iR = abs(dh) > 0.5 ? dist * HR * (exp(-h0 / HR) - exp(-h1 / HR)) / dh : dist * exp(-h0 / HR);
        float iM = abs(dh) > 0.5 ? dist * HM * (exp(-h0 / HM) - exp(-h1 / HM)) / dh : dist * exp(-h0 / HM);
        float3 tauR = float3(5.8e-6, 13.5e-6, 33.1e-6) * iR;
        float3 tauM = float3(\(f(mie * 1e5))e-5) * iM;
        T = exp(-tauR - tauM);
        float3 hor = skyHorizon(atan2(rd.x, -rd.z));
        float mu = dot(rd, \(v3(sun)));
        // thin air scatters blue; over long paths that blue saturates into the pale colour the real sky has at the horizon
        float3 cR = mix(\(v3(Sky.zenith)) * (1.25 + 0.6 * mu * mu), hor, 1.0 - exp(-tauR.g * 2.2));
        float3 cM = hor * mix(0.8, 1.0, smoothstep(-0.35, 0.02, rd.y)) * (1.0 + 0.35 * pow(max(mu, 0.0), 6.0));
        float3 c = (tauR * cR + tauM * cM) / max(tauR + tauM, float3(1e-9));
        return c;
    }
    """ }
    /// ground-level extinction of the haze layer (per metre): ~70 km visual range in the valleys, clear air above
    static let mie: Float = Float(ProcessInfo.processInfo.environment["MANTIS_HAZE"] ?? "") ?? 2.6e-5

    static var fragment: String { hazeFunc + """

    #pragma body
    float3 cam = scn_frame.inverseViewTransform[3].xyz;
    float3 wpos = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
    float3 T;
    float3 hz = atmoHaze(cam, wpos, T);
    _output.color.rgb = _output.color.rgb * T + hz * (1.0 - T) * _output.color.a;
    """ }

    static func apply(materials: [SCNMaterial], skipConstant: Bool = true) {
        let src = fragment
        for m in materials {
            if m.blendMode == .add { continue }
            if skipConstant && m.lightingModel == .constant { continue }
            var mods = m.shaderModifiers ?? [:]
            if mods[.fragment] != nil { continue }
            mods[.fragment] = src
            m.shaderModifiers = mods
        }
    }

    /// add the atmosphere to every material under `node` (including LOD geometries)
    static func apply(to node: SCNNode, skipConstant: Bool = true) {
        var seen = Set<ObjectIdentifier>(), list: [SCNMaterial] = []
        func doGeo(_ g: SCNGeometry?) {
            guard let g else { return }
            for m in g.materials where !seen.contains(ObjectIdentifier(m)) { seen.insert(ObjectIdentifier(m)); list.append(m) }
            g.levelsOfDetail?.forEach { doGeo($0.geometry) }
        }
        node.enumerateHierarchy { n, _ in doGeo(n.geometry) }
        apply(materials: list, skipConstant: skipConstant)
    }
}

/// Raymarched volumetric cumulus in a slab, coverage from the same map that drives the ground shadows.
final class VolumeClouds {
    static let base: Float = 3300, thick: Float = 1800
    let front = SCNNode(), back = SCNNode()

    static var shader: String {
        let s = Atmosphere.sun, B = Atmosphere.f(base), TH = Atmosphere.f(thick), TOP = Atmosphere.f(base + thick)
        return """
        float vhash(float2 p) { return fract(sin(dot(p, float2(12.9898, 78.233))) * 43758.5453); }
        float hgp(float c, float g) { float g2 = g * g; return (1.0 - g2) / (12.566 * pow(max(1.0 + g2 - 2.0 * g * c, 1e-3), 1.5)); }
        // coverage-only lookup (cheap) and full density (coverage + height profile + 3D noise texture erosion)
        float ccov(float3 p, texture2d<float> cm, float cs, float2 co) {
            constexpr sampler ms(filter::linear, address::clamp_to_edge);
            return smoothstep(0.3, 1.0, cm.sample(ms, (p.xz - co) / cs, level(0.0)).r);
        }
        float cdens(float3 p, float cov, texture3d<float> n3, float detail) {
            constexpr sampler rs(filter::linear, address::repeat);
            float hn = (p.y - \(B)) / \(TH);
            if (hn <= 0.0 || hn >= 1.0 || cov < 0.01) return 0.0;
            float4 nz = n3.sample(rs, p / 2400.0, level(0.0));
            float topH = (0.22 + 0.78 * cov) * (0.75 + 0.5 * nz.r);
            float shape = smoothstep(0.0, 0.06, hn) * (1.0 - smoothstep(topH * 0.45, topH, hn));
            if (shape <= 0.0) return 0.0;
            float n = dot(nz, float4(0.25, 0.42, 0.23, 0.10));
            if (detail > 0.0) n = mix(n, dot(n3.sample(rs, p / 520.0 + 0.37, level(0.0)), float4(0.1, 0.35, 0.35, 0.2)), 0.35 * detail);
            float d = cov * 1.75 * shape - n * (0.55 + 0.75 * hn) - 0.08;
            return saturate(d) * 0.026;
        }
        \(Atmosphere.hazeFunc)
        #pragma transparent
        #pragma arguments
        texture2d<float> cloudMap;
        texture3d<float> noise3;
        float cloudSize;
        float cloudOffX;
        float cloudOffZ;
        #pragma body
        float3 cam = scn_frame.inverseViewTransform[3].xyz;
        float3 wpos = (scn_frame.inverseViewTransform * float4(_surface.position, 1.0)).xyz;
        float3 rd = normalize(wpos - cam);
        float2 co = float2(cloudOffX, cloudOffZ);
        bool insideSlab = cam.y > \(B) && cam.y < \(TOP);
        float3 nW = (scn_frame.inverseViewTransform * float4(_surface.normal, 0.0)).xyz;
        if (!insideSlab && dot(nW, rd) > 0.0) discard_fragment();     // outside: front faces only (no double count)
        float t0 = 0.0, t1 = 0.0;
        if (abs(rd.y) < 1e-4) { t1 = (cam.y > \(B) && cam.y < \(TOP)) ? 30000.0 : 0.0; }
        else { float ta = (\(B) - cam.y) / rd.y, tb = (\(TOP) - cam.y) / rd.y; t0 = max(min(ta, tb), 0.0); t1 = max(ta, tb); }
        t1 = min(t1, t0 + 34000.0);
        float4 res = float4(0.0);
        if (t1 > t0) {
            const int N = 50;
            float jit = vhash(wpos.xz * 0.37 + wpos.y * 0.11);
            float t = t0 + 14.0 * jit;
            float T = 1.0;
            float3 C = float3(0.0);
            float3 sun = \(Atmosphere.v3(s));
            float mu = dot(rd, sun);
            float phase = mix(hgp(mu, 0.72), hgp(mu, -0.18), 0.45) * 12.566;
            float tFirst = -1.0;
            for (int i = 0; i < N; i++) {
                if (t > t1 || T < 0.015) break;
                float stepL = clamp(24.0 + (t - t0) * 0.018 + t0 * 0.006, 24.0, 650.0);   // fine near, coarse far
                stepL *= 0.7 + 0.6 * fract(jit * 17.31 + float(i) * 0.6180339);        // per-step jitter: banding → fine noise
                float3 p = cam + rd * t;
                float cov = ccov(p, cloudMap, cloudSize, co);
                if (cov < 0.01) { t += stepL * 3.2; continue; }                         // empty sky: stride ahead
                float near = 1.0 - smoothstep(1500.0, 6000.0, t);
                float d = cdens(p, cov, noise3, near);
                if (d > 0.0) {
                    if (tFirst < 0.0) tFirst = t;
                    float3 q1 = p + sun * 90.0, q2 = p + sun * 360.0;
                    float l = cdens(q2, ccov(q2, cloudMap, cloudSize, co), noise3, 0.0) * 450.0;
                    if (t < 3000.0) l = l * 0.75 + cdens(q1, ccov(q1, cloudMap, cloudSize, co), noise3, 0.0) * 120.0;
                    float sh = max(exp(-l), 0.3 * exp(-l * 0.25));          // + cheap multiple-scattering term
                    float hn = (p.y - \(B)) / \(TH);
                    float3 amb = mix(float3(0.34, 0.40, 0.50), float3(0.78, 0.85, 0.97), hn);
                    float powder = 1.0 - exp(-d * 140.0);
                    float3 S = float3(1.45, 1.32, 1.12) * sh * phase * mix(0.55, 1.0, powder) + amb * 0.55;
                    float Ts = exp(-d * stepL);
                    C += T * S * (1.0 - Ts);
                    T *= Ts;
                }
                t += stepL;
            }
            float a = 1.0 - T;
            if (a > 0.001) {
                float3 Th;
                float3 hz = atmoHaze(cam, cam + rd * (tFirst > 0.0 ? tFirst : t0), Th);
                C = C * Th + hz * (1.0 - Th) * a;
            }
            res = float4(C, a);
        }
        _output.color = res;
        """
    }

    init(cloudMap: MTLTexture) {
        let box = SCNBox(width: CGFloat(CloudCover.size), height: CGFloat(VolumeClouds.thick), length: CGFloat(CloudCover.size), chamferRadius: 0)
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = NSColor.white
        m.blendMode = .alpha
        m.writesToDepthBuffer = false
        m.readsFromDepthBuffer = true
        m.shaderModifiers = [.fragment: VolumeClouds.shader]
        func tp(_ t: MTLTexture) -> SCNMaterialProperty { let p = SCNMaterialProperty(contents: t); p.mipFilter = .linear; return p }
        m.setValue(tp(cloudMap), forKey: "cloudMap")
        m.setValue(tp(VolumeClouds.noiseTexture()), forKey: "noise3")
        for (k, v) in [("cloudSize", CloudCover.size), ("cloudOffX", CloudCover.offX), ("cloudOffZ", CloudCover.offZ)] { m.setValue(NSNumber(value: v), forKey: k) }
        m.isDoubleSided = true
        let g = box.copy() as! SCNGeometry; g.materials = [m]
        front.geometry = g
        front.simdPosition = SIMD3(CloudCover.offX + CloudCover.size / 2, VolumeClouds.base + VolumeClouds.thick / 2, CloudCover.offZ + CloudCover.size / 2)
        front.castsShadow = false
        front.renderingOrder = 20
        back.isHidden = true
    }

    /// tileable 64³ value-noise fbm, four octaves in RGBA
    static func noiseTexture() -> MTLTexture {
        let S = 64
        var px = [UInt8](repeating: 0, count: S * S * S * 4)
        func h(_ x: Int, _ y: Int, _ z: Int, _ p: Int) -> Float {
            var v = UInt32(truncatingIfNeeded: ((x % p + p) % p) &* 73856093 ^ ((y % p + p) % p) &* 19349663 ^ ((z % p + p) % p) &* 83492791 &+ p &* 977)
            v = (v ^ (v >> 13)) &* 1274126177; v ^= v >> 16
            return Float(v & 0xffffff) / 16777215
        }
        func vn(_ x: Float, _ y: Float, _ z: Float, _ p: Int) -> Float {
            let ix = Int(floor(x)), iy = Int(floor(y)), iz = Int(floor(z))
            let fx = x - floor(x), fy = y - floor(y), fz = z - floor(z)
            let ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy), uz = fz * fz * (3 - 2 * fz)
            func l(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
            return l(l(l(h(ix, iy, iz, p), h(ix + 1, iy, iz, p), ux), l(h(ix, iy + 1, iz, p), h(ix + 1, iy + 1, iz, p), ux), uy),
                     l(l(h(ix, iy, iz + 1, p), h(ix + 1, iy, iz + 1, p), ux), l(h(ix, iy + 1, iz + 1, p), h(ix + 1, iy + 1, iz + 1, p), ux), uy), uz)
        }
        px.withUnsafeMutableBufferPointer { b in
            let bp = b.baseAddress!
            DispatchQueue.concurrentPerform(iterations: S) { z in
                for y in 0..<S { for x in 0..<S {
                    let u = Float(x) / Float(S), v = Float(y) / Float(S), w = Float(z) / Float(S)
                    let k = ((z * S + y) * S + x) * 4
                    for (c, per) in [4, 8, 16, 32].enumerated() {
                        // each channel: two-octave fbm starting at this period
                        let n = vn(u * Float(per), v * Float(per), w * Float(per), per) * 0.7 + vn(u * Float(per * 2), v * Float(per * 2), w * Float(per * 2), per * 2) * 0.3
                        bp[k + c] = UInt8(clampf(n, 0, 1) * 255)
                    }
                } }
            }
        }
        let d = MTLTextureDescriptor()
        d.textureType = .type3D; d.pixelFormat = .rgba8Unorm; d.width = S; d.height = S; d.depth = S; d.usage = [.shaderRead]; d.storageMode = .shared
        let t = GPUTex.device.makeTexture(descriptor: d)!
        px.withUnsafeBytes { t.replace(region: MTLRegionMake3D(0, 0, 0, S, S, S), mipmapLevel: 0, slice: 0, withBytes: $0.baseAddress!, bytesPerRow: S * 4, bytesPerImage: S * S * 4) }
        return t
    }

    /// outside the slab: draw its front faces (terrain occludes correctly); inside: back faces
    func update(camera: SIMD3<Float>) {
        let inside = camera.y > VolumeClouds.base && camera.y < VolumeClouds.base + VolumeClouds.thick
        _ = inside      // single double-sided slab; the shader picks faces
    }
}

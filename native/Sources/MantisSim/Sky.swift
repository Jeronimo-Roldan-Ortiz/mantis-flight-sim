import Foundation
import SceneKit
import Metal
import simd

/// The photographed sky (tools/world/sky.py): dome texture, measured sun and sky irradiance, horizon colours.
struct SkyMeta: Decodable {
    let hdri: String
    let sunDir: [Float], sunAzimuth: Float, sunElevation: Float
    let sunE: [Float], skyE: [Float], groundL: [Float], zenith: [Float], median: Float
    let horizon: [[Float]]
}

enum Sky {
    static let meta: SkyMeta = {
        do { return try JSONDecoder().decode(SkyMeta.self, from: Data(contentsOf: World.url("sky.json"))) }
        catch { fatalError("sky data missing: run tools/world/build.sh — \(error)") }
    }()
    /// scene exposure: HDRI radiance units → scene units (sunlit level ground ≈ the brightness of the orthophoto)
    static let exposure: Float = Float(ProcessInfo.processInfo.environment["MANTIS_SKY_EXPOSURE"] ?? "") ?? 0.42
    /// the photographed sun sits at the edge of a cloud; the scenery wants it clear
    static let sunBoost: Float = Float(ProcessInfo.processInfo.environment["MANTIS_SUN_BOOST"] ?? "") ?? 1.9
    static var sunDir: SIMD3<Float> { simd_normalize(SIMD3(meta.sunDir[0], meta.sunDir[1], meta.sunDir[2])) }
    static var sunE: SIMD3<Float> { SIMD3(meta.sunE[0], meta.sunE[1], meta.sunE[2]) * sunBoost }
    static var zenith: SIMD3<Float> { SIMD3(meta.zenith[0], meta.zenith[1], meta.zenith[2]) * exposure }

    /// horizon colour as a function of azimuth: mean + 3 harmonics per channel (cos / sin coefficients), in scene units
    static let horizonFit: [SIMD3<Float>] = {
        let h = meta.horizon, n = h.count
        var c = [SIMD3<Float>](repeating: .zero, count: 7)
        for (i, row) in h.enumerated() {
            let a = ((Float(i) + 0.5) / Float(n) - 0.5) * 2 * .pi
            let v = SIMD3(row[0], row[1], row[2]) * exposure
            c[0] += v / Float(n)
            for k in 1...3 { c[2 * k - 1] += v * cos(Float(k) * a) * 2 / Float(n); c[2 * k] += v * sin(Float(k) * a) * 2 / Float(n) }
        }
        return c
    }()
    /// Metal source: float3 skyHorizon(float az) (azimuth clockwise from north)
    static var horizonFunc: String {
        let c = horizonFit
        func v(_ x: SIMD3<Float>) -> String { Atmosphere.v3(x) }
        return """
        float3 skyHorizon(float az) {
            return max(\(v(c[0])) + \(v(c[1])) * cos(az) + \(v(c[2])) * sin(az) + \(v(c[3])) * cos(2.0 * az) + \(v(c[4])) * sin(2.0 * az)
                 + \(v(c[5])) * cos(3.0 * az) + \(v(c[6])) * sin(3.0 * az), float3(0.02));
        }
        """
    }

    static func apply(to scene: SCNScene, sun: SCNNode) {
        scene.background.contents = NSColor.black
        scene.lightingEnvironment.contents = World.url("env.hdr")
        scene.lightingEnvironment.intensity = CGFloat(exposure)
        let e = sunE * exposure / .pi                                 // radiance of a white surface facing the sun
        let peak = max(e.x, max(e.y, e.z))
        let l = sun.light!
        l.color = NSColor(calibratedRed: CGFloat(e.x / peak), green: CGFloat(e.y / peak), blue: CGFloat(e.z / peak), alpha: 1)
        l.intensity = CGFloat(1000 * peak)
    }
}

/// inside-out sphere around the camera showing the HDR sky photograph
final class SkyDome {
    let node: SCNNode
    static var shader: String { """
    #pragma arguments
    texture2d<float> skyTex;
    #pragma body
    constexpr sampler ss(filter::linear, mip_filter::linear, s_address::repeat, t_address::clamp_to_edge);
    float3 dir = normalize((scn_frame.inverseViewTransform * float4(_surface.position, 0.0)).xyz);
    float2 uv = float2(atan2(dir.x, -dir.z) * 0.15915494 + 0.5, 0.5 - asin(clamp(dir.y, -1.0, 1.0)) * 0.31830989);
    float fw = max(length(dfdx(dir)), length(dfdy(dir)));
    float lod = max(log2(fw * float(skyTex.get_width()) * 0.15915494), 0.0);
    float3 c = skyTex.sample(ss, uv, level(lod)).rgb * \(Atmosphere.f(Sky.exposure));
    _output.color = float4(c, 1.0);
    """ }

    init(texture: MTLTexture) {
        let s = SCNSphere(radius: 300000)
        s.segmentCount = 64
        let m = SCNMaterial()
        m.lightingModel = .constant
        m.diffuse.contents = NSColor.black
        m.cullMode = .front
        m.writesToDepthBuffer = false
        m.readsFromDepthBuffer = false
        m.shaderModifiers = [.fragment: SkyDome.shader]
        let p = SCNMaterialProperty(contents: texture); p.mipFilter = .linear; p.wrapS = .repeat
        m.setValue(p, forKey: "skyTex")
        s.materials = [m]
        node = SCNNode(geometry: s)
        node.castsShadow = false
        node.renderingOrder = -1000
    }
}

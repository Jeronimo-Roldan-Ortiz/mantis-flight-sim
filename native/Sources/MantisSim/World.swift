import Foundation
import SceneKit
import AppKit
import simd
import Metal

// MARK: - shader sources

enum Shaders {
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
}

// MARK: - world scene

final class World {
    let root = SCNNode()
    let sun = SCNNode()
    let sunDir: SIMD3<Float>
    let scenery = Scenery()
    let terrain = TerrainRenderer()
    var cloudTex: MTLTexture!
    var clouds: VolumeClouds!

    static func url(_ name: String) -> URL { Res.url("world/\(name)") }

    /// runway edge, threshold and end lights and the PAPI of runway 28 (the pavement and its markings are in the terrain shader)
    private func buildAirfieldLights() {
        func lamp(_ c: NSColor, _ r: CGFloat) -> SCNGeometry {
            let s = SCNSphere(radius: r); s.segmentCount = 8
            let m = SCNMaterial(); m.lightingModel = .constant; m.diffuse.contents = NSColor.black; m.emission.contents = c; m.emission.intensity = 2.2
            s.materials = [m]; return s
        }
        let white = lamp(NSColor(calibratedRed: 1, green: 0.95, blue: 0.82, alpha: 1), 0.22)
        let green = lamp(NSColor(calibratedRed: 0.2, green: 1, blue: 0.35, alpha: 1), 0.22), red = lamp(NSColor(calibratedRed: 1, green: 0.12, blue: 0.08, alpha: 1), 0.22)
        let lights = SCNNode()
        func put(_ g: SCNGeometry, _ along: Float, _ right: Float, up: Float = 0.35) { let n = SCNNode(geometry: g); n.simdPosition = Terrain.rw(along, right, up: up); lights.addChildNode(n) }
        let L = Terrain.rwLen, hw = Terrain.rwHalfW + 1.5
        var a: Float = 0
        while a <= L { put(white, a, hw); put(white, a, -hw); a += 60 }
        var x = -hw
        while x <= hw { put(green, -2, x); put(red, L + 2, x); x += 3 }      // start of runway 28 (east) / far end
        for (i, g) in [red, red, white, white].enumerated() { put(g, 320, -(hw + 12 + Float(i) * 9), up: 0.6) }      // PAPI, left of 28
        let flat = lights.flattenedClone()
        flat.castsShadow = false
        root.addChildNode(flat)
    }

    var dome: SkyDome!

    init() { sunDir = Sky.sunDir }

    func build(scene: SCNScene) {
        var t0 = Date()
        Terrain.build()
        Atmosphere.sun = sunDir
        cloudTex = CloudCover.texture()
        scene.rootNode.addChildNode(root)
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
        Sky.apply(to: scene, sun: sun)            // photographed sky: image based lighting, sun colour / strength

        terrain.build(sun: sunDir, cloudTex: cloudTex)
        root.addChildNode(terrain.root)
        dome = SkyDome(texture: terrain.textures["sky"]!)
        scene.rootNode.addChildNode(dome.node)
        print("terrain \(Date().timeIntervalSince(t0))"); t0 = Date()
        buildAirfieldLights()
        scenery.build(scene: scene, terrain: terrain, sun: sunDir, cloudTex: cloudTex)
        clouds = VolumeClouds(cloudMap: cloudTex)
        if ProcessInfo.processInfo.environment["MANTIS_VOLCLOUDS"] != nil { root.addChildNode(clouds.front) }   // the photographed sky carries the clouds
        if ProcessInfo.processInfo.environment["MANTIS_NO_ATMO"] == nil { Atmosphere.apply(to: root); Atmosphere.apply(to: scenery.root) }
    }
}

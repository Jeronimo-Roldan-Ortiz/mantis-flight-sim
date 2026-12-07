import Foundation
import SceneKit
import AppKit
import simd
import Metal

// MARK: - Landing gear detail
//
// The VSP model gives each leg as a plain cylinder that ends inside the wheel. Here each leg is rebuilt around the same
// pivot, axis and axle as a working oleo-pneumatic strut:
//   main gear: painted barrel, chrome piston, forged axle carrier beside the wheel with a cantilevered axle, torque links,
//              brake disc + caliper and a brake line;
//   nose gear: steering collar, chrome piston, fork crown + fork legs straddling the wheel, torque links, taxi light.
// Node tree per unit:  node (gear frame, retracts) ─ steer (nose-wheel steering about the strut axis)
//                                                     ─ slider (moves up the strut axis as the oleo compresses) ─ wheel (spins)
// Tyres flatten under load (geometry shader) and carry tread grooves; touching down with the wheels still puts up smoke.

enum GearShaders {
    static let tyreGeometry = """
    #pragma arguments
    float defl;
    float tyreRg;
    #pragma body
    float3 dn = normalize((scn_node.inverseModelTransform * float4(0.0, -1.0, 0.0, 0.0)).xyz);
    float3 p = _geometry.position.xyz;
    float d = dot(p, dn);
    float lim = tyreRg - defl;
    if (d > lim) {
        float e = d - lim;
        p -= dn * e;
        p.x += sign(p.x) * e * 0.55;
    }
    _geometry.position.xyz = p;
    """
    static let tyreSurface = """
    #pragma arguments
    float tyreW;
    float tyreR;
    #pragma body
    float3 mp = (scn_node.inverseModelViewTransform * float4(_surface.position, 1.0)).xyz;
    float r = length(mp.yz);
    float lx = mp.x / tyreW;
    float tread = smoothstep(tyreR * 0.86, tyreR * 0.92, r);
    float gd = min(abs(lx), abs(abs(lx) - 0.22));
    float groove = (1.0 - smoothstep(0.018, 0.034, gd)) * tread;
    float shoulder = smoothstep(0.36, 0.46, abs(lx)) * tread;
    float rib = 0.5 + 0.5 * sin(r * 520.0);
    float band = smoothstep(0.70, 0.72, r / tyreR) * (1.0 - smoothstep(0.80, 0.82, r / tyreR)) * (1.0 - tread);
    float3 rubber = float3(0.030, 0.030, 0.032);
    float3 worn = float3(0.055, 0.054, 0.052);
    float3 col = mix(rubber, worn, tread * (1.0 - groove) * 0.8);
    col *= 1.0 - groove * 0.55;
    col = mix(col, col * 1.25, band);
    _surface.diffuse = float4(col, 1.0);
    _surface.roughness = clamp(mix(0.62 + rib * 0.06 - band * 0.12, 0.92, tread) + groove * 0.05 - shoulder * 0.08, 0.3, 1.0);
    _surface.metalness = 0.0;
    _surface.ambientOcclusion = 1.0 - groove * 0.6;
    """
}

private func gpbr(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, rough: Float, metal: Float, clear: Float = 0) -> SCNMaterial {
    let m = SCNMaterial(); m.lightingModel = .physicallyBased
    m.diffuse.contents = NSColor(calibratedRed: r, green: g, blue: b, alpha: 1)
    m.roughness.contents = rough; m.metalness.contents = metal
    if clear > 0 { m.clearCoat.contents = clear; m.clearCoatRoughness.contents = 0.2 }
    return m
}

enum GearMats {
    static let paint = gpbr(0.70, 0.71, 0.72, rough: 0.4, metal: 0.0, clear: 0.35)     // gear-leg grey
    static let chrome = gpbr(0.93, 0.94, 0.95, rough: 0.07, metal: 1.0)
    static let forged = gpbr(0.40, 0.41, 0.43, rough: 0.42, metal: 0.85)
    static let caliper = gpbr(0.20, 0.20, 0.22, rough: 0.5, metal: 0.5)
    static let disc = gpbr(0.38, 0.37, 0.36, rough: 0.35, metal: 0.95)
    static let hose = gpbr(0.03, 0.03, 0.03, rough: 0.65, metal: 0.0)
    static let lamp: SCNMaterial = { let m = gpbr(0.9, 0.9, 0.85, rough: 0.1, metal: 0.0)
        m.emission.contents = NSColor(calibratedRed: 1.0, green: 0.94, blue: 0.82, alpha: 1); m.emission.intensity = 0; return m }()
    static func tyre(radius: Float, width: Float) -> SCNMaterial {
        let m = SCNMaterial(); m.lightingModel = .physicallyBased
        m.diffuse.contents = NSColor(white: 0.03, alpha: 1)
        m.shaderModifiers = [.geometry: GearShaders.tyreGeometry, .surface: GearShaders.tyreSurface]
        m.setValue(NSNumber(value: radius), forKey: "tyreRg"); m.setValue(NSNumber(value: radius), forKey: "tyreR")
        m.setValue(NSNumber(value: width), forKey: "tyreW"); m.setValue(NSNumber(value: 0.004), forKey: "defl")
        return m
    }
}

enum Prim {
    /// node whose local +y runs from a to b
    static func place(_ n: SCNNode, _ a: SIMD3<Float>, _ b: SIMD3<Float>, scaleLength: Bool = false) {
        let d = b - a, l = simd_length(d)
        n.simdPosition = (a + b) / 2
        n.simdOrientation = l > 1e-6 ? simd_quatf(from: SIMD3(0, 1, 0), to: d / l) : simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        if scaleLength { n.simdScale = SIMD3(1, max(l, 1e-4), 1) }
    }
    static func cyl(_ a: SIMD3<Float>, _ b: SIMD3<Float>, r: Float, _ m: SCNMaterial, seg: Int = 28) -> SCNNode {
        let c = SCNCylinder(radius: CGFloat(r), height: CGFloat(simd_length(b - a))); c.radialSegmentCount = seg; c.materials = [m]
        let n = SCNNode(geometry: c); place(n, a, b); return n
    }
    static func box(_ c: SIMD3<Float>, _ s: SIMD3<Float>, _ m: SCNMaterial, chamfer: Float = 0.004) -> SCNNode {
        let b = SCNBox(width: CGFloat(s.x), height: CGFloat(s.y), length: CGFloat(s.z), chamferRadius: CGFloat(min(chamfer, s.min() / 2.2)))
        b.materials = [m]
        let n = SCNNode(geometry: b); n.simdPosition = c; return n
    }
    /// a link of unit length along +y, stretched each frame with place(scaleLength:)
    static func link(w: Float, t: Float, _ m: SCNMaterial) -> SCNNode {
        let b = SCNBox(width: CGFloat(w), height: 1, length: CGFloat(t), chamferRadius: 0); b.materials = [m]
        return SCNNode(geometry: b)
    }
}

extension GearUnit {
    /// legPts: the VSP leg mesh in the gear frame (only used for its axis and end points).
    func buildDetail(legPts: [SIMD3<Float>], wheelWidth: Float) {
        // strut axis by PCA, oriented up; top = centre of its upper end
        let n = Float(legPts.count)
        let c0 = legPts.reduce(SIMD3<Float>.zero, +) / n
        var cov = simd_float3x3(0)
        for p in legPts { let d = p - c0; cov += simd_float3x3(columns: (d * d.x, d * d.y, d * d.z)) }
        var ax = simd_normalize(SIMD3<Float>(0.3, 1, 0.1))
        for _ in 0..<40 { ax = simd_normalize(cov * ax) }
        if ax.y < 0 { ax = -ax }
        let proj = legPts.map { simd_dot($0 - c0, ax) }
        top = c0 + ax * (proj.max() ?? 0)
        axisU = ax
        node.addChildNode(steer)
        steer.addChildNode(slider)
        wheel.removeFromParentNode()
        slider.addChildNode(wheel)
        let wc = wheelBase, hw = wheelWidth / 2
        let fwd = SIMD3<Float>(0, 0, -1)

        if nose {
            let yc = wc.y + radius + 0.06                      // fork crown just above the tyre
            let fx = hw + 0.032
            let pb = SIMD3<Float>(top.x, yc + 0.2, top.z)      // barrel bottom
            stroke = 0.13
            // fixed: barrel, upper torque-link lug, steering actuators, taxi light (on the steer node so they turn with it where needed)
            node.addChildNode(Prim.cyl(top, pb, r: 0.062, GearMats.paint))
            node.addChildNode(Prim.cyl(top - ax * 0.05, top + ax * 0.02, r: 0.075, GearMats.forged))          // upper trunnion block
            node.addChildNode(Prim.cyl(SIMD3(-0.11, top.y - 0.06, top.z), SIMD3(0.11, top.y - 0.06, top.z), r: 0.026, GearMats.forged))
            for s: Float in [-1, 1] {                                                                             // steering actuators
                node.addChildNode(Prim.cyl(SIMD3(s * 0.075, top.y - 0.16, top.z + 0.04), SIMD3(s * 0.075, pb.y + 0.12, top.z + 0.04), r: 0.016, GearMats.forged))
            }
            let collarY = pb.y + 0.025
            steer.addChildNode(Prim.cyl(SIMD3(0, collarY - 0.035, 0), SIMD3(0, collarY + 0.035, 0), r: 0.08, GearMats.forged))
            let lamp = Prim.cyl(SIMD3(0, pb.y + 0.17, -0.055), SIMD3(0, pb.y + 0.17, -0.1), r: 0.03, GearMats.lamp)
            node.addChildNode(lamp); taxiLamp = lamp
            node.addChildNode(Prim.cyl(top + SIMD3(0.07, -0.1, 0.05), SIMD3(0.07, pb.y + 0.05, 0.05), r: 0.007, GearMats.hose))
            // sliding: piston, crown, fork legs, axle
            slider.addChildNode(Prim.cyl(SIMD3(0, yc + 0.02, 0), pb + ax * 0.12, r: 0.044, GearMats.chrome))
            slider.addChildNode(Prim.box(SIMD3(0, yc, 0), SIMD3(2 * fx + 0.05, 0.055, 0.1), GearMats.forged, chamfer: 0.015))
            for s: Float in [-1, 1] {
                slider.addChildNode(Prim.box(SIMD3(s * fx, (yc + wc.y) / 2, 0), SIMD3(0.034, yc - wc.y + 0.03, 0.06), GearMats.forged, chamfer: 0.012))
            }
            slider.addChildNode(Prim.cyl(SIMD3(-fx - 0.022, wc.y, 0), SIMD3(fx + 0.022, wc.y, 0), r: 0.02, GearMats.chrome))
            linkU = SIMD3(0, pb.y - 0.005, -0.075)
            linkL0 = SIMD3(0, yc + 0.03, -0.06)
        } else {
            let s: Float = top.x >= 0 ? 1 : -1                 // towards the strut top (inboard)
            let xc = s * (hw + 0.047)                          // axle carrier beside the inboard tyre wall
            let tb = abs(ax.x) > 0.05 ? (abs(top.x) - (abs(xc) + 0.055)) / abs(ax.x) : 0.5
            let pb = top - ax * tb                             // barrel bottom
            let pp = pb - ax * 0.11                            // piston end (fully extended)
            stroke = 0.16
            node.addChildNode(Prim.cyl(top, pb, r: 0.058, GearMats.paint))
            node.addChildNode(Prim.cyl(pb + ax * 0.03, pb - ax * 0.005, r: 0.066, GearMats.forged))            // gland nut
            node.addChildNode(Prim.cyl(top + SIMD3(0, 0, -0.1), top + SIMD3(0, 0, 0.1), r: 0.045, GearMats.forged))   // trunnion
            node.addChildNode(Prim.cyl(top - ax * 0.12, top + ax * 0.02, r: 0.068, GearMats.forged))
            node.addChildNode(Prim.cyl(top + SIMD3(0, -0.02, 0.06) - ax * 0.05, pb + SIMD3(0, 0, 0.068), r: 0.007, GearMats.hose))   // brake line
            // sliding: piston, forged carrier down to the axle, axle, brake disc + caliper
            let axl = SIMD3<Float>(xc, wc.y, 0)
            slider.addChildNode(Prim.cyl(pp, pb + ax * 0.12, r: 0.04, GearMats.chrome))
            slider.addChildNode(Prim.cyl(pp + ax * 0.02, axl, r: 0.034, GearMats.forged))
            slider.addChildNode(Prim.box(axl, SIMD3(0.07, 0.085, 0.1), GearMats.forged, chamfer: 0.02))
            slider.addChildNode(Prim.cyl(axl, SIMD3(0, wc.y, 0), r: 0.024, GearMats.chrome))
            slider.addChildNode(Prim.cyl(SIMD3(s * (hw - 0.02), wc.y, 0), SIMD3(s * (hw - 0.036), wc.y, 0), r: 0.088, GearMats.disc))
            slider.addChildNode(Prim.box(SIMD3(s * (hw - 0.01), wc.y + 0.055, -0.045), SIMD3(0.045, 0.06, 0.075), GearMats.caliper, chamfer: 0.01))
            slider.addChildNode(Prim.cyl(SIMD3(s * (hw + 0.02), wc.y + 0.09, -0.05), pp + SIMD3(0, -0.02, 0.0), r: 0.006, GearMats.hose))
            linkU = pb + SIMD3(0, -0.01, -0.06)
            linkL0 = pp + SIMD3(0, 0, -0.06) - ax * 0.06
        }
        // torque links: two arms meeting at an apex that swings forward as the oleo compresses
        let d0 = simd_length(linkL0 - linkU)
        linkArm = sqrt(d0 * d0 / 4 + 0.05 * 0.05)
        linkFwd = fwd
        let up = Prim.link(w: 0.032, t: 0.014, GearMats.forged), lo = Prim.link(w: 0.032, t: 0.014, GearMats.forged)
        let pin = SCNNode(geometry: { let c = SCNCylinder(radius: 0.012, height: 0.05); c.materials = [GearMats.chrome]; return c }())
        steer.addChildNode(up); steer.addChildNode(lo); steer.addChildNode(pin)
        links = (up, lo, pin)
        updateLinks(compression: 0)

        // tyre smoke for touchdowns with the wheels still stopped
        let ps = SCNParticleSystem()
        ps.particleImage = Tex.soft; ps.birthRate = 0; ps.particleLifeSpan = 3.0; ps.particleLifeSpanVariation = 1.2
        ps.particleSize = 0.8; ps.particleColor = NSColor(white: 0.9, alpha: 0.8)
        ps.emitterShape = SCNSphere(radius: 0.12); ps.isLocal = false; ps.blendMode = .alpha; ps.isLightingEnabled = false
        ps.particleVelocity = 1.6; ps.particleVelocityVariation = 1.4; ps.spreadingAngle = 180
        let sz = CAKeyframeAnimation(); sz.values = [0.6, 4.5]; sz.keyTimes = [0, 1]
        let op = CAKeyframeAnimation(); op.values = [0.0, 0.8, 0.0]; op.keyTimes = [0, 0.05, 1]
        ps.propertyControllers = [.size: SCNParticlePropertyController(animation: sz), .opacity: SCNParticlePropertyController(animation: op)]
        smoke = ps
    }

    func updateLinks(compression c: Float) {
        guard let (up, lo, pin) = links else { return }
        let U = linkU, L = linkL0 + axisU * c
        let d = L - U, len = simd_length(d), dh = d / max(len, 1e-5)
        var f = linkFwd - simd_dot(linkFwd, dh) * dh
        f = simd_length(f) > 1e-5 ? simd_normalize(f) : SIMD3(0, 0, -1)
        let apex = (U + L) / 2 + f * sqrt(max(linkArm * linkArm - len * len / 4, 0))
        Prim.place(up, U, apex, scaleLength: true)
        Prim.place(lo, apex, L, scaleLength: true)
        pin.simdPosition = apex
        pin.simdOrientation = simd_quatf(from: SIMD3(0, 1, 0), to: simd_normalize(simd_cross(dh, f)))
    }
}

// MARK: - Surface detail noise (tiling, linear RGBA8)
//   R: fine grain (paint orange-peel / roughness), G: soft mottling (panel tone, grime),
//   B: streaks stretched along v (flow direction), A: speckle for paint chips.
enum DetailNoise {
    static let texture: MTLTexture = {
        let n = 1024
        var px = [UInt8](repeating: 0, count: n * n * 4)
        @inline(__always) func hash(_ x: Int, _ y: Int, _ s: Int) -> Float {
            var h = UInt32(truncatingIfNeeded: x &* 374761393 &+ y &* 668265263 &+ s &* 1442695041)
            h = (h ^ (h >> 13)) &* 1274126177; h ^= h >> 16
            return Float(h & 0xffffff) / Float(0xffffff)
        }
        @inline(__always) func vn(_ u: Float, _ v: Float, _ cx: Int, _ cy: Int, _ seed: Int) -> Float {
            let x = u * Float(cx), y = v * Float(cy)
            let xi = Int(x), yi = Int(y), fx = x - Float(xi), fy = y - Float(yi)
            let sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy)
            let x0 = xi % cx, x1 = (xi + 1) % cx, y0 = yi % cy, y1 = (yi + 1) % cy
            let a = hash(x0, y0, seed), b = hash(x1, y0, seed), c = hash(x0, y1, seed), d = hash(x1, y1, seed)
            return (a + (b - a) * sx) + ((c + (d - c) * sx) - (a + (b - a) * sx)) * sy
        }
        px.withUnsafeMutableBufferPointer { buf in
            let p = buf.baseAddress!
            DispatchQueue.concurrentPerform(iterations: n) { y in
                let v = (Float(y) + 0.5) / Float(n)
                for x in 0..<n {
                    let u = (Float(x) + 0.5) / Float(n)
                    let r = vn(u, v, 64, 64, 1) * 0.35 + vn(u, v, 128, 128, 2) * 0.3 + vn(u, v, 256, 256, 3) * 0.2 + vn(u, v, 512, 512, 4) * 0.15
                    let g = vn(u, v, 4, 4, 5) * 0.4 + vn(u, v, 8, 8, 6) * 0.3 + vn(u, v, 16, 16, 7) * 0.18 + vn(u, v, 32, 32, 8) * 0.12
                    let b = vn(u, v, 96, 3, 9) * 0.45 + vn(u, v, 192, 6, 10) * 0.3 + vn(u, v, 384, 12, 11) * 0.15 + vn(u, v, 16, 16, 12) * 0.1
                    let a = vn(u, v, 48, 48, 13) * 0.5 + vn(u, v, 96, 96, 14) * 0.3 + vn(u, v, 192, 192, 15) * 0.2
                    func q(_ f: Float, _ lo: Float, _ hi: Float) -> UInt8 { UInt8(max(0, min(255, (f - lo) / (hi - lo) * 255))) }
                    let i = (y * n + x) * 4
                    p[i] = q(r, 0.25, 0.75); p[i + 1] = q(g, 0.2, 0.8); p[i + 2] = q(b, 0.2, 0.8); p[i + 3] = q(a, 0.22, 0.78)
                }
            }
        }
        return px.withUnsafeBytes { GPUTex.make(.rgba8Unorm, n, n, bytes: $0.baseAddress!, bpr: n * 4) }
    }()
}

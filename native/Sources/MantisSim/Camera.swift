import Foundation
import AppKit
import SceneKit
import simd

final class CameraRig {
    let node = SCNNode()
    let cam = SCNCamera()
    static let modes = ["CHASE", "ORBIT", "FLYBY", "TOWER", "CLOSE"]
    var mode = 0
    var yaw: Float = 0, pitch: Float = 0.16, dist: Float = 22
    var dir = SIMD3<Float>(0, 0, -1)
    var flyby = SIMD3<Float>.zero, flyT: Float = 0
    var lastLook: Float = 10
    private var shakeT: Float = 0

    init() {
        cam.fieldOfView = 55
        cam.zNear = 0.3
        cam.zFar = 420000
        cam.automaticallyAdjustsZRange = false
        cam.wantsHDR = true
        cam.wantsExposureAdaptation = false
        let env = ProcessInfo.processInfo.environment
        func ev(_ k: String, _ d: CGFloat) -> CGFloat { CGFloat(Double(env[k] ?? "") ?? Double(d)) }
        cam.exposureOffset = ev("MANTIS_EV", 1.35)
        cam.whitePoint = ev("MANTIS_WP", 1.3)
        cam.bloomIntensity = ev("MANTIS_BLOOM", 0.35)
        cam.bloomThreshold = 1.0
        cam.bloomBlurRadius = 14
        cam.screenSpaceAmbientOcclusionIntensity = 1.0
        cam.screenSpaceAmbientOcclusionRadius = 0.7
        cam.screenSpaceAmbientOcclusionBias = 0.05
        cam.screenSpaceAmbientOcclusionDepthThreshold = 0.25
        cam.screenSpaceAmbientOcclusionNormalThreshold = 0.25
        cam.motionBlurIntensity = env["MANTIS_STILL"] != nil ? 0 : 0.3
        cam.vignettingIntensity = 0.3
        cam.vignettingPower = 0.8
        cam.saturation = ev("MANTIS_SAT", 0.98)
        cam.contrast = ev("MANTIS_CONTRAST", 0.04)
        if env["MANTIS_NO_GRADE"] == nil { cam.colorGrading.contents = CameraRig.gradeLUT() }
        node.camera = cam
    }

    /// 16x16x16 colour-grading table (horizontal strip): a gentle film curve — deeper shadows, a soft shoulder, slightly
    /// warm highlights and cool shadows — applied by SceneKit after tone mapping
    static func gradeLUT() -> NSImage {
        let n = 16
        var px = [UInt8](repeating: 255, count: n * n * n * 4)
        func curve(_ x: Float) -> Float { let s = x * x * (3 - 2 * x); return x + (s - x) * 0.08 }
        for b in 0..<n { for g in 0..<n { for r in 0..<n {
            var c = SIMD3<Float>(Float(r), Float(g), Float(b)) / Float(n - 1)
            let l = simd_dot(c, SIMD3(0.2126, 0.7152, 0.0722))
            c = SIMD3(curve(c.x), curve(c.y), curve(c.z))
            c += SIMD3(0.018, 0.004, -0.02) * l * l + SIMD3(-0.008, 0.0, 0.014) * (1 - l) * (1 - l)
            let l2 = simd_dot(c, SIMD3(0.2126, 0.7152, 0.0722))
            c = SIMD3(repeating: l2) + (c - SIMD3(repeating: l2)) * 1.06
            let k = ((g * n) * n + b * n + r) * 4          // slice b laid out along x
            px[k] = UInt8(clampf(c.x, 0, 1) * 255 + 0.5); px[k + 1] = UInt8(clampf(c.y, 0, 1) * 255 + 0.5); px[k + 2] = UInt8(clampf(c.z, 0, 1) * 255 + 0.5)
        } } }
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = CGContext(data: &px, width: n * n, height: n, bitsPerComponent: 8, bytesPerRow: n * n * 4, space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        return NSImage(cgImage: ctx.makeImage()!, size: NSSize(width: n * n, height: n))
    }

    func cycle(_ st: SimState) {
        mode = (mode + 1) % CameraRig.modes.count
        flyT = 0
        if mode == 1 { let d = node.simdPosition - st.pos; yaw = atan2f(d.x, d.z) }
        if mode == 0 || mode == 4 { yaw = 0; pitch = mode == 4 ? 0.1 : 0.16 }
    }

    func update(_ st: SimState, dt: Float, look: SIMD2<Float>, mouse: SIMD2<Float>, scroll: Float) {
        let P = st.pos
        if simd_length(look) > 0.01 || simd_length(mouse) > 0.1 { lastLook = 0 } else { lastLook += dt }
        yaw -= look.x * 2.4 * dt + mouse.x * 0.006
        pitch = clampf(pitch + look.y * 1.6 * dt + mouse.y * 0.005, -1.2, 1.4)
        dist = clampf(dist * expf(scroll * 0.01), 8, 220)
        var fov: Float = 55
        switch mode {
        case 0, 4, 1:
            if mode != 1 && lastLook > 1.8 { yaw *= expf(-dt * 1.2); pitch = lerpf(pitch, mode == 4 ? 0.1 : 0.16, 1 - expf(-dt * 1.2)) }
            var y = yaw, p = pitch
            if mode != 1 {
                let want = simd_length(st.vel) > 20 ? simd_normalize(st.vel) : st.fwd
                dir = simd_normalize(simd_mix(dir, want, SIMD3(repeating: 1 - expf(-dt * 4))))
                y += atan2f(-dir.x, -dir.z)
                p -= asinf(clampf(dir.y, -1, 1)) * 0.85
            }
            let d = mode == 4 ? dist * 0.55 : dist
            var off = SIMD3<Float>(sinf(y) * cosf(p), sinf(p), cosf(y) * cosf(p)) * d
            if st.onGround && !st.crashed {             // runway shake
                shakeT += dt
                // a low rumble: frequencies well below the frame rate, so motion blur smears it instead of speckling
                let a = min(simd_length(st.vel) / 80, 1) * 0.022
                off += SIMD3(sinf(shakeT * 9.3) * a, (sinf(shakeT * 13.1 + 1) + 0.5 * sinf(shakeT * 21.7)) * a, 0)
            }
            var pos = P + off
            pos.y = max(pos.y, Terrain.surface(pos.x, pos.z) + 1.5)
            node.simdPosition = pos
            node.simdLook(at: P + SIMD3(0, mode == 4 ? 0.4 : 1.2, 0), up: SIMD3(0, 1, 0), localFront: SIMD3(0, 0, -1))
            fov = mode == 4 ? 48 : 55
        case 2:
            flyT -= dt
            if flyT <= 0 || simd_distance(flyby, P) > 1200 {
                let d = simd_length(st.vel) > 5 ? simd_normalize(st.vel) : st.fwd
                flyby = P + d * (90 + simd_length(st.vel) * 2.2) + SIMD3(Float.random(in: -30...30), Float.random(in: 6...18), Float.random(in: -30...30))
                flyby.y = max(flyby.y, Terrain.surface(flyby.x, flyby.z) + 3)
                flyT = 7
            }
            node.simdPosition = flyby
            node.simdLook(at: P, up: SIMD3(0, 1, 0), localFront: SIMD3(0, 0, -1))
            fov = clampf(1800 / simd_distance(flyby, P), 10, 60)
        default:
            node.simdPosition = Terrain.rw(Terrain.rwLen * 0.45, 170, up: 28)
            node.simdLook(at: P, up: SIMD3(0, 1, 0), localFront: SIMD3(0, 0, -1))
            fov = clampf(2400 / simd_distance(node.simdPosition, P), 4, 60)
        }
        cam.fieldOfView = CGFloat(fov)
        // depth of field on the cinematic cameras, focused on the aircraft
        let cine = mode == 2 || mode == 3
        cam.wantsDepthOfField = cine
        if cine { cam.focusDistance = CGFloat(simd_distance(node.simdWorldPosition, P)); cam.fStop = 2.8; cam.focalBlurSampleCount = 10; cam.apertureBladeCount = 6 }
    }
}

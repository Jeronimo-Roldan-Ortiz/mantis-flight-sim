import Foundation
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
        cam.zFar = 140000
        cam.automaticallyAdjustsZRange = false
        cam.wantsHDR = true
        cam.wantsExposureAdaptation = false
        cam.exposureOffset = -0.35
        cam.whitePoint = 1.1
        cam.bloomIntensity = 0.55
        cam.bloomThreshold = 0.92
        cam.bloomBlurRadius = 12
        cam.screenSpaceAmbientOcclusionIntensity = 1.3
        cam.screenSpaceAmbientOcclusionRadius = 0.7
        cam.screenSpaceAmbientOcclusionBias = 0.05
        cam.screenSpaceAmbientOcclusionDepthThreshold = 0.25
        cam.screenSpaceAmbientOcclusionNormalThreshold = 0.25
        cam.motionBlurIntensity = 0.32
        cam.vignettingIntensity = 0.5
        cam.vignettingPower = 0.75
        cam.colorFringeStrength = 0.35
        cam.colorFringeIntensity = 0.5
        cam.saturation = 1.08
        cam.contrast = 0.08
        node.camera = cam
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
                let a = min(simd_length(st.vel) / 80, 1) * 0.035
                off += SIMD3(sinf(shakeT * 47) * a, sinf(shakeT * 61 + 1) * a, 0)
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
            node.simdPosition = SIMD3(-120, Terrain.runwayElev + 34, 260)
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

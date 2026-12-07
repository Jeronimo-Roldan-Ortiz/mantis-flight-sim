import Foundation
import SceneKit
import AVFoundation
import AppKit
import simd

// MARK: - Offline film: a scripted flight rendered frame by frame to an MP4 (no HUD, no text)
//   MantisSim --film out.mp4 [--seconds 30] [--fps 30] [--size 1920x1080] [--audio music.wav] [--dry]
// Take-off roll and lift-off, gear retraction, pylon + weapons-bay release, a hard turn, an aileron roll, climb-out.

private struct Cam { var pos: SIMD3<Float>; var look: SIMD3<Float>; var fov: Float; var dof = false; var up = SIMD3<Float>(0, 1, 0) }

func runFilm(_ args: [String]) {
    func arg(_ k: String) -> String? { args.firstIndex(of: k).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    let out = arg("--film")!
    let seconds = Float(arg("--seconds") ?? "30") ?? 30
    let fps = Float(arg("--fps") ?? "30") ?? 30
    let wh = (arg("--size") ?? "1920x1080").split(separator: "x").compactMap { Int($0) }
    let W = wh[0], H = wh[1]
    let stills = (arg("--stills") ?? "").split(separator: ",").compactMap { Float($0) }      // preview frames at these times
    let dry = args.contains("--dry") || !stills.isEmpty
    do {
        Vegetation.synchronous = true
        let game = try Game(interactive: false)
        let st = game.st, fm = game.fm, rig = game.rig
        // rolling down runway 28 at 50 m/s, full power
        st.pos = Terrain.rw(420, 0, up: 1.43); st.q = Terrain.startQ; st.vel = Terrain.rwDir * 50
        st.park = false; st.throttle = 1; st.gear = 1; st.gearCmd = 1; st.flapCmd = 1; st.flaps = 0.5; st.onGround = true
        for u in game.aircraft.gear { u.spin = 50 / u.radius; u.contactPrev = true }     // already rolling: no touchdown smoke
        var ap = Autopilot()
        var released = 0
        let relTimes: [Float] = [12.7, 13.3, 13.9, 14.5, 15.3, 15.45]
        var marks: [String: (SIMD3<Float>, SIMD3<Float>)] = [:]                 // positions / velocities captured at shot starts
        var cam = Cam(pos: .zero, look: .zero, fov: 50)

        // ---------------- video writer
        var writer: AVAssetWriter?, input: AVAssetWriterInput?, adaptor: AVAssetWriterInputPixelBufferAdaptor?
        let videoURL = URL(fileURLWithPath: dry ? "/dev/null" : (arg("--audio") != nil ? out + ".video.mp4" : out))
        if !dry {
            try? FileManager.default.removeItem(at: videoURL)
            let w = try AVAssetWriter(outputURL: videoURL, fileType: .mp4)
            let inp = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: W, AVVideoHeightKey: H,
                AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 24_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                                                  AVVideoMaxKeyFrameIntervalKey: 30]])
            inp.expectsMediaDataInRealTime = false
            let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: W, kCVPixelBufferHeightKey as String: H])
            w.add(inp); w.startWriting(); w.startSession(atSourceTime: .zero)
            writer = w; input = inp; adaptor = ad
        }
        let r = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
        r.scene = game.scene
        r.pointOfView = rig.node
        rig.cam.motionBlurIntensity = 0                       // SceneKit's blur is stochastic: it speckles offline frames

        let nFrames = Int(seconds * fps)
        let t0 = Date()
        for f in 0..<nFrames {
            let t = Float(f) / fps
            let dt = 1 / fps
            // ---------------- flight script
            if ap.ground && !st.onGround && t > 2 { ap.ground = false; ap.gamma = 9 * DEG }
            if t > 5.6 { st.gearCmd = 0 }
            if t > 7.5 { st.flapCmd = 0 }
            if t > 10.5 && t < 19.5 { ap.gamma = 1.5 * DEG; ap.bank = 0; ap.throttle = 0.82 }
            while released < relTimes.count && t >= relTimes[released] { game.perform(.release); released += 1 }
            if t >= 19.5 && t < 24.0 { ap.bank = 68 * DEG; ap.gamma = 2 * DEG; ap.pull = 0.18; ap.throttle = 1 }
            if t >= 24.0 && t < 25.0 { ap.bank = 0; ap.pull = 0 }
            if t >= 24.9 && t < 28.85 { ap.rollRate = -1 } else { ap.rollRate = nil }
            if t >= 28.85 { ap.bank = 0; ap.gamma = 12 * DEG; ap.pull = 0 }
            if !st.crashed { fm.applyInput(st, ap.input(st), dt: dt) }
            game.tick(dt: dt, now: Double(t))

            // ---------------- cameras (world positions; body frame where noted)
            let P = st.pos, fwd = st.fwd, up = st.up, right = st.right
            let Y = SIMD3<Float>(0, 1, 0)
            let fwdH = simd_normalize(SIMD3(fwd.x, 0.0001, fwd.z)), rightH = simd_normalize(simd_cross(fwdH, Y))
            func body(_ x: Float, _ y: Float, _ z: Float) -> SIMD3<Float> { P + right * x + up * y - fwd * z }
            func mark(_ k: String) -> (SIMD3<Float>, SIMD3<Float>) { if marks[k] == nil { marks[k] = (P, st.vel) }; return marks[k]! }
            switch t {
            case ..<3.6:                                     // low on the runway edge, the jet rolls past
                let c = Terrain.rw(420 + 190, -28, up: 1.7)
                cam = Cam(pos: c, look: P + Y * 0.6, fov: clampf(1300 / simd_distance(c, P), 9, 55), dof: true)
            case ..<8.0:                                     // behind and low: rotation, lift-off, gear starts up
                let u = (t - 3.6) / 4.4
                let back: SIMD3<Float> = fwdH * (16 + 6 * u), lift: SIMD3<Float> = Y * (1.2 + 3 * u)
                cam = Cam(pos: P - back + lift - rightH * 3, look: P + fwdH * 6, fov: 48)
            case ..<12.4:                                    // alongside, slightly below: gear and doors folding away
                let u = (t - 8) / 4.4
                cam = Cam(pos: body(-7.5, -1.6, -2.5 + 6 * u), look: body(0, -0.3, 0.4), fov: 42, up: up)
            case ..<17.0:                                    // under the belly: pylons drop, bay doors open, two more fall clear
                let u = (t - 12.4) / 4.6
                cam = Cam(pos: body(6.5 - 2 * u, -6.0, 2.5 - 3 * u), look: body(0, -1.2, 0.3), fov: 46, up: up)
            case ..<19.6:                                    // behind and to the side: motors light, smoke trails race ahead
                let u = (t - 17) / 2.6
                let back: SIMD3<Float> = fwdH * (22 + 6 * u), ahead: SIMD3<Float> = fwdH * (30 + 50 * u)
                cam = Cam(pos: P - back + Y * 3.5 - rightH * 9, look: P + ahead - Y * 2, fov: 50)
            case ..<24.2:                                    // hard turn, chase from above the jet's back, horizon level
                let vd: SIMD3<Float> = simd_normalize(st.vel)
                let cp: SIMD3<Float> = P - vd * 15 + up * 4.5
                cam = Cam(pos: cp, look: P + vd * 10, fov: 50)
            case ..<27.6:                                    // fly-by: the roll passes right beside the camera
                let (m0, v0) = mark("flyby")
                let vH: SIMD3<Float> = simd_normalize(SIMD3<Float>(v0.x, 0, v0.z))
                let side: SIMD3<Float> = simd_normalize(simd_cross(vH, Y))
                let ahead: SIMD3<Float> = SIMD3<Float>(v0.x, 0, v0.z) * Float(2.3)
                let rise: SIMD3<Float> = Y * (v0.y * Float(1.1))
                let c: SIMD3<Float> = m0 + ahead + rise + side * Float(16)
                cam = Cam(pos: c, look: P, fov: clampf(1000 / simd_distance(c, P), 5, 50), dof: true)
            default:                                         // climbing away into the valley; the camera follows, slower
                let (m0, v0) = mark("away")
                let dd: SIMD3<Float> = simd_normalize(v0)
                let drift: SIMD3<Float> = v0 * Float(0.6 * (t - 27.6))
                let c: SIMD3<Float> = m0 - dd * 22 + Y * 2 + drift
                cam = Cam(pos: c, look: P, fov: clampf(1000 / simd_distance(c, P), 6, 45), dof: true)
            }
            cam.pos.y = max(cam.pos.y, Terrain.surface(cam.pos.x, cam.pos.z) + 1.2)
            rig.node.simdPosition = cam.pos
            rig.node.simdLook(at: cam.look, up: cam.up, localFront: SIMD3(0, 0, -1))
            rig.cam.fieldOfView = CGFloat(cam.fov)
            rig.cam.wantsDepthOfField = cam.dof
            if cam.dof { rig.cam.focusDistance = CGFloat(simd_distance(cam.pos, P)); rig.cam.fStop = 4; rig.cam.focalBlurSampleCount = 12 }
            game.world.dome.node.simdPosition = cam.pos

            if let k = stills.firstIndex(where: { abs($0 - t) < 0.5 / fps }) {
                let im = r.snapshot(atTime: Double(t), with: CGSize(width: W, height: H), antialiasingMode: .multisampling4X)
                if let tiff = im.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff), let png = rep.representation(using: .png, properties: [:]) {
                    try? png.write(to: URL(fileURLWithPath: out + "_\(k).png"))
                }
            }
            if dry {
                if !stills.isEmpty { continue }
                if f % Int(fps / 2) == 0 {
                    let V = simd_length(st.vel), agl = P.y - Terrain.surface(P.x, P.z) - 1.43
                    let phi = atan2f(simd_dot(up, rightH), simd_dot(up, Y)) / DEG
                    print(String(format: "t %5.1f  V %5.1f  agl %6.1f  pitch %5.1f  bank %6.1f  g %4.1f  gear %.2f  stores %d  bay %.2f%@",
                                 t, V, agl, asinf(fwd.y) / DEG, phi, st.g, st.gear, game.aircraft.storesLeft, game.aircraft.bayOpen, st.crashed ? "  CRASHED" : ""))
                }
                continue
            }
            // ---------------- render + encode
            let img = r.snapshot(atTime: Double(t), with: CGSize(width: W, height: H), antialiasingMode: .multisampling4X)
            guard let ad = adaptor, let inp = input, let pool = ad.pixelBufferPool,
                  let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { continue }
            var pbOut: CVPixelBuffer?
            CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut)
            guard let pb = pbOut else { continue }
            CVPixelBufferLockBaseAddress(pb, [])
            let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb), width: W, height: H, bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(pb),
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)!
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: W, height: H))
            CVPixelBufferUnlockBaseAddress(pb, [])
            while !inp.isReadyForMoreMediaData { Thread.sleep(forTimeInterval: 0.002) }
            ad.append(pb, withPresentationTime: CMTime(value: CMTimeValue(f), timescale: CMTimeScale(fps)))
            if f % 30 == 0 { print(String(format: "frame %d/%d  %.0f s", f, nFrames, Date().timeIntervalSince(t0))); fflush(stdout) }
        }
        if dry { exit(0) }
        input?.markAsFinished()
        let sem = DispatchSemaphore(value: 0)
        writer?.finishWriting { sem.signal() }
        sem.wait()
        if let a = arg("--audio") {                         // mux the music in (AAC)
            let comp = AVMutableComposition()
            let va = AVURLAsset(url: videoURL), aa = AVURLAsset(url: URL(fileURLWithPath: a))
            let dur = CMTime(value: CMTimeValue(nFrames), timescale: CMTimeScale(fps))
            if let vt = va.tracks(withMediaType: .video).first, let ct = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid) {
                try ct.insertTimeRange(CMTimeRange(start: .zero, duration: dur), of: vt, at: .zero)
            }
            if let at = aa.tracks(withMediaType: .audio).first, let ct = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid) {
                try ct.insertTimeRange(CMTimeRange(start: .zero, duration: min(dur, aa.duration)), of: at, at: .zero)
            }
            try? FileManager.default.removeItem(atPath: out)
            let ex = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetHighestQuality)!
            ex.outputURL = URL(fileURLWithPath: out); ex.outputFileType = .mp4
            ex.exportAsynchronously { sem.signal() }
            sem.wait()
            if ex.status != .completed { print("mux failed: \(String(describing: ex.error))"); exit(1) }
            try? FileManager.default.removeItem(at: videoURL)
        }
        print(String(format: "wrote %@ (%d frames, %.0f s)", out, nFrames, Date().timeIntervalSince(t0)))
        exit(0)
    } catch { print("error: \(error)"); exit(1) }
}

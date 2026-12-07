import Foundation
import AVFoundation

/// Procedural turbofan + wind, synthesised in real time.
final class EngineAudio {
    private let engine = AVAudioEngine()
    private var src: AVAudioSourceNode!
    var throttle: Float = 0, speed: Float = 0, alive: Float = 1, onGround = true
    /// one-shot cues: set > 0 to trigger (amplitude 0..1); the audio thread clears them
    var thunkCue: Float = 0, chirpCue: Float = 0, gearMoving = false

    init() {
        let out = engine.outputNode.outputFormat(forBus: 0)
        let sr = Float(out.sampleRate > 0 ? out.sampleRate : 48000)
        let fmt = AVAudioFormat(standardFormatWithSampleRate: Double(sr), channels: 2)!
        var ph1: Float = 0, ph2: Float = 0, lp: Float = 0, lpw: Float = 0, rpm: Float = 0.25, seed: UInt32 = 22222, gain: Float = 0
        var thE: Float = 0, thPh: Float = 0, chE: Float = 0, chPh: Float = 0, bp1: Float = 0, bp2: Float = 0, rl: Float = 0, hyd: Float = 0, hydPh: Float = 0
        src = AVAudioSourceNode(format: fmt) { [unowned self] _, _, frames, abl -> OSStatus in
            let buffers = UnsafeMutableAudioBufferListPointer(abl)
            let thr = self.throttle, v = self.speed, al = self.alive
            let tgtRpm = 0.25 + 0.75 * thr
            let fr = 200 + 500 * thr
            let aR = 1 - expf(-2 * .pi * fr / sr), aW = 1 - expf(-2 * .pi * 900 / sr)
            let windG = min(0.3, (v / 250) * (v / 250))
            if self.thunkCue > 0 { thE = min(1.2, thE + self.thunkCue); thPh = 0; self.thunkCue = 0 }
            if self.chirpCue > 0 { chE = max(chE, self.chirpCue); self.chirpCue = 0 }
            let rollG: Float = self.onGround ? min(0.35, v / 160) : 0
            let hydT: Float = self.gearMoving ? 1 : 0
            let dThE = expf(-14 / sr), dChE = expf(-7 / sr)
            let aBP = 1 - expf(-2 * .pi * 2400 / sr), aRl = 1 - expf(-2 * .pi * 120 / sr)
            for i in 0..<Int(frames) {
                rpm += (tgtRpm - rpm) * 0.00004
                gain += (al - gain) * 0.0005
                seed = seed &* 1664525 &+ 1013904223
                let white = Float(Int32(bitPattern: seed)) / 2147483648
                lp += aR * (white - lp)
                lpw += aW * (white - lpw)
                let f = 380 + 1500 * rpm
                ph1 += 2 * .pi * f / sr; if ph1 > 2 * .pi { ph1 -= 2 * .pi }
                ph2 += 2 * .pi * f * 2.03 / sr; if ph2 > 2 * .pi { ph2 -= 2 * .pi }
                let whine = (sinf(ph1) + 0.3 * sinf(ph2)) * (0.012 + 0.03 * rpm)
                let rumble = lp * (0.25 + 1.1 * thr)
                let wind = (white - lpw) * windG
                // gear / door clunk: a short low thump with a metallic click on top
                thPh += 2 * .pi * (55 + 90 * thE) / sr
                let thunk = (sinf(thPh) * 0.9 + white * 0.25) * thE * thE * 0.5
                thE *= dThE
                // tyre chirp: band-limited squeal with a wobbling pitch
                bp1 += aBP * (white - bp1); bp2 += aBP * (bp1 - bp2)
                chPh += 2 * .pi * (1150 + 180 * sinf(chPh * 0.0013)) / sr
                let chirp = ((bp1 - bp2) * 2.5 + sinf(chPh) * 0.25) * chE * 0.35
                chE *= dChE
                // runway roll rumble and the hydraulic whine while the gear travels
                rl += aRl * (white - rl)
                hyd += (hydT - hyd) * 0.0002
                hydPh += 2 * .pi * 410 / sr; if hydPh > 2 * .pi { hydPh -= 2 * .pi }
                let roll = rl * rollG * 1.8 + sinf(hydPh) * 0.012 * hyd
                let s = (rumble + whine + wind + thunk + chirp + roll) * gain * 0.6
                for b in buffers { b.mData!.assumingMemoryBound(to: Float.self)[i] = s }
            }
            return noErr
        }
        engine.attach(src)
        engine.connect(src, to: engine.mainMixerNode, format: fmt)
        engine.mainMixerNode.outputVolume = 0.8
        try? engine.start()
    }
}

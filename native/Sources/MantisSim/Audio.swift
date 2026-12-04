import Foundation
import AVFoundation

/// Procedural turbofan + wind, synthesised in real time.
final class EngineAudio {
    private let engine = AVAudioEngine()
    private var src: AVAudioSourceNode!
    var throttle: Float = 0, speed: Float = 0, alive: Float = 1, onGround = true

    init() {
        let out = engine.outputNode.outputFormat(forBus: 0)
        let sr = Float(out.sampleRate > 0 ? out.sampleRate : 48000)
        let fmt = AVAudioFormat(standardFormatWithSampleRate: Double(sr), channels: 2)!
        var ph1: Float = 0, ph2: Float = 0, lp: Float = 0, lpw: Float = 0, rpm: Float = 0.25, seed: UInt32 = 22222, gain: Float = 0
        src = AVAudioSourceNode(format: fmt) { [unowned self] _, _, frames, abl -> OSStatus in
            let buffers = UnsafeMutableAudioBufferListPointer(abl)
            let thr = self.throttle, v = self.speed, al = self.alive
            let tgtRpm = 0.25 + 0.75 * thr
            let fr = 200 + 500 * thr
            let aR = 1 - expf(-2 * .pi * fr / sr), aW = 1 - expf(-2 * .pi * 900 / sr)
            let windG = min(0.3, (v / 250) * (v / 250))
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
                let s = (rumble + whine + wind) * gain * 0.6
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

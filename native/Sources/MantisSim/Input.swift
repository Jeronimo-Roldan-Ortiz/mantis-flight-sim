import Foundation
import GameController
import CoreHaptics
import simd

enum Action: Equatable { case gear, flaps, release, camera, reset, pause, hud, help, cameraReset, sas, menu, navUp, navDown, pick(Int), focus(Int) }

/// DualShock 4 / DualSense (or any MFi/extended gamepad) + keyboard + mouse.
///
/// PlayStation layout (DualShock 4 and DualSense share it; DS4 "Share" = DualSense "Create")
///   Left stick   pitch / roll           Right stick  look around (camera)
///   L1 / R1      rudder left / right    R2 / L2      throttle up / down (analog); L2 also brakes
///   Cross        release payload        Circle       landing gear
///   Square       flaps                  Triangle     camera mode
///   D-pad ↑/↓    pitch trim             R3           re-centre camera
///   Options      menu (pauses a flight) Share/Create reset           Touchpad click  HUD
///   PS           menu too, when macOS lets it through (it is a system button: Launchpad / Game Center)
final class InputManager {
    enum PadKind: String { case none = "", dualShock4 = "DualShock 4", dualSense = "DualSense", generic = "Controller" }
    private let lock = NSLock()
    private var keys = Set<UInt16>()
    private var shift = false
    private var queued: [Action] = []
    private(set) var controller: GCController?
    private(set) var dualSense: GCDualSenseGamepad?
    private(set) var padKind: PadKind = .none
    /// called on the main thread whenever a controller connects / disconnects
    var onPadChange: ((PadKind) -> Void)? { didSet { onPadChange?(padKind) } }
    private var deadZone: Float = 0.07
    /// "DualShock 4 · 80%" for the HUD
    var padLabel: String {
        guard let c = controller else { return "" }
        let name = padKind == .generic ? (c.vendorName ?? "Controller") : padKind.rawValue
        guard let b = c.battery, b.batteryState != .unknown else { return name }
        return b.batteryState == .charging ? "\(name) · charging" : "\(name) · \(Int((b.batteryLevel * 100).rounded()))%"
    }
    var mouseDelta = SIMD2<Float>(0, 0)
    var scrollDelta: Float = 0
    let haptics = PadHaptics()
    var controllerName: String { controller?.vendorName ?? "" }

    init() {
        GCController.shouldMonitorBackgroundEvents = true
        NotificationCenter.default.addObserver(forName: .GCControllerDidConnect, object: nil, queue: .main) { [weak self] n in
            if let c = n.object as? GCController { self?.attach(c) }
        }
        NotificationCenter.default.addObserver(forName: .GCControllerDidDisconnect, object: nil, queue: .main) { [weak self] n in
            guard let self, let c = n.object as? GCController, c == self.controller else { return }
            self.controller = nil; self.dualSense = nil; self.padKind = .none; self.haptics.detach()
            if let next = GCController.controllers().first(where: { $0 != c && $0.extendedGamepad != nil }) { self.attach(next) }
            self.onPadChange?(self.padKind)
        }
        GCController.startWirelessControllerDiscovery {}
        if let c = GCController.controllers().first { attach(c) }
    }

    private func push(_ a: Action) { lock.lock(); queued.append(a); lock.unlock() }
    /// actions from the UI (menu clicks), applied on the next sim frame
    func enqueue(_ a: Action) { push(a) }
    func drainActions() -> [Action] { lock.lock(); defer { queued.removeAll(); lock.unlock() }; return queued }

    private func attach(_ c: GCController) {
        guard let pad = c.extendedGamepad else { return }
        if controller != nil, controller != c, padKind != .generic { return }      // keep a PlayStation pad over a later generic one
        if let old = controller, old != c { haptics.detach() }
        controller = c
        dualSense = pad as? GCDualSenseGamepad
        let ds4 = pad as? GCDualShockGamepad
        padKind = dualSense != nil ? .dualSense : (ds4 != nil || c.productCategory == "DualShock 4") ? .dualShock4 : .generic
        // DS4 sticks are looser and drift more with age than DualSense ones
        deadZone = padKind == .dualShock4 ? 0.11 : 0.07
        let on: (GCControllerButtonInput?, Action) -> Void = { b, a in
            b?.pressedChangedHandler = { [weak self] _, _, pressed in if pressed { self?.push(a) } }
        }
        on(pad.buttonA, .release); on(pad.buttonB, .gear); on(pad.buttonX, .flaps); on(pad.buttonY, .camera)
        on(pad.buttonMenu, .menu)                                        // Options: menu (the PlayStation convention, and always delivered)
        on(pad.buttonOptions, .reset)                                    // Share / Create
        on(pad.rightThumbstickButton, .cameraReset); on(pad.leftThumbstickButton, .sas)
        on(ds4?.touchpadButton ?? dualSense?.touchpadButton, .hud)
        // PS is a system button on macOS (Launchpad / Game Center): ask for it, and use it when the system hands it over
        pad.buttonHome?.preferredSystemGestureState = .disabled
        pad.buttonOptions?.preferredSystemGestureState = .disabled      // no screenshot / recording gesture on Share
        on(pad.buttonHome, .menu)
        on(pad.dpad.up, .navUp); on(pad.dpad.down, .navDown)             // menu navigation (trim in flight reads the d-pad directly)
        haptics.attach(c, kind: padKind)
        idleLight()
        if Aircraft.debug {
            print("pad: \(padKind.rawValue) [\(c.vendorName ?? "?") / \(c.productCategory)] PS button \(pad.buttonHome == nil ? "held by macOS" : "available"), light \(c.light != nil), haptics \(c.haptics != nil), battery \(padLabel)")
            fflush(stdout)
        }
        onPadChange?(padKind)
    }

    // MARK: keyboard / mouse (called from the view)
    func keyDown(_ code: UInt16) {
        lock.lock(); let fresh = keys.insert(code).inserted; lock.unlock()
        guard fresh else { return }
        switch code {
        case 5: push(.gear)            // G
        case 3: push(.flaps)           // F
        case 40, 36: push(.release)    // K, Return
        case 8: push(.camera)          // C
        case 15: push(.reset)          // R
        case 35: push(.pause)          // P
        case 32: push(.hud)            // U
        case 4: push(.help)            // H
        case 9: push(.sas)             // V
        case 53: push(.menu)           // Esc
        case 126: push(.navUp)         // ↑ (also pitch in flight)
        case 125: push(.navDown)       // ↓
        default: break
        }
    }
    func keyUp(_ code: UInt16) { lock.lock(); keys.remove(code); lock.unlock() }
    func setShift(_ on: Bool) { lock.lock(); shift = on; lock.unlock() }

    /// Combined pilot input + camera look for this frame.
    func poll(onGround: Bool) -> (PilotInput, SIMD2<Float>) {
        lock.lock(); let k = keys, sh = shift; lock.unlock()
        func key(_ c: UInt16...) -> Float { c.contains(where: k.contains) ? 1 : 0 }
        var inp = PilotInput()
        inp.roll = key(2, 124) - key(0, 123)          // D/→  A/←
        inp.pitch = key(1, 125) - key(13, 126)        // S/↓  W/↑   (back = nose up)
        inp.yaw = key(14) - key(12)                   // E / Q
        inp.throttleRate = ((sh || k.contains(24)) ? 1 : 0) - key(7, 27)
        inp.trimRate = key(30) - key(33)
        inp.brake = key(11, 49)
        var look = SIMD2<Float>(0, 0)
        if let pad = controller?.extendedGamepad {
            let d = deadZone
            let dz: (Float) -> Float = { abs($0) < d ? 0 : ($0 - ($0 > 0 ? d : -d)) / (1 - d) }
            let lx = dz(pad.leftThumbstick.xAxis.value), ly = dz(pad.leftThumbstick.yAxis.value)
            // gentle expo for fine control around centre
            inp.roll += lx * (0.35 + 0.65 * abs(lx))
            inp.pitch += -ly * (0.35 + 0.65 * abs(ly))
            inp.yaw += (pad.rightShoulder.isPressed ? 1 : 0) - (pad.leftShoulder.isPressed ? 1 : 0)
            // DS4 triggers have no stop or resistance and rest slightly open: ignore the first few percent
            let tz: Float = padKind == .dualShock4 ? 0.04 : 0
            let r2 = max(0, pad.rightTrigger.value - tz) / (1 - tz), l2 = max(0, pad.leftTrigger.value - tz) / (1 - tz)
            inp.throttleRate += (r2 - l2) * 1.6
            inp.brake = max(inp.brake, l2)
            inp.trimRate += (pad.dpad.up.isPressed ? -1 : 0) + (pad.dpad.down.isPressed ? 1 : 0)
            look = SIMD2(dz(pad.rightThumbstick.xAxis.value), dz(pad.rightThumbstick.yAxis.value))
        }
        inp.roll = clampf(inp.roll, -1, 1); inp.pitch = clampf(inp.pitch, -1, 1); inp.yaw = clampf(inp.yaw, -1, 1)
        return (inp, look)
    }

    // MARK: feedback: light bar (DS4 + DualSense) + adaptive triggers (DualSense)
    private var lastTrigger = ""
    private var idle = false
    /// menu / display mode: a calm light bar, triggers free, no rumble
    func idleLight() {
        guard let c = controller else { return }
        c.light?.color = GCColor(red: 0.35, green: 0.55, blue: 1.0)
        dualSense?.rightTrigger.setModeOff(); dualSense?.leftTrigger.setModeOff()
        lastTrigger = ""
    }
    func setIdle(_ on: Bool) {
        guard on != idle else { return }
        idle = on
        if on { idleLight(); haptics.silence() }
    }
    func feedback(st: SimState) {
        guard let c = controller, !idle else { return }
        let stall = abs(st.alpha) > st.aStall - 1.5 * DEG && !st.onGround && simd_length(st.vel) > 5
        // light bar: green gear down, amber in transit, cool white gear up, red flashing stall / crash
        let col: (Float, Float, Float)
        if st.crashed { col = (1, 0.05, 0.02) }
        else if stall { col = fmodf(st.time, 0.3) < 0.15 ? (1, 0.1, 0.05) : (0.2, 0, 0) }
        else if st.gear >= 0.999 { col = (0.1, 0.9, 0.3) }
        else if st.gear <= 0.001 { col = (0.55, 0.7, 1.0) }
        else { col = (1.0, 0.6, 0.05) }
        c.light?.color = GCColor(red: col.0, green: col.1, blue: col.2)

        guard let ds = dualSense else { return }
        let mode: String = st.crashed ? "off" : stall ? "stall" : (st.throttle > 0.97 ? "max" : (st.onGround ? "ground" : "air"))
        if mode == lastTrigger { return }
        lastTrigger = mode
        switch mode {
        case "stall":    // buffet through both triggers
            ds.rightTrigger.setModeVibrationWithStartPosition(0, amplitude: 0.8, frequency: 0.35)
            ds.leftTrigger.setModeVibrationWithStartPosition(0, amplitude: 0.8, frequency: 0.35)
        case "max":      // throttle hard against the stop
            ds.rightTrigger.setModeFeedbackWithStartPosition(0.15, resistiveStrength: 0.85)
            ds.leftTrigger.setModeFeedbackWithStartPosition(0.1, resistiveStrength: 0.25)
        case "ground":   // brake pedal feel on L2
            ds.rightTrigger.setModeFeedbackWithStartPosition(0.05, resistiveStrength: 0.25)
            ds.leftTrigger.setModeFeedbackWithStartPosition(0.1, resistiveStrength: 0.65)
        case "air":
            ds.rightTrigger.setModeFeedbackWithStartPosition(0.05, resistiveStrength: 0.3)
            ds.leftTrigger.setModeFeedbackWithStartPosition(0.1, resistiveStrength: 0.3)
        default:
            ds.rightTrigger.setModeOff(); ds.leftTrigger.setModeOff()
        }
    }
}

/// Rumble through CoreHaptics on the controller: a continuous layer (runway, buffet, g-load, engine)
/// plus one-shot transients (gear lock, touchdown, store release, crash).
final class PadHaptics {
    private var engine: CHHapticEngine?
    private var player: CHHapticAdvancedPatternPlayer?
    private var lastSend = 0.0
    /// DS4 rumble is two plain eccentric motors (heavy left, light right): it reads stronger and muddier than the
    /// DualSense voice-coil actuators, so the continuous layer is scaled down and pushed sharper to reach the light motor
    private var gain: Float = 1, sharpBias: Float = 0

    func attach(_ c: GCController, kind: InputManager.PadKind = .generic) {
        gain = kind == .dualShock4 ? 0.75 : 1
        sharpBias = kind == .dualShock4 ? 0.15 : 0
        guard let h = c.haptics, let e = h.createEngine(withLocality: .default) else { return }
        do {
            try e.start()
            let ev = CHHapticEvent(eventType: .hapticContinuous, parameters: [
                CHHapticEventParameter(parameterID: .hapticIntensity, value: 1),
                CHHapticEventParameter(parameterID: .hapticSharpness, value: 0.3)], relativeTime: 0, duration: 100)
            let p = try e.makeAdvancedPlayer(with: CHHapticPattern(events: [ev], parameters: []))
            p.loopEnabled = true
            try p.start(atTime: 0)
            engine = e; player = p
            e.resetHandler = { [weak self] in try? self?.engine?.start(); try? self?.player?.start(atTime: 0) }
        } catch { engine = nil; player = nil }
    }
    func detach() { engine?.stop(); engine = nil; player = nil }
    func silence() {
        try? player?.sendParameters([CHHapticDynamicParameter(parameterID: .hapticIntensityControl, value: 0, relativeTime: 0)], atTime: 0)
    }

    func update(st: SimState, now: Double) {
        guard let p = player, now - lastSend > 1.0 / 30 else { return }
        lastSend = now
        let V = simd_length(st.vel)
        var i: Float = 0, s: Float = 0.2
        if st.onGround && !st.crashed { i = max(i, 0.08 + min(V / 70, 1) * 0.45); s = 0.15 + min(V / 70, 1) * 0.3 }
        let stall = smoothf(st.aStall - 3 * DEG, st.aStall + 1.5 * DEG, abs(st.alpha)) * (st.onGround ? 0 : 1)
        if stall > 0 { i = max(i, 0.35 + 0.5 * stall); s = 0.55 }
        if st.g > 4 { i = max(i, min((st.g - 4) / 4, 1) * 0.5); s = max(s, 0.2) }
        i = max(i, st.throttle * 0.06)                        // faint engine hum
        if st.paused || st.crashed { i = 0 }
        i *= gain; s = min(1, s + sharpBias)
        try? p.sendParameters([CHHapticDynamicParameter(parameterID: .hapticIntensityControl, value: i, relativeTime: 0),
                               CHHapticDynamicParameter(parameterID: .hapticSharpnessControl, value: s - 0.3, relativeTime: 0)], atTime: 0)
    }

    func transient(_ intensity0: Float, _ sharpness0: Float, duration: Double = 0) {
        guard let e = engine else { return }
        let intensity = min(1, intensity0 * (gain < 1 ? 0.9 : 1)), sharpness = min(1, sharpness0 + sharpBias)
        let ev = duration > 0
            ? CHHapticEvent(eventType: .hapticContinuous, parameters: [CHHapticEventParameter(parameterID: .hapticIntensity, value: intensity), CHHapticEventParameter(parameterID: .hapticSharpness, value: sharpness)], relativeTime: 0, duration: duration)
            : CHHapticEvent(eventType: .hapticTransient, parameters: [CHHapticEventParameter(parameterID: .hapticIntensity, value: intensity), CHHapticEventParameter(parameterID: .hapticSharpness, value: sharpness)], relativeTime: 0)
        if let p = try? e.makePlayer(with: CHHapticPattern(events: [ev], parameters: [])) { try? p.start(atTime: 0) }
    }
}

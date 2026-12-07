import AppKit
import SceneKit
import SwiftUI
import simd

// MARK: - Game: owns the scene and runs the simulation each rendered frame

final class Game: NSObject, SCNSceneRendererDelegate {
    let scene = SCNScene()
    let world = World()
    let store: ModelStore
    let aircraft: Aircraft
    let st = SimState()
    let fm = FlightModel()
    let rig = CameraRig()
    let input: InputManager?
    let audio: EngineAudio?
    let hud = HUDModel()
    private var lastFade: Double = -1
    private var lastTime: Double = -1, acc: Float = 0, hudT: Float = 0, fbT: Float = 0, frames = 0, fpsT: Float = 0, fps = 0
    private let boom = SCNNode()
    var scripted: ((Float) -> Void)?             // snapshot scenarios drive controls through this
    /// home menu / flying / display mode (sim-thread copy; mirrored to the HUD model)
    private(set) var screen: HUDModel.Screen = .fly
    private var menuIndex = 0
    lazy var director = ShowcaseDirector()

    init(interactive: Bool) throws {
        store = try ModelStore()
        world.build(scene: scene)
        let ta = Date(); aircraft = Aircraft(store: store); print("aircraft \(Date().timeIntervalSince(ta))")
        scene.rootNode.addChildNode(aircraft.root)
        Atmosphere.apply(to: aircraft.root)
        fm.gearContacts = aircraft.gear.map { ($0.contact, $0.nose) }
        fm.hull = aircraft.hull
        scene.rootNode.addChildNode(rig.node)
        scene.rootNode.addChildNode(boom)
        input = interactive ? InputManager() : nil
        audio = interactive ? EngineAudio() : nil
        super.init()
        buildBoom()
        reset()
    }

    func reset() {
        st.reset(); fm.storeMass = 6 * MantisData.storeMass; aircraft.resetStores(); boom.isHidden = true
        boom.particleSystems?.forEach { $0.reset() }
        aircraft.root.isHidden = false
        rig.dir = Terrain.rwDir
        tick(dt: 0, now: 0)
    }

    private func buildBoom() {
        func ps(_ color: NSColor, life: CGFloat, size: CGFloat, vel: CGFloat, add: Bool) -> SCNParticleSystem {
            let p = SCNParticleSystem()
            p.particleImage = add ? Tex.glow : Tex.soft
            p.birthRate = 0; p.loops = false; p.emissionDuration = 0.25; p.particleLifeSpan = life; p.particleLifeSpanVariation = life * 0.4
            p.particleSize = size; p.particleColor = color; p.particleVelocity = vel; p.particleVelocityVariation = vel * 0.6
            p.spreadingAngle = 180; p.emitterShape = SCNSphere(radius: 2); p.blendMode = add ? .additive : .alpha
            p.isLightingEnabled = false; p.isAffectedByGravity = !add; p.acceleration = SCNVector3(0, add ? 3 : 1.5, 0)
            let sz = CAKeyframeAnimation(); sz.values = [1.0, 6.0]; sz.keyTimes = [0, 1]
            let op = CAKeyframeAnimation(); op.values = [1.0, 0.0]; op.keyTimes = [0, 1]
            p.propertyControllers = [.size: SCNParticlePropertyController(animation: sz), .opacity: SCNParticlePropertyController(animation: op)]
            return p
        }
        boom.addParticleSystem(ps(NSColor(calibratedRed: 1, green: 0.6, blue: 0.25, alpha: 1), life: 1.4, size: 3, vel: 14, add: true))
        boom.addParticleSystem(ps(NSColor(white: 0.18, alpha: 0.8), life: 7, size: 5, vel: 6, add: false))
    }

    func perform(_ a: Action) {
        switch a {
        case .gear: if !st.crashed { st.gearCmd = st.gearCmd > 0.5 ? 0 : 1 }
        case .flaps: st.flapCmd = (st.flapCmd + 1) % 3
        case .release:
            if !st.crashed && aircraft.release(st: st) { fm.storeMass = max(0, fm.storeMass - MantisData.storeMass); input?.haptics.transient(1.0, 0.75); st.events.append("release") }
        case .camera: rig.cycle(st)
        case .cameraReset: rig.yaw = 0; rig.pitch = 0.16
        case .reset: reset()
        case .pause: st.paused.toggle()
        case .sas: st.sas.toggle(); input?.haptics.transient(0.4, 0.8)
        case .hud: DispatchQueue.main.async { self.hud.showHUD.toggle() }
        case .help: DispatchQueue.main.async { self.hud.showHelp.toggle() }
        default: break
        }
    }

    // MARK: home menu / display mode
    /// what a menu row does; the row list depends on where the menu was opened from
    enum MenuItem { case resume, fly, restart, display, quit }
    /// the menu was opened from a flight, which waits frozen behind it (Resume returns to it)
    private var flightPaused = false
    private var menuItems: [MenuItem] { flightPaused ? [.resume, .restart, .display, .quit] : [.fly, .display, .quit] }

    func enterMenu() {
        flightPaused = false
        menuIndex = screen == .display ? 1 : 0            // from display mode, its own row stays selected
        if screen != .display { director.begin(self) }     // at launch: the showcase starts behind the menu
        screen = .menu
        publishScreen()
    }
    /// Options / Esc in flight: freeze the flight behind the menu
    private func pauseToMenu() {
        flightPaused = true; st.paused = true; menuIndex = 0
        screen = .menu
        publishScreen()
    }
    /// straight into display mode (kiosk use: MANTIS_START=display)
    func startDisplay() { enterMenu(); choose(.display) }
    private func pick(_ i: Int) { let it = menuItems; if it.indices.contains(i) { menuIndex = i; choose(it[i]) } }
    private func choose(_ item: MenuItem) {
        switch item {
        case .resume:
            flightPaused = false; st.paused = false; screen = .fly
        case .fly, .restart:
            flightPaused = false
            screen = .fly
            reset()
            rig.mode = 0; rig.yaw = 0; rig.pitch = 0.16; rig.cam.wantsDepthOfField = false
        case .display:
            if flightPaused { flightPaused = false; st.paused = false; director.begin(self) }
            screen = .display
            DispatchQueue.main.async { self.hud.showHint = true }
            DispatchQueue.main.asyncAfter(deadline: .now() + 4) { self.hud.showHint = false }
        case .quit:
            DispatchQueue.main.async { NSApp.terminate(nil) }
        }
        publishScreen()
    }
    private func route(_ a: Action) {
        if Aircraft.debug { print("action \(a) on \(screen)"); fflush(stdout) }
        switch screen {
        case .fly:
            if a == .menu { pauseToMenu() } else { perform(a) }
        case .menu:
            let n = menuItems.count
            switch a {
            case .navUp: menuIndex = (menuIndex + n - 1) % n; publishScreen()
            case .navDown: menuIndex = (menuIndex + 1) % n; publishScreen()
            case .release: pick(menuIndex)                    // Return / K / ✕
            case .pick(let i): pick(i)
            case .focus(let i): menuIndex = i
            case .menu, .pause: if flightPaused { choose(.resume) }     // Options again: back to the flight
            case .gear: if flightPaused { choose(.resume) }             // ◯: back
            default: break
            }
        case .display:
            if a == .menu || a == .release { enterMenu() }
            if case .pick(let i) = a { pick(i) }
        }
    }
    private func publishScreen() {
        let sc = screen, mi = menuIndex
        let rows: [(String, String)] = menuItems.map {
            switch $0 {
            case .resume: return ("Resume", "Back to the flight")
            case .fly: return ("Fly", "Take off from Meiringen and fly it yourself")
            case .restart: return ("Restart", "Back to the runway, re-armed")
            case .display: return ("Display mode", "Sit back: the jet flies, fires and loops on its own")
            case .quit: return ("Quit", "")
            }
        }
        DispatchQueue.main.async { self.hud.screen = sc; self.hud.menuIndex = mi; self.hud.menuItems = rows }
    }

    // MARK: per frame
    private var profT0 = 0.0, profTick = 0.0, profScene = 0.0, profFrames = 0, profLast = CACurrentMediaTime(), profMaxInt = 0.0, profPrev = 0.0
    func renderer(_ renderer: SCNSceneRenderer, updateAtTime time: TimeInterval) {
        let dt = lastTime < 0 ? 1 / 60 : Float(min(max(time - lastTime, 0), 0.1))
        lastTime = time
        let a = CACurrentMediaTime()
        if profPrev > 0 { profMaxInt = max(profMaxInt, a - profPrev) }
        profPrev = a
        tick(dt: dt, now: time)
        profTick += CACurrentMediaTime() - a
        profT0 = CACurrentMediaTime()
    }
    func renderer(_ renderer: SCNSceneRenderer, didRenderScene scene: SCNScene, atTime time: TimeInterval) {
        profScene += CACurrentMediaTime() - profT0
        profFrames += 1
        let now = CACurrentMediaTime()
        if now - profLast > 4, ProcessInfo.processInfo.environment["MANTIS_PROFILE"] != nil {
            let n = Double(profFrames)
            print(String(format: "prof: %.1f fps  tick %.2f ms  scenekit-cpu %.2f ms  worst interval %.1f ms", n / (now - profLast), profTick / n * 1000, profScene / n * 1000, profMaxInt * 1000))
            fflush(stdout)
            profFrames = 0; profTick = 0; profScene = 0; profLast = now; profMaxInt = 0
        }
    }

    func tick(dt: Float, now: Double) {
        var look = SIMD2<Float>(0, 0), mouse = SIMD2<Float>(0, 0), scroll: Float = 0
        if let input {
            for a in input.drainActions() { route(a) }
            mouse = input.mouseDelta; input.mouseDelta = .zero
            scroll = input.scrollDelta; input.scrollDelta = 0
            let (inp, l) = input.poll(onGround: st.onGround)
            if screen == .fly {
                look = l
                if !st.paused && !st.crashed { fm.applyInput(st, inp, dt: dt) }
            } else { mouse = .zero; scroll = 0 }
        }
        let showcase = screen != .fly && !flightPaused          // the display-mode flight runs behind the menu
        if showcase && st.paused { st.paused = false }
        if !st.paused {
            if showcase { director.preStep(self, dt: dt) }
            scripted?(st.time)
            if !st.crashed {
                acc += dt
                let h: Float = 1 / 240
                while acc >= h { fm.step(st, dt: h); acc -= h; if st.crashed { break } }
            } else { st.crashT += dt; st.time += dt }
            for (i, u) in aircraft.gear.enumerated() where i < fm.lastCompress.count { u.compress = fm.lastCompress[i] }
            aircraft.updateStores(st: st, dt: dt)
            // open weapons-bay doors. (The report's C_D0 is the polar it flies the loaded outbound cruise with,
            // so the stores themselves add nothing on top of it.)
            fm.extraCD = 0.004 * aircraft.bayOpen
        }
        handleEvents()
        aircraft.update(st: st, dt: st.paused ? 0 : dt, time: st.time)
        rig.update(st, dt: dt, look: look, mouse: mouse, scroll: scroll)
        if showcase { director.camera(self, dt: dt) }
        let fadeNow = showcase ? Double(director.fade) : 0
        if abs(fadeNow - lastFade) > 0.004 { lastFade = fadeNow; DispatchQueue.main.async { self.hud.fade = fadeNow } }
        world.sun.simdPosition = st.pos
        world.scenery.update(dt: st.paused ? 0 : dt, camera: rig.node.simdWorldPosition)
        world.clouds.update(camera: rig.node.simdWorldPosition)
        world.dome.node.simdPosition = rig.node.simdWorldPosition
        // feedback
        input?.setIdle(screen != .fly || st.paused)
        if let input, screen == .fly {
            fbT += dt
            if fbT > 0.1 { fbT = 0; input.feedback(st: st) }
            input.haptics.update(st: st, now: now)
        }
        if let audio {
            audio.throttle = st.throttle; audio.speed = simd_length(st.vel); audio.alive = (st.crashed || st.paused) ? 0 : 1
            audio.onGround = st.onGround; audio.gearMoving = st.gear > 0.001 && st.gear < 0.999 && st.gear != st.gearCmd
            if aircraft.thunk > 0 { audio.thunkCue = min(1, aircraft.thunk) }
            if aircraft.chirp > 0 { audio.chirpCue = aircraft.chirp }
        }
        if aircraft.chirp > 0 { input?.haptics.transient(min(1, 0.3 + aircraft.chirp), 0.9) }
        aircraft.thunk = 0; aircraft.chirp = 0
        frames += 1; fpsT += dt
        if fpsT >= 0.5 { fps = Int(Float(frames) / fpsT); frames = 0; fpsT = 0 }
        hudT += dt
        if hudT > 1.0 / 30 { hudT = 0; publishHUD() }
    }

    private func handleEvents() {
        for e in st.events {
            switch e {
            case "gearLock": input?.haptics.transient(0.7, 0.35)
            case "gearUp": input?.haptics.transient(0.45, 0.6)
            case "touchdown": input?.haptics.transient(clampf(0.3 + st.touchdownImpulse / 4, 0.3, 1), 0.3)
            case "crash":
                input?.haptics.transient(1.0, 0.2, duration: 0.9)
                boom.simdPosition = st.pos; boom.isHidden = false
                boom.particleSystems?.forEach { $0.reset(); $0.birthRate = $0.particleImage as AnyObject === Tex.glow ? 900 : 300 }
            default: break
            }
        }
        st.events.removeAll()
    }

    private func publishHUD() {
        var s = HUDSnap()
        let fwd = st.fwd
        s.pitch = asinf(clampf(fwd.y, -1, 1))
        let rightH = simd_normalize(simd_cross(fwd, SIMD3(0, 1, 0)))
        s.roll = atan2f(simd_dot(st.up, rightH) * -1, simd_dot(st.up, SIMD3(0, 1, 0)))
        s.heading = (atan2f(fwd.x, -fwd.z) / DEG + 360).truncatingRemainder(dividingBy: 360)
        s.kias = st.kias; s.alt = st.pos.y * FTM; s.vs = st.vel.y * FTM * 60; s.g = st.g; s.aoa = st.alpha / DEG; s.mach = st.mach; s.fuel = st.fuel / MantisData.lb
        s.throttle = st.throttle; s.gear = st.gear; s.flaps = st.flapCmd; s.brake = st.brake > 0.05; s.park = st.park
        s.sas = st.sas; s.stores = aircraft.storesLeft; s.trim = st.trim; s.cam = CameraRig.modes[rig.mode]
        s.stall = abs(st.alpha) > st.aStall - 2 * DEG && !st.onGround && simd_length(st.vel) > 5
        s.crashed = st.crashed; s.paused = st.paused; s.pad = input?.padLabel ?? ""
        s.fps = fps
        if simd_length(st.vel) > 15 {
            let vb = st.q.inverse.act(st.vel)
            s.fpm = SIMD2(atan2f(vb.x, -vb.z), -atan2f(vb.y, -vb.z)) / DEG; s.fpmValid = true
        }
        // sun position on screen + occlusion by terrain and clouds (for the lens flare)
        let camT = rig.node.simdWorldTransform, camP = rig.node.simdWorldPosition, sun = world.sunDir
        let sc = camT.inverse * SIMD4(sun, 0)
        if sc.z < 0 {
            let th = tanf(Float(rig.cam.fieldOfView) * DEG / 2)
            s.sunNDC = SIMD2(sc.x / -sc.z / th, sc.y / -sc.z / th)
            var occ: Float = 1
            for k in 1...26 { let p = camP + sun * Float(k * k) * 28; if p.y < Terrain.surface(p.x, p.z) { occ = 0; break } }
            let midC = VolumeClouds.base + VolumeClouds.thick * 0.3
            if occ > 0 && camP.y < midC {
                let p = camP + sun * ((midC - camP.y) / sun.y)
                occ *= 1 - smoothf(0.45, 0.85, CloudCover.at(p.x, p.z))
            }
            s.sunI = occ
        }
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            let h = Float(NSApp?.keyWindow?.contentView?.bounds.height ?? 900)
            s.fpm *= h / 60
            self.hud.s = s
        }
    }
}

// MARK: - View: keyboard + mouse go to the input manager

final class GameView: SCNView {
    weak var input: InputManager?
    private var last: NSPoint?
    override var acceptsFirstResponder: Bool { true }
    override func keyDown(with e: NSEvent) { input?.keyDown(e.keyCode) }
    override func keyUp(with e: NSEvent) { input?.keyUp(e.keyCode) }
    override func flagsChanged(with e: NSEvent) { input?.setShift(e.modifierFlags.contains(.shift)) }
    override func mouseDown(with e: NSEvent) { last = e.locationInWindow }
    override func mouseDragged(with e: NSEvent) {
        if let l = last { input?.mouseDelta += SIMD2(Float(e.locationInWindow.x - l.x), Float(e.locationInWindow.y - l.y)) }
        last = e.locationInWindow
    }
    override func scrollWheel(with e: NSEvent) { input?.scrollDelta += Float(e.scrollingDeltaY) }
}

final class PassThroughHost<V: View>: NSHostingView<V> {
    override func hitTest(_ point: NSPoint) -> NSView? { nil }
}

/// takes the mouse only while the home menu is up (so camera dragging still reaches the 3D view in flight)
final class MenuHost: NSHostingView<MenuView> {
    var model: HUDModel?
    override func hitTest(_ point: NSPoint) -> NSView? { model?.screen == .menu ? super.hitTest(point) : nil }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var game: Game!

    func applicationDidFinishLaunching(_ n: Notification) {
        do { game = try Game(interactive: true) } catch {
            let a = NSAlert(); a.messageText = "Could not load the MANTIS model"; a.informativeText = "\(error)"; a.runModal(); NSApp.terminate(nil); return
        }
        if ProcessInfo.processInfo.environment["MANTIS_DEMO"] == "air" {          // start in the air over the lake (self-test / attract mode)
            let st = game.st
            st.pos = Terrain.rw(Terrain.rwLen + 1500, 0, up: 450); st.vel = Terrain.rwDir * 130; st.throttle = 0.62; st.park = false
            st.gear = 0; st.gearCmd = 0; st.flapCmd = 0; st.flaps = 0; st.onGround = false
        }
        if ProcessInfo.processInfo.environment["MANTIS_DEMO"] == "landing" {      // short final, wheels stopped (touchdown self-test)
            let st = game.st
            st.pos = Terrain.rw(600, 0, up: 4.5); st.vel = Terrain.rwDir * 62 + SIMD3(0, -2.3, 0); st.throttle = 0.15; st.park = false
            st.q = simd_quatf(angle: -Terrain.rwHeading, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: 4 * DEG, axis: SIMD3(1, 0, 0))
            st.gear = 1; st.gearCmd = 1; st.onGround = false
            st.paused = true                                  // wait for shaders to compile, so the touchdown is seen in real time
            DispatchQueue.main.asyncAfter(deadline: .now() + 5) { st.paused = false }
        }
        let frame = NSRect(x: 0, y: 0, width: 1600, height: 1000)
        window = NSWindow(contentRect: frame, styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView], backing: .buffered, defer: false)
        window.title = "MANTIS"
        window.titlebarAppearsTransparent = true
        window.collectionBehavior = [.fullScreenPrimary]
        let rs = Double(ProcessInfo.processInfo.environment["MANTIS_RENDER_SCALE"] ?? "") ?? 0.6
        if let y = ProcessInfo.processInfo.environment["MANTIS_CAM_YAW"].flatMap(Float.init) {      // debug: start in orbit cam at this yaw
            game.rig.mode = 1; game.rig.yaw = y; game.rig.pitch = Float(ProcessInfo.processInfo.environment["MANTIS_CAM_PITCH"] ?? "") ?? 0.05
        }
        let view = RenderView(frame: frame, scene: game.scene, pointOfView: game.rig.node, delegate: game, scale: rs)
        view.input = game.input
        view.autoresizingMask = [.width, .height]
        let host = PassThroughHost(rootView: HUDView(m: game.hud))
        host.frame = frame; host.autoresizingMask = [.width, .height]
        let menu = MenuHost(rootView: MenuView(m: game.hud))
        menu.model = game.hud; menu.frame = frame; menu.autoresizingMask = [.width, .height]
        game.input?.onPadChange = { [weak self] k in self?.game.hud.pad = k.rawValue }
        game.hud.onFocus = { [weak self] i in self?.game.input?.enqueue(.focus(i)) }
        game.hud.onPick = { [weak self, weak view] i in
            self?.game.input?.enqueue(.pick(i))
            if let v = view { self?.window.makeFirstResponder(v) }
        }
        let container = NSView(frame: frame)
        container.addSubview(view); container.addSubview(host); container.addSubview(menu)
        if ProcessInfo.processInfo.environment["MANTIS_START"] == "display" { game.startDisplay() }
        else if ProcessInfo.processInfo.environment["MANTIS_DEMO"] == nil { game.enterMenu() }
        window.contentView = container
        window.center()
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(view)
        NSApp.activate(ignoringOtherApps: true)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }
}

// MARK: - headless snapshot mode (verification + stills)
//   MantisSim --snapshot out.png [--scenario ground|air|gear|release|landing|takeoff] [--cam 0..4] [--yaw r] [--pitch r] [--dist m]
//             [--seconds s] [--size 1600x900] [--gear f] [--bay] [--releases n] [--release-at s-before-end]

func runSnapshot(_ args: [String]) {
    func arg(_ k: String) -> String? { args.firstIndex(of: k).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    let out = arg("--snapshot")!
    let scenario = arg("--scenario") ?? "ground"
    let seconds = Float(arg("--seconds") ?? "1") ?? 1
    let wh = (arg("--size") ?? "1600x900").split(separator: "x").compactMap { Double($0) }
    do {
        let t0 = Date()
        Vegetation.synchronous = true
        let game = try Game(interactive: false)
        print("scene built in \(String(format: "%.2f", Date().timeIntervalSince(t0))) s")
        let st = game.st
        switch scenario {
        case "air", "gear", "release":
            st.pos = Terrain.rw(Terrain.rwLen + 3500, 0, up: 700); st.vel = Terrain.rwDir * 135; st.throttle = 0.62; st.park = false
            st.gear = scenario == "gear" ? 0.5 : 0; st.gearCmd = st.gear; st.flapCmd = 0; st.flaps = 0; st.onGround = false
        case "takeoff":
            st.park = false; st.throttle = 1
        case "landing":                 // wheels stopped, ~2 m above the runway, sinking: touchdown after ~0.6 s
            st.pos = Terrain.rw(600, 0, up: 3.5); st.vel = Terrain.rwDir * 62 + SIMD3(0, -2.3, 0); st.throttle = 0.15; st.park = false
            st.q = simd_quatf(angle: -Terrain.rwHeading, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: 4 * DEG, axis: SIMD3(1, 0, 0))
            st.gear = 1; st.gearCmd = 1; st.onGround = false
        default: break
        }
        if let g = arg("--gear"), let gv = Float(g) { st.gear = gv; st.gearCmd = gv }
        if let at = arg("--at") {      // x,z,altitude-above-ground[,heading-deg]
            let v = at.split(separator: ",").compactMap { Float($0) }
            let hd = (v.count > 3 ? v[3] : 0) * DEG
            st.pos = SIMD3(v[0], Terrain.surface(v[0], v[1]) + v[2], v[1]); st.vel = SIMD3(sin(hd), 0, -cos(hd)) * 125
            st.q = simd_quatf(angle: -hd, axis: SIMD3(0, 1, 0)); st.gear = 0; st.gearCmd = 0; st.onGround = false; st.throttle = 0.6; st.park = false
        }
        game.rig.mode = Int(arg("--cam") ?? "0") ?? 0
        if let y = arg("--yaw") { game.rig.yaw = Float(y) ?? 0 }
        if let p = arg("--pitch") { game.rig.pitch = Float(p) ?? 0.16 }
        if let d = arg("--dist") { game.rig.dist = Float(d) ?? 22 }
        game.rig.lastLook = 0
        let fps: Float = 30
        var released = false
        if args.contains("--bay") { game.aircraft.bayForce = true }          // hold the weapons bay doors open
        let nRel = Int(arg("--releases") ?? "2") ?? 2
        let relAt = Float(arg("--release-at") ?? "3") ?? 3
        for i in 0..<Int(seconds * fps) {
            if scenario == "release" && !released && Float(i) / fps > seconds - relAt {
                released = true
                for _ in 0..<nRel { game.perform(.release) }
            }
            if scenario == "gear" { st.gearCmd = st.gear }    // freeze the gear where requested
            game.tick(dt: 1 / fps, now: Double(i) / Double(fps))
            game.rig.lastLook = 0
        }
        let r = SCNRenderer(device: MTLCreateSystemDefaultDevice(), options: nil)
        r.scene = game.scene
        r.pointOfView = game.rig.node
        _ = r.snapshot(atTime: 0, with: CGSize(width: wh[0], height: wh[1]), antialiasingMode: .multisampling4X)   // warm-up (shader compile)
        let img = r.snapshot(atTime: Double(seconds), with: CGSize(width: wh[0], height: wh[1]), antialiasingMode: .multisampling4X)
        guard let tiff = img.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff), let png = rep.representation(using: .png, properties: [:]) else { print("encode failed"); exit(1) }
        try png.write(to: URL(fileURLWithPath: out))
        print("wrote \(out)  pos=\(st.pos) kias=\(Int(st.kias)) onGround=\(st.onGround) crashed=\(st.crashed) total \(String(format: "%.2f", Date().timeIntervalSince(t0))) s")
        exit(0)
    } catch { print("error: \(error)"); exit(1) }
}

// MARK: - headless benchmark: fly the take-off valley and time frames at the app's internal resolution
//   MantisSim --bench [--size 1814x1134] [--frames 400]

func runBench(_ args: [String]) {
    func arg(_ k: String) -> String? { args.firstIndex(of: k).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
    let wh = (arg("--size") ?? "1814x1134").split(separator: "x").compactMap { Int($0) }
    let frames = Int(arg("--frames") ?? "400") ?? 400
    do {
        let game = try Game(interactive: false)
        let st = game.st
        st.pos = Terrain.rw(-800, 0, up: 250); st.vel = Terrain.rwDir * 125; st.throttle = 0.6; st.park = false
        st.gear = 0; st.gearCmd = 0; st.flapCmd = 0; st.flaps = 0; st.onGround = false
        if let at = arg("--at") {
            let v = at.split(separator: ",").compactMap { Float($0) }
            let hd = (v.count > 3 ? v[3] : 0) * DEG
            st.pos = SIMD3(v[0], Terrain.surface(v[0], v[1]) + v[2], v[1]); st.vel = SIMD3(sin(hd), 0, -cos(hd)) * 125
            st.q = simd_quatf(angle: -hd, axis: SIMD3(0, 1, 0))
        }
        let dev = GPUTex.device
        let r = SCNRenderer(device: dev, options: nil)
        r.scene = game.scene; r.pointOfView = game.rig.node
        let cd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: wh[0], height: wh[1], mipmapped: false)
        cd.usage = [.renderTarget, .shaderRead]; cd.storageMode = .private
        let color = dev.makeTexture(descriptor: cd)!
        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float_stencil8, width: wh[0], height: wh[1], mipmapped: false)
        dd.usage = [.renderTarget]; dd.storageMode = .private
        let depth = dev.makeTexture(descriptor: dd)!
        var cpu = [Double](), gpu = [Double](), tick = [Double]()
        for i in 0..<(frames + 150) {
            let t = Double(i) / 60
            let a = CACurrentMediaTime()
            game.tick(dt: 1 / 60, now: t)
            let b = CACurrentMediaTime()
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = color; pass.colorAttachments[0].loadAction = .clear; pass.colorAttachments[0].storeAction = .store
            pass.depthAttachment.texture = depth; pass.depthAttachment.loadAction = .clear; pass.depthAttachment.storeAction = .dontCare; pass.depthAttachment.clearDepth = 1
            pass.stencilAttachment.texture = depth; pass.stencilAttachment.loadAction = .clear; pass.stencilAttachment.storeAction = .dontCare
            let cb = GPUTex.queue.makeCommandBuffer()!
            r.render(atTime: t, viewport: CGRect(x: 0, y: 0, width: wh[0], height: wh[1]), commandBuffer: cb, passDescriptor: pass)
            cb.commit(); cb.waitUntilCompleted()
            let c = CACurrentMediaTime()
            if i >= 150 { tick.append(b - a); cpu.append(c - a); gpu.append(cb.gpuEndTime - cb.gpuStartTime) }
        }
        func stat(_ v: [Double]) -> String { let s = v.sorted(); return String(format: "avg %.2f  p50 %.2f  p95 %.2f  max %.2f ms", v.reduce(0, +) / Double(v.count) * 1000, s[s.count / 2] * 1000, s[Int(Double(s.count) * 0.95)] * 1000, s.last! * 1000) }
        print("bench \(wh[0])x\(wh[1]), \(frames) frames, trees \(game.world.scenery.vegetation.treeCount)")
        print("  frame (cpu+gpu, serial): \(stat(cpu))   → \(String(format: "%.0f", Double(cpu.count) / cpu.reduce(0, +))) fps")
        print("  gpu:   \(stat(gpu))")
        print("  tick:  \(stat(tick))")
        exit(0)
    } catch { print("error: \(error)"); exit(1) }
}

func runFDMTest(_ direct: Bool) {
    // headless handling check: trimmed cruise, then stick steps; prints the responses
    Terrain.build()
    let fm = FlightModel(), st = SimState()
    fm.gearContacts = []
    func reset() {
        st.reset(); st.pos = SIMD3(0, 5000, -3000); st.vel = SIMD3(0, 0, -130); st.gear = 0; st.gearCmd = 0
        st.flapCmd = 0; st.flaps = 0; st.throttle = 0.55; st.park = false; st.onGround = false; st.sas = !direct
        st.q = simd_quatf(angle: 2.2 * DEG, axis: SIMD3(1, 0, 0))
        st.vel = st.q.act(SIMD3(0, 0, -130)) * 1
        st.vel = SIMD3(0, 0, -130)
    }
    let dt: Float = 1 / 240
    func run(_ secs: Float, pitch: Float = 0, roll: Float = 0, log: String = "", every: Float = 0.5) {
        var t: Float = 0, next: Float = 0
        while t < secs {
            fm.applyInput(st, PilotInput(roll: roll, pitch: pitch), dt: dt); fm.step(st, dt: dt); t += dt
            if !log.isEmpty && t >= next {
                let e = st.fwd, pitchDeg = asinf(e.y) / DEG
                let bank = atan2f(-simd_dot(st.up, simd_normalize(simd_cross(e, SIMD3(0, 1, 0)))), simd_dot(st.up, SIMD3(0, 1, 0))) / DEG
                let qb = simd_dot(st.w, st.right) / DEG, pb = simd_dot(st.w, st.fwd) / DEG
                print(String(format: "%@ t=%4.1f kt=%3.0f alt=%5.0f pitch=%6.1f bank=%6.1f q=%6.1f°/s p=%6.1f°/s aoa=%5.1f beta=%5.2f g=%4.2f de=%5.2f", log, t, st.kias, st.pos.y, pitchDeg, bank, qb, pb, st.alpha / DEG, st.beta / DEG, st.g, st.de))
                next += every
            }
        }
    }
    print("== \(direct ? "DIRECT" : "AUGMENTED")")
    reset(); run(8); run(6, log: "hands-off", every: 1.5)
    reset(); run(8); run(2.5, pitch: 0.5, log: "pull 50%", every: 0.25); run(4, log: "release", every: 0.5)
    reset(); run(8); run(1.5, roll: 1, log: "roll full", every: 0.25); run(4, log: "neutral", every: 1)
    reset(); run(8); run(2, pitch: 1, log: "full pull", every: 0.25)
    exit(0)
}

let args = CommandLine.arguments
if args.contains("--fdmtest") { runFDMTest(args.contains("--direct")) }
if args.contains("--perf-test") { runPerfTest() }
if args.contains("--film") { runFilm(args) }
if args.contains("--display-test") { runDisplayTest(args) }
if args.contains("--bench") {
    _ = NSApplication.shared
    runBench(args)
} else if args.contains("--snapshot") {
    _ = NSApplication.shared
    runSnapshot(args)
} else {
    let app = NSApplication.shared
    let delegate = AppDelegate()
    app.delegate = delegate
    app.setActivationPolicy(.regular)
    app.run()
}

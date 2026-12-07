import Foundation
import SceneKit
import simd

// MARK: - Autopilot (shared by the film and display mode)
// Commands bank, flight-path angle and throttle through the same stick inputs a pilot would use
// (the flight-control augmentation then flies the airframe).

struct Autopilot {
    var bank: Float = 0, gamma: Float = 0, pull: Float = 0, rollRate: Float? = nil, throttle: Float = 1
    var ground = true
    mutating func input(_ st: SimState) -> PilotInput {
        var inp = PilotInput()
        inp.throttleAbsolute = throttle
        let fwd = st.fwd, Y = SIMD3<Float>(0, 1, 0)
        let rightH = simd_normalize(simd_cross(fwd, Y))
        let phi = atan2f(simd_dot(st.up, rightH), simd_dot(st.up, Y))               // + = right wing down
        let pitch = asinf(clampf(fwd.y, -1, 1))
        let V = simd_length(st.vel)
        let gam = V > 5 ? asinf(clampf(st.vel.y / V, -1, 1)) : 0
        if ground {
            inp.pitch = V > 66 ? clampf((9 * DEG - pitch) * 4, -1, 1) : 0
            inp.roll = clampf(-phi * 3, -1, 1)
            return inp
        }
        if let r = rollRate { inp.roll = r; inp.pitch = 0.06; return inp }          // aileron roll: stick held over, pitch neutral
        inp.roll = clampf((bank - phi) * 2.2, -1, 1)
        let level = cosf(phi)
        inp.pitch = clampf(((gamma - gam) * 3.0) * max(level, 0.2) + (1 / max(level, 0.3) - 1) * 0.42 + pull, -1, 1)
        return inp
    }
}

@inline(__always) func bankAngle(_ st: SimState) -> Float {
    let Y = SIMD3<Float>(0, 1, 0), rightH = simd_normalize(simd_cross(st.fwd, Y))
    return atan2f(simd_dot(st.up, rightH), simd_dot(st.up, Y))
}
@inline(__always) func wrapPi(_ a: Float) -> Float { var x = a; while x > .pi { x -= 2 * .pi }; while x < -.pi { x += 2 * .pi }; return x }

// MARK: - Display mode: the jet flies itself, for as long as the app runs
//
// Cycle: rolling take-off from runway 28 → gear up → it follows the valley floor (a path traced through the terrain at start-up)
// out over Lake Brienz and back, turning round over the widest ground, with aileron rolls and two weapon salvos (pylons, then the
// bay) on the straight legs → after a few minutes (or a crash) it fades to black and starts again, re-armed.
// The camera cuts between chase, alongside, belly, wide, orbit and fly-by shots, timed to what the jet is doing.

final class ShowcaseDirector {
    enum Shot { case runway, behind, alongside, belly, wide, chase, turnChase, orbit, flyby }
    private(set) var fade: Float = 1                          // 1 = black
    private var t: Float = 0, cycleLen: Float = 230
    private var ap = Autopilot()
    private var path: [SIMD3<Float>] = []                       // valley floor: x, ground height, z
    private var wp = 1, dirSign = 1, turnSide: Float = 0
    private var shot: Shot = .runway, shotT: Float = 0, shotLen: Float = 3.6
    private var shotP = SIMD3<Float>.zero, shotV = SIMD3<Float>.zero, orbitA: Float = 0
    private var rollUntil: Float = -1, rollDir: Float = 1
    private var schedule: [(Float, String)] = []
    private var resetAt: Float? = nil
    private var pendingRel: [Float] = []
    private var rng = SystemRandomNumberGenerator()
    private(set) var cycles = 0

    init() { buildPath() }

    /// trace the valley floor west from the runway: each step picks the lowest ground within ±40° of the current direction
    private func buildPath() {
        var p = Terrain.rw(Terrain.rwLen * 0.5, 0)
        var dir = Terrain.rwDir
        path = [SIMD3(p.x, Terrain.surface(p.x, p.z), p.z)]
        for _ in 0..<26 {
            var best: (Float, SIMD3<Float>, SIMD3<Float>)? = nil
            for k in -8...8 {
                let a = Float(k) * 5 * DEG
                let d = simd_normalize(simd_quatf(angle: a, axis: SIMD3(0, 1, 0)).act(dir))
                var hmax: Float = -1e9
                for s in stride(from: Float(150), through: 900, by: 150) { let q = p + d * s; hmax = max(hmax, Terrain.surface(q.x, q.z)) }
                let cost = hmax + abs(a) * 60
                if best == nil || cost < best!.0 { best = (cost, d, p + d * 700) }
            }
            dir = best!.1; p = best!.2
            path.append(SIMD3(p.x, Terrain.surface(p.x, p.z), p.z))
        }
        // trim the far end where the valley stops being low (keep it to the lake / plain)
        let floor0 = path[0].y
        if let cut = path.firstIndex(where: { $0.y > floor0 + 250 }), cut > 6 { path = Array(path[..<cut]) }
    }

    func begin(_ g: Game) {
        t = 0; resetAt = nil; pendingRel = []                   // before reset(): it runs a zero-length frame through preStep
        g.reset()
        let st = g.st
        st.pos = Terrain.rw(420, 0, up: 1.43); st.q = Terrain.startQ; st.vel = Terrain.rwDir * 50
        st.park = false; st.throttle = 1; st.gear = 1; st.gearCmd = 1; st.flapCmd = 1; st.flaps = 0.5; st.onGround = true
        for u in g.aircraft.gear { u.spin = 50 / u.radius; u.contactPrev = true }
        ap = Autopilot()
        t = 0; wp = 1; dirSign = 1; turnSide = 0; rollUntil = -1; resetAt = nil; pendingRel = []
        cycleLen = Float.random(in: 200...260, using: &rng)
        // weapon salvos and rolls at loosely random times on the cruise (deferred until the wings are level)
        let r1 = Float.random(in: 55...75, using: &rng), r2 = r1 + Float.random(in: 55...75, using: &rng)
        schedule = [(Float.random(in: 32...45, using: &rng), "roll"), (r1, "pylons"), ((r1 + r2) / 2, "roll"), (r2, "bay"),
                    (r2 + Float.random(in: 25...40, using: &rng), "roll")].sorted { $0.0 < $1.0 }
        setShot(.runway, 3.6, g)
        cycles += 1
    }

    private func setShot(_ s: Shot, _ len: Float, _ g: Game) {
        shot = s; shotT = 0; shotLen = len; shotP = g.st.pos; shotV = g.st.vel
        orbitA = Float.random(in: 0...(2 * .pi), using: &rng)
    }

    private func nextCruiseShot(_ g: Game) {
        let turning = abs(bankAngle(g.st)) > 35 * DEG
        let pool: [Shot] = turning ? [.turnChase, .orbit, .chase, .wide] : [.chase, .alongside, .orbit, .wide, .flyby, .belly, .turnChase]
        var s = pool.randomElement(using: &rng)!
        if s == shot { s = pool[(pool.firstIndex(of: s)! + 1) % pool.count] }
        setShot(s, Float.random(in: 5...8, using: &rng), g)
    }

    /// before the physics step: autopilot, navigation, events
    func preStep(_ g: Game, dt: Float) {
        guard dt > 0 else { return }
        let st = g.st
        t += dt
        // fades and restarts
        if let r = resetAt {
            fade = min(1, fade + dt / 0.9)
            if t >= r { begin(g); return }
        } else {
            fade = max(0, fade - dt / 1.2)
            if t > cycleLen || (st.crashed && st.crashT > 2.2) { resetAt = t + 0.9 }
        }
        if st.crashed { return }
        let V = simd_length(st.vel), P = st.pos
        // take-off
        if ap.ground && !st.onGround && t > 2 { ap.ground = false; ap.gamma = 9 * DEG }
        if t > 5.6 { st.gearCmd = 0 }
        if t > 7.5 { st.flapCmd = 0 }
        if t > 11 {
            // ---- navigate the valley path
            var tgt = path[wp]
            let dW = simd_distance(SIMD2(tgt.x, tgt.z), SIMD2(P.x, P.z))
            let behind = abs(wrapPi(atan2f(tgt.x - P.x, -(tgt.z - P.z)) - atan2f(st.vel.x, -st.vel.z))) > 1.75
            if dW < 900 || (dW < 2600 && behind && turnSide == 0) {   // reached, or passed it (never orbit a waypoint)
                wp += dirSign
                if wp < 0 || wp >= path.count {                     // end of the valley: turn round over the lower side
                    dirSign = -dirSign; wp = max(0, min(path.count - 1, wp + 2 * dirSign))
                    let vH = simd_normalize(SIMD3(st.vel.x, 0, st.vel.z)), side = simd_cross(vH, SIMD3(0, 1, 0))
                    var hR: Float = 0, hL: Float = 0
                    for s in [Float(400), 800, 1200] { let a = P + side * s, b = P - side * s; hR += Terrain.surface(a.x, a.z); hL += Terrain.surface(b.x, b.z) }
                    turnSide = hR < hL ? 1 : -1
                }
                tgt = path[wp]
            }
            let d = SIMD2(tgt.x - P.x, tgt.z - P.z)
            let want = atan2f(d.x, -d.y), have = atan2f(st.vel.x, -st.vel.z)
            var err = wrapPi(want - have)
            if turnSide != 0 { if abs(err) > 0.6 { err = turnSide * abs(err) } else { turnSide = 0 } }
            ap.bank = clampf(err * 1.7, -64 * DEG, 64 * DEG)
            // ---- altitude: ~380 m over the valley floor, never closer than 240 m to the ground ahead
            let floorY = max(path[max(0, min(path.count - 1, wp))].y, path[0].y)
            var gam = clampf((floorY + 400 - P.y) * 0.006, -7 * DEG, 9 * DEG)
            let vH = SIMD3(st.vel.x, 0, st.vel.z)
            for k: Float in [1, 2, 3.5, 5, 7, 10] {
                let q = P + vH * k, need = Terrain.surface(q.x, q.z) + 240
                if need > P.y { gam = max(gam, atanf((need - P.y) / max(V * k, 1))) }
            }
            ap.gamma = min(gam, 22 * DEG)
            ap.pull = 0
            ap.throttle = clampf(0.5 + (120 - V) * 0.04, 0.0, 1)
            // ---- events on the straight legs
            if let e = schedule.first, t >= e.0, abs(bankAngle(st)) < 14 * DEG, rollUntil < t {
                let agl = P.y - Terrain.surface(P.x, P.z)
                switch e.1 {
                case "roll" where agl > 220:
                    rollUntil = t + 3.95; rollDir = Bool.random(using: &rng) ? 1 : -1
                    setShot(.flyby, 4.6, g); schedule.removeFirst()
                case "roll": schedule[0].0 += 6                       // too low: try again shortly
                case "pylons":
                    pendingRel = (0..<4).map { t + Float($0) * 0.6 }
                    setShot(.belly, 5.5, g); schedule.removeFirst()
                case "bay":
                    g.perform(.release); g.perform(.release)
                    setShot(.belly, 4.2, g); schedule.removeFirst()
                default: schedule.removeFirst()
                }
            }
            while let r = pendingRel.first, t >= r { g.perform(.release); pendingRel.removeFirst() }
            if rollUntil > t { ap.rollRate = rollDir } else { ap.rollRate = nil }
        }
        g.fm.applyInput(st, ap.input(st), dt: dt)
    }

    /// after the rig has placed its own camera: replace it with this shot
    func camera(_ g: Game, dt: Float) {
        let st = g.st, rig = g.rig
        shotT += dt
        // the take-off sequence is fixed; afterwards shots run their length and the next is picked to suit the moment
        if t < 3.6 { if shot != .runway { setShot(.runway, 3.6, g) } }
        else if t < 8 { if shot != .behind { setShot(.behind, 4.4, g) } }
        else if t < 12.4 { if shot != .alongside { setShot(.alongside, 4.4, g) } }
        else if shotT > shotLen {
            if shot == .belly && g.aircraft.storesLeft < 6 && shotLen < 6 { setShot(.wide, 3.5, g) } else { nextCruiseShot(g) }
        }
        let P = st.pos, fwd = st.fwd, up = st.up, right = st.right, Y = SIMD3<Float>(0, 1, 0)
        let fwdH = simd_normalize(SIMD3(fwd.x, 0.0001, fwd.z)), rightH = simd_normalize(simd_cross(fwdH, Y))
        func body(_ x: Float, _ y: Float, _ z: Float) -> SIMD3<Float> { P + right * x + up * y - fwd * z }
        let u = clampf(shotT / max(shotLen, 0.1), 0, 1)
        var pos = P, look = P, fov: Float = 50, dof = false, camUp = Y
        switch shot {
        case .runway:
            pos = Terrain.rw(420 + 190, -28, up: 1.7); look = P + Y * 0.6
            fov = clampf(1300 / simd_distance(pos, P), 9, 55); dof = true
        case .behind:
            let back: SIMD3<Float> = fwdH * (16 + 6 * u), lift: SIMD3<Float> = Y * (1.2 + 3 * u)
            pos = P - back + lift - rightH * 3; look = P + fwdH * 6; fov = 48
        case .alongside:
            pos = body(-7.5, -1.6, -2.5 + 6 * u); look = body(0, -0.3, 0.4); fov = 42; camUp = up
        case .belly:
            pos = body(6.5 - 2 * u, -6.0, 2.5 - 3 * u); look = body(0, -1.2, 0.3); fov = 46; camUp = up
        case .wide:
            let back: SIMD3<Float> = fwdH * (22 + 6 * u), ahead: SIMD3<Float> = fwdH * (30 + 50 * u)
            pos = P - back + Y * 3.5 - rightH * 9; look = P + ahead - Y * 2; fov = 50
        case .chase:
            let vd: SIMD3<Float> = simd_normalize(st.vel)
            pos = P - vd * (17 - 3 * u) + Y * 3 + rightH * 2.5; look = P + vd * 8; fov = 50
        case .turnChase:
            let vd: SIMD3<Float> = simd_normalize(st.vel)
            let lift: SIMD3<Float> = simd_normalize(up + Y * 1.5) * 4.5             // above the jet, but keep the horizon in view
            pos = P - vd * 15 + lift; look = P + vd * 10; fov = 50
        case .orbit:
            let a = orbitA + shotT * 0.32, e: Float = 0.12 + 0.1 * sinf(shotT * 0.4)
            let off: SIMD3<Float> = SIMD3(sinf(a) * cosf(e), sinf(e), cosf(a) * cosf(e)) * 17
            pos = P + off; look = P; fov = 46
        case .flyby:
            let vH: SIMD3<Float> = simd_normalize(SIMD3<Float>(shotV.x, 0, shotV.z))
            let side: SIMD3<Float> = simd_normalize(simd_cross(vH, Y))
            let ahead: SIMD3<Float> = SIMD3<Float>(shotV.x, 0, shotV.z) * Float(2.3)
            pos = shotP + ahead + Y * (shotV.y * 1.1) + side * 16; look = P
            fov = clampf(1000 / simd_distance(pos, P), 5, 50); dof = true
        }
        pos.y = max(pos.y, Terrain.surface(pos.x, pos.z) + 1.2)
        rig.node.simdPosition = pos
        rig.node.simdLook(at: look, up: camUp, localFront: SIMD3(0, 0, -1))
        rig.cam.fieldOfView = CGFloat(fov)
        rig.cam.wantsDepthOfField = dof
        if dof { rig.cam.focusDistance = CGFloat(simd_distance(pos, P)); rig.cam.fStop = 4; rig.cam.focalBlurSampleCount = 10 }
        g.world.dome.node.simdPosition = pos
    }

    var pathPoints: Int { path.count }
    var debugNav: String { String(format: "wp %d/%d dir %d  floor %.0f  tgt %.0f,%.0f", wp, path.count, dirSign, path[max(0, min(path.count - 1, wp))].y,
                                  path[max(0, min(path.count - 1, wp))].x, path[max(0, min(path.count - 1, wp))].z) }
}

// MARK: - headless soak test of display mode:  MantisSim --display-test [minutes]
func runDisplayTest(_ args: [String]) {
    let minutes = Float(args.firstIndex(of: "--display-test").flatMap { $0 + 1 < args.count ? Float(args[$0 + 1]) : nil } ?? 20) ?? 20
    do {
        Vegetation.synchronous = true
        let g = try Game(interactive: false)
        g.enterMenu()
        print("valley path: \(g.director.pathPoints) points")
        let dt: Float = 1 / 30
        var minAGL: Float = 1e9, crashes = 0, wasCrashed = false, releases = 0, lastStores = 6, lastCycle = g.director.cycles
        var segMin: Float = 1e9
        for f in 0..<Int(minutes * 60 / dt) {
            g.tick(dt: dt, now: Double(Float(f) * dt))
            let st = g.st
            let agl = st.pos.y - Terrain.surface(st.pos.x, st.pos.z)
            if !st.onGround && st.gear < 0.5 { minAGL = min(minAGL, agl); segMin = min(segMin, agl) }
            if st.crashed && !wasCrashed { crashes += 1; print(String(format: "  CRASH at %.0f s  pos %.0f %.0f  agl %.0f", Float(f) * dt, st.pos.x, st.pos.z, agl)) }
            wasCrashed = st.crashed
            let sl = g.aircraft.storesLeft
            if sl < lastStores { releases += lastStores - sl }
            lastStores = sl
            if g.director.cycles != lastCycle { lastCycle = g.director.cycles; lastStores = 6 }
            if f % Int(30 / dt) == 0 {
                print(String(format: "t %5.0f s  cycle %d  V %4.0f  agl %5.0f (min %4.0f)  bank %5.0f  stores %d  crashes %d  pos %.0f,%.0f y %.0f  ", Float(f) * dt, g.director.cycles,
                             simd_length(st.vel), agl, segMin, bankAngle(st) / DEG, sl, crashes, st.pos.x, st.pos.z, st.pos.y) + g.director.debugNav)
                segMin = 1e9
            }
        }
        print(String(format: "done: %.0f min, %d cycles, %d releases, %d crashes, lowest cruise AGL %.0f m", minutes, g.director.cycles, releases, crashes, minAGL))
        exit(0)
    } catch { print("error: \(error)"); exit(1) }
}

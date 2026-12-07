import Foundation
import simd

/// Pilot commands for one frame (already smoothed / combined from controller + keyboard).
struct PilotInput {
    var roll: Float = 0, pitch: Float = 0, yaw: Float = 0          // -1..1 targets
    var throttleRate: Float = 0                                   // -1..1 (per second scale)
    var throttleAbsolute: Float? = nil
    var brake: Float = 0                                          // 0..1
    var trimRate: Float = 0
}

final class SimState {
    var pos = Terrain.startPos
    var vel = SIMD3<Float>.zero
    var q = Terrain.startQ
    var w = SIMD3<Float>.zero
    var throttle: Float = 0, park = true, gear: Float = 1, gearCmd: Float = 1, flaps: Float = 0, flapCmd = 1
    var trim: Float = 0.012, brake: Float = 0
    var ail: Float = 0, ele: Float = 0, rud: Float = 0       // pilot (slewed stick)
    var da: Float = 0, de: Float = 0, dr: Float = 0          // actual surface deflections after flight control augmentation
    var sas = true, pitchInt: Float = 0, yawHP: Float = 0
    var crashed = false, crashT: Float = 0, paused = false
    var g: Float = 1, alpha: Float = 0, beta: Float = 0, onGround = true, time: Float = 0
    var touchdownImpulse: Float = 0          // for haptics: vertical speed at the moment of a touchdown
    var events: [String] = []                // one-shot events for haptics / audio ("gearLock", "touchdown", "release", "crash")

    func reset() {
        pos = Terrain.startPos; vel = .zero; q = Terrain.startQ; w = .zero
        throttle = 0; park = true; gear = 1; gearCmd = 1; flaps = 0; flapCmd = 1; trim = 0.012; brake = 0
        ail = 0; ele = 0; rud = 0; da = 0; de = 0; dr = 0; pitchInt = 0; yawHP = 0; crashed = false; crashT = 0; g = 1; onGround = true
    }
    var fwd: SIMD3<Float> { q.act(SIMD3(0, 0, -1)) }
    var up: SIMD3<Float> { q.act(SIMD3(0, 1, 0)) }
    var right: SIMD3<Float> { q.act(SIMD3(1, 0, 0)) }
    var kias: Float { simd_length(vel) * sqrtf(FlightModel.rho(pos.y) / 1.225) * KT }
}

final class FlightModel {
    let mass0: Float = 4500, S: Float = 18.7, b: Float = 11.69, c: Float = 1.62, Tmax: Float = 37000
    let I = SIMD3<Float>(7000, 22000, 27000)               // roll, pitch, yaw (kg m²)
    // stability derivatives (per rad; rates non-dimensionalised as p·b/2V, q·c/2V, r·b/2V)
    let CmA: Float = -0.354, Cmq: Float = -6.562
    let ClB: Float = -0.159, Clp: Float = -0.574, Clr: Float = 0.125
    let CnB: Float = 0.049, Cnr: Float = -0.568, Cnp: Float = 0.011
    let CYB: Float = -0.9
    // control derivatives (per unit command)
    let CmDe: Float = 0.20, ClDa: Float = 0.085, CnDr: Float = 0.045, CnDa: Float = -0.008
    let CLa: Float = 4.05, CL0: Float = 0.12, aStall: Float = 15 * DEG, CD0: Float = 0.021, e: Float = 0.8
    var mass: Float = 4500
    var AR: Float { b * b / S }
    let flapStages: [Float] = [0, 0.5, 1]
    var gearContacts: [(SIMD3<Float>, Bool)] = []        // (contact point in body frame, isNose)
    var hull: [SIMD3<Float>] = []

    static func rho(_ h: Float) -> Float { 1.225 * expf(-max(h, 0) / 8500) }

    func liftCoef(_ a: Float, _ flapCL: Float) -> Float {
        let lin = CL0 + flapCL + CLa * a
        let plate = 1.15 * sinf(2 * a)
        let s = smoothf(aStall, aStall + 8 * DEG, abs(a))
        let capped = (lin < 0 ? -1 : 1) * min(abs(lin), CL0 + flapCL + CLa * aStall)
        return lerpf(capped, plate, s)
    }

    func applyInput(_ st: SimState, _ inp: PilotInput, dt: Float) {
        let rate: Float = 3.2
        func slew(_ v: Float, _ t: Float) -> Float { clampf(v + clampf(clampf(t, -1, 1) - v, -rate * dt, rate * dt), -1, 1) }
        st.ail = slew(st.ail, inp.roll); st.ele = slew(st.ele, inp.pitch); st.rud = slew(st.rud, inp.yaw)
        if let a = inp.throttleAbsolute { st.throttle = clampf(a, 0, 1) }
        st.throttle = clampf(st.throttle + inp.throttleRate * 0.45 * dt, 0, 1)
        st.trim = clampf(st.trim + inp.trimRate * 0.04 * dt, -0.15, 0.2)
        if st.throttle > 0.12 { st.park = false }
        st.brake = st.park ? 1 : inp.brake
    }

    func step(_ st: SimState, dt: Float) {
        st.time += dt
        let prevGear = st.gear
        st.gear = clampf(st.gear + (st.gearCmd > st.gear ? 1 : (st.gearCmd < st.gear ? -1 : 0)) * dt / 6, 0, 1)
        if prevGear <= GEAR_SWING.1 && st.gear > GEAR_SWING.1 { st.events.append("gearLock") }
        if prevGear > GEAR_SWING.0 && st.gear <= GEAR_SWING.0 { st.events.append("gearUp") }
        let flapT = flapStages[st.flapCmd]
        st.flaps = clampf(st.flaps + clampf(flapT - st.flaps, -dt / 3, dt / 3), 0, 1)

        let fwd = st.fwd, up = st.up, right = st.right
        let V = simd_length(st.vel), h = st.pos.y, r = FlightModel.rho(h)
        let qd = 0.5 * r * V * V, Mach = V / 340
        var F = SIMD3<Float>(0, -mass * 9.81, 0), Tq = SIMD3<Float>.zero

        let thrust = Tmax * (0.035 + 0.965 * st.throttle) * powf(r / 1.225, 0.75) * (1 - 0.32 * min(Mach, 1))
        F += fwd * thrust

        var alpha: Float = 0, beta: Float = 0
        if V > 0.5 {
            let u = simd_dot(st.vel, fwd), wv = -simd_dot(st.vel, up), sv = simd_dot(st.vel, right)
            alpha = u >= 0 ? atan2f(wv, max(u, 0.01)) : atan2f(wv, u)
            beta = asinf(clampf(sv / V, -1, 1))
            let vhat = st.vel / V
            // ground effect: more lift, less induced drag within about one span of the ground
            let hW = max(st.pos.y - Terrain.surface(st.pos.x, st.pos.z) - 0.8, 0.3)
            let k16 = powf(16 * hW / b, 2), phi = k16 / (1 + k16)
            let CL = liftCoef(alpha, 0.42 * st.flaps) * (1 + 0.12 * (1 - phi))
            let CDi = CL * CL / (.pi * e * AR) * phi
            let airbrake: Float = (!st.onGround ? st.brake * 0.03 : 0)
            var CD = CD0 + 0.017 * st.gear + 0.045 * st.flaps * st.flaps + CDi + airbrake
            CD = max(CD, 1.25 * sinf(alpha) * sinf(alpha) + CD0)
            if Mach > 0.78 { CD += 2.2 * (Mach - 0.78) * (Mach - 0.78) }
            let liftDir = simd_normalize(simd_cross(right, vhat))
            F += liftDir * (qd * S * CL) - vhat * (qd * S * CD) + right * (qd * S * CYB * beta)
            let p = simd_dot(st.w, fwd), qq = simd_dot(st.w, right), rr = -simd_dot(st.w, up)
            let Vd = max(V, 12)
            let ph = p * b / (2 * Vd), qh = qq * c / (2 * Vd), rh = rr * b / (2 * Vd)
            let qRef: Float = 0.5 * 1.225 * 105 * 105
            let auth = clampf(qRef / max(qd, 1), 0.22, 1)          // surface authority shrinks at high dynamic pressure
            let stallFade = 1 - 0.55 * smoothf(aStall, aStall + 10 * DEG, abs(alpha))
            augment(st, p: p, q: qq, r: rr, V: V, dt: dt)
            let Cl = ClDa * st.da * min(1, 0.45 + 0.55 * auth) * stallFade + Clp * ph + ClB * beta + Clr * rh
            let Cm = st.trim - 0.08 * st.flaps + CmA * alpha + CmDe * st.de * auth * (st.onGround ? 3.2 : 1) + Cmq * qh
            let Cn = CnB * beta + CnDr * st.dr + Cnr * rh + Cnp * ph + CnDa * st.da
            Tq += fwd * (qd * S * b * Cl) + right * (qd * S * c * Cm) - up * (qd * S * b * Cn)
        }
        st.alpha = alpha; st.beta = beta
        if V <= 0.5 { st.da = st.ail; st.de = st.ele; st.dr = st.rud }

        // landing gear
        let wasGround = st.onGround
        st.onGround = false
        var compress: [Float] = Array(repeating: 0, count: gearContacts.count)
        if st.gear > GEAR_SWING.1 {
            for (i, (cb, nose)) in gearContacts.enumerated() {
                let rc = st.q.act(cb)
                let pw = st.pos + rc
                let pen = Terrain.surface(pw.x, pw.z) - pw.y
                if pen <= 0 { continue }
                st.onGround = true
                let vw = simd_cross(st.w, rc) + st.vel
                // oleo-pneumatic strut: air spring stiffens as it compresses, orifice damping is softer
                // going in than coming out (so a firm landing settles instead of bouncing back into the air)
                let k: Float = nose ? 180000 : 260000, cdmp: Float = nose ? 22000 : 30000
                let x = min(pen, 0.5), prog = 1 + 3 * (x / 0.3) * (x / 0.3)
                let damp = vw.y < 0 ? cdmp : cdmp * 2.2
                let Fn = max(0, k * x * prog - damp * vw.y)
                var wf = simd_normalize(SIMD3(fwd.x, 0, fwd.z))
                if nose { let steer = -st.rud * 0.45 * (1 - smoothf(15, 40, V)); wf = simd_quatf(angle: steer, axis: SIMD3(0, 1, 0)).act(wf) }
                let wl = simd_cross(wf, SIMD3(0, 1, 0))
                let vl = simd_dot(vw, wf), vs = simd_dot(vw, wl)
                var Fl = -0.015 * Fn * clampf(vl / 0.3, -1, 1)
                if st.brake > 0.05 && !nose { Fl = -0.55 * st.brake * Fn * clampf(vl / 0.6, -1, 1) }
                let Fs = -0.85 * Fn * clampf(vs / 0.35, -1, 1)
                let Fw = SIMD3<Float>(0, Fn, 0) + wf * Fl + wl * Fs
                F += Fw; Tq += simd_cross(rc, Fw)
                compress[i] = min(pen, 0.4)
            }
        }
        lastCompress = compress
        if st.onGround && !wasGround { st.touchdownImpulse = -st.vel.y; st.events.append("touchdown") }

        let acc = F / mass
        st.g = simd_dot(acc - SIMD3(0, -9.81, 0), up) / 9.81
        st.vel += acc * dt
        st.pos += st.vel * dt
        // rigid-body rotation (Euler's equations in body axes, incl. gyroscopic coupling)
        // local axes: x = right (pitch), y = up (yaw), z = aft (roll)
        let Il = SIMD3<Float>(I.y, I.z, I.x)
        let wl = st.q.inverse.act(st.w), tl = st.q.inverse.act(Tq)
        let wdot = (tl - simd_cross(wl, Il * wl)) / Il
        st.w = st.q.act(wl + wdot * dt) * (1 - 0.02 * dt)
        let wq = simd_quatf(ix: st.w.x * dt * 0.5, iy: st.w.y * dt * 0.5, iz: st.w.z * dt * 0.5, r: 0) * st.q
        st.q = simd_normalize(simd_quatf(vector: st.q.vector + wq.vector))

        for p in hull {
            let pw = st.q.act(p) + st.pos
            if pw.y < Terrain.surface(pw.x, pw.z) - 0.05 { crash(st); break }
        }
        if st.onGround && st.vel.y < -7 { crash(st) }
    }
    var lastCompress: [Float] = []

    /// Flight control augmentation (like a UAV's fly-by-wire): stick = pitch/roll-rate command with an
    /// integrator (hands-off holds attitude), yaw damper + turn coordination, G-limit. Off → raw surfaces.
    func augment(_ st: SimState, p: Float, q: Float, r: Float, V: Float, dt: Float) {
        guard st.sas && !st.onGround && V > 35 else {
            st.da = st.ail; st.de = st.ele; st.dr = st.rud; st.pitchInt = 0; st.yawHP = 0; return
        }
        let spd = smoothf(35, 70, V)
        // pitch: rate command, G-limited
        var qCmd = st.ele * 0.55 * spd
        if st.g > 7.0 && qCmd > 0 { qCmd *= max(0, 1 - (st.g - 7.0) / 1.5) }
        if st.g < -2.5 && qCmd < 0 { qCmd *= max(0, 1 - (-2.5 - st.g) / 1.0) }
        let aLim = aStall - 2.5 * DEG                                  // AoA limiter keeps it out of the stall
        if st.alpha > aLim - 3 * DEG && qCmd > 0 { qCmd = qCmd * max(0, 1 - (st.alpha - (aLim - 3 * DEG)) / (3 * DEG)) - max(0, st.alpha - aLim) * 2.5 }
        let eq = qCmd - q
        if abs(st.alpha) < aStall { st.pitchInt = clampf(st.pitchInt + eq * dt * 0.9, -0.6, 0.6) }
        st.de = clampf(st.ele * 0.3 + 1.25 * eq + st.pitchInt, -1, 1)
        // roll: rate command
        let pCmd = st.ail * 2.3
        st.da = clampf(st.ail * 0.35 + 0.42 * (pCmd - p), -1, 1)
        // yaw: washed-out yaw-rate damper + sideslip suppression, plus the pilot's rudder
        st.yawHP += (r - st.yawHP) * min(dt / 1.5, 1)
        st.dr = clampf(st.rud + clampf(-0.9 * (r - st.yawHP) + 2.2 * st.beta, -0.5, 0.5), -1, 1)
    }

    func crash(_ st: SimState) {
        if st.crashed { return }
        st.crashed = true; st.crashT = 0; st.events.append("crash")
    }
}

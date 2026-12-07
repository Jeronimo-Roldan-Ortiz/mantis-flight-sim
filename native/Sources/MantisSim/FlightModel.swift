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
    var trim: Float = 0, brake: Float = 0
    var ail: Float = 0, ele: Float = 0, rud: Float = 0       // pilot (slewed stick)
    var da: Float = 0, de: Float = 0, dr: Float = 0          // actual surface deflections after flight control augmentation
    var sas = true, pitchInt: Float = 0, yawHP: Float = 0
    var crashed = false, crashT: Float = 0, paused = false
    var g: Float = 1, alpha: Float = 0, beta: Float = 0, onGround = true, time: Float = 0
    /// engine spool (0 idle … 1 max), lagging the throttle; nil = start spooled to the throttle setting
    var spool: Float? = nil
    /// fuel on board, kg (summed in double precision: one 240 Hz step burns less than a Float can resolve at 600 kg)
    var fuelKg = Double(MantisData.fuel0)
    var fuel: Float { get { Float(fuelKg) } set { fuelKg = Double(newValue) } }
    var thrust: Float = 0, mach: Float = 0
    var aStall: Float = 20 * DEG                             // stall angle of attack now (depends on Mach and flaps)
    var touchdownImpulse: Float = 0          // for haptics: vertical speed at the moment of a touchdown
    var events: [String] = []                // one-shot events for haptics / audio ("gearLock", "touchdown", "release", "crash")

    func reset() {
        pos = Terrain.startPos; vel = .zero; q = Terrain.startQ; w = .zero
        throttle = 0; park = true; gear = 1; gearCmd = 1; flaps = 0; flapCmd = 1; trim = 0; brake = 0
        ail = 0; ele = 0; rud = 0; da = 0; de = 0; dr = 0; pitchInt = 0; yawHP = 0; crashed = false; crashT = 0; g = 1; onGround = true
        spool = nil; fuel = MantisData.fuel0; thrust = 0
    }
    var fwd: SIMD3<Float> { q.act(SIMD3(0, 0, -1)) }
    var up: SIMD3<Float> { q.act(SIMD3(0, 1, 0)) }
    var right: SIMD3<Float> { q.act(SIMD3(1, 0, 0)) }
    var kias: Float { simd_length(vel) * sqrtf(FlightModel.rho(pos.y) / 1.225) * KT }
}

/// Mantis CCA data from the design report (~/Documents/CCA/01_Report). Section numbers are the report's.
/// Imperial values are kept as published and converted once here.
enum MantisData {
    static let ft: Float = 0.3048, lb: Float = 0.45359237, lbf: Float = 4.448222
    // reference geometry and drag polar (§6, sizing point table)
    static let S = 176.4 * ft * ft                  // 16.39 m²
    static let b = 32.53 * ft                       // 9.92 m
    static let cbar = 5.68 * ft                     // 1.73 m
    static let AR: Float = 6.0
    static let CD0: Float = 0.01362
    static let K1: Float = 0.06241                  // Class I induced factor, e = 0.85 (incl. lift-dependent viscous drag)
    // wing (§6): CAST 10-2/DOA 2, t/c 0.122, quarter-chord sweep 34°, taper 0.45
    static let sweep = 34 * DEG, tc: Float = 0.122, kappa: Float = 0.95
    static let tanHalfChord2: Float = 0.3737        // tan²Λ(c/2) for the DATCOM lift-slope formula (Λc/2 = 31.4°)
    static let CLmaxClean: Float = 1.476            // clean, cos Λ scaling of the section limit (§6.6)
    static let CLmaxLanding: Float = 2.10           // landing flaps (§6.2)
    // full aircraft, Mach 0.80: lift slope from the §9 stability table, and C_L at α = 0 set so the cruise
    // C_L of 0.396 comes at the report's α = −0.33° (§6/§9). (§9 also quotes C_L 0.440 at α = 0 with 0.396 at −0.33°,
    // which implies 7.6 /rad, beyond what an aspect-ratio-6 wing can give: the stability-table slope is used.)
    static let CLa08: Float = 4.052, CL0_08: Float = 0.396 + 4.052 * 0.33 * DEG
    // stability derivatives at cruise, forward CG (§9 table; static margin 0.087)
    static let CmA08: Float = -0.354, Cmq: Float = -6.562
    static let ClB: Float = -0.159, Clp: Float = -0.574, Clr: Float = 0.125
    static let CnB: Float = 0.049, Cnr: Float = -0.568, Cnp: Float = 0.011
    // weights (§4 / §6): W_TO 10,405 lb with 3,000 lb payload and 2,128 lb mission fuel incl. reserves
    static let mTO = 10405 * lb
    static let fuel0 = 2128 * lb
    static let storeMass = 500 * lb                 // Barracuda-500: 2 internal + 4 external = 3,000 lb
    static let mEmpty = mTO - fuel0 - 6 * storeMass // 5,277 lb: airframe, engine and systems, no fuel or payload
    // powerplant (§5, §11): one non-afterburning AE3007, T/W 0.512 at W_TO, cruise TSFC 0.70 lb/lbf/h
    static let T0 = 0.512 * 10405 * lbf             // 23.7 kN sea-level static
}

final class FlightModel {
    typealias D = MantisData
    let S = D.S, b = D.b, c = D.cbar
    /// inertia at take-off weight (roll, pitch, yaw; kg m²): Roskam radii of gyration R̄x 0.28, R̄y 0.36, R̄z 0.47
    /// on the report span and the 9.6 m fuselage of the model (not given in the report)
    let I0 = SIMD3<Float>(9100, 14000, 24750)
    // not in the report: side force from the V tail's 21.3 ft² vertical projection plus the fuselage (estimate)
    let CYB: Float = -0.55
    // control derivatives (per unit command; not in the report)
    let CmDe: Float = 0.20, ClDa: Float = 0.085, CnDr: Float = 0.045, CnDa: Float = -0.008
    let Cm0: Float = -0.002                     // trims the cruise point (α −0.33°, §6/§9) with neutral surfaces
    var storeMass: Float = 6 * MantisData.storeMass
    var extraCD: Float = 0                      // open bay doors (set by the game each frame)
    var mass: Float = MantisData.mTO
    let flapStages: [Float] = [0, 0.5, 1]
    var gearContacts: [(SIMD3<Float>, Bool)] = []        // (contact point in body frame, isNose)
    var hull: [SIMD3<Float>] = []

    // MARK: atmosphere (ISA; world y is metres above sea level)
    static func isa(_ h: Float) -> (rho: Float, a: Float) {
        let z = clampf(h, -500, 25000)
        if z <= 11000 {
            let T = 288.15 - 0.0065 * z
            return (101325 * powf(T / 288.15, 5.25588) / (287.053 * T), sqrtf(1.4 * 287.053 * T))
        }
        return (22632.1 * expf(-(z - 11000) / 6341.62) / (287.053 * 216.65), 295.07)
    }
    static func rho(_ h: Float) -> Float { isa(h).rho }

    // MARK: aerodynamics
    /// DATCOM lift-curve slope of the wing (A 6, Λc/2 31.4°, η 0.95) at Mach M: scales the report's Mach 0.80
    /// full-aircraft values to other speeds (Prandtl-Glauert for a swept finite wing)
    static func datcom(_ M: Float) -> Float {
        let B2 = 1 - min(M, 0.92) * min(M, 0.92), A = D.AR, eta: Float = 0.95
        return 2 * .pi * A / (2 + sqrtf(4 + A * A * B2 / (eta * eta) * (1 + D.tanHalfChord2 / B2)))
    }
    static let datcom08 = datcom(0.8)
    func machScale(_ M: Float) -> Float { FlightModel.datcom(M) / FlightModel.datcom08 }

    /// Korn drag-divergence Mach number of the 34° wing at this C_L (§6, κ 0.95)
    func mdd(_ CL: Float) -> Float {
        let cs = cosf(D.sweep)
        return D.kappa / cs - D.tc / (cs * cs) - abs(CL) / (10 * cs * cs * cs)
    }

    struct Aero { var CL: Float, CD: Float, aStall: Float, CLmax: Float }

    /// lift and drag coefficients. alpha = body angle of attack, phi = ground-effect induced-drag factor (1 = none)
    func aero(alpha: Float, M: Float, flaps: Float, gear: Float, phi: Float = 1) -> Aero {
        let k = machScale(M)
        let CLa = D.CLa08 * k
        let dFlap = 0.70 * flaps                                          // flap lift increment at a given α
        let cl0 = D.CL0_08 * k + dFlap
        // maximum lift: the report's clean and landing values, eroded by shock-induced separation past divergence
        let top = (D.CLmaxClean + (D.CLmaxLanding - D.CLmaxClean) * flaps) * (1 - 3 * max(0, M - mdd(0.3)))
        let bot: Float = -0.85
        func sat(_ x: Float, _ m: Float) -> Float { let kn = 0.8 * m; return x <= kn ? x : kn + (m - kn) * tanhf((x - kn) / (m - kn)) }
        let lin = cl0 + CLa * alpha
        var CL = lin >= 0 ? sat(lin, top) : -sat(-lin, -bot)
        // stall: where the rounded lift curve tops out (gentle CAST 10-2 break, §6); beyond it the wing
        // falls toward a flat plate
        let aS = (1.1 * top - cl0) / CLa, aSn = (1.1 * bot - cl0) / CLa
        let s = alpha >= 0 ? smoothf(aS, aS + 10 * DEG, alpha) : smoothf(-aSn, -aSn + 10 * DEG, -alpha)
        CL = lerpf(CL, 1.15 * sinf(2 * alpha), s)
        // drag: Class I polar + gear / flaps / stores + Lock wave drag past the Korn critical Mach number
        let mcr = mdd(CL) - 0.1077                                         // (0.1/80)^(1/3): dCD/dM = 0.1 at M_DD
        let wave = M > mcr ? 20 * powf(M - mcr, 4) : 0
        let cd0 = D.CD0 + 0.018 * gear + 0.045 * flaps * flaps + extraCD
        var CD = cd0 + D.K1 * CL * CL * phi + wave
        CD = max(CD, 1.25 * sinf(alpha) * sinf(alpha) + cd0)
        return Aero(CL: CL, CD: CD, aStall: aS, CLmax: top)
    }

    // MARK: powerplant
    /// maximum thrust at this density and Mach: lapse fitted so the report's three binding constraints (3 g sustained
    /// turn at 30,000 ft M 0.80, 50,000 ft service ceiling, climb) all meet T/W 0.512, as in its constraint diagram
    func thrustMax(rho: Float, M: Float) -> Float { D.T0 * powf(rho / 1.225, 1.085) * (1 - 0.22 * M) }
    /// TSFC (lb/lbf/h): ~0.42 static, the report's 0.70 at Mach 0.80
    func tsfc(_ M: Float) -> Float { 0.42 + 0.35 * M }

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

        mass = D.mEmpty + max(st.fuel, 0) + storeMass
        let fwd = st.fwd, up = st.up, right = st.right
        let V = simd_length(st.vel), h = st.pos.y
        let (r, a) = FlightModel.isa(h)
        let qd = 0.5 * r * V * V, Mach = V / a
        st.mach = Mach
        var F = SIMD3<Float>(0, -mass * 9.81, 0), Tq = SIMD3<Float>.zero

        // engine: the spool lags the throttle (about 5 s idle to max), idle gives 4 % of max thrust
        var n = st.spool ?? st.throttle
        let tau: Float = st.throttle > n ? (n < 0.5 ? 1.9 : 1.0) : 1.1
        n += (st.throttle - n) * min(dt / tau, 1)
        st.spool = n
        let thrust = st.fuel > 0 ? thrustMax(rho: r, M: Mach) * (0.04 + 0.96 * n) : 0
        st.thrust = thrust
        st.fuelKg = max(0, st.fuelKg - Double(tsfc(Mach) * (thrust / 9.80665) / 3600 * dt))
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
            let ae = aero(alpha: alpha, M: Mach, flaps: st.flaps, gear: st.gear, phi: phi)
            st.aStall = ae.aStall
            let CL = ae.CL * (1 + 0.12 * (1 - phi))
            let airbrake: Float = (!st.onGround ? st.brake * 0.03 : 0)
            let CD = ae.CD + airbrake
            let liftDir = simd_normalize(simd_cross(right, vhat))
            F += liftDir * (qd * S * CL) - vhat * (qd * S * CD) + right * (qd * S * CYB * beta)
            let p = simd_dot(st.w, fwd), qq = simd_dot(st.w, right), rr = -simd_dot(st.w, up)
            let Vd = max(V, 12)
            let ph = p * b / (2 * Vd), qh = qq * c / (2 * Vd), rh = rr * b / (2 * Vd)
            let qRef: Float = 0.5 * 1.225 * 105 * 105
            let auth = clampf(qRef / max(qd, 1), 0.22, 1)          // surface authority shrinks at high dynamic pressure
            let stallFade = 1 - 0.55 * smoothf(ae.aStall, ae.aStall + 10 * DEG, abs(alpha))
            augment(st, p: p, q: qq, r: rr, V: V, dt: dt)
            // static stability scales with the lift slope at a fixed static margin (Cmα = −CLα·SM)
            let CmA = D.CmA08 * machScale(Mach)
            let Cl = ClDa * st.da * min(1, 0.45 + 0.55 * auth) * stallFade + D.Clp * ph + D.ClB * beta + D.Clr * rh
            let Cm = Cm0 + st.trim - 0.08 * st.flaps + CmA * alpha + CmDe * st.de * auth * (st.onGround ? 3.2 : 1) + D.Cmq * qh
            let Cn = D.CnB * beta + CnDr * st.dr + D.Cnr * rh + D.Cnp * ph + CnDa * st.da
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
        let I = I0 * (0.45 + 0.55 * mass / D.mTO)             // stores and fuel come off: lighter, more agile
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
        let aLim = st.aStall - 2.5 * DEG                                 // AoA limiter keeps it out of the stall
        if st.alpha > aLim - 3 * DEG && qCmd > 0 { qCmd = qCmd * max(0, 1 - (st.alpha - (aLim - 3 * DEG)) / (3 * DEG)) - max(0, st.alpha - aLim) * 2.5 }
        let eq = qCmd - q
        if abs(st.alpha) < st.aStall { st.pitchInt = clampf(st.pitchInt + eq * dt * 0.9, -0.6, 0.6) }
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

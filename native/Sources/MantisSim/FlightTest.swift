import Foundation
import simd

/// `MantisSim --perf-test`: flies the flight model against the design report's numbers (~/Documents/CCA/01_Report).
/// Static checks use the model's own aero / thrust functions; the take-off and cruise checks run the full simulation.
func runPerfTest() {
    typealias D = MantisData
    let fm = FlightModel()
    let ftm: Float = 0.3048, lb = D.lb, g0: Float = 9.80665
    func row(_ name: String, _ sim: String, _ rep: String) {
        print(name.padding(toLength: 44, withPad: " ", startingAt: 0) + sim.padding(toLength: 16, withPad: " ", startingAt: 0) + rep)
    }
    struct Pt { var alpha: Float, CL: Float, CD: Float, drag: Float, tmax: Float, M: Float, ok: Bool }
    /// level (or n-g) flight at altitude h (ft), speed V (m/s), weight W (lb)
    func level(_ hft: Float, _ V: Float, _ Wlb: Float, n: Float = 1, flaps: Float = 0, gear: Float = 0) -> Pt {
        let (rho, a) = FlightModel.isa(hft * ftm), M = V / a, q = 0.5 * rho * V * V
        let need = n * Wlb * lb * g0 / (q * D.S)
        var lo = -14 * DEG, hi = fm.aero(alpha: 0, M: M, flaps: flaps, gear: gear).aStall
        let ok = fm.aero(alpha: hi, M: M, flaps: flaps, gear: gear).CL >= need
        for _ in 0..<60 { let m = (lo + hi) / 2; if fm.aero(alpha: m, M: M, flaps: flaps, gear: gear).CL < need { lo = m } else { hi = m } }
        let ae = fm.aero(alpha: hi, M: M, flaps: flaps, gear: gear)
        return Pt(alpha: hi, CL: ae.CL, CD: ae.CD, drag: ae.CD * q * D.S, tmax: fm.thrustMax(rho: rho, M: M), M: M, ok: ok)
    }
    func speed(_ hft: Float, M: Float) -> Float { M * FlightModel.isa(hft * ftm).a }
    func clmax(_ M: Float, flaps: Float) -> Float {
        var best: Float = 0
        for i in 0...400 { best = max(best, fm.aero(alpha: Float(i) * 0.1 * DEG, M: M, flaps: flaps, gear: flaps > 0 ? 1 : 0).CL) }
        return best
    }
    func rocMax(_ hft: Float, _ Wlb: Float) -> (Float, Float) {
        var best: Float = -1e9, bestM: Float = 0
        for i in 20...95 {
            let M = Float(i) / 100, p = level(hft, speed(hft, M: M), Wlb)
            if !p.ok { continue }
            let roc = speed(hft, M: M) * (p.tmax - p.drag) / (Wlb * lb * g0)
            if roc > best { best = roc; bestM = M }
        }
        return (best, bestM)
    }

    print("MANTIS flight model vs design report\n")
    row("quantity", "sim", "report")
    print(String(repeating: "-", count: 76))
    // ---- cruise, §6 / §9
    let cr = level(45000, speed(45000, M: 0.8), 9640)
    row("Cruise M0.80 45,000 ft (9,640 lb): C_L", String(format: "%.3f", cr.CL), "0.396")
    row("  angle of attack (deg)", String(format: "%.2f", cr.alpha / DEG), "-0.33 (AVL, full a/c)")
    row("  C_D", String(format: "%.4f", cr.CD), "0.0234 (Class I)")
    row("  L/D", String(format: "%.1f", cr.CL / cr.CD), "16.9 (Class I)")
    row("  thrust needed / available (lbf)", String(format: "%.0f / %.0f", cr.drag / D.lbf, cr.tmax / D.lbf), "")
    row("  fuel flow (lb/h)", String(format: "%.0f", fm.tsfc(0.8) * cr.drag / D.lbf), "TSFC 0.70")
    var ldBest: Float = 0, clBest: Float = 0
    for i in 5...140 { let cl = Float(i) / 100, cd = D.CD0 + D.K1 * cl * cl; if cl / cd > ldBest { ldBest = cl / cd; clBest = cl } }
    row("(L/D)max, C_L at (L/D)max", String(format: "%.2f @ %.2f", ldBest, clBest), "17.15 @ 0.47")
    // ---- the other governing conditions, §6 table
    let tn = level(30000, speed(30000, M: 0.8), 8521, n: 3)
    row("3 g turn M0.80 30,000 ft: C_L", String(format: "%.3f", tn.CL), "0.515")
    row("  thrust excess (lbf)", String(format: "%+.0f", (tn.tmax - tn.drag) / D.lbf), ">= 0 (sizing point)")
    var nMax: Float = 1
    for i in 10...80 { let n = Float(i) / 10, p = level(30000, speed(30000, M: 0.8), 8521, n: n); if p.ok && p.tmax >= p.drag { nMax = n } }
    row("  max sustained load factor (g)", String(format: "%.1f", nMax), "3.0 required")
    let dash = level(40000, speed(40000, M: 0.9), 9329)
    row("Dash M0.90 40,000 ft: C_L", String(format: "%.3f", dash.CL), "0.238")
    row("  M_DD at dash C_L", String(format: "%.3f", fm.mdd(dash.CL)), "0.927 (Korn)")
    row("  thrust excess (lbf)", String(format: "%+.0f", (dash.tmax - dash.drag) / D.lbf), ">= 0")
    var mMax: Float = 0
    for i in 300...1000 { let M = Float(i) / 1000, p = level(40000, speed(40000, M: M), 9329); if p.ok && p.tmax >= p.drag { mMax = M } }
    row("  max level Mach at 40,000 ft", String(format: "%.3f", mMax), "0.90 required")
    var mSL: Float = 0
    for i in 300...1000 { let M = Float(i) / 1000, p = level(1800, speed(1800, M: M), 10405); if p.ok && p.tmax >= p.drag { mSL = M } }
    row("  max level Mach near the ground (1,800 ft)", String(format: "%.3f", mSL), "")
    var ceil: Float = 0
    for hk in stride(from: 30000, through: 60000, by: 250) where rocMax(Float(hk), 9301).0 >= 0.508 { ceil = Float(hk) }
    row("Service ceiling, 100 fpm (9,301 lb) (ft)", String(format: "%.0f", ceil), "50,000")
    let (rocSL, rocM) = rocMax(1800, 10405)
    row("Max climb rate, 1,800 ft, W_TO (fpm)", String(format: "%.0f at M%.2f", rocSL / ftm * 60, rocM), "")
    // ---- low speed
    let wTO = 10405 * lb * g0, wL = 9477 * lb * g0
    let csl = clmax(0.2, flaps: 0), cto = clmax(0.2, flaps: 0.5), cld = clmax(0.2, flaps: 1)
    row("C_L max clean / take-off flap / landing flap", String(format: "%.2f/%.2f/%.2f", csl, cto, cld), "1.476 / - / 2.10")
    let vsC = sqrtf(2 * wTO / (1.225 * D.S * csl)), vsL = sqrtf(2 * wL / (1.225 * D.S * cld)), vsT = sqrtf(2 * wTO / (1.225 * D.S * cto))
    row("Stall speed clean, W_TO, sea level (kt)", String(format: "%.0f", vsC * KT), "")
    row("Stall speed landing flap, 9,477 lb (kt)", String(format: "%.0f", vsL * KT), "")
    let ap = level(0, 130 / KT, 9477, flaps: 1, gear: 1)
    row("Approach 130 kt, landing flap: AoA (deg)", String(format: "%.1f", ap.alpha / DEG), "130 kt = \(String(format: "%.2f", 130 / KT / vsL)) Vs")
    row("Stall AoA clean, M0.2 / M0.8 (deg)", String(format: "%.1f / %.1f", fm.aero(alpha: 0, M: 0.2, flaps: 0, gear: 0).aStall / DEG, fm.aero(alpha: 0, M: 0.8, flaps: 0, gear: 0).aStall / DEG), "AVL limit 21.7 / 15.6 (wing)")
    row("Sea-level static thrust (lbf)", String(format: "%.0f", D.T0 / D.lbf), "T/W 0.512 x 10,405")

    // ---- take-off, full simulation on the runway (3,000 ft to 50 ft)
    do {
        Vegetation.synchronous = true
        let game = try Game(interactive: false)
        let st = game.st, f = game.fm
        game.reset()
        st.park = false; st.throttle = 1; st.spool = 1; st.flapCmd = 1; st.flaps = 0.5
        let vr = 1.1 * vsT, start = st.pos, groundY = st.pos.y - 1.43
        var t: Float = 0, liftoff: Float = -1, fifty: Float = -1, vLO: Float = 0, rotated = false, air: Float = 0, airAt: Float = 0, airV: Float = 0
        var log = ""
        let dt: Float = 1 / 240
        while t < 60 && fifty < 0 && !st.crashed {
            let V = simd_length(st.vel), pitch = asinf(st.fwd.y)
            if V >= vr { rotated = true }
            var inp = PilotInput()
            inp.throttleAbsolute = 1
            if rotated { inp.pitch = clampf((10 * DEG - pitch) * 4, -1, 1) }
            f.applyInput(st, inp, dt: dt); f.step(st, dt: dt); t += dt
            let dist = simd_length(SIMD2(st.pos.x - start.x, st.pos.z - start.z))
            if !st.onGround { if air == 0 { airAt = dist; airV = V }; air += dt } else { air = 0 }
            if liftoff < 0 && air > 1.0 { liftoff = airAt; vLO = airV }      // airborne for a full second
            if Int(t * 240) % 480 == 0 { log += String(format: "    t %4.1f  %3.0f kt  pitch %4.1f  aoa %4.1f  ground %@  h %.1f\n", t, V * KT, pitch / DEG, st.alpha / DEG, st.onGround ? "y" : "n", st.pos.y - groundY - 1.43) }
            if liftoff >= 0 && st.pos.y - groundY > 15.24 + 1.43 { fifty = dist }
        }
        print("")
        row("Take-off (W_TO, take-off flap, full thrust)", "", "")
        row("  rotation speed (kt)", String(format: "%.0f", vr * KT), "1.1 Vs")
        row("  ground roll (ft)", String(format: "%.0f", liftoff / ftm), "")
        row("  lift-off speed (kt)", String(format: "%.0f", vLO * KT), "")
        if ProcessInfo.processInfo.environment["MANTIS_TO_LOG"] != nil { print(log) }
        row("  distance to 50 ft (ft)", fifty > 0 ? String(format: "%.0f", fifty / ftm) : "not reached", "3,000 required")

        // ---- hands-off cruise: trimmed at 45,000 ft M0.80, FCS on, fixed throttle, 90 s
        st.reset(); st.gear = 0; st.gearCmd = 0; st.flapCmd = 0; st.flaps = 0; st.park = false; st.onGround = false
        st.fuel = (9640 - 5277 - 3000) * lb
        let hC = 45000 * ftm, vC = speed(45000, M: 0.8)
        let p = level(45000, vC, 9640)
        st.pos = SIMD3(Terrain.startPos.x, hC, Terrain.startPos.z)
        st.q = simd_quatf(angle: p.alpha, axis: SIMD3(1, 0, 0))
        st.vel = SIMD3(0, 0, -vC)
        // throttle for thrust = drag
        let thr = clampf((p.drag / p.tmax - 0.04) / 0.96, 0, 1)
        st.throttle = thr; st.spool = thr
        var t2: Float = 0
        if ProcessInfo.processInfo.environment["MANTIS_TO_LOG"] != nil {
            f.applyInput(st, PilotInput(), dt: dt); f.step(st, dt: dt); t2 += dt
            let ae = f.aero(alpha: st.alpha, M: st.mach, flaps: st.flaps, gear: st.gear)
            let (rho, _) = FlightModel.isa(st.pos.y), V = simd_length(st.vel), q = 0.5 * rho * V * V
            print(String(format: "    trim: CL %.4f CD %.5f D %.1f lbf | sim: CL %.4f CD %.5f D %.1f lbf  T %.1f  lift/W %.4f  extraCD %.4f brake %.2f gear %.2f flaps %.2f mass %.1f lb",
                         p.CL, p.CD, p.drag / D.lbf, ae.CL, ae.CD, ae.CD * q * D.S / D.lbf, st.thrust / D.lbf, ae.CL * q * D.S / (f.mass * 9.81), f.extraCD, st.brake, st.gear, st.flaps, f.mass / lb))
        }
        while t2 < 90 {
            f.applyInput(st, PilotInput(), dt: dt); f.step(st, dt: dt); t2 += dt
            if ProcessInfo.processInfo.environment["MANTIS_TO_LOG"] != nil && Int(t2 * 240) % 1200 == 0 {
                print(String(format: "    t %4.0f  M %.3f  dh %+5.0f ft  aoa %5.2f  pitch %5.2f  q %6.3f°/s  de %5.2f  int %5.2f  beta %5.2f  bank %5.2f  T %4.0f",
                             t2, st.mach, (st.pos.y - hC) / ftm, st.alpha / DEG, asinf(st.fwd.y) / DEG, simd_dot(st.w, st.right) / DEG, st.de, st.pitchInt, st.beta / DEG, bankAngle(st) / DEG, st.thrust / D.lbf))
            }
        }
        print("")
        row("Hands-off cruise, 90 s (FCS, fixed throttle)", "", "")
        row("  throttle for level flight", String(format: "%.0f %%", thr * 100), "")
        row("  altitude change (ft)", String(format: "%+.0f", (st.pos.y - hC) / ftm), "")
        row("  Mach after 90 s", String(format: "%.3f", st.mach), "0.800")
        row("  angle of attack (deg)", String(format: "%.2f", st.alpha / DEG), "")
        row("  fuel burnt in 90 s (lb)", String(format: "%.1f", ((9640 - 5277 - 3000) * lb - st.fuel) / lb), "")
    } catch { print("game: \(error)") }
    exit(0)
}

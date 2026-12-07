import SwiftUI
import simd

struct HUDSnap {
    var pitch: Float = 0, roll: Float = 0, heading: Float = 0
    var kias: Float = 0, alt: Float = 0, vs: Float = 0, g: Float = 1, aoa: Float = 0, mach: Float = 0
    var throttle: Float = 0, fuel: Float = 0, gear: Float = 1, flaps = 1, brake = false, park = true, stores = 4, trim: Float = 0
    var sas = true
    var cam = "CHASE", stall = false, crashed = false, paused = false, pad = "", fps: Int = 0
    var fpm: SIMD2<Float> = .zero, fpmValid = false
    var sunNDC: SIMD2<Float> = .zero, sunI: Float = 0
}

final class HUDModel: ObservableObject {
    enum Screen { case menu, fly, display }
    @Published var s = HUDSnap()
    @Published var showHUD = true
    @Published var showHelp = true
    @Published var screen: Screen = .fly
    @Published var menuIndex = 0
    @Published var fade: Double = 0
    @Published var showHint = false
    @Published var menuItems: [(String, String)] = [("Fly", ""), ("Display mode", ""), ("Quit", "")]
    /// connected pad: "DualShock 4", "DualSense", "Controller" or "" (keyboard only); picks the button names shown
    @Published var pad = ""
    var share: String { pad == "DualSense" ? "Create" : "Share" }
    var menuButtons: String { pad.isEmpty ? "Esc" : pad == "Controller" ? "Esc / Menu" : "Esc / Options" }
    var onPick: ((Int) -> Void)?
    var onFocus: ((Int) -> Void)?
}

struct HUDView: View {
    @ObservedObject var m: HUDModel
    let green = Color(red: 0.72, green: 1.0, blue: 0.81)

    var body: some View {
        ZStack {
            Canvas { ctx, size in flare(ctx, size) }
            if m.screen == .fly { flight }
            Color.black.opacity(m.fade)
        }
        .allowsHitTesting(false)
    }

    @ViewBuilder var flight: some View {
        ZStack {
            if m.showHUD {
                Canvas { ctx, size in draw(ctx, size) }
                VStack(alignment: .leading, spacing: 3) { status }
                    .font(.system(size: 13, weight: .medium, design: .monospaced))
                    .foregroundStyle(green)
                    .shadow(color: .black.opacity(0.7), radius: 2)
                    .padding(18)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
                Text("MANTIS  MT-4").font(.system(size: 12, weight: .semibold)).tracking(4).foregroundStyle(.white.opacity(0.9))
                    .padding(16).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            }
            if m.showHelp { help.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomTrailing).padding(18) }
            if m.s.crashed || m.s.paused {
                VStack(spacing: 8) {
                    Text(m.s.crashed ? "CRASHED" : "PAUSED").font(.system(size: 30, weight: .semibold)).tracking(6)
                    Text(m.s.crashed ? "Create / R to reset" : "Options / P to resume").font(.system(size: 13))
                }.foregroundStyle(.white).shadow(radius: 4).frame(maxHeight: .infinity, alignment: .center).offset(y: -120)
            }
        }
        .allowsHitTesting(false)
    }

    @ViewBuilder var status: some View {
        let s = m.s
        HStack(spacing: 8) {
            Text("THR")
            ZStack(alignment: .leading) {
                Rectangle().stroke(green.opacity(0.6), lineWidth: 1).frame(width: 130, height: 9)
                Rectangle().fill(green).frame(width: CGFloat(130 * s.throttle), height: 9)
            }
            Text("\(Int(s.throttle * 100))%").foregroundStyle(.white)
        }
        Text("GEAR ").foregroundStyle(green) + Text(s.gear >= 0.999 ? "DOWN" : s.gear <= 0.001 ? "UP" : "TRANSIT").foregroundStyle(s.gear > 0.001 && s.gear < 0.999 ? .orange : .white)
            + Text("  FLAPS ") + Text(["UP", "TO", "LDG"][s.flaps]).foregroundStyle(.white)
            + Text(s.park ? "  PARK BRK" : s.brake ? "  BRAKE" : "").foregroundStyle(.orange)
        Text("G \(String(format: "%.1f", s.g))  AOA \(String(format: "%.1f", s.aoa))°  M \(String(format: "%.2f", s.mach))")
        Text("VS \(Int(s.vs)) fpm  FUEL \(Int(s.fuel)) lb  STORES \(s.stores)  TRIM \(Int(s.trim * 100))  CAM \(s.cam)")
        Text("FCS ") + Text(s.sas ? "AUGMENTED" : "DIRECT").foregroundStyle(s.sas ? .white : .orange) + Text("  (V / L3)").foregroundStyle(green.opacity(0.6))
        Text(s.pad.isEmpty ? "No controller — keyboard active" : "🎮 \(s.pad)").foregroundStyle(s.pad.isEmpty ? .orange : green)
        Text("\(s.fps) fps").foregroundStyle(green.opacity(0.6))
    }

    var help: some View {
        VStack(alignment: .trailing, spacing: 4) {
            Text(m.pad.isEmpty || m.pad == "Controller" ? "Gamepad (PlayStation layout)" : m.pad).font(.system(size: 12, weight: .bold))
            Text("L-stick fly · L1/R1 rudder · R2/L2 throttle (L2 brakes)")
            Text("✕ release · ◯ gear · ▢ flaps · △ camera · R-stick look")
            Text("D-pad trim · L3 flight assist · R3 centre view · Touchpad HUD")
            Text("Options menu + pause · \(m.share) reset")
            Text("Keyboard").font(.system(size: 12, weight: .bold)).padding(.top, 4)
            Text("W/S A/D Q/E · Shift/X throttle · G F B C K/Return · V assist · R P U · H help · Esc menu + pause")
        }
        .font(.system(size: 11, design: .monospaced)).foregroundStyle(.white.opacity(0.85)).shadow(color: .black, radius: 2)
    }

    /// sun lens flare: glow, anamorphic streak and ghosts along the sun→centre axis
    private func flare(_ ctx: GraphicsContext, _ size: CGSize) {
        let s = m.s
        guard s.sunI > 0.01 else { return }
        let h = size.height, cx = size.width / 2, cy = h / 2
        let sp = CGPoint(x: cx + CGFloat(s.sunNDC.x) * h / 2, y: cy - CGFloat(s.sunNDC.y) * h / 2)
        if abs(sp.x - cx) > size.width * 0.75 || abs(sp.y - cy) > h * 0.75 { return }
        let I = CGFloat(s.sunI)
        var c = ctx
        c.blendMode = .plusLighter
        func glow(_ p: CGPoint, _ r: CGFloat, _ col: Color, _ a: CGFloat, sx: CGFloat = 1, sy: CGFloat = 1) {
            let rect = CGRect(x: p.x - r * sx, y: p.y - r * sy, width: 2 * r * sx, height: 2 * r * sy)
            c.fill(Path(ellipseIn: rect), with: .radialGradient(Gradient(colors: [col.opacity(a), col.opacity(0)]), center: p, startRadius: 0, endRadius: r * max(sx, sy)))
        }
        glow(sp, 220, Color(red: 1, green: 0.92, blue: 0.75), 0.30 * I)
        glow(sp, 60, .white, 0.55 * I)
        glow(sp, 300, Color(red: 0.75, green: 0.85, blue: 1), 0.16 * I, sx: 1.6, sy: 0.035)     // anamorphic streak
        let axis = CGPoint(x: cx - sp.x, y: cy - sp.y)
        for (t, r, col, a) in [(0.45, 26.0, Color(red: 0.4, green: 0.9, blue: 1), 0.10), (0.8, 12.0, Color(red: 1, green: 0.7, blue: 0.3), 0.14),
                               (1.25, 52.0, Color(red: 0.7, green: 0.4, blue: 1), 0.07), (1.55, 18.0, Color(red: 0.5, green: 1, blue: 0.6), 0.10),
                               (1.9, 80.0, Color(red: 1, green: 0.6, blue: 0.4), 0.05)] as [(CGFloat, CGFloat, Color, CGFloat)] {
            glow(CGPoint(x: sp.x + axis.x * t, y: sp.y + axis.y * t), r, col, a * I)
        }
    }

    private func draw(_ ctx: GraphicsContext, _ size: CGSize) {
        let s = m.s
        let cx = size.width / 2, cy = size.height / 2, h = size.height
        let pxDeg = h / 60
        let col = GraphicsContext.Shading.color(green.opacity(0.9))
        var c = ctx
        c.addFilter(.shadow(color: .black.opacity(0.6), radius: 2))
        // pitch ladder
        var lad = c
        lad.translateBy(x: cx, y: cy); lad.rotate(by: .radians(Double(-s.roll)))
        lad.clip(to: Path(CGRect(x: -210, y: -h * 0.32, width: 420, height: h * 0.64)))
        for d in stride(from: -90, through: 90, by: 5) {
            let y = CGFloat(s.pitch / DEG - Float(d)) * pxDeg
            if abs(y) > h * 0.32 { continue }
            let w: CGFloat = d == 0 ? 180 : (d % 10 == 0 ? 74 : 36)
            var p = Path(); p.move(to: CGPoint(x: -w, y: y)); p.addLine(to: CGPoint(x: -24, y: y)); p.move(to: CGPoint(x: 24, y: y)); p.addLine(to: CGPoint(x: w, y: y))
            lad.stroke(p, with: col, style: StrokeStyle(lineWidth: 1.4, dash: d < 0 ? [6, 5] : []))
            if d != 0 && d % 10 == 0 {
                lad.draw(Text("\(d)").font(.system(size: 11, design: .monospaced)).foregroundStyle(green), at: CGPoint(x: w + 14, y: y))
                lad.draw(Text("\(d)").font(.system(size: 11, design: .monospaced)).foregroundStyle(green), at: CGPoint(x: -w - 14, y: y))
            }
        }
        // waterline
        var wl = Path()
        wl.move(to: CGPoint(x: cx - 30, y: cy)); wl.addLine(to: CGPoint(x: cx - 12, y: cy)); wl.addLine(to: CGPoint(x: cx - 6, y: cy + 6))
        wl.addLine(to: CGPoint(x: cx, y: cy)); wl.addLine(to: CGPoint(x: cx + 6, y: cy + 6)); wl.addLine(to: CGPoint(x: cx + 12, y: cy)); wl.addLine(to: CGPoint(x: cx + 30, y: cy))
        c.stroke(wl, with: col, lineWidth: 1.5)
        if s.fpmValid {
            let mx = cx + CGFloat(clampf(s.fpm.x, -220, 220)), my = cy + CGFloat(clampf(s.fpm.y, -Float(h) * 0.3, Float(h) * 0.3))
            var f = Path(); f.addEllipse(in: CGRect(x: mx - 7, y: my - 7, width: 14, height: 14))
            f.move(to: CGPoint(x: mx - 18, y: my)); f.addLine(to: CGPoint(x: mx - 7, y: my)); f.move(to: CGPoint(x: mx + 7, y: my)); f.addLine(to: CGPoint(x: mx + 18, y: my))
            f.move(to: CGPoint(x: mx, y: my - 7)); f.addLine(to: CGPoint(x: mx, y: my - 14))
            c.stroke(f, with: col, lineWidth: 1.5)
        }
        // tapes
        func tape(_ x: CGFloat, _ val: Float, _ step: Float, _ px: CGFloat, _ label: String, left: Bool) {
            var t = c
            t.clip(to: Path(CGRect(x: x - 44, y: cy - 135, width: 88, height: 270)))
            let v0 = floor(val / step) * step
            for k in -8...8 {
                let v = v0 + Float(k) * step
                let y = cy - CGFloat(v - val) * px
                var p = Path(); p.move(to: CGPoint(x: left ? x + 26 : x - 26, y: y)); p.addLine(to: CGPoint(x: left ? x + 18 : x - 18, y: y))
                t.stroke(p, with: col, lineWidth: 1.2)
                if Int(v) % Int(step * 2) == 0 && v >= 0 {
                    t.draw(Text("\(Int(v))").font(.system(size: 11, design: .monospaced)).foregroundStyle(green), at: CGPoint(x: left ? x - 6 : x + 6, y: y))
                }
            }
            let box = CGRect(x: x - 36, y: cy - 12, width: 72, height: 24)
            c.fill(Path(box), with: .color(.black.opacity(0.45))); c.stroke(Path(box), with: col, lineWidth: 1.2)
            c.draw(Text("\(Int(val.rounded()))").font(.system(size: 14, weight: .bold, design: .monospaced)).foregroundStyle(.white), at: CGPoint(x: x, y: cy))
            c.draw(Text(label).font(.system(size: 11, design: .monospaced)).foregroundStyle(green), at: CGPoint(x: x, y: cy - 146))
        }
        let tx = min(340, size.width * 0.32)
        tape(cx - tx, s.kias, 10, 3.2, "KIAS", left: true)
        tape(cx + tx, s.alt, 100, 0.32, "ALT FT", left: false)
        // heading
        var hc = c; hc.clip(to: Path(CGRect(x: cx - 170, y: 22, width: 340, height: 36)))
        var d = (floor(s.heading / 5) * 5) - 40
        while d <= s.heading + 40 {
            let x = cx + CGFloat(d - s.heading) * 4, dd = Int((d.truncatingRemainder(dividingBy: 360) + 360).truncatingRemainder(dividingBy: 360))
            var p = Path(); p.move(to: CGPoint(x: x, y: 50)); p.addLine(to: CGPoint(x: x, y: Int(d) % 10 == 0 ? 42 : 46)); hc.stroke(p, with: col, lineWidth: 1.2)
            if dd % 30 == 0 {
                let lbl = dd == 0 ? "N" : dd == 90 ? "E" : dd == 180 ? "S" : dd == 270 ? "W" : String(format: "%02d", dd / 10)
                hc.draw(Text(lbl).font(.system(size: 11, design: .monospaced)).foregroundStyle(green), at: CGPoint(x: x, y: 32))
            }
            d += 5
        }
        c.draw(Text(String(format: "%03d", Int(s.heading))).font(.system(size: 12, design: .monospaced)).foregroundStyle(green), at: CGPoint(x: cx, y: 70))
        if s.stall && Int(s.g * 0 + Float(Date().timeIntervalSince1970 * 3)) % 2 == 0 {
            c.draw(Text("STALL").font(.system(size: 18, weight: .bold, design: .monospaced)).foregroundStyle(Color(red: 1, green: 0.42, blue: 0.35)), at: CGPoint(x: cx, y: cy + h * 0.22))
        }
    }
}

// MARK: - Home menu (over the display-mode flight running behind it)

struct MenuView: View {
    @ObservedObject var m: HUDModel
    private var items: [(String, String)] { m.menuItems }

    var body: some View {
        ZStack(alignment: .leading) {
            if m.screen == .menu {
                LinearGradient(stops: [.init(color: .black.opacity(0.78), location: 0), .init(color: .black.opacity(0.45), location: 0.55),
                                       .init(color: .clear, location: 1)], startPoint: .leading, endPoint: .trailing)
                    .frame(width: 760).frame(maxHeight: .infinity).allowsHitTesting(false)
                VStack(alignment: .leading, spacing: 0) {
                    Spacer()
                    Text("MANTIS").font(.system(size: 66, weight: .heavy)).tracking(20)
                    Text("MT-4   ·   BERNESE OBERLAND").font(.system(size: 13, weight: .semibold)).tracking(5).opacity(0.7).padding(.top, 2)
                    Rectangle().fill(Color.white.opacity(0.85)).frame(width: 44, height: 2).padding(.top, 26).padding(.bottom, 40)
                    ForEach(items.indices, id: \.self) { i in row(i) }
                    Spacer()
                    Text(m.pad.isEmpty ? "↑ ↓  select     Return  confirm     Esc  menu"
                         : "↑ ↓ / D-pad  select     Return / ✕  confirm     \(m.menuButtons)  menu")
                        .font(.system(size: 11, weight: .medium)).tracking(1.5).opacity(0.55)
                }
                .padding(.leading, 80).padding(.vertical, 70)
                .foregroundStyle(.white)
                .transition(.opacity)
            } else if m.screen == .display && m.showHint {
                Text("\(m.menuButtons): menu").font(.system(size: 12, weight: .medium)).tracking(2).foregroundStyle(.white.opacity(0.75))
                    .shadow(radius: 3).padding(24).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing)
                    .transition(.opacity)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        .animation(.easeOut(duration: 0.35), value: m.screen)
        .animation(.easeOut(duration: 0.6), value: m.showHint)
    }

    private func row(_ i: Int) -> some View {
        let on = m.menuIndex == i
        return HStack(alignment: .center, spacing: 16) {
            Rectangle().fill(Color.white).frame(width: on ? 26 : 0, height: 2)
            VStack(alignment: .leading, spacing: 4) {
                Text(items[i].0.uppercased()).font(.system(size: on ? 30 : 24, weight: on ? .bold : .semibold)).tracking(5)
                    .opacity(on ? 1 : 0.55)
                if on && !items[i].1.isEmpty { Text(items[i].1).font(.system(size: 13)).opacity(0.7) }
            }
        }
        .frame(height: 74, alignment: .leading)
        .contentShape(Rectangle())
        .onHover { if $0 { m.menuIndex = i; m.onFocus?(i) } }
        .onTapGesture { m.onPick?(i) }
        .animation(.easeOut(duration: 0.18), value: on)
    }
}

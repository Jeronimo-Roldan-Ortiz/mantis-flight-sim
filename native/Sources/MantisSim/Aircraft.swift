import Foundation
import SceneKit
import AppKit
import simd
import MetalKit

let GEAR_SWING: (Float, Float) = (0.2, 0.8)
let GEAR_DOORS_OPEN: (Float, Float) = (0.0, 0.22)
let GEAR_DOORS_CLOSE: (Float, Float) = (0.8, 1.0)

final class ControlSurface { let pivot: SCNNode; let axis: SIMD3<Float>; let kind: String; let side: String
    init(_ p: SCNNode, _ a: SIMD3<Float>, _ k: String, _ s: String) { pivot = p; axis = a; kind = k; side = s } }
final class Door { let pivot: SCNNode; let axis: SIMD3<Float>; let sign: Float; let maxAngle: Float
    init(_ p: SCNNode, _ a: SIMD3<Float>, _ s: Float, _ m: Float) { pivot = p; axis = a; sign = s; maxAngle = m } }

final class GearUnit {
    let node = SCNNode(), wheel = SCNNode(), steer = SCNNode(), slider = SCNNode()
    let D: simd_float4x4, pivot: SIMD3<Float>, axis: SIMD3<Float>, angle: Float
    let contact: SIMD3<Float>, radius: Float, nose: Bool, wheelBase: SIMD3<Float>
    var spin: Float = 0, compress: Float = 0
    // oleo strut (gear frame): axis pointing up, top of the strut, usable stroke
    var axisU = SIMD3<Float>(0, 1, 0), top = SIMD3<Float>.zero, stroke: Float = 0.15
    var linkU = SIMD3<Float>.zero, linkL0 = SIMD3<Float>.zero, linkFwd = SIMD3<Float>(0, 0, -1), linkArm: Float = 0.1
    var links: (SCNNode, SCNNode, SCNNode)?
    var tyreMat: SCNMaterial?, taxiLamp: SCNNode?
    var smoke: SCNParticleSystem?, smokeT: Float = 0, contactPrev = false
    var bounceT: Float = 9, stowPrev: Float = 1, steerAngle: Float = 0
    init(_ g: GearInfo) {
        D = g.deployed.m4; pivot = g.hinge.pivot.v3; axis = g.hinge.axis.v3; angle = g.hinge.angle
        contact = g.contact.v3; radius = g.wheel.radius; nose = g.name.hasPrefix("Front"); wheelBase = g.wheel.center.v3
    }
    func matrix(stow f: Float) -> simd_float4x4 {
        .translation(pivot) * .rotation(axis: axis, angle: angle * f) * .translation(-pivot) * D
    }
}

final class Store {
    let key: String, node: SCNNode, home: SIMD3<Float>
    var wings: [(SCNNode, Float)] = [], folded: [SCNNode] = []
    var released = false, t: Float = 0, vel = SIMD3<Float>.zero, goal: SIMD3<Float>? = nil
    var internalBay = false, pending = false           // internal: waits in the bay until the doors are open
    var flame: SCNNode?, smoke: SCNParticleSystem?
    init(key: String, node: SCNNode) { self.key = key; self.node = node; home = node.simdPosition }
}

final class Aircraft {
    static var device: MTLDevice? = MTLCreateSystemDefaultDevice()
    static let debug = ProcessInfo.processInfo.environment["MANTIS_PROFILE"] != nil
    let root = SCNNode()
    var controls: [ControlSurface] = []
    var gear: [GearUnit] = []
    var doors: [Door] = []
    var stores: [String: Store] = [:]
    var hull: [SIMD3<Float>] = []
    let exhaust = SCNNode(), heat = SCNNode()
    var navR = SCNNode(), navL = SCNNode(), strobe = SCNNode()
    var tipR = SIMD3<Float>.zero, tipL = SIMD3<Float>.zero
    let vortexR = SCNParticleSystem(), vortexL = SCNParticleSystem()
    private var bodyMaterial: SCNMaterial!
    private var nozzleZ: (Float, Float) = (4, 5), nozzleY: Float = 0.13
    private static let liveryKeys = ["lvTop", "lvSide", "lvBot", "lvTopH", "lvSideH", "lvBotH", "detailTex"]
    private var doorMaterial: SCNMaterial!
    private var fuselage: SCNNode?
    static let releaseOrder = ["Baracuda 5 + 6|L", "Baracuda 5 + 6|R", "Baracuda 3 +4|L", "Baracuda 3 +4|R", "Baracuda 1|C", "Baracuda 2|C"]
    /// weapons bay doors (hinged on their outboard edges) and their state: 0 closed .. 1 open
    var bayDoors: [String: (pivot: SCNNode, axis: SIMD3<Float>, sign: Float)] = [:]
    var gearDoors: [String: (pivot: SCNNode, axis: SIMD3<Float>, sign: Float)] = [:]
    static let GEAR_DOOR_ANGLE: Float = 80 * DEG
    var bayOpen: Float = 0, bayHold: Float = 0, bayForce = false
    /// sound cues for the audio engine (read and cleared by the game each frame)
    var thunk: Float = 0, chirp: Float = 0
    static let BAY_DOOR_ANGLE: Float = 106 * DEG, BAY_DOOR_TIME: Float = 0.85

    init(store ms: ModelStore) {
        if let p = ms.model.parts.first(where: { $0.name == "Tail Nozzle" }) {
            let zs = ms.positions(p.vOffset, p.vCount).map { $0.z }
            nozzleZ = (zs.min() ?? 4, zs.max() ?? 5)
            let pos = ms.positions(p.vOffset, p.vCount), ys = pos.filter { $0.z > nozzleZ.1 - 0.05 }.map { $0.y }
            if !ys.isEmpty { nozzleY = ys.reduce(0, +) / Float(ys.count) }
        }
        makeMaterials(ms.livery.LV)
        var allPts: [SIMD3<Float>] = []
        // crease-normal meshes for every part, built in parallel
        let parts = ms.model.parts
        func translateFor(_ p: PartInfo) -> SIMD3<Float> {
            var t = SIMD3<Float>.zero
            if p.store != nil, let o = p.origin, p.deploy != true { t = o.v3 }
            if p.deploy == true, let pv = p.pivot { t = pv.v3 }
            if p.control != nil || p.bayDoor != nil || p.gearDoor != nil, let h = p.hinge { t = SIMD3(h[0], h[1], h[2]) }
            return t
        }
        var built = [SCNGeometry?](repeating: nil, count: parts.count)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: parts.count) { i in
            let p = parts[i]
            let g = MeshBuilder.geometry(positions: ms.positions(p.vOffset, p.vCount), indices: ms.indices(p.iOffset, p.iCount),
                                         crease: p.type == "Wing" ? 40 : 34, translate: translateFor(p))
            lock.lock(); built[i] = g; lock.unlock()
        }
        for (pi, p) in parts.enumerated() {
            let pos = ms.positions(p.vOffset, p.vCount)
            let translate = translateFor(p)
            let geo = built[pi]!
            let mat = material(for: p.mat, offset: translate, part: p.name)
            geo.materials = [mat]
            let mesh = SCNNode(geometry: geo)
            mesh.name = p.name
            if p.mat == "duct" { mat.isDoubleSided = true }
            if let side = p.gearDoor, let h = p.hinge {                    // main-gear doors cut from the skin
                let a = SIMD3(h[0], h[1], h[2]), b = SIMD3(h[3], h[4], h[5])
                let d = gearDoors[side] ?? { let piv = SCNNode(); piv.simdPosition = a; root.addChildNode(piv)
                    return (piv, simd_normalize(b - a), a.x > 0 ? 1 : -1) }()
                gearDoors[side] = d
                d.pivot.addChildNode(mesh)
                continue
            }
            if let side = p.bayDoor, let h = p.hinge {
                let a = SIMD3(h[0], h[1], h[2]), b = SIMD3(h[3], h[4], h[5])
                let d = bayDoors[side] ?? { let piv = SCNNode(); piv.simdPosition = a; root.addChildNode(piv)
                    return (piv, simd_normalize(b - a), side == "R" ? 1 : -1) }()
                bayDoors[side] = d
                d.pivot.addChildNode(mesh)
                continue
            }
            if let key = p.store, let o = p.origin {
                let st = stores[key] ?? { let n = SCNNode(); n.simdPosition = o.v3; root.addChildNode(n); let s = Store(key: key, node: n); stores[key] = s; return s }()
                if p.internal == true { st.internalBay = true }
                if p.deploy == true, let pv = p.pivot {
                    let piv = SCNNode(); piv.simdPosition = pv.v3 - o.v3; piv.addChildNode(mesh); st.node.addChildNode(piv)
                    let mx = pos.reduce(Float(0)) { $0 + $1.x - pv[0] } / Float(max(pos.count, 1))
                    let fold = -(mx >= 0 ? 1 : -1) * Float.pi / 2 * 0.97
                    piv.isHidden = true; piv.simdEulerAngles.y = fold
                    st.wings.append((piv, fold))
                } else {
                    st.node.addChildNode(mesh)
                    if p.folded == true { st.folded.append(mesh) }
                }
                continue
            }
            if p.control != nil, let h = p.hinge {
                let a = SIMD3(h[0], h[1], h[2]), b = SIMD3(h[3], h[4], h[5])
                var ax = simd_normalize(b - a); if ax.x < 0 { ax = -ax }
                let piv = SCNNode(); piv.simdPosition = a; piv.addChildNode(mesh); root.addChildNode(piv)
                controls.append(ControlSurface(piv, ax, p.control!, p.side))
            } else {
                root.addChildNode(mesh)
                if p.name == "Fuselage" && p.mat == "body" { fuselage = mesh }
            }
            for i in stride(from: 0, to: pos.count, by: 23) { allPts.append(pos[i]) }
        }
        for g in ms.model.gear { buildGear(g, ms) }
        buildDoors(ms.livery.BAYS)
        buildHull(allPts)
        buildEffects(ms)
    }

    // MARK: materials
    private func pbr(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat, rough: Float, metal: Float, clear: Float = 0) -> SCNMaterial {
        let m = SCNMaterial(); m.lightingModel = .physicallyBased
        m.diffuse.contents = NSColor(calibratedRed: r, green: g, blue: b, alpha: 1)
        m.roughness.contents = rough; m.metalness.contents = metal
        if clear > 0 { m.clearCoat.contents = clear; m.clearCoatRoughness.contents = 0.15 }
        return m
    }
    private lazy var mats: [String: SCNMaterial] = [
        "black": pbr(0.07, 0.075, 0.085, rough: 0.32, metal: 0.55, clear: 0.6),
        "yellow": pbr(0.80, 0.62, 0.18, rough: 0.45, metal: 0.05),
        "nozzle": pbr(0.16, 0.15, 0.15, rough: 0.28, metal: 0.95),
        "duct": pbr(0.10, 0.11, 0.12, rough: 0.75, metal: 0.2),
        "tyre": pbr(0.035, 0.035, 0.035, rough: 0.88, metal: 0),
        "strut": pbr(0.80, 0.81, 0.83, rough: 0.16, metal: 1.0),
        "hub": pbr(0.55, 0.57, 0.60, rough: 0.32, metal: 0.85),
        // weapons bay: primer-grey liner, slightly greener door insides, satin aluminium frames
        "bay": { let m = pbr(0.30, 0.32, 0.31, rough: 0.78, metal: 0.05); m.isDoubleSided = true; return m }(),
        "bayin": { let m = pbr(0.42, 0.45, 0.40, rough: 0.7, metal: 0.05); m.isDoubleSided = true; return m }(),
        "bayframe": pbr(0.46, 0.48, 0.50, rough: 0.45, metal: 0.6),
    ]
    private func makeMaterials(_ lv: LiveryBounds) {
        func tex(_ n: String) -> SCNMaterialProperty {
            let mode = ProcessInfo.processInfo.environment["MANTIS_TEXMODE"] ?? "mtl"
            var contents: Any = NSImage(contentsOf: Res.url(n)) as Any
            if mode == "cg", let src = CGImageSourceCreateWithURL(Res.url(n) as CFURL, nil), let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) { contents = cg }
            if mode == "mtl", let dev = Aircraft.device {
                let loader = MTKTextureLoader(device: dev)
                if let t = try? loader.newTexture(URL: Res.url(n), options: [.generateMipmaps: true, .SRGB: n.contains("color"), .textureStorageMode: MTLStorageMode.private.rawValue]) { contents = t }
            }
            let p = SCNMaterialProperty(contents: contents)
            p.mipFilter = .linear; p.minificationFilter = .linear; p.magnificationFilter = .linear; p.maxAnisotropy = 16
            return p
        }
        func mk(_ bn: String, _ bhn: String) -> SCNMaterial {
            let top = tex("livery_top_color.jpg"), side = tex("livery_side_color.jpg"), b = tex(bn)
            let topH = tex("livery_top_height.png"), sideH = tex("livery_side_height.png"), bh = tex(bhn)
            let m = SCNMaterial(); m.lightingModel = .physicallyBased
            m.diffuse.contents = NSColor.white
            let lOverride = ProcessInfo.processInfo.environment["MANTIS_LSHADER"].flatMap { try? String(contentsOfFile: $0, encoding: .utf8) }
            m.shaderModifiers = [.surface: lOverride ?? Shaders.livery]
            let ts = ProcessInfo.processInfo.environment["MANTIS_TEXSET"] ?? "all"
            if ts == "all" || ts == "color" { m.setValue(top, forKey: "lvTop"); m.setValue(side, forKey: "lvSide"); m.setValue(b, forKey: "lvBot") }
            if ts == "all" || ts == "height" { m.setValue(topH, forKey: "lvTopH"); m.setValue(sideH, forKey: "lvSideH"); m.setValue(bh, forKey: "lvBotH") }
            for (k, v) in [("lvMinX", lv.x0), ("lvMinY", lv.y0), ("lvMinZ", lv.z0), ("lvSizeX", lv.x1 - lv.x0), ("lvSizeY", lv.y1 - lv.y0),
                           ("lvSizeZ", lv.z1 - lv.z0), ("lvOffX", 0), ("lvOffY", 0), ("lvOffZ", 0)] { m.setValue(NSNumber(value: v), forKey: k) }
            m.setValue(NSNumber(value: 0.011), forKey: "bump")
            let dt = SCNMaterialProperty(contents: DetailNoise.texture); dt.wrapS = .repeat; dt.wrapT = .repeat
            m.setValue(dt, forKey: "detailTex")
            m.setValue(NSNumber(value: nozzleZ.1 - 1.5), forKey: "sootZ0"); m.setValue(NSNumber(value: nozzleZ.1 - 0.1), forKey: "sootZ1")
            m.setValue(NSNumber(value: nozzleY), forKey: "sootY")
            return m
        }
        bodyMaterial = mk("livery_bot_color.jpg", "livery_bot_height.png")
        doorMaterial = ProcessInfo.processInfo.environment["MANTIS_NODOOR"] != nil ? bodyMaterial.copy() as! SCNMaterial : mk("livery_botdoor_color.jpg", "livery_botdoor_height.png")
        doorMaterial.isDoubleSided = true
    }
    private func liveryCopy(_ base: SCNMaterial, offset: SIMD3<Float>) -> SCNMaterial {
        if offset == .zero { return base }
        let m = base.copy() as! SCNMaterial
        for k in Aircraft.liveryKeys { if let v = base.value(forKey: k) { m.setValue(v, forKey: k) } }     // copy() drops custom bindings
        m.setValue(NSNumber(value: offset.x), forKey: "lvOffX"); m.setValue(NSNumber(value: offset.y), forKey: "lvOffY"); m.setValue(NSNumber(value: offset.z), forKey: "lvOffZ")
        return m
    }
    private lazy var nozzleMat: SCNMaterial = {
        let m = SCNMaterial(); m.lightingModel = .physicallyBased
        m.shaderModifiers = [.surface: Shaders.nozzle]
        m.setValue(NSNumber(value: nozzleZ.0), forKey: "nzZ0"); m.setValue(NSNumber(value: nozzleZ.1), forKey: "nzZ1")
        m.setValue(SCNMaterialProperty(contents: DetailNoise.texture), forKey: "detailTex")
        return m
    }()
    private func material(for name: String, offset: SIMD3<Float>, part: String = "") -> SCNMaterial {
        if name == "body" { return liveryCopy(bodyMaterial, offset: offset) }
        if name == "bodydoor" { return liveryCopy(doorMaterial, offset: offset) }
        if part == "Tail Nozzle" { return nozzleMat }
        return mats[name] ?? mats["strut"]!
    }

    // MARK: gear + doors
    private func buildGear(_ g: GearInfo, _ ms: ModelStore) {
        let u = GearUnit(g)
        u.node.simdTransform = u.D
        u.wheel.simdPosition = u.wheelBase
        u.node.addChildNode(u.wheel)
        var legPts: [SIMD3<Float>] = []
        for m in g.meshes {
            let pos = ms.positions(m.vOffset, m.vCount)
            if !m.wheel { legPts += pos; continue }                 // the VSP leg is replaced by the detailed strut
            let geo = MeshBuilder.geometry(positions: pos, indices: ms.indices(m.iOffset, m.iCount), crease: 40, translate: u.wheelBase)
            if m.mat == "tyre" {
                let tm = GearMats.tyre(radius: g.wheel.radius, width: g.wheel.width); geo.materials = [tm]; u.tyreMat = tm
            } else { geo.materials = [mats[m.mat] ?? mats["strut"]!] }
            u.wheel.addChildNode(SCNNode(geometry: geo))
        }
        u.buildDetail(legPts: legPts, wheelWidth: g.wheel.width)
        if let ps = u.smoke { let e = SCNNode(); e.simdPosition = u.contact + SIMD3(0, 0.1, 0); root.addChildNode(e); e.addParticleSystem(ps) }
        root.addChildNode(u.node)
        gear.append(u)
    }

    private func lowY(_ x: Float, _ z: Float) -> Float? {
        guard let f = fuselage else { return nil }
        let hits = f.hitTestWithSegment(from: SCNVector3(x, -4, z), to: SCNVector3(x, 3, z),
                                        options: [SCNHitTestOption.backFaceCulling.rawValue: false,
                                                  SCNHitTestOption.searchMode.rawValue: SCNHitTestSearchMode.all.rawValue])
        return hits.map { Float($0.localCoordinates.y) }.min()
    }

    private func buildDoors(_ bays: [Bay]) {
        func door(_ x0: Float, _ x1: Float, _ z0: Float, _ z1: Float, hingeX: Float, sign: Float, maxA: Float) {
            let NX = 8, NZ = 14
            var v: [SIMD3<Float>] = [], idx: [UInt32] = []
            for j in 0...NZ { for i in 0...NX {
                let x = x0 + (x1 - x0) * Float(i) / Float(NX), z = z0 + (z1 - z0) * Float(j) / Float(NZ)
                let y = (lowY(x, z) ?? lowY(x * 0.7, z) ?? -0.6) - 0.006
                v.append(SIMD3(x, y, z))
            } }
            for j in 0..<NZ { for i in 0..<NX {
                let a = UInt32(j * (NX + 1) + i), b = a + 1, c = a + UInt32(NX + 2), d = a + UInt32(NX + 1)
                idx += [a, b, c, a, c, d]
            } }
            let edge = v.filter { abs($0.x - hingeX) < 1e-5 }
            let H = SIMD3(hingeX, edge.map { $0.y }.reduce(0, +) / Float(max(edge.count, 1)), (z0 + z1) / 2)
            let geo = MeshBuilder.geometry(positions: v, indices: idx, crease: 60, translate: H)
            geo.materials = [liveryCopy(doorMaterial, offset: H)]
            let piv = SCNNode(); piv.simdPosition = H; piv.addChildNode(SCNNode(geometry: geo)); root.addChildNode(piv)
            doors.append(Door(piv, SIMD3(0, 0, 1), sign, maxA))
        }
        for b in bays {
            if !b.nose && !gearDoors.isEmpty { continue }              // main wells have real doors cut from the skin
            if b.nose {
                let xm = (b.x0 + b.x1) / 2
                door(b.x0, xm - 0.004, b.z0, b.z1, hingeX: b.x0, sign: -1, maxA: 1.45)
                door(xm + 0.004, b.x1, b.z0, b.z1, hingeX: b.x1, sign: 1, maxA: 1.45)
            } else {
                let outer = abs(b.x0) > abs(b.x1) ? b.x0 : b.x1
                door(b.x0, b.x1, b.z0, b.z1, hingeX: outer, sign: outer < 0 ? -1 : 1, maxA: 1.75)
            }
        }
        // leg doors ride on the strut and sit flush at the strut exit when stowed
        for u in gear {
            let S = u.matrix(stow: 1), Sinv = S.inverse
            let w: Float = u.nose ? 0.14 : 0.2, l: Float = 0.22
            var v: [SIMD3<Float>] = [], idx: [UInt32] = []
            for j in 0...4 { for i in 0...3 {
                let x = u.pivot.x - w / 2 + w * Float(i) / 3, z = u.pivot.z - 0.12 + l * Float(j) / 4
                let y = (lowY(x, z) ?? u.pivot.y - 0.05) - 0.007
                let p = Sinv * SIMD4(x, y, z, 1)
                v.append(SIMD3(p.x, p.y, p.z))
            } }
            for j in 0..<4 { for i in 0..<3 { let a = UInt32(j * 4 + i), b = a + 1, c = a + 5, d = a + 4; idx += [a, b, c, a, c, d] } }
            let geo = MeshBuilder.geometry(positions: v, indices: idx, crease: 60)
            let m = mats["nozzle"]!.copy() as! SCNMaterial
            m.diffuse.contents = NSColor(calibratedRed: 0.5, green: 0.52, blue: 0.55, alpha: 1); m.metalness.contents = 0.2; m.roughness.contents = 0.55; m.isDoubleSided = true
            geo.materials = [m]
            u.node.addChildNode(SCNNode(geometry: geo))
        }
    }

    private func buildHull(_ pts: [SIMD3<Float>]) {
        tipR = pts.max { $0.x < $1.x } ?? .zero
        tipL = pts.min { $0.x < $1.x } ?? .zero
        let tail = pts.max { $0.z < $1.z } ?? .zero
        var dirs: [SIMD3<Float>] = [SIMD3(0, -1, 0)]
        for a in 0..<26 {
            let t = Float(a) / 26 * 2 * .pi
            dirs.append(simd_normalize(SIMD3(cos(t), -0.35, sin(t)))); dirs.append(simd_normalize(SIMD3(cos(t), -0.9, sin(t))))
        }
        hull = dirs.compactMap { d in pts.max { simd_dot($0, d) < simd_dot($1, d) } } + [tipR, tipL, tail]
    }

    // MARK: effects
    private func buildEffects(_ ms: ModelStore) {
        // nozzle exit = aft-most ring of the "Tail Nozzle" part
        var zmax: Float = -1e9, ys: [Float] = []
        if let p = ms.model.parts.first(where: { $0.name == "Tail Nozzle" }) {
            let pos = ms.positions(p.vOffset, p.vCount)
            zmax = pos.map { $0.z }.max() ?? 5
            ys = pos.filter { $0.z > zmax - 0.05 }.map { $0.y }
        }
        let ny = ys.isEmpty ? 0.13 : ys.reduce(0, +) / Float(ys.count)
        let disc = SCNCylinder(radius: 0.27, height: 0.01); disc.radialSegmentCount = 32
        let hm = SCNMaterial(); hm.lightingModel = .constant; hm.diffuse.contents = NSColor.black
        hm.emission.contents = NSColor(calibratedRed: 1.0, green: 0.42, blue: 0.12, alpha: 1)
        disc.materials = [hm]
        heat.geometry = disc; heat.eulerAngles.x = .pi / 2; heat.simdPosition = SIMD3(0, ny, zmax - 0.04)
        root.addChildNode(heat)
        let g = SCNPlane(width: 1.3, height: 1.3)
        let gm = SCNMaterial(); gm.lightingModel = .constant; gm.diffuse.contents = Tex.glow; gm.blendMode = .add; gm.writesToDepthBuffer = false
        g.materials = [gm]
        exhaust.geometry = g; exhaust.constraints = [SCNBillboardConstraint()]; exhaust.simdPosition = SIMD3(0, ny, zmax + 0.3)
        exhaust.castsShadow = false
        root.addChildNode(exhaust)

        func nav(_ p: SIMD3<Float>, _ c: NSColor, _ s: CGFloat) -> SCNNode {
            let pl = SCNPlane(width: s, height: s)
            let m = SCNMaterial(); m.lightingModel = .constant; m.diffuse.contents = Tex.glow; m.multiply.contents = c
            m.blendMode = .add; m.writesToDepthBuffer = false; pl.materials = [m]
            let n = SCNNode(geometry: pl); n.constraints = [SCNBillboardConstraint()]; n.simdPosition = p; n.castsShadow = false
            root.addChildNode(n); return n
        }
        navR = nav(tipR, NSColor(calibratedRed: 0.15, green: 0.6, blue: 0.22, alpha: 1), 0.22)
        navL = nav(tipL, NSColor(calibratedRed: 0.6, green: 0.12, blue: 0.1, alpha: 1), 0.22)
        strobe = nav(hull.last ?? .zero, NSColor(white: 0.8, alpha: 1), 0.7)

        for (ps, tip) in [(vortexR, tipR), (vortexL, tipL)] {
            ps.particleImage = Tex.soft
            ps.birthRate = 0
            ps.particleLifeSpan = 0.9
            ps.particleSize = 0.12
            ps.particleColor = NSColor(white: 1, alpha: 0.35)
            ps.emitterShape = SCNSphere(radius: 0.02)
            ps.isLocal = false
            ps.blendMode = .alpha
            ps.isLightingEnabled = false
            ps.particleVelocity = 0
            let sz = CAKeyframeAnimation(); sz.values = [0.1, 0.35]; sz.keyTimes = [0, 1]
            let op = CAKeyframeAnimation(); op.values = [0.5, 0.0]; op.keyTimes = [0, 1]
            ps.propertyControllers = [.size: SCNParticlePropertyController(animation: sz), .opacity: SCNParticlePropertyController(animation: op)]
            let n = SCNNode(); n.simdPosition = tip; root.addChildNode(n); n.addParticleSystem(ps)
        }
    }

    // MARK: per-frame
    func update(st: SimState, dt: Float, time: Float) {
        root.simdPosition = st.pos
        root.simdOrientation = st.q
        for c in controls {
            var a: Float = 0
            switch c.kind {
            case "aileron": a = (c.side == "R" ? -1 : 1) * st.da * 20 * DEG
            case "flap": a = st.flaps * 32 * DEG
            case "ruddervator": a = (-st.de * 22 + (c.side == "R" ? 1 : -1) * st.dr * 18) * DEG
            default: break
            }
            c.pivot.simdOrientation = simd_quatf(angle: a, axis: c.axis)
        }
        let fwdSpeed = simd_dot(st.vel, st.q.act(SIMD3(0, 0, -1)))
        let V = simd_length(st.vel)
        for u in gear {
            let lag: Float = u.nose ? 0 : 0.06
            let f = 1 - smoothf(GEAR_SWING.0 + lag, GEAR_SWING.1 + lag * 0.3, st.gear)
            u.node.simdTransform = u.matrix(stow: f)
            u.node.isHidden = st.gear < 0.01
            if u.stowPrev > 0.001 && f <= 0.001 && !st.onGround { u.bounceT = 0; thunk += 0.8 }   // down-lock: the oleo tops out and rebounds
            if u.stowPrev < 0.999 && f >= 0.999 { thunk += 0.5 }                                  // up-lock
            u.stowPrev = f
            u.bounceT += dt
            // oleo + tyre share the compression the physics reports: the tyre takes the first couple of centimetres
            let contact = u.compress > 0.0005 && st.gear > 0.97
            let tyreDef = min(0.022, u.compress * 0.35)
            var c = clampf((u.compress - tyreDef) / max(u.axisU.y, 0.5), 0, u.stroke)
            c += 0.035 * exp(-u.bounceT * 5) * abs(sin(u.bounceT * 17))
            u.slider.simdPosition = u.axisU * c
            u.updateLinks(compression: c)
            u.tyreMat?.setValue(NSNumber(value: 0.003 + tyreDef), forKey: "defl")
            // nose-wheel steering follows the rudder like the physics; centred in the air
            if u.nose {
                let tgt: Float = contact ? -st.rud * 0.45 * (1 - smoothf(15, 40, V)) : 0
                u.steerAngle += (tgt - u.steerAngle) * (1 - exp(-dt * 8))
                u.steer.simdTransform = .translation(u.top) * .rotation(axis: u.axisU, angle: u.steerAngle) * .translation(-u.top)
                (u.taxiLamp?.geometry?.firstMaterial)?.emission.intensity = CGFloat(st.gear > 0.99 ? 3 : 0)
            }
            // wheel spin: spin-up on touchdown takes a moment, and that skid makes smoke
            if contact {
                let target = fwdSpeed / u.radius
                let skid = abs(target - u.spin) * u.radius
                if !u.contactPrev && skid > 6 {
                    u.smokeT = 0.22; u.smoke?.birthRate = CGFloat(min(1500, skid * 26))
                    chirp = max(chirp, min(1, skid / 55))
                    if Aircraft.debug { print(String(format: "touchdown %@ skid %.0f m/s  t=%.2f", u.nose ? "nose" : "main", skid, CACurrentMediaTime())); fflush(stdout) }
                }
                u.spin += (target - u.spin) * (1 - exp(-dt / 0.07))
            } else { u.spin *= exp(-dt * (st.gear < 0.95 ? 3 : 0.4)) }
            u.contactPrev = contact
            if u.smokeT > 0 { u.smokeT -= dt; if u.smokeT <= 0 { u.smoke?.birthRate = 0 } }
            u.wheel.simdOrientation = simd_quatf(angle: -u.spin * dt, axis: SIMD3(1, 0, 0)) * u.wheel.simdOrientation
        }
        let open = smoothf(GEAR_DOORS_OPEN.0, GEAR_DOORS_OPEN.1, st.gear) * (1 - smoothf(GEAR_DOORS_CLOSE.0, GEAR_DOORS_CLOSE.1, st.gear))
        for d in doors { d.pivot.simdOrientation = simd_quatf(angle: d.sign * d.maxAngle * smoothf(0, 1, open), axis: d.axis) }
        for d in gearDoors.values { d.pivot.simdOrientation = simd_quatf(angle: d.sign * Aircraft.GEAR_DOOR_ANGLE * smoothf(0, 1, open), axis: d.axis) }
        // bay doors: quick hydraulic swing with a slight overshoot as they hit the stops
        let bo = bayOpen, ease = bo < 1 ? smoothf(0, 1, bo) : 1
        let kick = bo > 0.7 ? sin((bo - 0.7) / 0.3 * .pi) * 0.04 : 0
        for d in bayDoors.values { d.pivot.simdOrientation = simd_quatf(angle: d.sign * Aircraft.BAY_DOOR_ANGLE * (ease + kick), axis: d.axis) }
        let thr = st.crashed ? 0 : st.throttle
        exhaust.opacity = CGFloat(max(0, thr - 0.82) * 1.6); exhaust.simdScale = SIMD3(repeating: 0.45 + 0.4 * thr)     // only a hint of flame near full power
        let hot = max(0, thr - 0.55) / 0.45
        (heat.geometry?.firstMaterial)?.emission.intensity = CGFloat(0.6 * hot * hot)         // turbine face only glows at high power
        strobe.isHidden = fmodf(time, 1.2) > 0.08
        let vort = st.g > 3.2 && !st.onGround ? (st.g - 3.2) * 260 : 0
        vortexR.birthRate = CGFloat(vort); vortexL.birthRate = CGFloat(vort)
        root.isHidden = st.crashed && st.crashT > 0.15
    }

    // MARK: stores
    func release(st: SimState) -> Bool {
        guard !st.onGround, let key = Aircraft.releaseOrder.first(where: { stores[$0]?.released == false && stores[$0]?.pending == false }), let s = stores[key] else { return false }
        if s.internalBay && bayOpen < 0.98 { s.pending = true; return true }        // doors first; it leaves when they are open
        launch(s, st: st)
        return true
    }

    private func launch(_ s: Store, st: SimState) {
        s.pending = false
        let wp = s.node.simdWorldPosition, wq = s.node.simdWorldOrientation
        s.node.removeFromParentNode()
        root.parent?.addChildNode(s.node)
        s.node.simdWorldPosition = wp; s.node.simdWorldOrientation = wq
        let r = wp - st.pos
        // pylon stores drop off their racks; bay stores are kicked clear of the airflow by the ejector pistons
        s.vel = st.vel + simd_cross(st.w, r) - st.q.act(SIMD3(0, 1, 0)) * (s.internalBay ? 6.5 : 2.5)
        if s.internalBay { bayHold = 1.3 }
        s.released = true; s.t = 0; s.goal = nil
        let fl = SCNPlane(width: 1.6, height: 1.6)
        let fm = SCNMaterial(); fm.lightingModel = .constant; fm.diffuse.contents = Tex.glow; fm.blendMode = .add; fm.writesToDepthBuffer = false
        fl.materials = [fm]
        let flame = SCNNode(geometry: fl); flame.constraints = [SCNBillboardConstraint()]; flame.simdPosition = SIMD3(0, 0, 3.45); flame.opacity = 0
        s.node.addChildNode(flame); s.flame = flame
        let ps = SCNParticleSystem()
        ps.particleImage = Tex.soft; ps.birthRate = 0; ps.particleLifeSpan = 5; ps.particleLifeSpanVariation = 1.5
        ps.particleSize = 0.7; ps.particleColor = NSColor(white: 0.86, alpha: 0.55); ps.particleColorVariation = SCNVector4(0, 0, 0.08, 0)
        ps.emitterShape = SCNSphere(radius: 0.08); ps.isLocal = false; ps.blendMode = .alpha; ps.isLightingEnabled = false
        ps.particleVelocity = 2; ps.particleVelocityVariation = 2; ps.spreadingAngle = 180
        let sz = CAKeyframeAnimation(); sz.values = [0.6, 5.5]; sz.keyTimes = [0, 1]
        let op = CAKeyframeAnimation(); op.values = [0.0, 0.55, 0.0]; op.keyTimes = [0, 0.04, 1]
        ps.propertyControllers = [.size: SCNParticlePropertyController(animation: sz), .opacity: SCNParticlePropertyController(animation: op)]
        let emitter = SCNNode(); emitter.simdPosition = SIMD3(0, 0, 3.6); s.node.addChildNode(emitter); emitter.addParticleSystem(ps)
        s.smoke = ps
    }

    func updateStores(st: SimState, dt: Float) {
        // weapons bay doors: open while a bay store is waiting or has just left, then close
        let waiting = stores.values.contains { $0.pending }
        bayHold = max(0, bayHold - dt)
        let target: Float = (waiting || bayHold > 0 || bayForce) ? 1 : 0
        let prevBay = bayOpen
        bayOpen = clampf(bayOpen + (target > bayOpen ? 1 : -1) * dt / Aircraft.BAY_DOOR_TIME, 0, 1)
        if (prevBay < 1 && bayOpen >= 1) || (prevBay > 0 && bayOpen <= 0) { thunk += 0.45 }
        if bayOpen >= 0.98, let s = Aircraft.releaseOrder.compactMap({ stores[$0] }).first(where: { $0.pending }) { launch(s, st: st) }
        for s in stores.values where s.released && !s.node.isHidden {
            s.t += dt
            let t = s.t, n = s.node
            let f = n.simdWorldOrientation.act(SIMD3(0, 0, -1))
            let motor = t > 1.15
            s.vel.y -= 9.81 * dt * (motor ? 1 - smoothf(1.15, 2.2, t) : 1)
            s.vel *= 1 - 0.02 * dt
            if motor {
                s.vel += f * ((t < 6 ? 70 : 25) * dt)
                if s.goal == nil { var h = SIMD3(st.vel.x, 0, st.vel.z); h = simd_normalize(h); s.goal = simd_normalize(h * cos(4 * DEG) + SIMD3(0, sin(4 * DEG), 0)) }
                let sp = simd_length(s.vel)
                let d = simd_normalize(simd_mix(s.vel / sp, s.goal!, SIMD3(repeating: 1 - exp(-dt * 1.4))))
                s.vel = d * sp
            }
            n.simdWorldPosition += s.vel * dt
            let dir = simd_normalize(s.vel)
            let target = simd_quatf(from: SIMD3(0, 0, -1), to: dir)
            n.simdWorldOrientation = simd_slerp(n.simdWorldOrientation, target, 1 - exp(-dt * (motor ? 3 : 1.2)))
            let k = smoothf(0.35, 0.95, t)
            for (piv, fold) in s.wings { piv.isHidden = t <= 0.35; piv.simdEulerAngles.y = fold * (1 - k) }
            for m in s.folded { m.isHidden = t > 0.35 }
            if motor {
                s.flame?.opacity = 0.95; s.flame?.simdScale = SIMD3(repeating: Float.random(in: 0.9...1.3))
                s.smoke?.birthRate = 320
            }
            if t > 24 || n.simdWorldPosition.y < Terrain.surface(n.simdWorldPosition.x, n.simdWorldPosition.z) { n.isHidden = true; s.smoke?.birthRate = 0 }
        }
    }

    func resetStores() {
        bayOpen = 0; bayHold = 0
        for s in stores.values {
            s.node.removeFromParentNode(); root.addChildNode(s.node)
            s.node.simdPosition = s.home; s.node.simdOrientation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
            s.node.isHidden = false; s.released = false; s.pending = false; s.t = 0
            for (piv, fold) in s.wings { piv.isHidden = true; piv.simdEulerAngles.y = fold }
            for m in s.folded { m.isHidden = false }
            s.flame?.removeFromParentNode(); s.flame = nil
            if let ps = s.smoke { ps.birthRate = 0 }
            s.node.childNodes.filter { !($0.particleSystems ?? []).isEmpty }.forEach { $0.removeFromParentNode() }
            s.smoke = nil
        }
    }
    var storesLeft: Int { stores.values.filter { !$0.released && !$0.pending }.count }
}

import AppKit
import MetalKit
import MetalFX
import MetalPerformanceShaders
import SceneKit

/// Renders the SceneKit scene at a reduced internal resolution and upscales it to the window with MetalFX
/// (edge-adaptive spatial upscaling; bilinear fallback). Keyboard + mouse go to the input manager.
final class RenderView: MTKView, MTKViewDelegate {
    let sceneRenderer: SCNRenderer
    private let queue: MTLCommandQueue
    private var colorTex: MTLTexture?, depthTex: MTLTexture?
    private var scaler: MTLFXSpatialScaler?
    private var bilinear: MPSImageBilinearScale
    var renderScale: Double
    weak var input: InputManager?
    private var last: NSPoint?
    private var autoShot = ProcessInfo.processInfo.environment["MANTIS_AUTOSHOT"]
    private let autoShotAt = Double(ProcessInfo.processInfo.environment["MANTIS_AUTOSHOT_AT"] ?? "") ?? 10
    private let startTime = CACurrentMediaTime()

    init(frame: NSRect, scene: SCNScene, pointOfView: SCNNode, delegate: SCNSceneRendererDelegate, scale: Double) {
        let dev = GPUTex.device
        sceneRenderer = SCNRenderer(device: dev, options: nil)
        queue = dev.makeCommandQueue()!
        bilinear = MPSImageBilinearScale(device: dev)
        renderScale = scale
        super.init(frame: frame, device: dev)
        sceneRenderer.scene = scene
        sceneRenderer.pointOfView = pointOfView
        sceneRenderer.delegate = delegate
        sceneRenderer.isPlaying = true
        colorPixelFormat = .bgra8Unorm_srgb
        depthStencilPixelFormat = .invalid
        framebufferOnly = false
        preferredFramesPerSecond = 120
        self.delegate = self
    }
    required init(coder: NSCoder) { fatalError() }

    private func ensureTargets(outW: Int, outH: Int) {
        let w = max(Int(Double(outW) * renderScale), 64), h = max(Int(Double(outH) * renderScale), 64)
        if let c = colorTex, c.width == w, c.height == h, scaler?.outputWidth == outW, scaler?.outputHeight == outH { return }
        let cd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: w, height: h, mipmapped: false)
        cd.usage = [.renderTarget, .shaderRead]; cd.storageMode = .private
        colorTex = device!.makeTexture(descriptor: cd)
        let dd = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float_stencil8, width: w, height: h, mipmapped: false)
        dd.usage = [.renderTarget]; dd.storageMode = .private
        depthTex = device!.makeTexture(descriptor: dd)
        let sd = MTLFXSpatialScalerDescriptor()
        sd.inputWidth = w; sd.inputHeight = h; sd.outputWidth = outW; sd.outputHeight = outH
        sd.colorTextureFormat = .bgra8Unorm_srgb; sd.outputTextureFormat = .bgra8Unorm_srgb
        sd.colorProcessingMode = .perceptual
        scaler = MTLFXSpatialScalerDescriptor.supportsDevice(device!) ? sd.makeSpatialScaler(device: device!) : nil
        print("render target \(w)x\(h) → \(outW)x\(outH) \(scaler != nil ? "MetalFX" : "bilinear")"); fflush(stdout)
    }

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        guard let drawable = currentDrawable else { return }
        let out = drawable.texture
        ensureTargets(outW: out.width, outH: out.height)
        guard let color = colorTex, let depth = depthTex, let cb = queue.makeCommandBuffer() else { return }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = color
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.depthAttachment.texture = depth
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare
        pass.depthAttachment.clearDepth = 1
        pass.stencilAttachment.texture = depth
        pass.stencilAttachment.loadAction = .clear
        pass.stencilAttachment.storeAction = .dontCare
        sceneRenderer.render(atTime: CACurrentMediaTime(), viewport: CGRect(x: 0, y: 0, width: color.width, height: color.height),
                             commandBuffer: cb, passDescriptor: pass)
        if let s = scaler {
            s.colorTexture = color; s.outputTexture = out
            s.encode(commandBuffer: cb)
        } else {
            bilinear.encode(commandBuffer: cb, sourceTexture: color, destinationTexture: out)
        }
        if let path = autoShot, CACurrentMediaTime() - startTime > autoShotAt {       // self-test: save what is on screen, optionally quit
            autoShot = nil
            let w = out.width, h = out.height
            cb.addCompletedHandler { _ in
                var px = [UInt8](repeating: 0, count: w * h * 4)
                out.getBytes(&px, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
                for i in stride(from: 0, to: px.count, by: 4) { px.swapAt(i, i + 2); px[i + 3] = 255 }
                let cs = CGColorSpace(name: CGColorSpace.sRGB)!
                if let ctx = CGContext(data: &px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: cs, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
                   let img = ctx.makeImage(), let png = NSBitmapImageRep(cgImage: img).representation(using: .png, properties: [:]) {
                    try? png.write(to: URL(fileURLWithPath: path)); print("auto shot \(w)x\(h) -> \(path)"); fflush(stdout)
                }
                if ProcessInfo.processInfo.environment["MANTIS_AUTOQUIT"] != nil { DispatchQueue.main.async { NSApp.terminate(nil) } }
            }
        }
        cb.present(drawable)
        cb.commit()
    }

    // MARK: input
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

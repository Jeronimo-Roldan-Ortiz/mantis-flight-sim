// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "MantisSim",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "MantisSim",
            path: "Sources/MantisSim",
            swiftSettings: [.unsafeFlags(["-Ounchecked"])],
            linkerSettings: [
                .linkedFramework("SceneKit"), .linkedFramework("GameController"),
                .linkedFramework("CoreHaptics"), .linkedFramework("AVFoundation"),
                .linkedFramework("SwiftUI"), .linkedFramework("AppKit"),
                .linkedFramework("MetalFX"), .linkedFramework("MetalPerformanceShaders"), .linkedFramework("MetalKit"),
            ]
        )
    ],
    swiftLanguageVersions: [.v5]
)

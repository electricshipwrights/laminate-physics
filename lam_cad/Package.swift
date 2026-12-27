// swift-tools-version: 5.9
import PackageDescription

// `cad_import.lamp`: a native Lam Studio plugin that reads STEP, IGES and Rhino 3DM files.
//
//   CadImport        Pure-Swift readers, NURBS B-rep model and trimmed-surface tessellator
//                    (Foundation only: builds on macOS and Linux).
//   CadImportPlugin  `lam_bundle_descriptor()` shim exposing CadImport through the Laminate
//                    `.lamp` bundle ABI (`libkernels.dylib`).
//   cad-import       Command-line front end (STL / summary), used by the validation scripts.
let package = Package(
    name: "LamCad",
    products: [
        .library(name: "CadImport", targets: ["CadImport"]),
        .library(name: "kernels", type: .dynamic, targets: ["CadImportPlugin"]),
        .executable(name: "cad-import", targets: ["cad-import"]),
    ],
    targets: [
        .target(name: "CLamBundleABI", path: "Sources/CLamBundleABI", publicHeadersPath: "include"),
        .target(name: "CadImport", path: "Sources/CadImport"),
        .target(name: "CadImportPlugin", dependencies: ["CadImport", "CLamBundleABI"], path: "Sources/CadImportPlugin"),
        .executableTarget(name: "cad-import", dependencies: ["CadImport", "CadImportPlugin"], path: "Sources/cad-import"),
        .testTarget(
            name: "CadImportTests",
            dependencies: ["CadImport", "CadImportPlugin", "CLamBundleABI"],
            path: "Tests/CadImportTests",
            resources: [.copy("Fixtures")]
        ),
    ]
)

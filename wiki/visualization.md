+++
title = "Visualization (render, serve, view)"
slug = "visualization"
category = "CLI & Workflows"
summary = "Three ways to inspect Laminate Physics runs: headless cross-platform lamx render (PNG/APNG/MP4/.vtr), remote WebGL2 + SSE browser streaming via lamx serve / --serve, and native macOS Metal Lam Studio via lamx view."
aliases = ["Visualization", "lamx render", "lamx serve", "lamx view", "Lam Studio"]
nav_order = 3

[infobox]
subtitle = "Headless, Remote Browser & Native Metal"
[[infobox.rows]]
label = "Headless"
value = "`lamx render sdf|slice|wave|isosurface|sequence`"
[[infobox.rows]]
label = "Remote browser"
value = "`lamx serve` & `--serve` (WebGL2 + SSE, Tailscale)"
[[infobox.rows]]
label = "Native macOS"
value = "`lamx view mesh|sdf|play|plot|snapshot` (Lam Studio)"
[[infobox.rows]]
label = "Interactive gallery"
value = "[3D Results Viewer](results.html)"
[[infobox.rows]]
label = "Sources"
value = "`crates/lam-render/`, `lam_sdf_brick/sdf_raymarch.lay`"
+++

Every solver in `lamx` emits the same typed [[SDFBrick]], `WaveFieldArtifact`, `VolumeFieldArtifact`, `TableArtifact`, and `SequenceManifest` outputs, feeding three visualization backends without solver-specific conversion scripts.

## 1. Headless rendering (`lamx render`)

Works identically on macOS Metal GPUs and Linux C99 CPUs—producing PNG stills, pure-Rust APNG animations, storyboard contact sheets, H.264 MP4s (via `ffmpeg`), oriented Surface Nets `.stl` isosurfaces (e.g., α = 0.5 free surfaces), and ParaView `.vtr` files:

```bash
# 3D SDF + wave-field raymarch with 2x2 HDR SSAA and ACES tone mapping
lamx render sdf hull_sdf --wave wake.wave.json --ssaa 2 -o wake.png

# 2D orthogonal CFD slice (alpha, velocity, vorticity, pressure, eddy viscosity, SDF)
lamx render slice tank.field.json --field alpha --axis y --coord 0.0 -o slice.png

# Top-down wave elevation heatmap & Surface Nets .stl isosurface
lamx render wave wake.wave.json -o wave_map.png
lamx render isosurface tank.field.json --field alpha --iso 0.5 -o free_surface.stl

# Re-render a saved snapshots_dir with new camera angles or split layout
lamx render sequence tow_snaps --brick hull_sdf --layout split --apng out.apng
```

## 2. Live remote browser viewer (`lamx serve` & `--serve`)

`lamx serve` is a zero-dependency HTTP + Server-Sent Events server embedding Laminate Physics's native browser WebGL2 [[SDFBrick]] and 6-DOF free-surface raymarcher (the same viewer powering the [3D Interactive Results Gallery](results.html)):

- Streams raw format-v2 bricks and time-stepped wave fields for 60 fps local orbiting over SSH or Tailscale (`--tailscale`).
- Supports synchronized A/B hull comparison (`--compare`), [[Reverse-mode @grad]] adjoint heatmaps, 6-DOF telemetry plots, and 2D CFD slices.
- Pass `--serve --serve-tailscale --serve-hold` to any `lamx run`, `lamx interfoam`, or `lamx seakeeping` command to watch live frames arrive while the solver runs.

```bash
lamx serve tow_snaps --brick hull_sdf --tailscale --port 8765
lamx serve hull_sdf --compare opt_sdf --tailscale
lamx seakeeping tank --brick hull_sdf --stretched --steps 120 --frame-every 4 --serve --serve-tailscale --serve-hold
```

## 3. Native macOS Metal viewer (`lamx view` / Lam Studio)

On macOS, `lamx view` connects to [Lam Studio](https://electricshipwrights.github.io/laminate/studio.html) over a user-only `0600` Unix socket for native 60–120 FPS interactive 3D meshes, live Metal GPU `sdf_raymarch` windows, wave sequence playback, Retina 2D polar plots, and offscreen supersampled snapshots:

```bash
lamx view status
lamx view mesh hull.stl --id hull_mesh
lamx view sdf hull_sdf --wave wake.wave.json --show-lines
lamx view play hull_sdf --waves-dir tow_snaps --fps 15
lamx view snapshot --out studio_shot.png
```

## See also

- [[workflow.toml]] — embedding `render.*` and `view.*` steps inside workflows
- [[CLI & Workflows (lamx)]] — full list of 9 visualization ops and artifact formats
- [[SDFBrick]] — why the raymarcher renders the exact geometry seen by the solver

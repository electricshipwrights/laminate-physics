//! Cross-platform headless GPU/CPU rendering for `laminate-physics`:
//! - 3D two-level SDF brick & dynamic wave-field raymarching (`lam_sdf_brick/sdf_raymarch.lay`)
//!   on Apple Metal GPU or C99 CPU,
//! - 2D orthogonal CFD volume slice colormaps (`alpha`, `u_mag`, `vorticity_mag`, `p_rgh`, `nu_t`,
//!   `phi`, `alpha_v`) with free-surface `alpha = 0.5` contour & solid body masking,
//! - 2D top-down wave elevation `eta(x, y)` diverging colormaps.

pub mod raymarch;
pub mod slice;
pub mod video;

pub use lam_gen_sdf_raymarch as sdf_raymarch_gen;

pub use raymarch::{SdfRaymarchRenderer, SdfRenderMode, SdfRenderOptions, SdfRenderSummary};
pub use slice::{
    ColorMap, SliceAxis, SliceRenderOptions, SliceRenderSummary, WaveRenderOptions,
    WaveRenderSummary, render_volume_slice_png, render_volume_slice_rgb, render_wave_field_png,
};
pub use video::{
    FrameLayout, VideoOutputConfig, VideoSequenceSummary, VideoSequenceWriter,
    stack_frames_vertical, write_storyboard_png,
};

pub const RENDER_GUIDE_MD: &str = r#"# Headless CFD, Free-Surface & 3D SDF Rendering (`lamx render`)

Renders publication-ready PNGs, 3D free-surface `.stl` meshes, and ParaView `.vtr` volume fields
headlessly on macOS (Apple Metal GPU or CPU) and Linux (C99 CPU) with zero Python or GUI
dependencies.

## Commands

```bash
# 3D raymarched hull + optional dynamic wave field PNG (modes: shaded, cutcell, cutaway, zebra, diag, adjoint)
lamx render sdf hull.sdf --wave wake.wave.json --mode shaded --ssaa 2 -o hull_wake.png

# 2D orthogonal CFD volume slice PNG (supports uniform & stretched InterFoam / LES / Seakeeping fields)
lamx render slice tank.field.json --field alpha --axis y --coord 0.0 -o slice_alpha.png
lamx render slice tank.field.json --field u_mag --axis y --coord 0.0 --cmap viridis -o slice_vel.png
lamx render slice tank.field.json --field vorticity_mag --axis y --coord 0.0 --cmap turbo -o slice_vort.png

# 2D top-down wave elevation eta(x, y) heatmap PNG
lamx render wave wake.wave.json -o wave_eta.png

# Pure-Rust 3D Surface Nets isosurface extraction (e.g. VOF alpha = 0.5 free surface -> STL)
lamx render isosurface tank.field.json --field alpha --iso 0.5 -o free_surface.stl

# Offline re-rendering of a saved CFD snapshot directory (`--snapshots-dir`) to APNG / MP4 / Storyboard
lamx render sequence tank_snaps --brick hull.sdf --layout split --slice-field u_mag \
  --fps 15 --apng wake_vel.apng --storyboard wake_vel_sb.png
```
"#;

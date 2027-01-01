//! Pure-Rust STEP (`.step`/`.stp`), IGES (`.iges`/`.igs`), and Rhino 3DM (`.3dm`) CAD importer,
//! trimmed NURBS B-Rep tessellator, and topology/orientation healer (`lam-cad`).

#![forbid(unsafe_code)]

pub mod analytic;
pub mod ear_clip;
pub mod healing;
pub mod iges_reader;
pub mod inflate;
pub mod math;
pub mod model;
pub mod nurbs;
pub mod predicates;
pub(crate) mod refine_mesh;
pub mod rhino_3dm_archive;
pub mod rhino_3dm_reader;
pub(crate) mod step_file;
pub mod step_reader;
pub mod step_writer;
pub(crate) mod surface_sampling;
pub mod tessellate;
pub(crate) mod trim;

use std::fs;
use std::path::Path;

use lam_artifacts::MeshArtifact;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use analytic::Analytic;
pub use math::{Affine, Bounds3, Frame, V2, V3, cross, dot, dot2, length, length_sq, length2, normalize};
pub use model::{
    CadEdge, CadFace, CadFormat, CadMesh, CadModel, EdgeGeometry, LengthUnit, Triangle, TrimSide,
};
pub use nurbs::{Bspline, CadError, NurbsCurve, NurbsSurface};
pub use tessellate::{CadTessellation, TessellationOptions, Tessellator};

pub const CAD_GUIDE_MD: &str = r#"# CAD Import: STEP, IGES & Rhino 3DM (`lamx cad`)

Pure-Rust, cross-platform B-Rep & NURBS CAD reader and trimmed-surface tessellator converting
`.step`/`.stp`, `.iges`/`.igs`, and Rhino `.3dm` files directly into outward-oriented `MeshArtifact`
triangles (`.stl` or in-memory `$step_id` for `lamx sdf bake` in `workflow.toml`).

## Commands

```bash
# Import a STEP / IGES / Rhino 3DM hull or hydrofoil to metres and write watertight binary STL
lamx --json cad import hull.step -o hull.stl --metres --mirror-y

# Inspect CAD model faces, units, sewn boundary fraction, and enclosed volume without writing STL
lamx --json cad import foil.3dm --metres
```

## Options & Conventions
- `--metres` (`to_metres = true` in `workflow.toml`): scales from the CAD file's length unit (`mm`, `in`, `ft`, `m`, ...) into metres.
- `--mirror-y`: mirrors half-hull CAD surfaces across `y = 0` to form a closed full hull.
- Automatic orientation healing (`heal = true` by default) sews adjacent B-Rep face loops and flips inward shells so `signed_volume > 0` (outward normals for `sdf.bake`).
"#;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct CadImportSummary {
    pub format: String,
    pub unit: String,
    pub unit_scale_m: f64,
    pub output_unit: String,
    pub scaled_to_metres: bool,
    pub faces: usize,
    pub meshes: usize,
    pub layers: Vec<String>,
    pub triangles: usize,
    pub area: f64,
    pub signed_volume: f64,
    pub bbox_min: Option<[f64; 3]>,
    pub bbox_max: Option<[f64; 3]>,
    pub tolerance: f64,
    pub max_trim_gap: f64,
    pub sewn_fraction: f64,
    pub reversed_faces: usize,
    pub warnings: Vec<String>,
}

pub struct CadImporter;

impl CadImporter {
    /// Detects STEP, IGES, or Rhino 3DM from leading magic bytes, falling back to file extension.
    pub fn detect_format(data: &[u8], file_name: Option<&str>) -> Option<CadFormat> {
        if data.starts_with(b"3D Geometry File Format ") {
            return Some(CadFormat::Rhino3dm);
        }
        let mut i = 0usize;
        if data.starts_with(&[0xEF, 0xBB, 0xBF]) {
            i = 3;
        }
        while i < data.len() && matches!(data[i], b' ' | b'\t' | b'\n' | b'\r') {
            i += 1;
        }
        if data[i..].starts_with(b"ISO-10303-21") {
            return Some(CadFormat::Step);
        }
        // IGES: fixed 80-column records with 'S' in column 73 (index 72) and digits in 74..=80.
        let eol = data
            .iter()
            .position(|&b| b == b'\n' || b == b'\r')
            .unwrap_or(data.len());
        if eol >= 74 && data[72] == b'S' {
            let seq = &data[73..eol.min(80)];
            if seq.iter().all(|&c| c == b' ' || c.is_ascii_digit())
                && seq.iter().any(u8::is_ascii_digit)
            {
                return Some(CadFormat::Iges);
            }
        }
        let ext = file_name
            .and_then(|f| Path::new(f).extension())
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)?;
        match ext.as_str() {
            "step" | "stp" | "p21" => Some(CadFormat::Step),
            "iges" | "igs" => Some(CadFormat::Iges),
            "3dm" => Some(CadFormat::Rhino3dm),
            _ => None,
        }
    }

    pub fn read_bytes(
        data: &[u8],
        format: Option<CadFormat>,
        file_name: Option<&str>,
    ) -> Result<CadModel, CadError> {
        let fmt = format
            .or_else(|| Self::detect_format(data, file_name))
            .ok_or_else(|| {
                CadError::UnsupportedFormat("not a STEP, IGES or Rhino 3DM file".to_string())
            })?;
        let mut model = match fmt {
            CadFormat::Step => step_reader::read(data)?,
            CadFormat::Iges => iges_reader::read(data)?,
            CadFormat::Rhino3dm => rhino_3dm_reader::read(data)?,
        };
        model.finish();
        Ok(model)
    }

    pub fn read_path(path: &Path) -> Result<CadModel, CadError> {
        let data = fs::read(path)
            .map_err(|e| CadError::Malformed(format!("failed reading {}: {e}", path.display())))?;
        let fname = path.to_str();
        Self::read_bytes(&data, None, fname)
    }

    pub fn import_mesh_artifact(
        path: &Path,
        options: &TessellationOptions,
    ) -> Result<(MeshArtifact, CadImportSummary), CadError> {
        let model = Self::read_path(path)?;
        let tess = Tessellator::tessellate(&model, options);
        let stem = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "cad".to_string());
        let mut tris: Vec<[f32; 9]> = Vec::with_capacity(tess.triangles.len());
        for t in &tess.triangles {
            let arr = t.to_f32_9();
            if !arr.iter().all(|v| v.is_finite()) {
                return Err(CadError::InvalidGeometry(
                    "tessellated triangle coordinates overflow finite f32 range".to_string(),
                ));
            }
            tris.push(arr);
        }
        let (bbox_min, bbox_max) = if tess.bounds.is_empty() {
            (None, None)
        } else {
            (
                Some([tess.bounds.lo.x, tess.bounds.lo.y, tess.bounds.lo.z]),
                Some([tess.bounds.hi.x, tess.bounds.hi.y, tess.bounds.hi.z]),
            )
        };
        let output_unit = if options.to_metres {
            "m".to_string()
        } else {
            model.unit_name.clone()
        };
        let summary = CadImportSummary {
            format: model.format.as_str().to_string(),
            unit: model.unit_name.clone(),
            unit_scale_m: model.unit_scale,
            output_unit,
            scaled_to_metres: options.to_metres,
            faces: model.faces.len(),
            meshes: model.meshes.len(),
            layers: model.layers.clone(),
            triangles: tess.triangles.len(),
            area: tess.area,
            signed_volume: tess.signed_volume,
            bbox_min,
            bbox_max,
            tolerance: tess.tolerance,
            max_trim_gap: tess.max_trim_gap,
            sewn_fraction: tess.sewn_fraction,
            reversed_faces: tess.reversed_faces.len(),
            warnings: tess.warnings.clone(),
        };
        Ok((MeshArtifact { name: stem, tris }, summary))
    }
}

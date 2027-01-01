//! GPU/CPU triangle-mesh to format-v2 two-level `SDFBrick` baker (`lam_sdf_brick/sdf_mesh_bake.lay`).

pub mod cad_bricks;
pub mod reference_bricks;

use lam_artifacts::{MeshArtifact, SdfBrickArtifact, SdfBrickMeta, SdfCoarseMeta};
use lam_rt::{Buffer, Runtime};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use lam_gen_sdf_mesh_bake as generated;

use generated::{
    MeshI3, MeshTri_lay_F32, SdfBrickPackPoolF32Dims, SdfBrickPadLinearF32Dims, SdfMeshBakeKernels,
    SdfMeshEvalF32Dims, Vec3,
};

pub const SDF_GUIDE_MD: &str = r#"# Two-Level SDF Brick Baking & Inspection (`lamx sdf`)

Converts outward-oriented watertight `.stl` meshes into format-v2 two-level `SDFBrick` bundles
(`<base>.{json,blocks.bin,pool.bin,coarse.bin}`) consumed by `hullwave`, `interfoam`, `seakeeping`,
`les`, and `Lam Studio`'s 3D raymarch viewer.

## Commands

```bash
# Bake an STL mesh to a format-v2 two-level SDF brick (Apple Metal GPU by default, C99 CPU fallback)
lamx sdf bake hull.stl -o hull.sdf --resolution 64 --sym-y

# Inspect brick grid dimensions, active sparse blocks, and signed-distance range
lamx sdf inspect hull.sdf --probe 0,0,-0.05 --json
```

## Conventions
- Sign: `phi < 0` inside the solid, `phi > 0` outside, in the mesh's length units (metres).
- Symmetry (`--sym-y` / `sym_axis = 1`): stores only `y >= 0` with an exact mirror ghost layer at `y = 0`,
  halving GPU memory and doubling effective transverse resolution.
"#;

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfBakeConfig {
    /// Target fine-grid node count along the longest padded bounding-box axis (ignored if `h_fine` is set).
    #[serde(default = "default_res")]
    pub resolution: usize,
    /// Optional explicit isotropic fine node spacing [m].
    pub h_fine: Option<f64>,
    /// Padding fraction of longest bounding-box axis added around the mesh (default `0.15`).
    #[serde(default = "default_pad_frac")]
    pub padding_fraction: f64,
    /// Sparse block edge length in nodes (default `8`).
    #[serde(default = "default_block_size")]
    pub block_size: usize,
    /// Narrow-band half-width in fine cells within which `8^3` fine blocks are stored (default `3.5`).
    #[serde(default = "default_band_cells")]
    pub band_cells: f64,
    /// Symmetry axis (`1` = starboard `y >= 0` half-brick mirrored across `y = 0`; `-1` = full body).
    #[serde(default = "default_neg_one")]
    pub sym_axis: i32,
    #[serde(default)]
    pub sym_value: f64,
}

fn default_res() -> usize {
    48
}
fn default_pad_frac() -> f64 {
    0.15
}
fn default_block_size() -> usize {
    8
}
fn default_band_cells() -> f64 {
    3.5
}
fn default_neg_one() -> i32 {
    -1
}

impl Default for SdfBakeConfig {
    fn default() -> Self {
        Self {
            resolution: default_res(),
            h_fine: None,
            padding_fraction: default_pad_frac(),
            block_size: default_block_size(),
            band_cells: default_band_cells(),
            sym_axis: default_neg_one(),
            sym_value: 0.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, JsonSchema)]
pub struct SdfBakeSummary {
    pub backend: String,
    pub device_name: String,
    pub triangle_count: usize,
    pub fine_dims: [usize; 3],
    pub coarse_dims: [usize; 3],
    pub fine_spacing: [f64; 3],
    pub active_blocks: usize,
    pub total_blocks: usize,
    pub min_phi: f64,
    pub max_phi: f64,
}

pub struct MeshSdfBaker {
    kernels: SdfMeshBakeKernels,
}

impl MeshSdfBaker {
    pub fn new(rt: &Runtime) -> Result<Self, String> {
        let kernels = SdfMeshBakeKernels::new(rt).map_err(|e| e.to_string())?;
        Ok(Self { kernels })
    }

    pub fn runtime(&self) -> &Runtime {
        self.kernels.runtime()
    }

    pub fn bake_mesh(
        &self,
        mesh: &MeshArtifact,
        cfg: &SdfBakeConfig,
    ) -> Result<(SdfBrickArtifact, SdfBakeSummary), String> {
        if mesh.tris.is_empty() {
            return Err("cannot bake SDFBrick from an empty triangle mesh".to_string());
        }
        if !cfg.padding_fraction.is_finite() || cfg.padding_fraction < 0.0 {
            return Err(format!(
                "invalid padding_fraction={} (must be finite and >= 0)",
                cfg.padding_fraction
            ));
        }
        if !cfg.band_cells.is_finite() || cfg.band_cells <= 0.0 {
            return Err(format!(
                "invalid band_cells={} (must be finite and > 0)",
                cfg.band_cells
            ));
        }
        if !cfg.sym_value.is_finite() {
            return Err("invalid non-finite sym_value".to_string());
        }
        let audit = mesh.audit();
        let bmin = audit.bbox_min;
        let bmax = audit.bbox_max;
        let longest = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1e-6);
        let pad = cfg.padding_fraction.max(0.05) * longest;

        let mut lo = [bmin[0] - pad, bmin[1] - pad, bmin[2] - pad];
        let hi = [bmax[0] + pad, bmax[1] + pad, bmax[2] + pad];
        if (0..=2).contains(&cfg.sym_axis) {
            let ax = cfg.sym_axis as usize;
            lo[ax] = cfg.sym_value;
            if !(hi[ax] > lo[ax]) {
                return Err(format!(
                    "mesh lies entirely below sym_value={} on axis {ax} (hi={})",
                    cfg.sym_value, hi[ax]
                ));
            }
        }

        let grown_max = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(1e-6);
        let h = cfg.h_fine.unwrap_or_else(|| {
            let res = cfg.resolution.clamp(8, 256);
            grown_max / ((res - 1) as f64)
        });
        if h <= 0.0 || !h.is_finite() {
            return Err(format!("invalid fine spacing h={h}"));
        }

        let b = cfg.block_size.max(4);
        let mut fine_dims = [0usize; 3];
        for k in 0..3 {
            let raw = ((hi[k] - lo[k]) / h).ceil();
            if !raw.is_finite() || raw > 2048.0 {
                return Err(format!(
                    "SDF fine grid axis {k} exceeds 2048 nodes (extent={}, h={h})",
                    hi[k] - lo[k]
                ));
            }
            let raw_n = (raw as usize + 1).max(4);
            fine_dims[k] = raw_n.div_ceil(b) * b;
        }
        let [nx, ny, nz] = fine_dims;
        let total_fine = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| "SDF fine grid dims overflow".to_string())?;
        if total_fine > 64_000_000 {
            return Err(format!(
                "SDF fine grid {nx}x{ny}x{nz} ({total_fine} nodes) exceeds 64M node safety cap"
            ));
        }
        let fine_spacing = [h, h, h];
        let bdx = nx.div_ceil(b);
        let bdy = ny.div_ceil(b);
        let bdz = nz.div_ceil(b);
        let total_blocks = bdx * bdy * bdz;

        // Coarse grid spans the exact same domain `[lo, lo + (n-1)*h]` at ~2x spacing
        let cnx = ((nx + 1) / 2).max(4);
        let cny = ((ny + 1) / 2).max(4);
        let cnz = ((nz + 1) / 2).max(4);
        let coarse_dims = [cnx, cny, cnz];
        let coarse_spacing = [
            ((nx - 1) as f64) * h / ((cnx - 1) as f64),
            ((ny - 1) as f64) * h / ((cny - 1) as f64),
            ((nz - 1) as f64) * h / ((cnz - 1) as f64),
        ];

        let rt = self.runtime();
        let nt = mesh.tris.len();
        let nc = nt.div_ceil(32);
        let tri_structs: Vec<MeshTri_lay_F32> = mesh
            .tris
            .iter()
            .map(|t| MeshTri_lay_F32 {
                a: Vec3 {
                    x: t[0],
                    y: t[1],
                    z: t[2],
                },
                b: Vec3 {
                    x: t[3],
                    y: t[4],
                    z: t[5],
                },
                c: Vec3 {
                    x: t[6],
                    y: t[7],
                    z: t[8],
                },
            })
            .collect();
        let tris_buf = rt.buffer_from_slice(&tri_structs).map_err(|e| e.to_string())?;
        let chunk_idx: Vec<i32> = (0..nc as i32).collect();
        let chunk_buf = rt.buffer_from_slice(&chunk_idx).map_err(|e| e.to_string())?;

        // 1. Evaluate fine grid on GPU/CPU
        let fine_pts = build_grid_points(lo, fine_spacing, fine_dims);
        let fine_pts_buf = rt.buffer_from_slice(&fine_pts).map_err(|e| e.to_string())?;
        let fine_phi_buf = self
            .kernels
            .sdf_mesh_eval_f32_with_dims(
                SdfMeshEvalF32Dims {
                    NP: fine_pts.len(),
                    NT: nt,
                    NC: nc,
                },
                &fine_pts_buf,
                &tris_buf,
                &chunk_buf,
            )
            .map_err(|e| e.to_string())?;

        let mut min_phi = f64::INFINITY;
        let mut max_phi = f64::NEG_INFINITY;
        for &v in fine_phi_buf.as_slice() {
            let vf = v as f64;
            min_phi = min_phi.min(vf);
            max_phi = max_phi.max(vf);
        }

        // 2. Pad fine grid `(nx+2)*(ny+2)*(nz+2)`
        let npad_fine = (nx + 2) * (ny + 2) * (nz + 2);
        let pad_idx_fine = iota_buffer(rt, npad_fine)?;
        let fine_padded_buf = self
            .kernels
            .sdf_brick_pad_linear_f32_with_dims(
                SdfBrickPadLinearF32Dims {
                    NG: fine_pts.len(),
                    NPAD: npad_fine,
                },
                &fine_phi_buf,
                &pad_idx_fine,
                MeshI3 {
                    x: nx as i32,
                    y: ny as i32,
                    z: nz as i32,
                },
                cfg.sym_axis,
            )
            .map_err(|e| e.to_string())?;

        // 3. Select active narrow-band fine blocks (`|phi| <= band`)
        let band = (cfg.band_cells.max(1.5)) * h;
        let fine_slice = fine_phi_buf.as_slice();
        let mut slots = vec![-1i32; total_blocks];
        let mut active_coords: Vec<MeshI3> = Vec::new();
        for bx in 0..bdx {
            for by in 0..bdy {
                for bz in 0..bdz {
                    let mut hit = false;
                    let ix_end = ((bx + 1) * b).min(nx);
                    let iy_end = ((by + 1) * b).min(ny);
                    let iz_end = ((bz + 1) * b).min(nz);
                    'blk: for ix in (bx * b)..ix_end {
                        for iy in (by * b)..iy_end {
                            let row = (ix * ny + iy) * nz;
                            for iz in (bz * b)..iz_end {
                                if (fine_slice[row + iz].abs() as f64) <= band {
                                    hit = true;
                                    break 'blk;
                                }
                            }
                        }
                    }
                    if hit {
                        let slot_id = active_coords.len() as i32;
                        slots[(bx * bdy + by) * bdz + bz] = slot_id;
                        active_coords.push(MeshI3 {
                            x: bx as i32,
                            y: by as i32,
                            z: bz as i32,
                        });
                    }
                }
            }
        }
        if active_coords.is_empty() {
            slots[0] = 0;
            active_coords.push(MeshI3 { x: 0, y: 0, z: 0 });
        }

        let na = active_coords.len();
        let e = b + 2;
        let npool = na * e * e * e;
        let active_buf = rt.buffer_from_slice(&active_coords).map_err(|e| e.to_string())?;
        let pool_idx_buf = iota_buffer(rt, npool)?;
        let pool_buf = self
            .kernels
            .sdf_brick_pack_pool_f32_with_dims(
                SdfBrickPackPoolF32Dims {
                    NPAD: npad_fine,
                    NA: na,
                    NPOOL: npool,
                },
                &fine_padded_buf,
                &active_buf,
                &pool_idx_buf,
                MeshI3 {
                    x: nx as i32,
                    y: ny as i32,
                    z: nz as i32,
                },
                b as i32,
            )
            .map_err(|e| e.to_string())?;

        // 4. Evaluate and pad coarse grid
        let coarse_pts = build_grid_points(lo, coarse_spacing, coarse_dims);
        let coarse_pts_buf = rt.buffer_from_slice(&coarse_pts).map_err(|e| e.to_string())?;
        let coarse_phi_buf = self
            .kernels
            .sdf_mesh_eval_f32_with_dims(
                SdfMeshEvalF32Dims {
                    NP: coarse_pts.len(),
                    NT: nt,
                    NC: nc,
                },
                &coarse_pts_buf,
                &tris_buf,
                &chunk_buf,
            )
            .map_err(|e| e.to_string())?;
        let npad_coarse = (cnx + 2) * (cny + 2) * (cnz + 2);
        let pad_idx_coarse = iota_buffer(rt, npad_coarse)?;
        let coarse_padded_buf = self
            .kernels
            .sdf_brick_pad_linear_f32_with_dims(
                SdfBrickPadLinearF32Dims {
                    NG: coarse_pts.len(),
                    NPAD: npad_coarse,
                },
                &coarse_phi_buf,
                &pad_idx_coarse,
                MeshI3 {
                    x: cnx as i32,
                    y: cny as i32,
                    z: cnz as i32,
                },
                cfg.sym_axis,
            )
            .map_err(|e| e.to_string())?;

        let meta = SdfBrickMeta {
            format_version: 2,
            dims: fine_dims,
            origin: lo,
            spacing: fine_spacing,
            block_size: b,
            block_dims: [bdx, bdy, bdz],
            active_blocks: na,
            sym_axis: cfg.sym_axis,
            sym_value: cfg.sym_value,
            band,
            coarse: SdfCoarseMeta {
                dims: coarse_dims,
                origin: lo,
                spacing: coarse_spacing,
            },
        };
        let summary = SdfBakeSummary {
            backend: rt.backend().to_string(),
            device_name: rt.device_name().to_string(),
            triangle_count: nt,
            fine_dims,
            coarse_dims,
            fine_spacing,
            active_blocks: na,
            total_blocks,
            min_phi,
            max_phi,
        };
        let artifact = SdfBrickArtifact {
            meta,
            slots,
            pool: pool_buf.to_vec(),
            coarse: coarse_padded_buf.to_vec(),
        };
        Ok((artifact, summary))
    }
}

fn build_grid_points(origin: [f64; 3], spacing: [f64; 3], dims: [usize; 3]) -> Vec<Vec3> {
    let [nx, ny, nz] = dims;
    let mut pts = Vec::with_capacity(nx * ny * nz);
    for ix in 0..nx {
        let x = (origin[0] + (ix as f64) * spacing[0]) as f32;
        for iy in 0..ny {
            let y = (origin[1] + (iy as f64) * spacing[1]) as f32;
            for iz in 0..nz {
                let z = (origin[2] + (iz as f64) * spacing[2]) as f32;
                pts.push(Vec3 { x, y, z });
            }
        }
    }
    pts
}

fn iota_buffer(rt: &Runtime, len: usize) -> Result<Buffer<i32>, String> {
    let v: Vec<i32> = (0..len as i32).collect();
    rt.buffer_from_slice(&v).map_err(|e| e.to_string())
}

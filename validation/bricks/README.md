# Reference-vessel SDF bricks

Two-level signed-distance bricks (format v2, [`Chine/docs/sdf-brick-format.md`](https://github.com/electricshipwrights/Chine/blob/main/docs/sdf-brick-format.md))
of the reference vessels that have validation data in [`../literature`](../literature) and
[`../meshes`](../meshes), for the SDF-based solvers (`stdlib/sdf_brick`, `lam_hullwave`,
`lam_interfoam`, `lam_seakeeping`, `lam_les`).

The format is explained interactively at
[laminate-physics/sdf-brick.html](https://electricshipwrights.github.io/laminate-physics/sdf-brick.html).

Baked in pure Rust by [`crates/lam-sdf/src/bin/bake_reference_bricks.rs`](../../crates/lam-sdf/src/bin/bake_reference_bricks.rs)
(exact offset-table triangle distance in [`crates/lam-sdf/src/reference_bricks.rs`](../../crates/lam-sdf/src/reference_bricks.rs)) — or for
closed triangle meshes via `lamx sdf bake` (backed by `lam_sdf_brick/sdf_mesh_bake.lay`) — and fully reproducible from the
files in `../literature`. The brick files themselves (~37 MB) are not
committed (see `.gitignore` here); generate them locally:

```bash
bazel run -c opt //crates/lam-sdf:bake_reference_bricks                       # bake + check all 13
bazel run -c opt //crates/lam-sdf:bake_reference_bricks -- --only npl4b       # one hull
bazel run -c opt //crates/lam-sdf:bake_reference_bricks -- --check-only       # re-check existing files
lamx sdf bake --help                                                          # native Rust mesh-to-SDFBrick baker (crates/lam-sdf)
```

| Brick | Source | Origin (x = 0) |
|---|---|---|
| `athena_5365` | R/V Athena Model 5365 offsets, Jenkins (1984) | FP; transom at x = Lpp |
| `series64_5s` | Series 64 Model 5s offsets, Wellicome et al. (1999) | FP |
| `npl4b` | NPL series normalised offsets at model 4b's L/B = 9, B/T = 2, L = 1.6 m (Molland et al. 1994) | amidships |
| `wigley_kajitani` | Wigley, L = 2.5 m, L/B = 10, B/T = 1.6 (Kajitani et al. 1983) | amidships |
| `wigley_thin_michell` | Wigley, L = 10 m, B/L = 0.02, T = 0.625 m (Michell 1898) | amidships |
| `wigley_catamaran` | Wigley demihull, L = 1.8 m (Insel & Molland 1992, model C2) | amidships |
| `hummingbird` | Hummingbird (NACRA F18) catamaran demihull, L = 5.488 m, T = 0.241 m, S = 2.211 m (Electric Shipwrights OpenFOAM v2512 benchmark) | stem (x = 0) |
| `series60_cb060` | Todd (1963) Series 60 Cb = 0.60 parent (DTMB 4210W, IIHR 3.048 m scale, T = 0.1626 m) | FP (x = 0) |
| `s175` | ITTC S-175 containership 24-station ShipX MGF offsets, 1:50 model scale (Lpp = 3.50 m, T = 0.190 m) | FP (x = 0) |
| `fridsma_a` | Fridsma (1969) Model A constant-deadrise (20°) planing hull, L = 1.143 m, B = 0.2286 m, static WL (C_Δ = 0.608, 7.26 kg, T = 0.0521 m) | bow stem (x = 0) |
| `glasgow_swath3` | Chun (1988) University of Glasgow SWATH 3 single-strut demihull (Condition C1, Lb = 1.510 m, T = 0.1784 m, 2b = 0.575 m, analytical torpedo + parabolic/parallel strut) | nose (x = 0) |
| `glasgow_swath1` | Chun (1988) University of Glasgow SWATH 1 tandem-strut demihull (Condition C5, Lb = 1.510 m, T = 0.1784 m, 2b = 0.575 m, analytical torpedo + fore/aft struts) | nose (x = 0) |
| `dtmb_series62_4667` | Clement & Blount (1963) DTMB Series 62 Model 4667-1 hard-chine warped planing hull, 13-station Blount offsets scaled to 6.0 kg (Lp = 1.023 m, Bpx = 0.240 m) | bow stem (x = 0) |

## Conventions

- **Frame:** Chine's: −X bow, +Y starboard, +Z up, metres, z = 0 on the design waterline.
  Half bricks: symmetry plane y = 0 (`symAxis = 1`).
- **Catamarans:** each brick is one symmetric demihull. Set the spacing with the pose's
  `demihullOffset` (S/2); nothing is baked per spacing.
- **The solid** is the offset table read as a piecewise-linear half-breadth `h(x, z)` (each grid
  cell split along one diagonal), closed by flat caps at the deck, transom, bow and bottom.
  Distances are exact to that surface. The offset-table hulls include their tabulated freeboard.
  The Wigley formula only covers the wetted hull, so above the waterline its waterline section is
  extended wall-sided to z = T. That freeboard is an assumption, not reference data.
- **Levels:** fine spacing h per brick (see each `.json`), band ε + 1.5h with ε = 1.7h, coarse
  spacing 2h (Chine defaults to 4h; 2h keeps the far field within ~5% next to these hulls' sharp
  keel, stem and transom edges, where 4h reaches ~15%).
- Each `.json` carries a `reference` block: source, citation, main dimensions, origin, and notes.

## Checks (run on every bake)

Against the exact distance at 60k random points per brick (near the surface, through the fine box,
and through the coarse box):

1. every point within the band samples a stored fine block (contract 1);
2. in-band absolute error is gated at `p50 ≤ 0.02h`, `p99 ≤ 0.30h`, and `max ≤ 0.50h` (the spline
   is O(h²) accurate across smooth hull surfaces with p50 < 0.01h, and rounds sharp 90° edges at
   the keel, stem, and transom by ~0.35h–0.45h);
3. the sign is never wrong more than h from the surface (contract 4);
4. outside the hull beyond the band, |φ − φ*| ≤ 10% of φ* (contract 2); the same relative error
   deep inside the hull is reported but not checked, since the contract bounds only the outside;
5. the brick's displacement below z = 0 is within 2% of the table's own volume (typically
   0.1–0.5% small depending on hull and spacing, due to the spline's slight inward rounding of
   sharp edges).

It also reports the table's volume against the published Cb·L·B·T (or the analytic Wigley
volume), which checks the source data rather than the brick.

## CAD-baked hulls (11 bricks: KCS, JBC, DTMB 5415, KVLCC2, DTC, DSYHS Sysser 1/16/19/20, USNA N15, ONRT 5613)

All 11 upstream CAD archives are preserved directly in [`../sources/`](../sources/LICENSE_AUDIT.md) under verified open licenses or open workshop terms (see [`../sources/LICENSE_AUDIT.md`](../sources/LICENSE_AUDIT.md)). [`crates/lam-sdf/src/bin/bake_cad_bricks.rs`](../../crates/lam-sdf/src/bin/bake_cad_bricks.rs) resolves each archive from `validation/sources/` first (offline-reproducible, falling back to `~/.cache/laminate-physics/cad` or `$LAMINATE_CAD_CACHE`), verifies its pinned SHA-256, decompresses `.zip`/`.stl.gz` and tessellates IGES files in pure Rust via [`crates/lam-cad`](../../crates/lam-cad) (no Python or OpenCASCADE `DRAWEXE` required), and bakes each hull into a verified two-level SDF brick:

```bash
bazel run -c opt //crates/lam-sdf:bake_cad_bricks                                    # bake + check all 11 CAD bricks
bazel run -c opt //crates/lam-sdf:bake_cad_bricks -- --only kcs                      # one hull
bazel run -c opt //crates/lam-sdf:bake_cad_bricks -- --only usna_n15,onrt_5613       # direct 3D mesh bricks
bazel run -c opt //crates/lam-sdf:bake_cad_bricks -- --only jbc --cad ~/Downloads/jbc.igs  # custom file
```

| Brick | Source | Scale (matches `../literature`) |
|---|---|---|
| `kcs` | KCS hull, SVA IGES (T2015 geometry page; same file as G2010 and SIMMAN 2014) | T2015 Model 1: Lpp 7.2786 m, T 0.3418 m |
| `jbc` | JBC hull IGES without the duct, boss or rudder (T2015 geometry page, NMRI) | 1:40: Lpp 7.0 m, T 0.4125 m |
| `dtmb5415` | DTMB 5415 bare hull IGES with sonar dome (SIMMAN 2008, FORCE/IIHR/INSEAN 2005) | INSEAN model 2340: Lpp 5.719 m, T 0.248 m |
| `kvlcc2` | KVLCC2 tanker bare hull IGES (SIMMAN 2008 / G2010 / T2015) | MOERI 1:58: Lpp 5.5172 m, T 0.3586 m |
| `dtc` | Duisburg Test Case bare hull STL (OpenFOAM tutorial `DTC-scaled.stl.gz`, GPL-3.0) | SVA Potsdam 1:59.407: Lpp 5.976 m, T 0.244 m |
| `dsyhs_sysser01` | DSYHS Sysser 01 bare canoe body IGES (4TU DOI `10.4121/21501330.v1`, CC0) | Model scale: Lwl 1.600 m, Tc 0.1270 m |
| `dsyhs_sysser16` | DSYHS Sysser 16 bare canoe body IGES (4TU DOI `10.4121/21501330.v1`, CC0) | Model scale: Lwl 1.600 m, Tc 0.1805 m |
| `dsyhs_sysser19` | DSYHS Sysser 19 bare canoe body IGES (4TU DOI `10.4121/21501330.v1`, CC0) | Model scale: Lwl 1.600 m, Tc 0.1352 m |
| `dsyhs_sysser20` | DSYHS Sysser 20 bare canoe body IGES (4TU DOI `10.4121/21501330.v1`, CC0) | Model scale: Lwl 1.600 m, Tc 0.1352 m |
| `usna_n15` | USNA N15 double-stepped planing hull watertight STL (Zenodo 23017862, CC-BY-4.0, 106k tris, direct-mesh `ClosedMeshHull`) | USNA model: L 1.560 m, T 0.0848 m, 14.7 kg |
| `onrt_5613` | ONR Tumblehome Model 5613 full-appendage IGES (Tokyo 2015, skeg + bilge keels + twin shafts/struts/rudders, direct-mesh `ClosedMeshHull`) | IIHR 1:48.935: Lwl 3.147 m, T 0.112 m, 72.6 kg |

All eleven use x = 0 at the FP (stern towards +x) and z = 0 on the design waterline.

**How the CAD becomes a solid.**
- **Single-valued hulls (9 bricks):** The workshop IGES files are open surface patches with small gaps and, in 5415's case, overlapping patches. Because each bare hull is a single-valued half-breadth `y = h(x, z)`, the baker casts +y rays from the centreplane at the nodes of an `(x, z)` grid with spacing `h/2` and keeps the outermost hit (isolated holes are filled from neighbours and counted in `reference.table_holes_filled`).
- **Non-single-valued & appended hulls (`usna_n15`, `onrt_5613`):** Overhanging ventilated planing steps and external appendages (skeg, bilge keels, twin shafts/struts/rudders) cannot be represented as `y = h(x, z)`. [`ClosedMeshHull`](../../crates/lam-sdf/src/cad_bricks.rs) computes exact unsigned point-to-triangle distance directly against the 3D starboard triangle mesh via a 3D BVH and determines sign via fast 2D-binned Möller–Trumbore ray parity for watertight STL (`usna_n15`) or Barnes–Hut dipole Generalized Winding Number (`w(p) > 0.5`) for non-watertight appended IGES (`onrt_5613`).

**Extra checks.** Besides the checks above, every single-valued CAD mesh vertex is measured against the table surface (`p99 ≤ h/2`), and every brick's displaced volume is compared against the workshop's published displacement.

| Brick | Mode / h | Holes filled | CAD/Band p99 / max | Table vs published ∇ | Far field (out) |
|---|---|---|---|---|---|
| `kcs` | table / 10 mm | 29 | 0.13h / 0.50h | +0.00% | 4.9% |
| `jbc` | table / 10 mm | 0 | 0.13h / 0.34h | −0.02% | 3.5% |
| `dtmb5415` | table / 8 mm | 1 | 0.26h / 0.71h | −0.14% | 3.3% |
| `kvlcc2` | table / 10 mm | 0 | 0.27h / 0.69h | −0.06% | 4.6% |
| `dtc` | table / 10 mm | 0 | 0.15h / 0.39h | −0.10% | 6.5% |
| `dsyhs_sysser01` | table / 5 mm | 0 | 0.02h / 0.24h | −0.11% | 2.9% |
| `dsyhs_sysser16` | table / 5 mm | 0 | 0.03h / 0.20h | −0.88% | 2.8% |
| `dsyhs_sysser19` | table / 5 mm | 0 | 0.01h / 0.25h | −1.07% | 2.6% |
| `dsyhs_sysser20` | table / 5 mm | 0 | 0.01h / 0.23h | −0.92% | 3.4% |
| `usna_n15` | direct STL / 5 mm | — (watertight) | 0.18h / 0.45h | −0.01% | 4.2% |
| `onrt_5613` | direct IGES / 5 mm | — (Barnes–Hut GWN) | 0.16h / 0.47h | +1.22% | 11.5% |

5415's deep-interior relative error reaches 11% (inside the hull, beyond the band: reported, not
part of the contract).

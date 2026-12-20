# Reference-vessel SDF bricks

Two-level signed-distance bricks (format v2, [`Chine/docs/sdf-brick-format.md`](https://github.com/electricshipwrights/Chine/blob/main/docs/sdf-brick-format.md))
of the reference vessels that have validation data in [`../literature`](../literature) and
[`../meshes`](../meshes), for the SDF-based solvers (`stdlib/sdf_brick`, `lam_seakeeping`, `lam_vof`).

Baked by [`scripts/bake_reference_bricks.py`](../../scripts/bake_reference_bricks.py) (exact
triangle distance in [`scripts/hull_sdf_baker.py`](../../scripts/hull_sdf_baker.py)) and fully
reproducible from the files in `../literature`. The brick files themselves (~37 MB) are not
committed (see `.gitignore` here); generate them locally (about 4 minutes, numpy only):

```bash
python3 scripts/bake_reference_bricks.py                  # bake + check all
python3 scripts/bake_reference_bricks.py --only npl4b     # one hull
python3 scripts/bake_reference_bricks.py --check-only     # re-check existing files
```

| Brick | Source | Origin (x = 0) |
|---|---|---|
| `athena_5365` | R/V Athena Model 5365 offsets, Jenkins (1984) | FP; transom at x = Lpp |
| `series64_5s` | Series 64 Model 5s offsets, Wellicome et al. (1999) | FP |
| `npl4b` | NPL series normalised offsets at model 4b's L/B = 9, B/T = 2, L = 1.6 m (Molland et al. 1994) | amidships |
| `wigley_kajitani` | Wigley, L = 2.5 m, L/B = 10, B/T = 1.6 (Kajitani et al. 1983) | amidships |
| `wigley_thin_michell` | Wigley, L = 10 m, B/L = 0.02, T = 0.625 m (Michell 1898) | amidships |
| `wigley_catamaran` | Wigley demihull, L = 1.8 m (Insel & Molland 1992, model C2) | amidships |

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
2. the sign is never wrong more than h from the surface (contract 4);
3. outside the hull beyond the band, |φ − φ*| ≤ 10% of φ* (contract 2); the same relative error
   deep inside the hull is reported but not checked, since the contract bounds only the outside;
4. the brick's displacement below z = 0 is within 2% of the table's own volume (it comes out
   0.04–0.15% small, the spline's slight inward rounding of the hull's edges).

It also reports the table's volume against the published Cb·L·B·T (or the analytic Wigley
volume), which checks the source data rather than the brick.

---
name: lamx-local-harness
description: Run-and-iterate playbook for setting up, executing, visually inspecting, and refining lamx marine hydrodynamics workflows with compact context usage. Use alongside laminate-physics-cli whenever setting up or iterating on lamx runs.
---

# Local `lamx` Run-and-Iterate Playbook

Follow this loop when setting up and iterating on `lamx` runs:

1. **Keep schema lookups small:** Never run `lamx schema workflow` without filters in `bash` (it is ~113 KB). Use `lamx_op_schema` (or `lamx schema workflow --list-ops` / `lamx schema workflow --op <op>`) to inspect only the ops you need, and `lamx_guide` for physics and parameter conventions.
2. **Ground geometry & units first:** Before writing a multi-stage workflow for a user's CAD/mesh file (`.3dm`, `.step`, `.iges`, `.stl`), inspect it with `lamx --json cad import` / `lamx --json artifact inspect` / `lamx --json hydro eval` to confirm:
   - length, beam, depth, bounding box, and axis orientation (`+x` forward/bow, `+y` port, `+z` up, waterline near `z = 0`),
   - watertightness / manifold status,
   - realistic draft, displacement, wetted area, and Froude-number speed range.
3. **Prefer `lamx_workflow`:** Write multi-step studies with the `lamx_workflow` tool. It saves the TOML in `out_dir`, automatically validates syntax and `$step_id` artifact types with `--dry-run` first, runs `lamx --json run`, compacts large numeric arrays, and lists generated PNG renders.
4. **Climb fidelity tiers iteratively:**
   - Start with Tier 0–1 (`hydro`, `hullwave`, `seakeeping rao/irregular`) — milliseconds to seconds — to verify geometry, equilibrium, trim, and speed curves.
   - Move to Tier 2–3 (`les`, `interfoam`, `seakeeping tank` / `multifidelity`) once geometry, draft, and speeds are confirmed, starting with a coarse/short run before refining `dx` or `steps`.
5. **Physics sanity-checks before trusting numbers:**
   - Pass `mesh = "$hull"` alongside `brick = "$hull"` on `hullwave.steady` (standalone or inside `sweep`, plus `wetted_area_m2` and `waterline_length_m` when needed) so surface WLS integration and ITTC-57 friction drag are active.
   - When using `free_2dof = true`, match `mass_kg` to the hull's hydrostatic displacement (`volume * 1025` for seawater or `volume * 1000` for freshwater) unless explicitly testing a different loading—or omit `mass_kg` to use the default displacement—and verify that `sinkage_m` is small relative to draft and `fz_n` matches `mass_kg * g`.
   - Always check `converged`, `rms_m`, and whether wave drag and force magnitudes make physical sense for the hull's Froude number and displacement.
6. **Visually inspect renders before concluding:** Include `render.sdf`, `render.wave`, `render.slice`, or `storyboard` outputs (e.g. on `render.sequence`, `seakeeping.tank`, or `interfoam.tank`) when diagnosing geometry, waterline, wave fields, or VOF free surfaces, then call `read` on the generated `.png` paths to check for inverted axes, wrong draft, clipped domains, or numerical blow-up.
7. **Report cleanly:** Summarize concrete numbers (displacement, GM, sinkage/trim, drag components, grid spacing `dx`, wall time) and exact paths to the generated `workflow.toml` and artifacts so the user can reproduce or inspect them with `lamx serve` or `lamx view`.

+++
title = "JBC & PPTC VP1304"
slug = "jbc-vp1304"
category = "Benchmarks"
summary = "Tokyo 2015 JBC bulk carrier self-propulsion benchmark (Case 1.5a) and SVA Potsdam PPTC VP1304 5-blade skewed propeller benchmark used to validate lamx prop, lamx self-prop, and actuator-disk 3-DOF waves."
aliases = ["JBC", "PPTC VP1304", "VP1304", "Tokyo 2015 JBC"]
nav_order = 4

[infobox]
subtitle = "Propeller & Self-Propulsion Benchmarks"
[[infobox.rows]]
label = "Propeller EFD"
value = "SVA Potsdam Report 3752 (PPTC VP1304, 5-blade)"
[[infobox.rows]]
label = "Hull EFD"
value = "Tokyo 2015 JBC Case 1.5a (`L_pp = 7.0 m`, `Fn = 0.142`)"
[[infobox.rows]]
label = "Split status"
value = "**Blind EFD** (held-out)"
[[infobox.rows]]
label = "Solvers tested"
value = "[[Propellers & Self-Propulsion]], [[6-DOF Seakeeping]]"
[[infobox.rows]]
label = "Blind Mean V"
value = "**{{scorecard.solver:prop.mean_v}}** ({{scorecard.solver:prop.gates}} gates met)"
[[infobox.rows]]
label = "Interactive 3D"
value = "[VP1304 Opt & Rudder CFD](results.html)"
+++

**JBC (Japan Bulk Carrier)** and **PPTC VP1304 (Potsdam Propeller Test Case)** are the two canonical towing-tank benchmarks validating Laminate Physics's [[Propellers & Self-Propulsion]] solvers—both classified as held-out **`blind_validation`** datasets in the [[Blind vs. Calibration Split|Calibration Manifest]].

## SVA Potsdam PPTC VP1304 (open-water 5-blade propeller)

The VP1304 is a 5-blade skewed, raked, cambered controllable-pitch propeller reconstructed from the `12×43` `case2_PPTC.PFF` geometry table.

- **Unmodified M7 rotating VLM (`hullwave_vlm.lay`, 200 bound panels, 2,880 helical wake rings):** Across the core design range *J* = 0.80–1.00, matches SVA Report 3752 blades-only EFD within `−3.5% / +2.5%` on *K*<sub>T</sub> and `−0.5% / +7.4%` on 10*K*<sub>Q</sub>, tracking η<sub>O</sub> within `0.004–0.036` from *J* = 0.40 to 1.46 (`0.622` vs `0.652` at *J* = 1.00; peak `0.724` vs `0.750`).
- **Cyclic `@grad` VLM (`prop_vlm_grad.lay`):** At *J* = 1.00 matches SVA EFD on *K*<sub>T</sub> (`−0.3%`) and 10*K*<sub>Q</sub> (`+3.1%`), and re-optimizing cruise blade pitch/camber at *J* = 1.20 (`Opt-B`) raises η<sub>O</sub> by **`+3.51 pts`** (`0.6879 → 0.7230`), confirmed independently by unsteady M7 VLM (`+4.62 pts` on the exported `.pff` table).

<figure class="wiki-thumb">
  <img src="propeller_vlm_vp1304.png" alt="3D skewed 5-blade PPTC VP1304 VLM mesh with helical tip-vortex wake and open-water curves">
  <figcaption>5-blade PPTC VP1304 VLM mesh and helical trailing vortex wake solved in <code>hullwave_vlm.lay</code> (~3.7 s per <em>J</em> on 1-core C99) alongside SVA EFD curves and OpenFOAM v2512 RANS markers.</figcaption>
</figure>

## Tokyo 2015 JBC Case 1.5a (self-propelled bulk carrier)

The JBC Case 1.5a benchmark tests coupled hull–propeller powering on a 7.0 m bulk carrier (`Fn = 0.142`) driven by an NMRI MP687 fixed-pitch propeller:

- **Native ITTC-78 operating point (`lamx self-prop`):** Matches JBC Case 1.5a shaft speed *n*<sub>SP</sub> within **`+0.47%`** (`7.837` vs `7.80 rps`) and thrust coefficient *K*<sub>T</sub> within **`+0.37%`**.
- **3D Metal GPU actuator-disk coupling in waves (`lamx seakeeping tank`):** Captures stern suction thrust deduction **`1 − t = 0.820`** vs Tokyo 2015 EFD `0.803` (`+2.1%`), axial stern jet excess `+1.30 m/s`, swirl `0.36 m/s`, and free-running 3-DOF surge/heave/pitch in *H* = 0.18 m, λ = *L* head waves with zero tow rope.

<figure class="wiki-thumb">
  <video autoplay loop muted playsinline controls preload="metadata" poster="self_propelled_jbc_fpp_preview.png" width="640" height="360">
    <source src="video_self_propelled_jbc_fpp.mp4" type="video/mp4">
  </video>
  <figcaption>Free-running 3-DOF Tokyo 2015 JBC bulk carrier driven solely by a stern NMRI MP687 FPP actuator disk in head waves (176×32×36 Metal GPU, 1.81 s raymarch).</figcaption>
</figure>

<figure class="wiki-thumb">
  <img src="self_propelled_jbc_fpp_analysis.png" alt="Self-propelled JBC thrust deduction convergence, stern prop-wash jet with swirl vectors, and 3-DOF wave motions">
  <figcaption><strong>Left:</strong> Calm-water PI governor locking propeller thrust onto self-propelled drag (<code>1 − t = 0.820</code> vs EFD <code>0.803</code>). <strong>Center:</strong> Axial jet excess and swirl aft of the disk. <strong>Right:</strong> Free-running 3-DOF wave heave, pitch, and surge drift.</figcaption>
</figure>

## See also

- [[Propellers & Self-Propulsion]] — solver formulation, `@grad` Opt-B video, and STEP CAD export
- [3D Interactive Results](results.html) — WebGL2 viewer with VP1304 Opt-B and rudder CFD cases
- [[Verification & Validation]] — App 3 Self-Propelled Vessel validation pyramid

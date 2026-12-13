#!/usr/bin/env python3
"""
Hero, Table of Contents, Plain-English Layman's Guide to Marine CFD (Section 1),
and Unified Speed & Physics-Quality Scorecard (Section 2) for `docs/cfd.html`.
"""

CFD_EXTRA_CSS = """
  .rung-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
    gap: 1.05rem;
    margin: 1.25rem 0 1.6rem;
  }
  .rung-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 4px solid var(--accent);
    border-radius: 12px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
  }
  .rung-card.r2 { border-top-color: #7c3aed; }
  .rung-card.r3 { border-top-color: #0d9488; }
  .rung-card.r4 { border-top-color: #d97706; }
  .rung-card.r5 { border-top-color: #e11d48; }
  .rung-num {
    font-family: var(--font-mono);
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ink-subtle);
  }
  .rung-card h4 {
    margin: 0.3rem 0 0.5rem;
    font-size: 1.04rem;
    color: var(--ink);
  }
  .rung-card p {
    font-size: 0.87rem;
    color: var(--ink-muted);
    margin: 0 0 0.65rem;
  }
  .rung-meta {
    font-family: var(--font-mono);
    font-size: 0.76rem;
    color: #0f172a;
    background: #f1f5f9;
    padding: 0.28rem 0.55rem;
    border-radius: 6px;
    display: inline-block;
  }
  .decoder-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.2rem;
    margin: 1.15rem 0 1.5rem;
  }
  @media (max-width: 900px) {
    .decoder-grid { grid-template-columns: 1fr; }
  }
  .decoder-box {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 1.25rem 1.35rem;
  }
  .decoder-box h3 {
    margin: 0 0 0.65rem;
    font-size: 1.08rem;
  }
  .decoder-box ul {
    margin: 0;
    padding-left: 1.2rem;
    font-size: 0.89rem;
    color: #1e293b;
  }
  .decoder-box li {
    margin-bottom: 0.55rem;
  }
  .db3d-toolbar {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    flex-wrap: wrap;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 0.5rem 0.75rem;
    margin-bottom: 0.65rem;
    font-size: 0.81rem;
  }
  .db3d-btn {
    border: 1px solid #0284c7;
    background: #0284c7;
    color: #ffffff;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.28rem 0.72rem;
    border-radius: 6px;
    cursor: pointer;
    min-width: 84px;
  }
  .db3d-btn:hover { background: #0369a1; }
  .db3d-slider {
    flex: 1;
    min-width: 160px;
    accent-color: #0284c7;
    cursor: pointer;
  }
  .db3d-metrics {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.55rem;
    margin-top: 0.65rem;
  }
  .db3d-metric {
    background: #0f172a;
    color: #e2e8f0;
    border-radius: 8px;
    padding: 0.45rem 0.7rem;
    font-family: var(--font-mono);
    font-size: 0.76rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .db3d-metric .k { color: #94a3b8; }
  .db3d-metric .v { font-weight: 700; color: #f8fafc; }
"""

CFD_HERO_AND_INTRO_HTML = """
<header class="hero">
  <div class="container">
    <div class="eyebrow">Part II &middot; 3D Naval Hydrodynamics &amp; Computational Fluid Dynamics on a Single Apple M1 Laptop</div>
    <h1>Simulating Boats, Underwater Wings &amp; Breaking Waves in Compact Point-Free Laminate (876&ndash;2,501 Tokens)</h1>
    <p class="lead">
      How far can a 35-primitive array language go in real physical engineering? We stress-tested
      <strong>Laminate</strong> (<code style="color:#7dd3fc;">.lam</code>) across four progressively harder tiers of 3D marine fluid
      physics&mdash;from boat buoyancy and wave-cancelling hydrofoil optimization to million-cell turbulent air&ndash;water wave
      breaking&mdash;benchmarking both <strong>wall-clock speed</strong> and <strong>physical accuracy &amp; numerical trade-offs</strong> on a
      single fanless 2020 Apple M1 laptop.
    </p>
    <div class="stat-grid">
      <div class="stat-card">
        <div class="val">1.80 ms</div>
        <div class="lbl">Full 3D Boat Wave &amp; Wake Solve</div>
        <div class="sub"><strong>8.4&times;&ndash;25.2&times; faster</strong> than external Chine Swift + MLX GPU (6,332 &rarr; 1,029 tokens); <strong>3.5&times;10<sup>&minus;7</sup></strong> wave-drag parity</div>
      </div>
      <div class="stat-card">
        <div class="val emerald">10.1 ms</div>
        <div class="lbl">All 3,072 3D Mesh Gradients</div>
        <div class="sub"><strong>10.4&times; faster</strong> than 1-core C99 reverse AD (105.3 ms) &amp; <strong>763&times;&ndash;1,512&times;</strong> vs. 1,024-pass CPU forward AD; cuts wave drag <strong>&minus;28.4%</strong></div>
      </div>
      <div class="stat-card">
        <div class="val amber">45%&ndash;84%</div>
        <div class="lbl">Of M1 DRAM Bandwidth (0.22&ndash;1.11M Cells)</div>
        <div class="sub">Sustains <strong>30.6&ndash;57.4 GB/s</strong> of 68.25 GB/s M1 DRAM (and <strong>60.4 MCUPS</strong> = 1.03B sub-kernel dispatches/s at 102k)</div>
      </div>
      <div class="stat-card">
        <div class="val emerald">0.64 Cells</div>
        <div class="lbl">Water&ndash;Air Surface Sharpness</div>
        <div class="sub"><strong>19.7&times; more accurate</strong> than upwind on 2.1M-cell 3D swirl; matches <strong>Martin &amp; Moyce</strong> &amp; <strong>SPHERIC/MARIN</strong> (<code style="color:#6ee7b7;">H4</code> 4.9 mm &amp; <code style="color:#6ee7b7;">H2</code> 12.2 mm RMSE)</div>
      </div>
    </div>
  </div>
</header>

<nav class="toc">
  <div class="container">
    <a href="#layman-intro">1. Layman&rsquo;s Intro to CFD</a>
    <a href="#scorecard">2. Speed &amp; Quality Scorecard</a>
    <a href="#wake-viz">3. Live 3D Kelvin Wake</a>
    <a href="#benchmarks">4. Chine vs. Laminate Speed</a>
    <a href="#code-examples">5. Side-by-Side Code</a>
    <a href="#full-source">6. 51-Line kochin.lam</a>
    <a href="#adjoint-opt">7. Reverse-Mode Hull Opt</a>
    <a href="#urans-3d">8. 3D Turbulent URANS</a>
    <a href="#interfoam-3d">9. Two-Phase interFoam</a>
    <a href="#dambreak-3d" style="color:var(--accent);">&#9654; 3D Dam-Break</a>
    <a href="#vof-highres">10. 2.1M-Cell VOF &amp; MARIN</a>
    <a href="#openfoam-comparison">11. vs. OpenFOAM</a>
    <a href="#seakeeping-3d" style="color:#e11d48; font-weight:700;">12. 3D Vessel in Waves</a>
    <a href="#hydrostatics">13. Hull Stability (GZ)</a>
    <a href="#froude-kernels">14. Froude Panel Kernels</a>
    <a href="#les-waves">15. SA vs. Vreman-LES</a>
  </div>
</nav>

<main class="container">

  <!-- ===================================================================== -->
  <!-- SECTION 1: LAYMAN'S GUIDE TO MARINE FLUID SIMULATION                  -->
  <!-- ===================================================================== -->
  <section id="layman-intro">
    <h2>1. A Layman&rsquo;s Guide to Marine Fluid Simulation: Five Rungs of Difficulty</h2>
    <p>
      &ldquo;Computational Fluid Dynamics&rdquo; (CFD) sounds monolithic, as if simulating water around a boat were a single equation.
      In practice, naval architects climb a <strong>four-rung ladder of physical models</strong>. Each rung adds a major real-world
      phenomenon&mdash;waves, turbulence, or splashing air-and-water mixtures&mdash;and typically requires an entirely different class
      of numerical software (often tens of thousands of lines of Fortran or C++).
    </p>
    <p>
      Imagine a modern <strong>hydrofoil-assisted boat</strong> cruising at 15 knots (7.5 m/s): a slender hull skimming the surface,
      supported by an airplane-like underwater wing (<em>hydrofoil</em>) attached via a vertical strut slicing through the waterline.
      Here is what each of our six Laminate programs actually simulates, in plain English:
    </p>

    <div class="rung-grid">
      <div class="rung-card">
        <div class="rung-num">Rung 1 &middot; Geometry &amp; Archimedes</div>
        <h4>Floating &amp; Tipping Balance</h4>
        <p>
          Before the boat moves, how deep does it sink and how much does its bow tip up or down when wind heels it sideways?
          No fluid motion is needed yet&mdash;just exact 3D underwater volume and center-of-buoyancy integration coupled to a
          nested root-finder that balances weight and pitching torque at thousands of angles.
        </p>
        <span class="rung-meta">hydrostatics.lam &middot; 46 SLOC (876 tokens)</span>
      </div>

      <div class="rung-card r2">
        <div class="rung-num">Rung 2 &middot; Gravity Waves &amp; Shape AD</div>
        <h4>Wave-Making Drag &amp; Cancellation</h4>
        <p>
          Even if water had <em>zero</em> friction, a moving hull loses energy because it continuously radiates a V-shaped pattern
          of surface waves (Lord Kelvin&rsquo;s famous <strong>19.47&deg; wake wedge</strong>). Placing an underwater wing beneath
          the hull lets its wave trough cancel the hull&rsquo;s wave crest&mdash;like <strong>noise-cancelling headphones for ocean waves</strong>.
          Running the solver in reverse (<code class="inline">./lam grad</code>) computes all 3,072 3D mesh sensitivities in a single pass.
        </p>
        <span class="rung-meta">kochin.lam (51 SLOC / 1,029 tok) + kochin_ad.lam (2,986 tok)</span>
      </div>

      <div class="rung-card r3">
        <div class="rung-num">Rung 3 &middot; 3D Viscous Turbulence</div>
        <h4>Underwater Eddies &amp; Wing Stall</h4>
        <p>
          Real water has friction. At high speed (Reynolds number <em>Re</em> = 1,000,000), smooth flow shatters into microscopic
          swirling eddies that cause a steeply pitched wing (14&deg;) to <strong>stall</strong> and shed twin tornado-like wingtip vortices.
          Resolving every microscopic eddy would need billions of cells, so aerospace/marine <strong>URANS</strong> tracks bulk 3D flow
          (via 19-direction <strong>Lattice&ndash;Boltzmann</strong> packets) plus an evolving turbulent &ldquo;eddy viscosity&rdquo; field
          (<strong>Spalart&ndash;Allmaras</strong>).
        </p>
        <span class="rung-meta">urans.lam &middot; 63 SLOC (1,448 tokens)</span>
      </div>

      <div class="rung-card r4">
        <div class="rung-num">Rung 4 &middot; Breaking Air + Water</div>
        <h4>Violent Sloshing &amp; Air Ventilation</h4>
        <p>
          The hardest regime in marine CFD (modeled on OpenFOAM&rsquo;s industry-standard <strong><code class="inline">interFoam</code></strong>):
          simulating <strong>water and air together in one 3D tank</strong> when a wall of water collapses onto cargo (<em>dam break</em>),
          when shallow submergence (<em>h/C</em>: 0.75 &rarr; 0.28) throws up a <strong>42.8&deg; breaking wave</strong> and
          <strong>reduces wing lift by 45.8%</strong>, or when air gets sucked down a yawed strut (<em>ventilation</em>, forming a 90&ndash;130 mm air pocket).
        </p>
        <span class="rung-meta">vof3d.lam (36 SLOC / 1,122 tok) + interfoam.lam (89 SLOC / 2,501 tok)</span>
      </div>

      <div class="rung-card r5">
        <div class="rung-num">Rung 5 &middot; 6-DOF Vessel in Oblique Waves &amp; SE(3) Cut-Cells</div>
        <h4>Coupled 6-DOF Seakeeping &amp; Roll Decay</h4>
        <p>
          How strongly does a ship surge, sway, heave, roll, pitch, and yaw in head, bow-quartering (135&deg;), and beam (90&deg;) waves
          (<strong>6-DOF RAOs &amp; 2nd-order drift forces</strong>), and how do flared hard-chines damp resonant roll?
          Hoists a unit-quaternion rotation <code class="inline">R<sup>T</sup>(q) &isin; SO(3)</code> into an <strong>analytic 3D hull SDF</strong>
          directly in <code class="inline">.lam</code> to form smooth <em>C</em><sup>1</sup> cut-cells&mdash;eliminating 5.3&times; voxel heave spikes and &minus;22% roll metacentric error.
        </p>
        <span class="rung-meta">seakeeping.lam &middot; 556 SLOC (6,529 tokens)</span>
      </div>
    </div>

    <div class="callout">
      <strong>Why Rung 4 (Two-Phase Air + Water) Breaks Ordinary Fluid Solvers:</strong>
      <ul>
        <li style="margin-bottom:0.35rem;"><strong>The 833-to-1 Weight Cliff:</strong> Water (1,000 kg/m&sup3;) is <strong>833 times heavier</strong> than air (1.2 kg/m&sup3;) across a paper-thin surface. Any slight mismatch between gravity and pressure creates fake hurricane-speed air currents at rest (solved here via balanced-force hydrostatic-shifted pressure <code class="inline">p_rgh</code>).</li>
        <li style="margin-bottom:0.35rem;"><strong>Water Cannot Be Squeezed (Global Pressure Coupling):</strong> Because water is incompressible, pushing water in one corner instantaneously pushes water everywhere else. Every single time step must run ~12&ndash;22 coupled 3D Pressure-Poisson sweeps across the entire tank so velocity stays divergence-free.</li>
        <li><strong>Keeping Water From Turning Into Fog (Volume-of-Fluid / VOF):</strong> Each 3D grid cell tracks its water fraction <code class="inline">&alpha; &isin; [0, 1]</code> (<code class="inline">1</code> = water, <code class="inline">0</code> = air). Basic fluid schemes smear that boundary over <strong>6 to 16 grid cells</strong> within seconds&mdash;turning a crisp splashing wave into blurry grey mist! Laminate&rsquo;s <strong>2-Pass Zalesak-MULES + 3D CICSAM</strong> scheme actively compresses the water surface back to <strong>0.64 of a single grid cell</strong> without losing or inventing a drop of water.</li>
      </ul>
    </div>
  </section>

  <!-- ===================================================================== -->
  <!-- SECTION 2: UNIFIED SPEED & QUALITY SCORECARD                          -->
  <!-- ===================================================================== -->
  <section id="scorecard">
    <h2>2. Speed &amp; Physics-Quality Scorecard: What the Numbers Actually Mean</h2>
    <p>
      Every benchmark below was executed on the <strong>exact same fanless 2020 Apple M1 laptop</strong> (8-core integrated GPU,
      68.25 GB/s unified memory bandwidth&mdash;not a datacenter A100/H100 or multi-GPU workstation). In scientific computing, speed
      means nothing if the physics is blurry or wrong, so we grade every solver on <strong>both</strong> plain wall-clock speed and
      independent physical accuracy:
    </p>

    <div class="decoder-grid">
      <div class="decoder-box">
        <h3>&#9889; How to Read the Speed Numbers</h3>
        <ul>
          <li><strong>Wall-Clock Time &amp; Algorithmic AD Gain:</strong> Evaluating a 3D boat&rsquo;s wave drag and 4,096-point wake takes <strong>1.80 ms</strong> (555 designs/sec, 8.4&times;&ndash;10.6&times; faster than the external <code class="inline">Chine</code> Swift+MLX codebase, which is not bundled in this repo). Differentiating wrt all 3,072 3D mesh coordinates takes <strong>10.1 ms</strong> on M1 GPU vs. <strong>105.3 ms</strong> on 1-core C99 (<strong>10.4&times; GPU speedup</strong>) and 7.71&ndash;15.28 s in <code class="inline">Chine</code>&rsquo;s 8-core forward-mode <code class="inline">Dual3</code> (which needs 1,024 forward passes vs. 1 reverse pass). A 480-step 102k-cell dam-break finishes in <strong>0.81 s</strong>, and a <strong>1.11-million-cell</strong> breaking-wave run completes 10,080 GPU dispatches in <strong>~29 s</strong>.</li>
          <li><strong>Effective Logical Buffer Bandwidth Across Scales (45%&ndash;84% DRAM):</strong> Out of the base M1&rsquo;s <strong>68.25 GB/s</strong> DRAM bandwidth, DRAM-resident 3D grids sustain <strong>54.1&ndash;57.4 GB/s (79.2%&ndash;84.1%)</strong> at 221k cells, <strong>33.4 GB/s (48.9%)</strong> at 573k cells, and <strong>30.6 GB/s (44.8%)</strong> at 1.11M cells (while the small 102k-cell 4.1 MB dam-break buffers stay partially resident in System Level Cache, reaching <strong>82.2 GB/s</strong> logical traffic).</li>
          <li><strong>MCUPS (Physical Steps/s) vs. MDUPS / GDUPS (Kernel Dispatches/s):</strong> 1 MDUPS = <em>1M sub-kernel cell dispatches/sec</em>, whereas 1 MCUPS = <em>1M complete multi-stage physical cell time-steps/sec</em>. On the 17-dispatch/step 102k dam-break, <strong>1.03 GDUPS</strong> (1,027 MDUPS) equals <strong>60.43 MCUPS</strong> (30.7&times; single-core <code class="inline">-O3</code> C99).</li>
        </ul>
      </div>

      <div class="decoder-box">
        <h3>&#127919; Physics Quality, Oracles &amp; Honest Trade-Offs</h3>
        <ul>
          <li><strong>Wave-Tank Gauges (Official SPHERIC Test 2 / MARIN &amp; Fixed-Jacobi Limits):</strong> Dam-break runs match <strong>Martin &amp; Moyce (1952)</strong> surge-front kinematics and the official 1,000 Hz <strong>SPHERIC Test 2 / MARIN</strong> dataset (Kleefsman et al., 2005): reservoir drawdown <code class="inline">H4</code> has <strong>4.9 mm RMSE</strong> (0.335 vs. 0.332 m at 0.80 s) and upstream probe <code class="inline">H2</code> has <strong>12.2 mm RMSE</strong> (surge arrival at <strong>t = 0.425 s</strong>; 0.153 vs. 0.162 m at 0.875 s). On box front-face sensor <code class="inline">P1</code> (z = 0.021 m), simulated slamming peaks at <strong>9.21 kPa</strong> at <strong>t = 0.475 s</strong> vs. the MARIN <strong>9.76 kPa</strong> 25 ms-averaged peak (<strong>11.24 kPa</strong> raw 1 kHz spike) at <strong>t = 0.415 s</strong> (~60 ms arrival lag), tracking the post-impact plateau (5.17 &rarr; 4.14 &rarr; 3.36 kPa vs. 4.82 &rarr; 3.61 &rarr; 3.00 kPa; <strong>0.58 kPa RMSE</strong>) with 20 fixed Heavy-Ball Jacobi <code class="inline">p_rgh</code> sweeps/step and a <code class="inline">&plusmn;7.5 m/s</code> per-axis air-phase CFL clamp (12.99 m/s peak).</li>
          <li><strong>Sub-Cell Interface Sharpness (0.64&ndash;0.66 Cells):</strong> On the 2.10M-cell (128&sup3;) 3D LeVeque swirling-sphere test, naive upwind blurs the surface across <strong>16.3 cells (85.0% shape error)</strong>, whereas Laminate&rsquo;s 3D CICSAM recovers the sphere at <strong>0.64-cell thickness (4.32% error, 19.7&times; more accurate)</strong>.</li>
          <li><strong>Conservation, Oracles &amp; All-Fields CPU/GPU Parity:</strong> Water volume is conserved to <strong>0.0002%&ndash;0.023%</strong> across up to 54,000 dispatches; wave drag matches <code class="inline">Chine</code> <code class="inline">f64</code> (40.192648 N) to <strong>3.5&times;10<sup>&minus;7</sup></strong> and Python <code class="inline">f64</code> (40.192671 N) to <strong>6.4&times;10<sup>&minus;7</sup></strong>; <strong>9 sampled AD partials</strong> match 64-bit central FD to <strong>2.55&times;10<sup>&minus;7</sup></strong> (all 3,072 match C99 vs. Metal to <strong>9.54&times;10<sup>&minus;7</sup></strong>); and multi-step 3D C99/Metal parity is <strong>4.17&times;10<sup>&minus;7</sup></strong> (all fields, URANS) and <strong>4.17&times;10<sup>&minus;7</sup>&ndash;4.77&times;10<sup>&minus;6</sup></strong> on VOF <code class="inline">&alpha;</code> (<strong>5.96&times;10<sup>&minus;7</sup></strong> on 573k MARIN; <strong>0.0094&ndash;1.0 Pa</strong> across unnormalized pressure fields).</li>
          <li><strong>Non-Trapping Metal GPU Runtime Semantics (<code class="inline">-backend all</code>):</strong> While valid numerical runs agree to <code class="inline">10<sup>&minus;7</sup>..10<sup>&minus;5</sup></code> (verified on live GPU hardware via <code class="inline">./lam check -backend all</code>), GPU compute shaders cannot abort mid-dispatch&mdash;so on invalid inputs where the VM and C99 trap, <code class="inline">TargetMetal</code> clamps out-of-bounds <code class="inline">at</code> indices to <code class="inline">[0, len&minus;1]</code>, returns <code class="inline">0</code> for integer <code class="inline">/ 0</code> and <code class="inline">% 0</code> (IEEE <code class="inline">&plusmn;Inf</code>/<code class="inline">NaN</code> for float <code class="inline">/ 0.0</code>), and clamps <code class="inline">sqrt(x)</code> to <code class="inline">0</code> for <code class="inline">x &lt; 0</code>.</li>
        </ul>
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Experiment &amp; Physical Regime</th>
            <th class="num">Laminate Source</th>
            <th>Problem Scale</th>
            <th>Apple M1 Speed &amp; Bandwidth</th>
            <th>Physics Quality &amp; Trade-Offs</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong>1. 2-DOF Boat Hydrostatics</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">Archimedes sinkage + pitch balance</span></td>
            <td class="num"><strong>46 SLOC</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">876 tok &middot; hydrostatics.lam</span></td>
            <td>4,096 heel/displacement states &times; nested Pegasus root-finder</td>
            <td><strong>1.25 ms</strong> batch (<strong>3.28M 2-DOF solves/s</strong> GPU; 65&times; 1-core C99)</td>
            <td><span class="badge badge-fast">1.15&times;10&#8315;&#8310; max err</span> vs. analytical wall-sided barge &amp; 64-bit polygon oracle</td>
          </tr>
          <tr>
            <td><strong>2. 3D Boat Wave Drag &amp; Kelvin Wake</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">Curved panels + lifting foils (<a href="#wake-viz">Sec. 3&ndash;6</a>)</span></td>
            <td class="num"><strong>51 SLOC</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">1,029 tok &middot; kochin.lam</span></td>
            <td>256 curved 3D panels (2,304 GL nodes) + 32 wakes &times; 1,024 modes &times; 4,096 wake pts</td>
            <td><strong>1.80 ms</strong> total GPU (<strong>8.4&times;&ndash;10.6&times;</strong> vs. external Chine Swift+MLX; <strong>25.2&times;</strong> wake at 6.89B phasors/s)</td>
            <td><span class="badge badge-fast">3.49&times;10&#8315;&#8311; R_W diff</span> (40.192662 vs. Chine f64 40.192648 N); crisp 19.47&deg; Kelvin cusp</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>3. Reverse-Mode 3D Hull Optimization</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">Exact mesh sensitivities (<a href="#adjoint-opt">Sec. 7</a>)</span></td>
            <td class="num"><strong>0 manual AD</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">155 SLOC / 2,986 tok</span></td>
            <td>All <strong>3,072</strong> 3D quad vertex partial derivatives &times; 1,024 wave modes</td>
            <td><strong>10.10 ms</strong> GPU (<strong>10.4&times;</strong> 1-core C99 at 105.3 ms; <strong>763&times;&ndash;1,512&times;</strong> vs. 1,024-pass CPU forward <code class="inline">Dual3</code>)</td>
            <td><span class="badge badge-fast">2.55&times;10&#8315;&#8311; vs. f64 FD</span> (9 sampled DOFs; 9.54&times;10&#8315;&#8311; C/GPU all 3,072); cuts wave drag <strong>&minus;28.35%</strong></td>
          </tr>
          <tr>
            <td><strong>4. 3D Turbulent Hydrofoil URANS</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">D3Q19 LBM + Spalart&ndash;Allmaras (<a href="#urans-3d">Sec. 8</a>)</span></td>
            <td class="num"><strong>63 SLOC</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">1,448 tok &middot; urans.lam</span></td>
            <td>221,184 3D cells (4.42M DOFs/step), &alpha;=14&deg; NACA-4415 foil + T-strut, <em>Re</em>=10&#8310;</td>
            <td><strong>0.69 ms/step</strong> (1,800 steps in <strong>1.24 s</strong> = <strong>321.7 MLUPS</strong>; <strong>54.1 GB/s = 79.2% M1 DRAM</strong>)</td>
            <td><span class="badge badge-fast">4.17&times;10&#8315;&#8311; C99/GPU parity</span> (all 4.42M floats); mass drift &lt; 0.03%; suction stall &amp; wingtip vortices</td>
          </tr>
          <tr>
            <td><strong>5. 3D Sharp VOF Interface Benchmark</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">2-Pass Zalesak-MULES + CICSAM (<a href="#vof-highres">Sec. 10A</a>)</span></td>
            <td class="num"><strong>36 SLOC</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">1,122 tok &middot; vof3d.lam</span></td>
            <td>64&sup3; &rarr; 96&sup3; &rarr; <strong>128&sup3; = 2,097,152 cells</strong> (up to 8.05B dispatches/run)</td>
            <td><strong>235.1 MDUPS</strong> (117.6 MCUPS/sub-step) at 128&sup3; (<strong>34.6&times;</strong> 1-core C99; 0 B stack spill)</td>
            <td><span class="badge badge-fast">4.32% L1 shape err</span> (<strong>19.7&times; &lt; Upwind</strong>); <strong>0.64-cell</strong> thickness; &Delta;V/V&#8320; = &minus;1.9&times;10&#8315;&#8310;</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>6. 3D Two-Phase 833:1 <code class="inline">interFoam</code></strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">Dam-break (<a href="#dambreak-3d">3D player</a>), MARIN &amp; <a href="#openfoam-comparison">vs. OpenFOAM</a></span></td>
            <td class="num"><strong>89 SLOC</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">2,501 tok &middot; interfoam.lam</span></td>
            <td>102k &rarr; 221k &rarr; <strong>573k MARIN</strong> (31.0B dispatches) &rarr; <strong>1.11M-cell</strong> foil breaking/ventilation</td>
            <td><strong>60.4 MCUPS</strong> (1.03 GDUPS, 0.81 s) at 102k; <strong>30.6&ndash;57.4 GB/s (45%&ndash;84% DRAM)</strong> &amp; <strong>15.5&ndash;42.2 MCUPS</strong> at 0.22&ndash;1.11M</td>
            <td><span class="badge badge-fast">Martin&ndash;Moyce &amp; SPHERIC/MARIN</span> (H4 <strong>4.9 mm</strong> &amp; H2 <strong>12.2 mm</strong> RMSE, P1 <strong>9.21</strong> vs. <strong>9.76 kPa</strong> 25 ms-avg); <strong>0.66-cell</strong> 42.8&deg; wave &amp; &minus;45.8% shallow-<em>h/C</em> lift drop</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>7. 3D 6-DOF Vessel-in-Waves Seakeeping &amp; SE(3) Cut-Cells</strong><br><span style="font-size:0.78rem;color:var(--ink-subtle);">Roll decay, oblique/beam 6-DOF RAOs &amp; drift (<a href="#seakeeping-3d">Sec. 12</a>)</span></td>
            <td class="num"><strong>556 SLOC</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">6,529 tok &middot; seakeeping.lam</span></td>
            <td>102k head tank + 164k 6-DOF basin &times; 26 disp/step &times; 15 runs (<strong>343,174 GPU dispatches</strong>)</td>
            <td><strong>9.81 ms/step</strong> (102k) &amp; <strong>15.10 ms/step</strong> (164k; <strong>277&ndash;282 MDUPS</strong>, <strong>12.5&times;</strong> 1-core C99; 4.0&times;10&#8315;&sup3; Pa 6-DOF parity)</td>
            <td><span class="badge badge-fast">6-DOF Roll Decay &amp; Oblique Seas</span> Wigley roll T<sub>n</sub>=1.476 s (&minus;1.8% vs. GM<sub>T</sub>); hard-chine <strong>1.91&times; roll damping</strong>, cuts beam-sea Roll RAO <strong>&minus;61.6%</strong> &amp; head &Delta;R<sub>AW</sub> <strong>&minus;44.3%</strong></td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
"""

DB3D_PLAYER_HTML = """
    <div id="dambreak-3d" class="card" style="margin-bottom:1.4rem; border:1.5px solid #bae6fd;">
      <div class="viz-header">
        <div>
          <div class="viz-title">Interactive 3D MARIN Dam-Break Free-Surface Reconstruction (<code class="inline">interfoam.lam</code>, 89 SLOC &middot; Full 112&times;40&times;46 = 206,080-Cell Mesh &middot; 19.34 s M1 GPU)</div>
          <div style="font-size:0.79rem; color:var(--ink-muted); margin-top:0.15rem;">
            51 full-resolution volumetric 3D Surface-Nets (&alpha; = 0.50, &Delta;x = 2.93 cm, ~24k tris/frame) meshes across 1,600 physical steps (t = 0.00&ndash;1.44 s). Drag to orbit 360&deg; in Retina WebGL, scroll to zoom, or toggle the 2&times;2-SSAA GIF.
          </div>
        </div>
        <div class="tab-bar" data-tab-group="db3dmode" style="margin-bottom:0;">
          <button class="tab-btn active" onclick="switchTab('db3dmode', 'webgl', this)">Interactive 3D WebGL Orbit</button>
          <button class="tab-btn" onclick="switchTab('db3dmode', 'gif', this)">2&times;2-SSAA 3D GIF (dambreak_3d.gif)</button>
        </div>
      </div>

      <div class="tab-panel active" data-tab-panel="db3dmode:webgl">
        <div class="db3d-toolbar">
          <button type="button" id="db3d-play-btn" class="db3d-btn">&#9208; Pause</button>
          <input type="range" id="db3d-slider" class="db3d-slider" min="0" max="50" value="18" step="1">
          <span id="db3d-time-lbl" style="font-family:var(--font-mono); font-weight:700; min-width:86px;">t = 0.52 s</span>
          <select id="db3d-cam-preset" style="font-size:0.79rem; padding:0.24rem 0.45rem; border-radius:6px; border:1px solid #cbd5e1;">
            <option value="iso" selected>Camera: 3/4 Lab Isometric</option>
            <option value="box">Camera: Box Slamming Close-Up</option>
            <option value="top">Camera: Overhead 3D Horseshoe Split</option>
            <option value="side">Camera: Side Wave-Tank Profile</option>
          </select>
          <select id="db3d-speed-sel" style="font-size:0.79rem; padding:0.24rem 0.45rem; border-radius:6px; border:1px solid #cbd5e1;">
            <option value="1" selected>1.0&times; Playback</option>
            <option value="0.5">0.5&times; Slow-Mo</option>
          </select>
        </div>

        <canvas id="dambreak-3d-canvas" class="physics-canvas" width="960" height="460" style="cursor:grab;"></canvas>

        <div class="db3d-metrics">
          <div class="db3d-metric"><span class="k">Physical Time</span><span class="v" id="db3d-m-time">0.520 s</span></div>
          <div class="db3d-metric"><span class="k">Box Pressure P1</span><span class="v" id="db3d-m-p1" style="color:#fcd34d;">6.62 kPa</span></div>
          <div class="db3d-metric"><span class="k">Wave Probe H4</span><span class="v" id="db3d-m-h4" style="color:#7dd3fc;">0.430 m</span></div>
          <div class="db3d-metric"><span class="k">Wave Probe H2</span><span class="v" id="db3d-m-h2" style="color:#6ee7b7;">0.100 m</span></div>
          <div class="db3d-metric"><span class="k">3D Surface Mesh</span><span class="v" id="db3d-m-tris">&mdash;</span></div>
        </div>
        <div class="viz-footer">
          <span>Cyan Staff: Probe H4 (x=0.582 m) &middot; Emerald Staff: Probe H2 (x=2.228 m) &middot; Gold Obstacle: MARIN Box Sensor P1 (x=2.396 m)</span>
          <span id="db3d-renderer-tag">Drag canvas to rotate 3D camera &middot; Scroll wheel to zoom</span>
        </div>
      </div>

      <div class="tab-panel" data-tab-panel="db3dmode:gif">
        <img src="dambreak_3d.gif" alt="3D MARIN Dam-Break Animation rendered from 89-line interfoam.lam on Apple M1 GPU" style="width:100%; height:auto; border-radius:9px; border:1px solid #cbd5e1; display:block; background:#071324;">
        <div class="viz-footer">
          <span>Full-resolution 112&times;40&times;46 (206,080-cell) 3D Surface-Nets reconstruction &middot; 2&times;2-SSAA dual-light Phong + Sky Fresnel</span>
          <span>Standalone asset: <code class="inline">docs/dambreak_3d.gif</code> (51 frames, 20 FPS)</span>
        </div>
      </div>
    </div>
"""

OPENFOAM_SECTION_HTML = """
  <!-- ===================================================================== -->
  <!-- SECTION 11: SPEED & ARCHITECTURE COMPARISON VS. OPENFOAM (INTERFOAM)  -->
  <!-- ===================================================================== -->
  <section id="openfoam-comparison">
    <h2>11. How Does Speed Compare to OpenFOAM (<code class="inline">interFoam</code>)?</h2>
    <p>
      Because <code class="inline">interfoam.lam</code> (<strong>89 non-blank lines / 2,501 syntactic tokens</strong>) implements the core physical loop of
      OpenFOAM&rsquo;s industry-standard <code class="inline">interFoam</code> solver&mdash;<strong>833:1 two-phase air&ndash;water Volume-of-Fluid</strong>
      with <strong>2-pass multidimensional MULES flux limiting</strong>, <strong>3D CICSAM interface compression</strong>,
      <strong>hydrostatic-shifted balanced-force pressure <code class="inline">p_rgh</code></strong>, variable-density
      <strong>3D Pressure-Poisson projection</strong>, and <strong>free-surface-damped Spalart&ndash;Allmaras turbulence</strong>&mdash;a natural
      question is: <em>how fast is it compared to OpenFOAM, and what engineering trade-offs explain the gap?</em>
    </p>
    <p>
      To compare solvers fairly across different grid sizes and run durations, CFD benchmarks measure <strong>MCUPS</strong>
      (<em>Million Cell-Updates Per Second</em>, where <strong>1 cell-update = one complete physical two-phase PIMPLE/PISO time step</strong>
      of a 3D cell, including all internal VOF sub-cycles and 12&ndash;22 Pressure-Poisson sweeps&mdash;as opposed to raw kernel
      dispatches <code class="inline">MDUPS</code>):
    </p>

    <div class="card" style="margin-bottom:1.35rem;">
      <div class="viz-title" style="margin-bottom:0.3rem;">Measured Apple M1 Physical Two-Phase Time-Step Throughput (MCUPS = Million Full 3D Cell Time-Steps / Sec)</div>
      <div style="font-size:0.8rem; color:var(--ink-subtle); margin-bottom:0.95rem;">Higher is faster &middot; Direct measurements of <code class="inline">interfoam.lam</code> on a fanless 2020 Apple M1 laptop (8-core GPU vs. single-core <code class="inline">clang -O3</code> C99, 68.25 GB/s unified memory)</div>
      <div class="bar-group">
        <div class="bar-row">
          <div class="bar-label">Laminate &middot; M1 Laptop GPU (102k Dam-Break)</div>
          <div class="bar-track"><div class="bar-fill lam-gpu" style="width:100%;"></div></div>
          <div class="bar-val">60.43 MCUPS</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Laminate &middot; M1 Laptop GPU (221k Hydrofoil)</div>
          <div class="bar-track"><div class="bar-fill lam-gpu" style="width:69.8%;"></div></div>
          <div class="bar-val">42.18 MCUPS</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Laminate &middot; M1 Laptop GPU (1.11M Breaking Foil)</div>
          <div class="bar-track"><div class="bar-fill lam-sync" style="width:30.1%;"></div></div>
          <div class="bar-val">18.20 MCUPS</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Laminate &middot; M1 Laptop GPU (206k MARIN 3D Mesh)</div>
          <div class="bar-track"><div class="bar-fill lam-sync" style="width:28.2%;"></div></div>
          <div class="bar-val">17.05 MCUPS</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Laminate &middot; M1 Laptop GPU (573k SPHERIC MARIN)</div>
          <div class="bar-track"><div class="bar-fill lam-sync" style="width:25.6%;"></div></div>
          <div class="bar-val">15.46 MCUPS</div>
        </div>
        <div class="bar-row">
          <div class="bar-label">Laminate &middot; 1-Core C99 (-O3, Same Apple M1 CPU)</div>
          <div class="bar-track"><div class="bar-fill chine-cpu" style="width:3.7%;"></div></div>
          <div class="bar-val">0.75&ndash;2.22 MCUPS</div>
        </div>
      </div>
      <div style="font-size:0.77rem; color:var(--ink-subtle);">
        *Published external SPHERIC Test 2 / Kleefsman et al. (2005) 4,894,216-cell unstructured 3D MARIN dam-break benchmark (6.0 s simulated flow, <a href="https://brae.sh" target="_blank" rel="noopener" style="color:var(--accent);">brae.sh</a>):
        <strong>OpenFOAM v2412 on 26 Intel Xeon Platinum 8480+ datacenter cores = 5 h 37 m (20,220 s)</strong>;
        <strong>brae GPU-resident unstructured interFoam on 1 &times; NVIDIA H100 PCIe 80 GB (2,000 GB/s HBM) = 28 min (1,680 s, 11.9&times; Xeon wall time)</strong>.
        Total adaptive time-step counts are not published for those two runs, and OpenFOAM was not benchmarked locally on the Apple M1.
      </div>
    </div>

    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Two-Phase Solver &amp; Hardware</th>
            <th>3D Case &amp; Mesh Resolution</th>
            <th class="num">Wall-Clock Time</th>
            <th class="num">Full Step Rate<br>(MCUPS)</th>
            <th>Measured Speedup &amp; Memory-Bandwidth Context</th>
          </tr>
        </thead>
        <tbody>
          <tr class="highlight-row">
            <td><strong>Laminate (<code class="inline">interfoam.lam</code>, 89 SLOC)</strong><br><span style="font-size:0.77rem;color:var(--ink-subtle);">Apple M1 8-core GPU (68.25 GB/s, ~15 W)</span></td>
            <td>102,400 cells &middot; 3D Dam-Break + Obstacle<br><span style="font-size:0.77rem;color:var(--ink-subtle);">480 steps (0.72 s splash), 17 disp/step</span></td>
            <td class="num"><strong>0.81 s</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">1.69 ms/step</span></td>
            <td class="num"><strong>60.43 MCUPS</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">1,027 MDUPS</span></td>
            <td><span class="badge badge-fast">30.7&times; M1 1-core C99</span> &middot; 82.2 GB/s logical BW (SLC-assisted)</td>
          </tr>
          <tr>
            <td><strong>Laminate (<code class="inline">interfoam.lam</code>, 89 SLOC)</strong><br><span style="font-size:0.77rem;color:var(--ink-subtle);">Apple M1 8-core GPU (68.25 GB/s)</span></td>
            <td>221,184 cells &middot; 3D Hydrofoil + T-Strut<br><span style="font-size:0.77rem;color:var(--ink-subtle);">320 steps, 17 disp/step (1.20B updates)</span></td>
            <td class="num"><strong>1.68 s</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">5.24 ms/step</span></td>
            <td class="num"><strong>42.18 MCUPS</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">717 MDUPS</span></td>
            <td><span class="badge badge-fast">84.1% M1 DRAM roofline</span> (57.4 / 68.25 GB/s) &middot; <strong>19.0&times;</strong> M1 1-core C99</td>
          </tr>
          <tr>
            <td><strong>Laminate (<code class="inline">interfoam.lam</code>, 89 SLOC)</strong><br><span style="font-size:0.77rem;color:var(--ink-subtle);">Apple M1 8-core GPU</span></td>
            <td>206,080 cells &middot; 3D MARIN Animation (<a href="#dambreak-3d">above</a>)<br><span style="font-size:0.77rem;color:var(--ink-subtle);">1,600 steps (1.44 s flow), 25 disp/step</span></td>
            <td class="num"><strong>19.34 s</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">12.09 ms/step</span></td>
            <td class="num"><strong>17.05 MCUPS</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">426 MDUPS</span></td>
            <td><span class="badge badge-blue">34.1 GB/s (50.0% DRAM)</span> &middot; 51 full 3D Surface-Nets frames in 19.3 s</td>
          </tr>
          <tr class="highlight-row">
            <td><strong>Laminate (<code class="inline">interfoam.lam</code>, 89 SLOC)</strong><br><span style="font-size:0.77rem;color:var(--ink-subtle);">Apple M1 8-core GPU</span></td>
            <td>573,440 cells &middot; 3D MARIN SPHERIC Test 2<br><span style="font-size:0.77rem;color:var(--ink-subtle);">2,000 steps (1.25 s flow), 27 disp/step</span></td>
            <td class="num"><strong>74.18 s</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">37.09 ms/step</span></td>
            <td class="num"><strong>15.46 MCUPS</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">417.5 MDUPS</span></td>
            <td><span class="badge badge-fast">20.5&times; M1 1-core C99</span> &middot; 33.4 GB/s (48.9% DRAM) &middot; &Delta;V/V&#8320; = &minus;0.023%</td>
          </tr>
          <tr>
            <td><strong>Laminate (<code class="inline">interfoam.lam</code>, 89 SLOC)</strong><br><span style="font-size:0.77rem;color:var(--ink-subtle);">Apple M1 8-core GPU</span></td>
            <td>1,105,920 cells &middot; 3D Hydrofoil Wave-Breaking &amp; Ventilation<br><span style="font-size:0.77rem;color:var(--ink-subtle);">480 steps, 21 disp/step (11.15B dispatches/case)</span></td>
            <td class="num"><strong>29.11 s</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">60.65 ms/step</span></td>
            <td class="num"><strong>18.20 MCUPS</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">382.1 MDUPS</span></td>
            <td><span class="badge badge-fast">13.7&times; M1 1-core C99</span> &middot; 30.6 GB/s (44.8% DRAM)</td>
          </tr>
          <tr>
            <td><strong>Laminate (<code class="inline">interfoam.lam</code>) &middot; 1-Core C99</strong><br><span style="font-size:0.77rem;color:var(--ink-subtle);">Apple M1 single CPU core (<code class="inline">clang -O3</code>)</span></td>
            <td>102,400 &ndash; 1,105,920 cells<br><span style="font-size:0.77rem;color:var(--ink-subtle);">Identical 2-pass MULES + 3D CICSAM + Poisson</span></td>
            <td class="num">52.1 &ndash; 830 ms/step</td>
            <td class="num"><strong>0.75&ndash;2.22 MCUPS</strong></td>
            <td>1.0&times; measured Apple M1 single-core C99 baseline</td>
          </tr>
          <tr>
            <td><strong>OpenFOAM v2412 <code class="inline">interFoam</code></strong>*<br><span style="font-size:0.77rem;color:var(--ink-subtle);">26-Core Intel Xeon Platinum 8480+ (~350 W server)</span></td>
            <td>4,894,216 cells &middot; Published SPHERIC Test 2 MARIN Dam-Break<br><span style="font-size:0.77rem;color:var(--ink-subtle);">6.0 s physical simulation (<a href="https://brae.sh" target="_blank" rel="noopener" style="color:var(--accent);">brae.sh</a> benchmark)</span></td>
            <td class="num"><strong>5 h 37 m</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">20,220 s</span></td>
            <td class="num">&mdash;<br><span style="font-size:0.73rem;color:var(--ink-subtle);">step count not published</span></td>
            <td>Unstructured <code class="inline">fvMesh</code> (<code class="inline">f64</code>, <code class="inline">GAMG</code>/<code class="inline">PCG</code> + MULES)</td>
          </tr>
          <tr>
            <td><strong><code class="inline">brae</code> Unstructured GPU <code class="inline">interFoam</code></strong>*<br><span style="font-size:0.77rem;color:var(--ink-subtle);">1 &times; NVIDIA H100 PCIe 80 GB (2,000 GB/s HBM, ~350 W)</span></td>
            <td>4,894,216 cells &middot; Same SPHERIC Test 2 MARIN Dam-Break<br><span style="font-size:0.77rem;color:var(--ink-subtle);">Same 6.0 s unstructured mesh (<a href="https://brae.sh" target="_blank" rel="noopener" style="color:var(--accent);">brae.sh</a> benchmark)</span></td>
            <td class="num"><strong>28 min</strong><br><span style="font-size:0.75rem;color:var(--ink-subtle);">1,680 s</span></td>
            <td class="num">&mdash;<br><span style="font-size:0.73rem;color:var(--ink-subtle);">step count not published</span></td>
            <td><strong>11.9&times; faster wall time</strong> than 26-core Xeon Platinum 8480+</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="decoder-grid">
      <div class="decoder-box">
        <h3>&#128640; Architectural Differences: Structured <code class="inline">interfoam.lam</code> vs. Unstructured OpenFOAM</h3>
        <ul>
          <li><strong>Zero Sparse-Matrix Indirection (<code class="inline">shift3d</code> vs. <code class="inline">lduMatrix</code>):</strong> OpenFOAM stores every mesh&mdash;even a rectangular wave tank&mdash;as an unstructured polyhedral graph with <code class="inline">owner[]</code>/<code class="inline">neighbour[]</code> face-index arrays and sparse off-diagonal matrices, making indirect pointer lookups the primary memory bottleneck. Laminate&rsquo;s <code class="inline">shift3d</code> compiles to constant stride offsets (<code class="inline">in[idx + stride]</code>), sustaining <strong>44.8%&ndash;84.1% of physical DRAM bandwidth</strong> across 0.22M&ndash;1.11M-cell grids (and 82.2 GB/s cache-assisted at 102k).</li>
          <li><strong><code class="inline">SymVal</code> Register Fusion vs. Heap Operator Temporaries:</strong> In OpenFOAM C++, <code class="inline">fvc::div(phi, U) - fvc::laplacian(nuEff, U)</code> allocates, writes, and re-reads full-grid <code class="inline">tmp&lt;volVectorField&gt;</code> heap buffers per operator. Laminate unboxes all 10 cell variables into GPU registers (strictly 40 B read + 40 B written per dispatch; <strong>0 temporary buffers</strong>).</li>
          <li><strong><code class="inline">f32</code> Cell State &amp; <code class="inline">W_dyn</code> Zero-Division CICSAM:</strong> Packing <code class="inline">10 &times; f32</code> (40 B/cell) halves memory traffic vs. <code class="inline">f64</code> fields + matrix coefficients while keeping volume drift within 0.0002%&ndash;0.023%, and <code class="inline">./lam stats</code> eliminated all NVD divisions and <code class="inline">sqrt</code> calls.</li>
        </ul>
      </div>

      <div class="decoder-box">
        <h3>&#9878;&#65039; Honest Trade-Offs: What OpenFOAM Buys With Its Generality</h3>
        <ul>
          <li><strong>Body-Fitted Unstructured Polyhedral Meshes &amp; Dynamic AMR:</strong> OpenFOAM&rsquo;s <code class="inline">snappyHexMesh</code> and <code class="inline">dynamicRefineFvMesh</code> wrap curved hulls with wall-normal prism boundary layers (<em>y</em><sup>+</sup> &approx; 1) and split octree cells dynamically along the water surface. 89-line <code class="inline">interfoam.lam</code> uses a uniform Cartesian grid with immersed-solid masking (<code class="inline">mask = 0</code>)&mdash;suited to wave tanks, slamming, and appendages at 2&ndash;3 cm, though curved boundary layers stair-step without local refinement.</li>
          <li><strong>Algebraic Multigrid (<code class="inline">GAMG</code>) vs. Fixed Heavy-Ball Jacobi Sweeps &amp; Air-Phase CFL Clamping:</strong> OpenFOAM&rsquo;s hierarchical <code class="inline">GAMG</code> solver converges global elliptic pressure residuals to <code class="inline">10&#8315;&#8312;..10&#8315;&sup1;&#8304;</code> in <em>O</em>(<em>N</em>) iterations. Laminate runs 12&ndash;20 matrix-free Heavy-Ball damped-Jacobi sweeps/step (0.08&ndash;1.1 ms/sweep on M1 GPU) plus a <code class="inline">&plusmn;7.5 m/s</code> per-axis velocity clamp (<code class="inline">12.99 m/s</code> ceiling, keeping 3D explicit upwind Courant numbers &lt; 1 in entrapped <code class="inline">1.2 kg/m&sup3;</code> air pockets). On the 573k-cell MARIN tank, this matches <code class="inline">H4</code> (<strong>4.9 mm RMSE</strong>) and <code class="inline">H2</code> (<strong>12.2 mm RMSE</strong>) closely, with a ~60 ms arrival lag at <code class="inline">P1</code> (<strong>9.21 kPa</strong> at 0.475 s vs. <strong>9.76 kPa</strong> 25 ms-avg / <strong>11.24 kPa</strong> 1 kHz lab peak at 0.415 s) and a ~0.35&ndash;0.55 kPa higher post-impact plateau (<strong>0.58 kPa RMSE</strong>); scaling to 10M+ cells or large Courant numbers would require adding geometric multigrid (<code class="inline">restrict3d</code>/<code class="inline">prolong3d</code>).</li>
          <li><strong>20-Year Industrial Ecosystem:</strong> OpenFOAM includes implicit viscous/turbulence coupling, 6-DOF moving meshes, cavitation, and hundreds of boundary conditions out of the box.</li>
        </ul>
      </div>
    </div>
  </section>
"""

DB3D_PLAYER_JS = r"""
// =========================================================================
// Full-Resolution (112x40x46 = 206,080-Cell) Retina WebGL 3D MARIN Player
// =========================================================================
(function initDambreak3DPlayer() {
  const canvas = document.getElementById('dambreak-3d-canvas');
  const animData = (typeof window !== 'undefined' && window.DB3D_ANIM) ? window.DB3D_ANIM : ((typeof DB3D_ANIM !== 'undefined') ? DB3D_ANIM : null);
  if (!canvas || !animData || !animData.frames || !animData.frames.length) return;

  const frames = animData.frames;
  const decodedCache = new Array(frames.length);
  const frameOffsets = new Array(frames.length);
  let decompressedStream = null;

  // 5 aquarium glass / floor planes: 1=-X, 2=+X, 3=-Y (front), 4=+Y (back), 5=-Z (floor)
  const PLANE_OUTWARD = [
    [0, 0, 1],
    [-1, 0, 0],
    [ 1, 0, 0],
    [ 0,-1, 0],
    [ 0, 1, 0],
    [ 0, 0,-1]
  ];
  const PLANE_PT = [
    [1.61,  0.000, 0.30],
    [0.00,  0.000, 0.30],
    [3.22,  0.000, 0.30],
    [1.61, -0.505, 0.30],
    [1.61,  0.505, 0.30],
    [1.61,  0.000, 0.00]
  ];

  function decodeB64Bytes(b64) {
    if (typeof atob === 'function') {
      const bin = atob(b64);
      const out = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
      return out;
    }
    if (typeof Buffer !== 'undefined') {
      return new Uint8Array(Buffer.from(b64, 'base64'));
    }
    return new Uint8Array(0);
  }

  function indexStream(u8) {
    decompressedStream = u8;
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let ptr = 0;
    for (let k = 0; k < frames.length; k++) {
      frameOffsets[k] = ptr;
      const nv = dv.getUint32(ptr, true);
      const nq = dv.getUint32(ptr + 4, true);
      ptr += 8 + nv * 7 + nq * 9;
    }
  }

  function decodeFrame(idx) {
    if (decodedCache[idx]) return decodedCache[idx];
    if (!decompressedStream) return null;

    const u8 = decompressedStream;
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let ptr = frameOffsets[idx];
    const nv = dv.getUint32(ptr, true);
    const nq = dv.getUint32(ptr + 4, true);
    ptr += 8;

    const pos = new Float32Array(nv * 3);
    const spd = new Float32Array(nv);
    const nrm = new Float32Array(nv * 3);

    let acc = 0;
    for (let v = 0; v < nv; v++) {
      acc = (acc + dv.getUint16(ptr + v * 2, true)) & 0xFFFF;
      pos[v * 3] = (acc / 65535.0) * 3.22;
    }
    ptr += nv * 2;

    acc = 0;
    for (let v = 0; v < nv; v++) {
      acc = (acc + dv.getUint16(ptr + v * 2, true)) & 0xFFFF;
      pos[v * 3 + 1] = (acc / 65535.0) * 1.02 - 0.51;
    }
    ptr += nv * 2;

    acc = 0;
    for (let v = 0; v < nv; v++) {
      acc = (acc + dv.getUint16(ptr + v * 2, true)) & 0xFFFF;
      pos[v * 3 + 2] = (acc / 65535.0) * 1.25;
    }
    ptr += nv * 2;

    acc = 0;
    for (let v = 0; v < nv; v++) {
      acc = (acc + u8[ptr + v]) & 0xFF;
      spd[v] = (acc / 255.0) * 6.0;
    }
    ptr += nv;

    const qCols = [new Uint16Array(nq), new Uint16Array(nq), new Uint16Array(nq), new Uint16Array(nq)];
    for (let c = 0; c < 4; c++) {
      acc = 0;
      const dst = qCols[c];
      for (let q = 0; q < nq; q++) {
        acc = (acc + dv.getUint16(ptr + q * 2, true)) & 0xFFFF;
        dst[q] = acc;
      }
      ptr += nq * 2;
    }
    const qPlane = u8.subarray(ptr, ptr + nq);

    const pCounts = [0, 0, 0, 0, 0, 0];
    for (let q = 0; q < nq; q++) pCounts[qPlane[q]] += 6;
    const planeIdx = pCounts.map(cnt => new Uint16Array(cnt));
    const pWrite = [0, 0, 0, 0, 0, 0];

    const q0 = qCols[0], q1 = qCols[1], q2 = qCols[2], q3 = qCols[3];
    for (let q = 0; q < nq; q++) {
      const pl = qPlane[q];
      const i0 = q0[q], i1 = q1[q], i2 = q2[q], i3 = q3[q];
      const dst = planeIdx[pl];
      let w = pWrite[pl];
      dst[w]     = i0; dst[w + 1] = i1; dst[w + 2] = i2;
      dst[w + 3] = i0; dst[w + 4] = i2; dst[w + 5] = i3;
      pWrite[pl] = w + 6;

      if (pl === 0) {
        const ax = pos[i0 * 3], ay = pos[i0 * 3 + 1], az = pos[i0 * 3 + 2];
        const b1x = pos[i1 * 3] - ax, b1y = pos[i1 * 3 + 1] - ay, b1z = pos[i1 * 3 + 2] - az;
        const b2x = pos[i2 * 3] - ax, b2y = pos[i2 * 3 + 1] - ay, b2z = pos[i2 * 3 + 2] - az;
        const b3x = pos[i3 * 3] - ax, b3y = pos[i3 * 3 + 1] - ay, b3z = pos[i3 * 3 + 2] - az;

        const n1x = b1y * b2z - b1z * b2y, n1y = b1z * b2x - b1x * b2z, n1z = b1x * b2y - b1y * b2x;
        const n2x = b2y * b3z - b2z * b3y, n2y = b2z * b3x - b2x * b3z, n2z = b2x * b3y - b2y * b3x;

        nrm[i0 * 3] += n1x + n2x; nrm[i0 * 3 + 1] += n1y + n2y; nrm[i0 * 3 + 2] += n1z + n2z;
        nrm[i1 * 3] += n1x;       nrm[i1 * 3 + 1] += n1y;       nrm[i1 * 3 + 2] += n1z;
        nrm[i2 * 3] += n1x + n2x; nrm[i2 * 3 + 1] += n1y + n2y; nrm[i2 * 3 + 2] += n1z + n2z;
        nrm[i3 * 3] += n2x;       nrm[i3 * 3 + 1] += n2y;       nrm[i3 * 3 + 2] += n2z;
      }
    }

    for (let v = 0; v < nv; v++) {
      const nx = nrm[v * 3], ny = nrm[v * 3 + 1], nz = nrm[v * 3 + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-9) {
        nrm[v * 3] = nx / len; nrm[v * 3 + 1] = ny / len; nrm[v * 3 + 2] = nz / len;
      } else {
        nrm[v * 3] = 0.0; nrm[v * 3 + 1] = 0.0; nrm[v * 3 + 2] = 1.0;
      }
    }

    const vboData = new Float32Array(nv * 7);
    for (let v = 0; v < nv; v++) {
      vboData[v * 7 + 0] = pos[v * 3 + 0];
      vboData[v * 7 + 1] = pos[v * 3 + 1];
      vboData[v * 7 + 2] = pos[v * 3 + 2];
      vboData[v * 7 + 3] = nrm[v * 3 + 0];
      vboData[v * 7 + 4] = nrm[v * 3 + 1];
      vboData[v * 7 + 5] = nrm[v * 3 + 2];
      vboData[v * 7 + 6] = spd[v];
    }

    const mesh = { nv, nq, nt: nq * 2, pos, nrm, spd, vboData, planeIdx };
    decodedCache[idx] = mesh;
    return mesh;
  }

  let camAz = -55.3, camEl = 18.7, camDist = 3.75;
  let camTarget = [1.62, 0.0, 0.28];
  let curFrame = 18;
  let playing = true;
  let speedMult = 1.0;
  let lastTick = 0;

  function syncCanvasDPR() {
    const dpr = Math.min(2.0, (typeof window !== 'undefined' && window.devicePixelRatio) ? window.devicePixelRatio : 1.0);
    const rect = canvas.getBoundingClientRect();
    const cssW = (rect && rect.width > 120) ? rect.width : 960;
    const cssH = Math.round(cssW * (460.0 / 960.0));
    const wantW = Math.round(cssW * dpr);
    const wantH = Math.round(cssH * dpr);
    if (canvas.width !== wantW || canvas.height !== wantH) {
      canvas.width = wantW;
      canvas.height = wantH;
    }
  }

  function computeCamera(W, H) {
    const az = camAz * Math.PI / 180.0;
    const el = camEl * Math.PI / 180.0;
    const eye = [
      camTarget[0] + camDist * Math.cos(el) * Math.cos(az),
      camTarget[1] + camDist * Math.cos(el) * Math.sin(az),
      camTarget[2] + camDist * Math.sin(el)
    ];
    let fx = camTarget[0] - eye[0], fy = camTarget[1] - eye[1], fz = camTarget[2] - eye[2];
    const fl = Math.hypot(fx, fy, fz) || 1.0;
    fx /= fl; fy /= fl; fz /= fl;
    let rx = fy, ry = -fx, rz = 0.0;
    const rl = Math.hypot(rx, ry) || 1.0;
    rx /= rl; ry /= rl;
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    const fov = 36.0 * Math.PI / 180.0;
    const f = 1.0 / Math.tan(fov * 0.5);
    const aspect = W / H;
    const near = 0.15, far = 20.0;
    const sx = f / aspect, sy = f;
    const a = (far + near) / (near - far);
    const b = (2.0 * far * near) / (near - far);

    const tx = -(rx * eye[0] + ry * eye[1] + rz * eye[2]);
    const ty = -(ux * eye[0] + uy * eye[1] + uz * eye[2]);
    const tz = (fx * eye[0] + fy * eye[1] + fz * eye[2]);

    const mvp = new Float32Array([
      rx * sx, ux * sy, -fx * a, fx,
      ry * sx, uy * sy, -fy * a, fy,
      rz * sx, uz * sy, -fz * a, fz,
      tx * sx, ty * sy,  tz * a + b, -tz
    ]);
    return { eye, right: [rx, ry, rz], up: [ux, uy, uz], fwd: [fx, fy, fz], f, aspect, mvp };
  }

  function pushRod3D(out, p0, p1, rad, r, g, b, a) {
    let dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
    const dl = Math.hypot(dx, dy, dz);
    if (dl < 1e-6) return;
    dx /= dl; dy /= dl; dz /= dl;
    let ux, uy, uz;
    if (Math.abs(dz) < 0.85) {
      ux = -dy; uy = dx; uz = 0.0;
    } else {
      ux = 1.0; uy = 0.0; uz = 0.0;
    }
    const ul = Math.hypot(ux, uy, uz) || 1.0;
    ux = (ux / ul) * rad; uy = (uy / ul) * rad; uz = (uz / ul) * rad;
    let vx = dy * uz - dz * uy, vy = dz * ux - dx * uz, vz = dx * uy - dy * ux;
    const vl = Math.hypot(vx, vy, vz) || 1.0;
    vx = (vx / vl) * rad; vy = (vy / vl) * rad; vz = (vz / vl) * rad;

    const offs = [
      [ ux + vx,  uy + vy,  uz + vz],
      [-ux + vx, -uy + vy, -uz + vz],
      [-ux - vx, -uy - vy, -uz - vz],
      [ ux - vx,  uy - vy,  uz - vz]
    ];
    for (let s = 0; s < 4; s++) {
      const o0 = offs[s], o1 = offs[(s + 1) & 3];
      const sh = (s === 0 || s === 3) ? 1.06 : 0.86;
      const cr = Math.min(1, r * sh), cg = Math.min(1, g * sh), cb = Math.min(1, b * sh);
      const a0 = [p0[0] + o0[0], p0[1] + o0[1], p0[2] + o0[2]];
      const a1 = [p0[0] + o1[0], p0[1] + o1[1], p0[2] + o1[2]];
      const b1 = [p1[0] + o1[0], p1[1] + o1[1], p1[2] + o1[2]];
      const b0 = [p1[0] + o0[0], p1[1] + o0[1], p1[2] + o0[2]];
      [a0, a1, b1, a0, b1, b0].forEach(pt => out.push(pt[0], pt[1], pt[2], cr, cg, cb, a));
    }
  }

  let gl = null;
  try {
    gl = canvas.getContext('webgl', { antialias: true, alpha: false, preserveDrawingBuffer: false });
  } catch (e) { gl = null; }

  let glProgWater = null, glProgSolid = null, glProgBg = null;
  let glBufVbo = null, glBufIboPlanes = null;
  let glBufBg = null, glBufOpaqueScene = null, glBufGlassFrame = null;
  let nOpaqueSceneVerts = 0, nGlassFrameVerts = 0;

  if (gl) {
    const vsBg = `
      attribute vec2 a_uv;
      attribute vec3 a_col;
      varying vec3 v_col;
      void main() {
        v_col = a_col;
        gl_Position = vec4(a_uv, 0.999, 1.0);
      }
    `;
    const fsBg = `
      precision mediump float;
      varying vec3 v_col;
      void main() { gl_FragColor = vec4(v_col, 1.0); }
    `;
    const vsWater = `
      attribute vec3 a_pos;
      attribute vec3 a_nrm;
      attribute float a_spd;
      uniform mat4 u_mvp;
      varying vec3 v_pos;
      varying vec3 v_nrm;
      varying float v_spd;
      void main() {
        v_pos = a_pos;
        v_nrm = a_nrm;
        v_spd = a_spd;
        gl_Position = u_mvp * vec4(a_pos, 1.0);
      }
    `;
    const fsWater = `
      precision highp float;
      varying vec3 v_pos;
      varying vec3 v_nrm;
      varying float v_spd;
      uniform vec3 u_eye;
      uniform vec3 u_wall_nrm;
      uniform float u_wall_mode;
      uniform float u_alpha_scale;
      void main() {
        vec3 V = normalize(u_eye - v_pos);
        vec3 L1 = normalize(vec3(-0.42, -0.56, 0.72));
        vec3 L2 = normalize(vec3( 0.68, -0.35, 0.64));

        float sp = clamp(v_spd / 4.2, 0.0, 1.0);
        float hz = clamp(v_pos.z / 0.80, 0.0, 1.0);
        vec3 deep = vec3(0.05, 0.33, 0.66);
        vec3 turq = vec3(0.11, 0.72, 0.93);
        vec3 base = mix(deep, turq, sp);
        float zone = clamp((v_pos.x - 1.30) / 0.65, 0.0, 1.0);
        float foam = zone * clamp((sp - 0.38) * 1.15 + (hz - 0.28) * 0.85, 0.0, 0.90);

        vec3 col;
        if (u_wall_mode > 0.5) {
          vec3 Nw = normalize(u_wall_nrm);
          if (dot(Nw, V) < 0.0) Nw = -Nw;
          float w1 = max(0.0, dot(Nw, L1));
          float w2 = max(0.0, dot(Nw, L2));
          col = base * (0.55 + 0.35 * w1 + 0.15 * w2) + vec3(0.65, 0.88, 0.98) * (foam * 0.30);
        } else {
          vec3 N = normalize(v_nrm);
          if (!gl_FrontFacing) N = -N;
          float ndl1 = max(0.0, dot(N, L1));
          float ndl2 = max(0.0, dot(N, L2));
          float fres = pow(1.0 - clamp(abs(dot(N, V)), 0.0, 1.0), 2.6);
          float spec = pow(max(0.0, dot(N, normalize(L1 + V))), 38.0)
                     + 0.45 * pow(max(0.0, dot(N, normalize(L2 + V))), 26.0);
          float diff = 0.42 + 0.52 * ndl1 + 0.30 * ndl2;
          col = base * diff;
          col = mix(col, vec3(0.62, 0.88, 1.0), 0.48 * fres);
          col = mix(col, vec3(0.95, 0.99, 1.0), foam);
          col += vec3(0.62 * spec);
        }
        gl_FragColor = vec4(clamp(col, 0.0, 1.0), u_alpha_scale);
      }
    `;
    const vsSolid = `
      attribute vec3 a_pos;
      attribute vec4 a_col;
      uniform mat4 u_mvp;
      varying vec4 v_col;
      void main() {
        v_col = a_col;
        gl_Position = u_mvp * vec4(a_pos, 1.0);
      }
    `;
    const fsSolid = `
      precision mediump float;
      varying vec4 v_col;
      void main() { gl_FragColor = v_col; }
    `;

    function compileProg(vsSrc, fsSrc) {
      const vs = gl.createShader(gl.VERTEX_SHADER);
      gl.shaderSource(vs, vsSrc); gl.compileShader(vs);
      const fs = gl.createShader(gl.FRAGMENT_SHADER);
      gl.shaderSource(fs, fsSrc); gl.compileShader(fs);
      const p = gl.createProgram();
      gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
      return gl.getProgramParameter(p, gl.LINK_STATUS) ? p : null;
    }

    glProgBg = compileProg(vsBg, fsBg);
    glProgWater = compileProg(vsWater, fsWater);
    glProgSolid = compileProg(vsSolid, fsSolid);
    if (!glProgBg || !glProgWater || !glProgSolid) {
      gl = null;
    } else {
      glBufVbo = gl.createBuffer();
      glBufIboPlanes = [0, 1, 2, 3, 4, 5].map(() => gl.createBuffer());

      const topC = [8/255, 14/255, 28/255], botC = [18/255, 32/255, 56/255];
      const bgVerts = new Float32Array([
        -1, -1, ...botC,   1, -1, ...botC,   1,  1, ...topC,
        -1, -1, ...botC,   1,  1, ...topC,  -1,  1, ...topC
      ]);
      glBufBg = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, glBufBg);
      gl.bufferData(gl.ARRAY_BUFFER, bgVerts, gl.STATIC_DRAW);

      const opaqueVerts = [];
      const fc = [0.085, 0.125, 0.195, 1.0];
      [
        [0.0, -0.505, -0.003], [3.22, -0.505, -0.003], [3.22,  0.505, -0.003],
        [0.0, -0.505, -0.003], [3.22,  0.505, -0.003], [0.0,   0.505, -0.003]
      ].forEach(p => opaqueVerts.push(p[0], p[1], p[2], ...fc));

      for (let gx = 0; gx <= 8; gx++) {
        const xm = gx * 0.4025;
        pushRod3D(opaqueVerts, [xm, -0.505, -0.001], [xm, 0.505, -0.001], 0.0022, 0.25, 0.33, 0.44, 1.0);
      }
      for (let gy = -2; gy <= 2; gy++) {
        const ym = gy * 0.25;
        pushRod3D(opaqueVerts, [0.0, ym, -0.001], [3.22, ym, -0.001], 0.0022, 0.25, 0.33, 0.44, 1.0);
      }

      const bx0 = 2.3955, bx1 = 2.5565, by0 = -0.2015, by1 = 0.2015, bz0 = 0.0, bz1 = 0.161;
      const bc = [
        [bx0,by0,bz0],[bx1,by0,bz0],[bx1,by1,bz0],[bx0,by1,bz0],
        [bx0,by0,bz1],[bx1,by0,bz1],[bx1,by1,bz1],[bx0,by1,bz1]
      ];
      const L1 = [-0.42 / 0.999, -0.56 / 0.999, 0.72 / 0.999];
      const bFaces = [
        { idx:[4,5,6,7], n:[ 0, 0, 1] },
        { idx:[0,4,7,3], n:[-1, 0, 0] },
        { idx:[1,2,6,5], n:[ 1, 0, 0] },
        { idx:[0,1,5,4], n:[ 0,-1, 0] },
        { idx:[3,7,6,2], n:[ 0, 1, 0] }
      ];
      bFaces.forEach(f => {
        const ndl = Math.max(0.0, f.n[0] * L1[0] + f.n[1] * L1[1] + f.n[2] * L1[2]);
        const sh = 0.38 + 0.62 * ndl;
        const cr = 0.92 * sh, cg = 0.58 * sh, cb = 0.15 * sh;
        const q = f.idx;
        [[q[0],q[1],q[2]], [q[0],q[2],q[3]]].forEach(tri => {
          tri.forEach(vi => opaqueVerts.push(bc[vi][0], bc[vi][1], bc[vi][2], cr, cg, cb, 1.0));
        });
      });
      [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(e => {
        pushRod3D(opaqueVerts, bc[e[0]], bc[e[1]], 0.0028, 1.0, 0.85, 0.42, 1.0);
      });

      pushRod3D(opaqueVerts, [0.582, 0.0, 0.0], [0.582, 0.0, 0.95], 0.0046, 0.22, 0.74, 0.97, 1.0);
      pushRod3D(opaqueVerts, [2.228, 0.0, 0.0], [2.228, 0.0, 0.95], 0.0046, 0.20, 0.83, 0.60, 1.0);

      nOpaqueSceneVerts = opaqueVerts.length / 7;
      glBufOpaqueScene = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, glBufOpaqueScene);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(opaqueVerts), gl.STATIC_DRAW);

      const glassVerts = [];
      const tw = [
        [0,-0.505,0],[3.22,-0.505,0],[3.22,0.505,0],[0,0.505,0],
        [0,-0.505,1],[3.22,-0.505,1],[3.22,0.505,1],[0,0.505,1]
      ];
      [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(e => {
        pushRod3D(glassVerts, tw[e[0]], tw[e[1]], 0.0034, 0.64, 0.72, 0.84, 0.62);
      });
      nGlassFrameVerts = glassVerts.length / 7;
      glBufGlassFrame = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, glBufGlassFrame);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(glassVerts), gl.STATIC_DRAW);
    }
  }

  const tagEl = document.getElementById('db3d-renderer-tag');
  if (tagEl) {
    tagEl.textContent = (gl ? 'Retina WebGL Full-Res 3D (206k Cells)' : 'Canvas 3D Projection') + ' · Drag to orbit · Scroll wheel to zoom';
  }

  function renderFrame() {
    const fMeta = frames[curFrame];
    const mesh = decodeFrame(curFrame);
    if (!mesh) return;

    syncCanvasDPR();
    const W = canvas.width, H = canvas.height;
    const cam = computeCamera(W, H);

    if (gl) {
      gl.viewport(0, 0, W, H);
      gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.disable(gl.CULL_FACE);

      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.disable(gl.BLEND);
      gl.useProgram(glProgBg);
      const aUvBg = gl.getAttribLocation(glProgBg, 'a_uv');
      const aColBg = gl.getAttribLocation(glProgBg, 'a_col');
      gl.bindBuffer(gl.ARRAY_BUFFER, glBufBg);
      gl.enableVertexAttribArray(aUvBg);
      gl.enableVertexAttribArray(aColBg);
      gl.vertexAttribPointer(aUvBg, 2, gl.FLOAT, false, 20, 0);
      gl.vertexAttribPointer(aColBg, 3, gl.FLOAT, false, 20, 8);
      gl.drawArrays(gl.TRIANGLES, 0, 6);
      gl.disableVertexAttribArray(aUvBg);
      gl.disableVertexAttribArray(aColBg);

      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(true);
      gl.useProgram(glProgSolid);
      const uMvpS = gl.getUniformLocation(glProgSolid, 'u_mvp');
      const aPosS = gl.getAttribLocation(glProgSolid, 'a_pos');
      const aColS = gl.getAttribLocation(glProgSolid, 'a_col');
      gl.uniformMatrix4fv(uMvpS, false, cam.mvp);
      gl.enableVertexAttribArray(aPosS);
      gl.enableVertexAttribArray(aColS);
      gl.bindBuffer(gl.ARRAY_BUFFER, glBufOpaqueScene);
      gl.vertexAttribPointer(aPosS, 3, gl.FLOAT, false, 28, 0);
      gl.vertexAttribPointer(aColS, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(gl.TRIANGLES, 0, nOpaqueSceneVerts);
      gl.disableVertexAttribArray(aPosS);
      gl.disableVertexAttribArray(aColS);

      const backPlanes = [];
      const frontPlanes = [];
      for (let p = 1; p <= 5; p++) {
        if (mesh.planeIdx[p].length === 0) continue;
        const n = PLANE_OUTWARD[p], pt = PLANE_PT[p];
        const vx = cam.eye[0] - pt[0], vy = cam.eye[1] - pt[1], vz = cam.eye[2] - pt[2];
        const facing = vx * n[0] + vy * n[1] + vz * n[2];
        const dist2 = vx * vx + vy * vy + vz * vz;
        if (facing > 0.0) {
          frontPlanes.push({ p, dist2 });
        } else {
          backPlanes.push({ p, dist2 });
        }
      }
      frontPlanes.sort((a, b) => b.dist2 - a.dist2);

      gl.useProgram(glProgWater);
      const uMvpW = gl.getUniformLocation(glProgWater, 'u_mvp');
      const uEyeW = gl.getUniformLocation(glProgWater, 'u_eye');
      const uWNrm = gl.getUniformLocation(glProgWater, 'u_wall_nrm');
      const uWMod = gl.getUniformLocation(glProgWater, 'u_wall_mode');
      const uAlpW = gl.getUniformLocation(glProgWater, 'u_alpha_scale');
      gl.uniformMatrix4fv(uMvpW, false, cam.mvp);
      gl.uniform3fv(uEyeW, new Float32Array(cam.eye));

      const aPosW = gl.getAttribLocation(glProgWater, 'a_pos');
      const aNrmW = gl.getAttribLocation(glProgWater, 'a_nrm');
      const aSpdW = gl.getAttribLocation(glProgWater, 'a_spd');
      gl.enableVertexAttribArray(aPosW);
      gl.enableVertexAttribArray(aNrmW);
      gl.enableVertexAttribArray(aSpdW);

      gl.bindBuffer(gl.ARRAY_BUFFER, glBufVbo);
      gl.bufferData(gl.ARRAY_BUFFER, mesh.vboData, gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(aPosW, 3, gl.FLOAT, false, 28, 0);
      gl.vertexAttribPointer(aNrmW, 3, gl.FLOAT, false, 28, 12);
      gl.vertexAttribPointer(aSpdW, 1, gl.FLOAT, false, 28, 24);

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(true);
      gl.uniform1f(uWMod, 1.0);
      gl.uniform1f(uAlpW, 0.85);
      for (let i = 0; i < backPlanes.length; i++) {
        const p = backPlanes[i].p;
        gl.uniform3fv(uWNrm, new Float32Array(PLANE_OUTWARD[p]));
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glBufIboPlanes[p]);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.planeIdx[p], gl.DYNAMIC_DRAW);
        gl.drawElements(gl.TRIANGLES, mesh.planeIdx[p].length, gl.UNSIGNED_SHORT, 0);
      }

      gl.disable(gl.BLEND);
      gl.depthMask(true);
      if (mesh.planeIdx[0].length > 0) {
        gl.uniform1f(uWMod, 0.0);
        gl.uniform1f(uAlpW, 1.0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glBufIboPlanes[0]);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.planeIdx[0], gl.DYNAMIC_DRAW);
        gl.drawElements(gl.TRIANGLES, mesh.planeIdx[0].length, gl.UNSIGNED_SHORT, 0);
      }

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.uniform1f(uWMod, 1.0);
      gl.uniform1f(uAlpW, 0.42);
      for (let i = 0; i < frontPlanes.length; i++) {
        const p = frontPlanes[i].p;
        gl.uniform3fv(uWNrm, new Float32Array(PLANE_OUTWARD[p]));
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glBufIboPlanes[p]);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.planeIdx[p], gl.DYNAMIC_DRAW);
        gl.drawElements(gl.TRIANGLES, mesh.planeIdx[p].length, gl.UNSIGNED_SHORT, 0);
      }

      gl.disableVertexAttribArray(aPosW);
      gl.disableVertexAttribArray(aNrmW);
      gl.disableVertexAttribArray(aSpdW);

      gl.useProgram(glProgSolid);
      gl.enableVertexAttribArray(aPosS);
      gl.enableVertexAttribArray(aColS);
      gl.bindBuffer(gl.ARRAY_BUFFER, glBufGlassFrame);
      gl.vertexAttribPointer(aPosS, 3, gl.FLOAT, false, 28, 0);
      gl.vertexAttribPointer(aColS, 4, gl.FLOAT, false, 28, 12);
      gl.drawArrays(gl.TRIANGLES, 0, nGlassFrameVerts);
      gl.disableVertexAttribArray(aPosS);
      gl.disableVertexAttribArray(aColS);

      gl.depthMask(true);
      gl.disable(gl.BLEND);
    } else {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.fillStyle = '#0a101e';
        ctx.fillRect(0, 0, W, H);
        function projPt(x, y, z) {
          const dx = x - cam.eye[0], dy = y - cam.eye[1], dz = z - cam.eye[2];
          const depth = dx * cam.fwd[0] + dy * cam.fwd[1] + dz * cam.fwd[2];
          if (depth < 0.15) return null;
          const vx = dx * cam.right[0] + dy * cam.right[1] + dz * cam.right[2];
          const vy = dx * cam.up[0] + dy * cam.up[1] + dz * cam.up[2];
          return [
            (0.5 + 0.5 * (vx * cam.f / (cam.aspect * depth))) * W,
            (0.5 - 0.5 * (vy * cam.f / depth)) * H,
            depth
          ];
        }
        const pVerts = new Array(mesh.nv);
        for (let v = 0; v < mesh.nv; v++) {
          pVerts[v] = projPt(mesh.pos[v * 3], mesh.pos[v * 3 + 1], mesh.pos[v * 3 + 2]);
        }
        const freeIdx = mesh.planeIdx[0];
        const drawList = [];
        for (let i = 0; i < freeIdx.length; i += 3) {
          const a = freeIdx[i], b = freeIdx[i + 1], c = freeIdx[i + 2];
          const pa = pVerts[a], pb = pVerts[b], pc = pVerts[c];
          if (!pa || !pb || !pc) continue;
          const sp = Math.min(1, (mesh.spd[a] + mesh.spd[b] + mesh.spd[c]) / 12.6);
          const nz = Math.abs(mesh.nrm[a * 3 + 2] + mesh.nrm[b * 3 + 2] + mesh.nrm[c * 3 + 2]) / 3.0;
          const r = Math.round((20 + 185 * sp) * (0.55 + 0.45 * nz));
          const g = Math.round((115 + 130 * sp) * (0.55 + 0.45 * nz));
          const bl = Math.round((205 + 48 * sp) * (0.60 + 0.40 * nz));
          drawList.push({ z: (pa[2] + pb[2] + pc[2]) / 3, pa, pb, pc, col: 'rgb(' + r + ',' + g + ',' + bl + ')' });
        }
        drawList.sort((u, v) => v.z - u.z);
        for (let i = 0; i < drawList.length; i++) {
          const d = drawList[i];
          ctx.fillStyle = d.col;
          ctx.beginPath();
          ctx.moveTo(d.pa[0], d.pa[1]);
          ctx.lineTo(d.pb[0], d.pb[1]);
          ctx.lineTo(d.pc[0], d.pc[1]);
          ctx.closePath();
          ctx.fill();
        }
      }
    }

    const slider = document.getElementById('db3d-slider');
    if (slider) slider.value = String(curFrame);
    const tStr = fMeta.t.toFixed(2) + ' s';
    const lbl = document.getElementById('db3d-time-lbl');
    if (lbl) lbl.textContent = 't = ' + tStr;
    const mTime = document.getElementById('db3d-m-time');
    if (mTime) mTime.textContent = fMeta.t.toFixed(3) + ' s';
    const mP1 = document.getElementById('db3d-m-p1');
    if (mP1) mP1.textContent = fMeta.p1.toFixed(2) + ' kPa';
    const mH4 = document.getElementById('db3d-m-h4');
    if (mH4) mH4.textContent = fMeta.h4.toFixed(3) + ' m';
    const mH2 = document.getElementById('db3d-m-h2');
    if (mH2) mH2.textContent = fMeta.h2.toFixed(3) + ' m';
    const mTris = document.getElementById('db3d-m-tris');
    if (mTris) mTris.textContent = mesh.nt.toLocaleString() + ' tris';
  }

  const playBtn = document.getElementById('db3d-play-btn');
  const slider = document.getElementById('db3d-slider');
  const presetSel = document.getElementById('db3d-cam-preset');
  const speedSel = document.getElementById('db3d-speed-sel');

  function setPlaying(p) {
    playing = p;
    if (playBtn) playBtn.innerHTML = playing ? '&#9208; Pause' : '&#9654; Play';
  }

  if (playBtn) {
    playBtn.addEventListener('click', () => {
      setPlaying(!playing);
      if (playing && typeof requestAnimationFrame === 'function') {
        lastTick = performance.now();
        requestAnimationFrame(tick);
      }
    });
  }
  if (slider) {
    slider.max = String(frames.length - 1);
    slider.addEventListener('input', () => {
      setPlaying(false);
      curFrame = Math.max(0, Math.min(frames.length - 1, parseInt(slider.value, 10) || 0));
      renderFrame();
    });
  }
  if (presetSel) {
    presetSel.addEventListener('change', () => {
      const v = presetSel.value;
      if (v === 'iso')  { camAz = -55.3; camEl = 18.7; camDist = 3.75; camTarget = [1.62, 0.0, 0.28]; }
      if (v === 'box')  { camAz = -42.0; camEl = 19.0; camDist = 2.05; camTarget = [2.35, 0.0, 0.24]; }
      if (v === 'top')  { camAz = -88.0; camEl = 58.0; camDist = 3.35; camTarget = [1.68, 0.0, 0.22]; }
      if (v === 'side') { camAz = -90.0; camEl =  5.0; camDist = 3.50; camTarget = [1.61, 0.0, 0.30]; }
      renderFrame();
    });
  }
  if (speedSel) {
    speedSel.addEventListener('change', () => {
      speedMult = parseFloat(speedSel.value) || 1.0;
    });
  }

  let dragging = false, lastX = 0, lastY = 0;
  canvas.addEventListener('mousedown', e => {
    dragging = true; lastX = e.clientX; lastY = e.clientY;
    canvas.style.cursor = 'grabbing';
  });
  window.addEventListener('mouseup', () => {
    if (dragging) { dragging = false; canvas.style.cursor = 'grab'; }
  });
  window.addEventListener('mousemove', e => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    camAz -= dx * 0.42;
    camEl = Math.max(-5.0, Math.min(82.0, camEl + dy * 0.35));
    renderFrame();
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    camDist = Math.max(1.35, Math.min(6.5, camDist * (e.deltaY > 0 ? 1.08 : 0.92)));
    renderFrame();
  }, { passive: false });
  if (typeof window !== 'undefined' && window.addEventListener) {
    window.addEventListener('resize', () => { if (decompressedStream) renderFrame(); });
  }

  function tick(now) {
    if (!playing || !decompressedStream) return;
    const intervalMs = 55.0 / speedMult;
    if (now - lastTick >= intervalMs) {
      curFrame = (curFrame + 1) % frames.length;
      lastTick = now;
      renderFrame();
    }
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(tick);
    }
  }

  function startPlayback() {
    renderFrame();
    if (typeof requestAnimationFrame === 'function') {
      lastTick = (typeof performance !== 'undefined') ? performance.now() : 0;
      requestAnimationFrame(tick);
    }
  }

  const compBytes = decodeB64Bytes(animData.zlib_b64);
  if (typeof animData._preinflated !== 'undefined') {
    indexStream(animData._preinflated);
    startPlayback();
  } else if (typeof DecompressionStream === 'function' && typeof Response === 'function' && typeof Blob === 'function') {
    new Response(new Blob([compBytes]).stream().pipeThrough(new DecompressionStream('deflate')))
      .arrayBuffer()
      .then(ab => {
        indexStream(new Uint8Array(ab));
        startPlayback();
      });
  }
})();
"""


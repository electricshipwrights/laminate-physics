DATASET: EXPERIMENTAL ANALYSIS OF FORCED OSCILLATIONS FOR A DOUBLE-STEPPED PLANING HULL
========================================================================================

This dataset supports the paper:

F. Franciosa, M. Morabito, W. Beaver, S. Brizzolara, "Experimental Analysis of Forced
Oscillations for a Double-Stepped Planing Hull," Journal of Marine Science and
Engineering (2026). DOI: https://doi.org/10.3390/jmse14191856

Tests were conducted with a Vertical Planar Motion Mechanism (VPMM) on the N15
double-stepped planing hull model at the U.S. Naval Academy Hydromechanics Laboratory
towing tank, at a volumetric Froude number Fr_nabla = 4.0. The full test matrix
(motion types, amplitudes, frequencies), instrumentation, and processing methodology
are described in the paper (Sections 2 and 3) and are not repeated here; this file
documents only the structure, units, and conventions of the shared data files.


FILES
-----

rawdataset_SI.mat      - raw, time-synchronized sensor channels for every run, in SI
                          units, sampled at 500 Hz.

results_combined.mat   - processed, phase-averaged results derived from the raw
                          data, used for the linear coefficient identification in
                          the paper (Section 4.6).

Both files share the same nested organization:

  data.<inWater|inAir>.<pureHeave|purePitch|combined>.<A0p5in|A1p0in>.<f1p5Hz|f2p0Hz|f2p5Hz|f3p0Hz>

  inWater / inAir            in-water test, or in-air baseline run (used to isolate
                             and subtract purely inertial loads; see paper Section 4.1)
  pureHeave / purePitch /
  combined                   motion type
  A0p5in / A1p0in             nominal oscillation amplitude (0.5 in / 12.7 mm, or
                             1.0 in / 25.4 mm)
  f1p5Hz ... f3p0Hz           nominal oscillation frequency (1.5, 2.0, 2.5, or 3.0 Hz)

Not every combination of amplitude/frequency/motion type is populated - some
conditions were omitted from the test matrix, and a few of the most severe cases
(A = 1.0 in at the highest frequencies) were excluded where the load cells exceeded
their rated range (see paper Section 4.2). Missing branches simply do not appear in
the struct.

KNOWN NAMING DISCREPANCY: the branch labeled inWater / pureHeave / A1p0in / f1p5Hz
was actually recorded at an oscillation frequency of 1.0 Hz, not 1.5 Hz. This
applies only to that specific inWater branch (in both rawdataset_SI.mat and
results_combined.mat) - the corresponding inAir baseline branch is unaffected and
is correctly recorded at 1.5 Hz. This is consistent with the paper's Figure 9, whose
legend notes "A = 1.0 in (f = 1.0 Hz)" for that case.

results_combined.mat additionally has a "noInertial" branch at the top level:
noInertial = inWater minus inAir, i.e. the net hydrodynamic load with the inertial
(in-air) component subtracted out. This is the quantity used throughout the paper's
results and coefficient identification.


RAWDATASET_SI.MAT
-----------------

Each leaf is an [N x 13] array (500 Hz sample rate) with the following columns, all
in SI units:

  1  Time          s
  2  V              m/s     Carriage speed. Ramps up from 0 to the target towing
                             speed (approx. 6.04 m/s) at the start of each run.
  3  Inclinometer   deg     Absolute trim angle, independent of the string-pot zero
                             reference. Left in degrees.
  4  CGHeave        m       Forward string-pot heave position. Zeroed daily (not
                             per-run) at the equilibrium condition.
  5  AftHeave       m       Aft string-pot heave position. Same daily zeroing as
                             CGHeave.
  6  CGDrag         N       Forward load cell, drag/horizontal direction.
  7  AftDrag        N       Aft load cell, drag/horizontal direction.
  8  CGZ            N       Forward load cell, vertical direction. Rated +/-222.4 N.
  9  AftZ           N       Aft load cell, vertical direction. Rated +/-222.4 N.
  10 CGAcc          m/s^2   Forward accelerometer.
  11 AftAcc         m/s^2   Aft accelerometer.
  12 SonicWv        m       Sonic wave probe.
  13 VRMHt          m       Positive down. Zeroed when the model, at the equilibrium
                             trim, has the forward step touching the water surface.
                             Zeroed daily (not per-run), same as CGHeave/AftHeave.

Original raw channels were in mixed imperial/lbf/g units; rawdataset_SI.mat is the
SI-converted version (in -> m, lbf -> N, g -> m/s^2, ft/s -> m/s) of the originally
recorded data.

Note on daily zeroing: CGHeave, AftHeave, and VRMHt were re-zeroed once per test day
(the campaign spanned roughly 10 days), not before each individual run. Values from
these three channels are directly comparable within the same test day, but a
nonzero offset between runs on different days may reflect the day's calibration
rather than a real physical change. The Inclinometer is independent of this daily
zeroing and gives an absolute trim reading at all times. Lad cells were zeroed with
the model suspended in the air, discounting the weight of the model. 


RESULTS_COMBINED.MAT
---------------------

Each leaf contains phase-averaged results over one oscillation cycle, resampled to
332 phase points:

  mean_period   [332 x 8] array, the phase-averaged mean of each quantity.
  std_period    [332 x 8] array, the phase-averaged standard deviation
                (cycle-to-cycle variability) of each quantity.
  phase         [332 x 1] array, present only under the "noInertial" branch, the
                phase angle in radians (0 to 2*pi) corresponding to each row of
                mean_period/std_period.

The 8 columns of mean_period / std_period are:

  1  eta3          m         heave displacement
  2  eta3dot       m/s
  3  eta3dotdot    m/s^2
  4  eta5          rad       pitch displacement
  5  eta5dot       rad/s
  6  eta5dotdot    rad/s^2
  7  Fz            N         total hydrodynamic vertical force
  8  My            N*m       hydrodynamic pitching moment about the CG

All quantities in this file are already in SI units; no further conversion is
needed. Fz and My under "noInertial" are the net hydrodynamic force/moment
(in-water minus in-air), consistent with Eq. (3)-(4) and the results presented in
Section 4 of the paper.


SIGN CONVENTIONS AND REFERENCE FRAME
-------------------------------------

See Figure 8 and Section 2.4 of the paper for the full reference frame definition.
Briefly: heave (eta3) is positive up, zeroed at the equilibrium draft; pitch (eta5)
is the deviation from the mean equilibrium trim tau = 4.46 degrees, with positive
pitch corresponding to bow-up. VRMHt in the raw dataset (above) uses an independent,
positive-down convention referenced to the forward step touching the water surface,
and should not be confused with eta3.


REFERENCE
---------

For the full experimental setup, test matrix, instrumentation details, calibration,
uncertainty analysis, and the linear coefficient identification methodology, see the
associated paper (citation above). This file covers only the data files' structure
and is not a substitute for the paper's Methods sections.


LICENSE AND CITATION
---------------------

If you use this dataset, please cite the paper above.


CONTACT
-------

Federico Franciosa - ffranciosa@vt.edu
Kevin T. Crofton Department of Aerospace and Ocean Engineering, Virginia Tech
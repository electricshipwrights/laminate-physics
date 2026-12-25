# Ship Hydrodynamics Dataset for GPL Method Validation

## 1. Overview

This repository provides numerical and experimental data associated with the validation and application of the Ghost Potential Layer (GPL) method to ship wave-making and hydrodynamic motion problems.

The dataset includes resistance and running-attitude results, as well as added-mass and damping coefficients for ship models. It contains results obtained using the present GPL method, together with experimental measurements and numerical results from previously published studies for comparison.

The dataset is intended to support the reproducibility and assessment of the numerical results presented in the related publication.

## 2. Related Publication

**Title:** Investigation and Application of Ghost Potential Layer Method to Hydrodynamic Problems of Ship Wave-Making and Motions

**Authors:** Haofeng Tian, Renchuan Zhu, Kaiyuan Shi, and Hengdong Bian

**Journal:** *Ships and Offshore Structures*

**Article type:** Research Article

The manuscript has been submitted to the journal. Publication details and the article DOI will be added when available.

## 3. Dataset Structure

The dataset is organized into two main categories according to the hydrodynamic quantities considered:

Ship_Hydrodynamics_Dataset/
│
├── README.md
├── draw_pic.m
│
├── Resistance_and_Running_Attitude/
│   ├── wigley/
│   │   ├── *.txt
│   │   └── Figures/
│   │       └── *.pdf
│   │
│   └── S60_(Cb=0.6)/
│       ├── *.txt
│       └── Figures/
│           └── *.pdf
│
└── Forced_Oscillation/
    ├── wigley_I/
    │   ├── *.txt
    │   └── Figures/
    │       └── *.pdf
    │
    └── S60_(Cb=0.7)/
        ├── *.txt
        └── Figures/
            └── *.pdf

### 3.1 Resistance and Running Attitude

This directory contains resistance and running-attitude data for the Wigley hull and the Series 60 hull with a block coefficient of 0.6.

The data include resistance-related quantities and the corresponding ship attitudes, such as sinkage and trim, under different forward-speed conditions.

### 3.2 Forced Oscillation

This directory contains added-mass and damping coefficients obtained from forced-oscillation analyses of the Wigley I hull and the Series 60 hull with a block coefficient of 0.7.

The data cover heave and pitch oscillations under the specified forward-speed conditions.

## 4. Numerical Methods

The numerical results obtained in the present study are based on the following methods and computational tools:

- **Coupling method:** Ghost Potential Layer (GPL) method.
- **Potential-flow solver:** High-Order Spectral (HOS) method.
- **Viscous-flow solver:** STAR-CCM+.
- **Grid technique:** Overset grids.
- **Hull configurations:** Wigley hull and Series 60 hull.

The GPL method is used to couple the global potential-flow solution with the near-field viscous-flow solution.

## 5. File Formats and Data Organization

### 5.1 Text Data Files

The numerical data are provided in plain-text `.txt` files.

Each data file contains comment lines beginning with `#`, which describe the corresponding figure, ship configuration, computational or experimental conditions, data contents, and column definitions.

The comments also specify the physical quantities, units, and definitions of dimensionless variables or coefficients where applicable.

The tabulated data are organized in columns, with each group of columns corresponding to a particular numerical method or experimental dataset. The column descriptions identify the corresponding data source and physical quantities.

### 5.2 Figures

Each `Figures/` directory contains individual PDF files corresponding to the figures presented in the related publication.

The PDF filenames follow the figure numbering used in the manuscript (e.g., `Fig15.pdf` for Figure 15).

These files provide convenient visual references for the corresponding numerical data.

## 6. MATLAB Plotting Script

The dataset includes a MATLAB script, `draw_pic.m`, for plotting the data stored in the `.txt` files.

The script provides interactive options for selecting an input data file and choosing the desired curve format.

**Requirements and usage:**

- MATLAB R2023a.
- Input data: the `.txt` files included in this dataset.
- No additional MATLAB toolboxes are expected to be required.

To use the script:

1. Open `draw_pic.m` in MATLAB.
2. Run the script.
3. Select the desired `.txt` data file when prompted.
4. Choose the preferred curve format.
5. The corresponding data will be plotted.

## 7. Data Sources and References

The dataset contains three types of data:

1. **Present method:** Numerical results obtained using the GPL method in the present study.
2. **Experimental data:** Measurements reproduced from previously published experimental studies.
3. **Other numerical results:** Numerical results obtained using other computational methods and reported in previously published studies.

The sources of experimental data and numerical results from other methods are identified in the comments of the corresponding `.txt` files. Source identifiers in these files correspond to the references listed below.

### References

[1] Kajitani H, Miyata H, Ikehata M, et al. 1983. The summary of the cooperative experiment on Wigley parabolic model in Japan. In: Proceedings of the 17th International Towing Tank Conference. Tokyo, Japan. p. 5–35.

[2] Huan JC, Huang TT. 2007. Surface ship total resistance prediction based on a nonlinear free surface potential flow solver and a Reynolds-Averaged Navier-Stokes viscous correction. J. Ship Res. 51:47–64.

[3] Shi K. 2024. Numerical methods and applications for fully nonlinear hydrodynamics of ships and marine structures in broad waters based on fully nonlinear potential method. [Ph.d. dissertation]: Shanghai Jiao Tong University.

[4] Takeshi H, Hino T. 1987. ITTC cooperative experiments on a Series 60 model at Ship Research Institute- flow measurements and resistance tests. Papers Supplement No. 9. Ship Research Institute.

[5] Tang K. 2014. Time domain hybrid Green function method and prediction of ship motions in waves. Ph.d. dissertation. [Shanghai, China]: Shanghai Jiao Tong University.

[6] Journée JMJ. 1992. Experiments and calculations on 4 Wigley hull forms in head waves. Technical Report 0909. Delft University of Technology, Ship Hydromechanics Laboratory. Delft, The Netherlands.

[7] Peng H, Qiu W. 2014. Computation of motion and added wave resistance with the panel-free method. J. Offshore Mech. Arct. Eng. 136:031103.

[8] Gerritsma J. 1960. Ship motions in longitudinal waves. Int. Shipbuild. Prog. 7:49–71.

[9] Magee AR, Beck RF. 1988. Compendium of ship motion calculations using linear time-domain analysis. Report 310. Department of Naval Architecture and Marine Engineering, The University of Michigan. Ann Arbor, MI.

## 8. Data Availability and Scope

This dataset is publicly available through Zenodo.

It provides the processed numerical data relevant to the related publication, the MATLAB plotting script, and the corresponding PDF figures.

The following materials are not included:

- STAR-CCM+ simulation project files.
- Complete three-dimensional flow-field data, such as velocity, pressure, and volume-fraction fields.
- Raw solver output files generated during CFD simulations.

## 9. License

This dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

Users are free to share and adapt the material for any purpose, provided that appropriate credit is given, a link to the license is provided, and any changes are indicated.

License details: https://creativecommons.org/licenses/by/4.0/
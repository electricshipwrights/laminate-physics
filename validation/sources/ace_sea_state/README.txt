***** Dataset title *****

Reconstructed sea state using ship motion data recorded during the Antarctic Circumnavigation Expedition (ACE).

***** Dataset abstract *****

The Antarctic Circumnavigation Expedition (ACE) took place aboard the Russian icebreaker, Akademik Tryoshnikov, from December 2016 to March 2017. Throughout the expedition, the ship's motion was recorded with an Inertial Measurement Unit (IMU) at a sampling rate of 1 Hz. The sea state is reconstructed based on the ship's motion relying on the principle that the vessel is a rigid body with six degrees of freedom that moves in response to the incident wave field and restoring forces. The relation between the ship's motion and the wave field is evaluated via the response amplitude operator R(f), i.e. a ship-specific function that translates the motion spectrum into the wave spectrum. Motion spectra were evaluated by applying a Discrete Fourier Transform to 5-minute time series of heave motion. An approximation of R(f) for the Akademik Tryoshnikov was calculated solving the equation of motion with a model based on the boundary element method.

***** Original data collection *****

The records of ship motion were measured throughout the expedition with an Inertial Measurement Unit (IMU) at a sampling rate of 1 Hz (Landwehr et al., 2020; Derkani et al. 2021).

IMU was part of the standard equipment on the Akademik Tryoshnikov. Sea state data were reconstructed from ship motion based on the linear equation of motion. A calibration to adjust unknown ship details was carried out using available observations from satellite ship borne sensors. See details in e.g. Derkani et al. 2021.

***** Data processing *****

The sea state is reconstructed based on the ship's motion to infer the bulk wave parameters (significant wave height and wave period). An overview of ship motion to sea state conversion (the wave-buoy-analogy) can be found in e.g. Nielsen (2017). The method relies on the principle that the vessel is a rigid body with six degrees of freedom (three translations: heave, surge and sway; and three rotations: pitch, roll and yaw) that moves in response to the incident wave field expressed as the frequency spectrum S(f) and restoring forces expressed as a function of its mass, geometry, loading conditions, and forward speed, among other parameters (Newman, 2018). The relation between the ship motion and the wave field is evaluated via the response amplitude operator (R(f), see Newman, 2018), i.e. a ship-specific function that translates the motion spectrum S_ship(f) into the wave spectrum: S(f)=S_ship(f)/R(f)^2. Motion spectra were evaluated by applying a Discrete Fourier Transform to 5-minute time series of heave motion. An approximation of R(f) for the Akademik Tryoshnikov was calculated solving the equation of motion with a model based on the boundary element method (NEMOH, Babarit and Delhommeau, 2015) and taking into account the ship’s heading, forward speed and loading conditions. The model is based on a linear approach and, thus, nonlinearities were excluded. The data processing is described by Derkani et al., 2021.

***** Quality checking *****

No quality flag is assigned.

The quality of the data set is described by Derkani et al., 2021. Significant wave heights reconstructed from ship motion data were validated against freely available satellite observations (Ribal and Young, 2019) for the entire ACE voyage. Due to the coarse resolution of satellite data, average values are computed for clusters with spatial resolution of 0.5 deg. X 0.5 deg. and temporal resolution of 3 h. Overall, there is a good agreement between reconstructed and observed sea state. The root-mean squared error (RMSE) is 0.4 m, the correlation coefficient (R) is 0.94, and the scatter index (SI) is 0.17. Similar error metrics is obtained by comparing the reconstructed sea state against parameters from the European Centre for Medium-Range Weather Forecasts (ECMWF-https://www.ecmwf.int/en/forecasts/datasets/reanalysis-datasets/era5) ERA-5 database.

***** Standards *****
 
The data set contains wave data computed based on the definition specified by the World Meteorological Organisation (WMO).

***** Further information for interpreting the data and using the dataset *****

Filters: Wave periods below ~4 seconds are excluded from the data set.

Timescales: Timescales of aspects of this data are around 5 minutes.

Interpolation: Data should not be interpolated. 

Aggregation to lower temporal resolution: Data can be aggregated to lower temporal resolution by simple averaging depending on the application.

***** Dataset contents *****

- Reconstructed-Sea-State.csv, data file, comma-separated values
- data_file_header.txt, metadata, text
- README.txt, metadata, text

***** Dataset contact *****

Marzieh H. Derkani. Department of Infrastructure Engineering, The University of Melbourne, 3010, Melbourne, VIC, Australia. ORCID: 0000-0001-7989-2192 Email: marzieh.h.derkani@gmail.com

Alessandro Toffoli. Department of Infrastructure Engineering, The University of Melbourne, 3010, Melbourne, VIC, Australia. ORCID: 0000-0003-3112-6856 Email: toffoli.alessandro@gmail.com

***** Dataset license*****

This reconstructed sea state dataset from ACE is made available under the Creative Commons Attribution 4.0 International License (CC BY 4.0) whose full text can be found at https://creativecommons.org/licenses/by/4.0/

***** Dataset citation *****

Derkani, M.H., Nelli, F., Alberello, A. and Toffoli, A. (2021). Reconstructed sea state using ship motion data recorded during the Antarctic Circumnavigation Expedition (ACE). (Version 1.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.4541564

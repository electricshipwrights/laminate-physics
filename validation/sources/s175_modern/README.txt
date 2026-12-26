Large experimental data set for extreme wave impacts on S175 ship with and without surge and with various bow drafts and freeboards
Anna Boon & Peter Wellens
EXPERIMENTS
START 30-11-2022 END 25-1-2023


contact info: Anna Boon (a.d.boon@tudelft.nl/adymfnaboon@gmail.com) & Peter Wellens (p.r.wellens@tudelft.nl/pwellens@gmail.com)

---DESCRIPTION---
The data provided are two datasets obtained in one experimental campaign conducted as part of workpackage B of the 
“Multi-fidelity probabilistic design framework for complex marine structures”  project.  Both datasets are from experiments 
where a model was placed in a wave-current tank in the faculty of ME of the Delft University of Technology. The model 
is stationairy and the waves and current flow past the model. The modelled forward velocity of the model was 0.25 m/s and 
the waves were irregular and the model was free to heave and pitch. As this test facillity has been used before there is a previous
publication with an explanation. Please cite it as follows when using the data (bibtex at the bottom of this description):
Boon, A. D. and Wellens, P. R. (2023) ‘The effect of surge on extreme wave impacts and an insight into clustering’, 
Journal of Marine Structures. 

The data itself can also be referenced. Please cite it as follows (bibtex at the bottom of this description):
Boon, A.D. and Wellens, P.R. (2023) 'Large experimental data set for extreme wave impacts on S175 ship with and without 
surge and with various bow drafts and freeboards (Repository)'. 4TU.ResearchData

The first dataset is focussed on finding the influence of surge on green water and slamming. The model was thus free to surge
but for half of the tests surge was restricted to find the difference. These experiments were conducted with the S175 model.
A publication has been made based on this dataset: "A. D. Boon and P. R. Wellens, ‘The effect of surge on extreme wave impacts 
and an insight into clustering’, Journal of Ship Research, 2024.

The second dataset is focussed on finding the influence of freeboard hight and draft on green water and slamming. To find the
influence the back half of the S175 was kept but three different axe-like bows were attached to the back. For each of the three
different bow shapes attachements were placed at the bow to test three different freeboard heights per bow. There is also a 
publication based on this dataset: "A. D. Boon and P. R. Wellens, ‘How draft and freeboard affect green water: a probabilistic
analysis of a large experimental dataset’, Proceedings of the ASME 2024 43th International Conference on Ocean, Offshore and 
Arctic Engineering, June 9-14, 2024"

For further information you can reach us through our contact information:

Anna Boon (a.d.boon@tudelft.nl/adymfnaboon@gmail.com)
Peter Wellens (p.r.wellens@tudelft.nl)


---LIST OF COMPLIMENTARY FILES---
Information besides the data obtained through the sensors is needed to be able to work with the data.
This information can be found in the following additional files:

'Logbook_exp.xlsx' --> Notes during experiments, water depth and temperature information, experimental setup information
'S175_Videos' and 'BOWS_Videos' --> Contains video footage of all the experiments (shows 2 views of experiments, time and raw data measured)
'DataS175.zip' --> Contains all data files for the experiments with and without surge with the S175 ship model
'DataBOWS.zip' --> Contains all data files for the experiments with varying drafts and freeboards at the bow
'Calibrations/Logbook_calibration.xlsx' --> Calibrations of sensors linked to sensor names
'Calibrations' --> Contains the raw data files of the calibrations
'Calibrations/CoG_Inertia_S175_on_swing.xlsx' --> Results of weighing and swing tests
'Calibrations/CoG_Inertia_BOWS_on_swing.xlsx' --> Results of weighing and swing tests
'Print_files.zip' --> This folder contains the 3D print and laser cut files for the ship model made by J.G. den Ouden and are shared with his permission

---DATA DESCRIPTION ----	
The data has been obtained through two DAQs (NI 6009 and NI 6211). 
The NI 6009 collects the data of the force sensor for the resistance ('Res'), the 3 relative wave elevation probes ('RWE1', 'RWE2', 'RWE3' (from bow to stern)),
the surge ('surge') and the laser height sensors which measure the height of the model at the CoG ('heave') and at the
back of the model ('height back') (to measure the heave and pitch). The NI 6211 is used for 6 pressure sensors ('pres 1-6', named from bow to stern),
a wetness sensors ('wetness'), the wave probe which measures the water height in the tank overall ('wave height') the accelerometer which was placed 
in the bow of the model which seems to be broken as it did not give data ('acceleration'), and the water height in the tank overall ('waveheight'). 
The data has been bundled in LabVIEW software. All data was obtained at 1000Hz. Since two different DAQ devices were used a shift in time between
them occurred since only the NI 6211 is hardware-timed and the NI 6009 is software timed. Because the wave height was measured on both DAQ devices and the signal
is irregular this signal can be used to synchronise the data. 

All of the sensors have been calibrated before the start of the experiments. The data can be found
in the excel sheet 'Logbook_calibration' in the folder 'Calibration'.

The data is saved to TDMS files, which are structured binary files. Even though these are not data types
which are easy to use, they allow for structured data storage while minimizing the amount of 
storage needed for the data. It is recommended to use the Python package npTDMS to work with the TDMS files.
The TDMS data for the surge S175 tests are in 'S175' and the data for the bow variations is saved in the folder 'BOWS'.


---NAMING CONVENTION---
Throughout the data naming as 'H0016', 'H0020' and 'H0024' is used. These refer to the significant wave height 
that was expected from the wave files. These names relate to the naming used in publications as: 'H0016' = 's_op=0.030',
'H0020' = 's_op=0037' and 'H0024' = 's_op=0.042'. 

Certain tests had to be repeated as the amplifier of the relative wave elevation turned out to be turned off. The 
data from the same experiments but with the amplifier turned off is saved in folders 'noRWE'. 
To evaluate the repeatability of experiments 1 hour of the steepest sea states was repeated for about 8 times. 
The data of the repeatability tests is saved in 'repeating'.

The experiments consisted of 2 experimental campaigns combined into one. First was the experimental campaign with the S175
model, where three sea states with different spectral steepnesses were repeated with and without surge. These tests are labelled 'S175'.
The second was experiments in the same sea state with a model free to surge where the bow height and draft were varied. The
different variations of bow height and draft have been called 123ABC, where 1 is the bow with the smallest draft and 3 with the
largest and A the bow with the smallest freeboard and C with the largest. The bow variation experiments are labelled 'BOWS' or '123ABC'.

---MAKING THE MODELS---
The models have been made using 3D printing, laser cutting and more conventional tools for manufacturing. The documents for manufacturing are made by
J.G. den Ouden and are published with his permission. The 3D printing files and the lasercutting files are provided in the folder 'Print_files'. 
The titles are in Dutch. For 3D printing PETG was used with a 0.8 mm nozzle, 400 micron layer thickness and 2 layers of perimeters. The models have been sanded, 
puttied with two component putty, sanded, epoxied with two component epoxy, sanded, epoxied, sanded and finally painted. Even with this special 
treatment to make the models watertight some problems with water comming into the double wall of the 3D print remained, but was finally solved 
with another round of sanding, epoxy, sanding and painting. 

The models have all been weight, measured and swinged to get the radius of gyration. The measurements and results can be found in 'CoG_Inertia_S175_on_swing.xlsx'
for the surge S175 test and in 'CoG_Inertia_BOWS_on_swing.xlsx' for the experiments with various bows. As the importance of the pitch on extreme wave 
impacts is known special care is taken with ballasting the bow variation models to make sure the radius of gyration over y stayed close to constant, 
as well as the centre of gravity in relation to the centre of bouyancy. Regular wave tests and excitation tests have been conducted to find the radius of gyration.

---CALIBRATION NOTES---
--Wave probe--
To measure the waves a wave probe which was world fixed was placed in the tank. This wave probe was regularly
calibrated to ensure high measurement quality. This means that the calibrations for this wave probe are not in the 'Calibrations' file
but in separate calib*.tdms files. The calibration value was obtained and saved in Calibration_chan_16.csv files. 
In these files, the second value in the top row is the calibration value (m/V).
Calibration of wave probe: started on top and 4 turns (2 cm) per step

--clipping RWE sensors--
For all three wave probes the measurements for the surge experiments with the S175 clipped above certain RWE values, resulting in a somewhat constant
value above the clipping limit. All measurements above the values were eliminated and with a 3rd order curve fitted to the data from 0.15 seconds before 
and after the clipping was used. The resulting curve was used to find information about the relative wave elevation. To ensure the quality of 
this method for 100 events where clipping occurred the footage was used to get a measurement of the maximum relative wave elevation and those
values were compared to the fitted curve for those cases. In general agreement was found, but it should be noted that the visual measurement was 
of low quality because of the limited frame rate of the footage (leading to a low sampling rate) and the limited resolution of the footage.

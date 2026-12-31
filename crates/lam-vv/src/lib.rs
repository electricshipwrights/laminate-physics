//! Zero-kernel-dependency V&V math library:
//! - `vv_convergence`: 3-grid Richardson/GCI, Roy et al. mixed 1st+2nd order extrapolation, 2-grid GCI, sensitivity bounds
//! - `vv_metrics`: Oberkampf & Trucano Eq. 16 / 18 / 22 continuous metrics `V`, Student-t CDF/PPF, spectral/RAO metrics
//! - `e1`: standardized `experimental_uncertainty` ($E_1$) schema validator & loader

pub mod e1;
pub mod vv_convergence;
pub mod vv_metrics;

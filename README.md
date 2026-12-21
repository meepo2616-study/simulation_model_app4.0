# Quasi-One-Dimensional Cohesive Breach Rapid Assessment App

Interactive Streamlit web application accompanying the *Journal of Hydrology* article:

> **A quasi-one-dimensional model of breach evolution caused by overtopping of cohesive embankments**

This web prototype executes the exact unified quasi-one-dimensional numerical solver (`breach_solver.py`, Eqs. 1–19) used for the manuscript's field calibration, independent dam-breach transfer checks, and global sensitivity analysis.

## Features

- **Three built-in paper benchmark presets**:
  1. `3.2 m Field Test (Calibration Baseline)`
  2. `NHRI#F2 Dam (9.7 m, Floor-Constrained)` (Zhong et al., 2019; zero-refit transfer)
  3. `Laurel Run Dam (12.8 m, Unconstrained)` (Wahl, 1998; zero-refit transfer)
- **Custom field rapid assessment mode**: qualitative site descriptors (`soil type`, `erosion-resistance class`, `surface condition`, `sidewall-collapse evidence`) mapped onto physically bounded cohesive-soil parameters.
- **W05 dominant-parameter scenario envelopes**: `low / baseline / high` scenarios perturbing the four highest-priority uncertainty controls (`c_sat`, `k_col`, `K_d`, `C_h`).
- **Interactive outputs & downloads**: discharge/width/depth hydrographs, instantaneous longitudinal profile with free water surface, transverse trapezoidal cross-section, reconstructed 3D breach geometry, CSV time series, and reproducible `BreachConfig` JSON export.

## Files Required for Streamlit Community Cloud

- `app.py` (main entry point)
- `breach_solver.py` (unified quasi-1D solver)
- `breach_model.py` (UI state adapter & 3D surface reconstruction)
- `parameter_library.py` (paper presets, descriptor mapping & scenario generator)
- `visualization.py` (scientific plotting utilities)
- `.streamlit/config.toml` (light academic theme)
- `requirements.txt`
- `runtime.txt`

## Local Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud Deployment

1. Push the files listed above to a GitHub repository.
2. In Streamlit Community Cloud, connect the repository and set the main file path to `app.py`.

## Scientific Positioning

This web prototype is designed for preliminary field screening, rapid scenario comparison, and interactive exploration of the paper's benchmark cases. The 3D breach shape is reconstructed from quasi-1D state variables and should not be interpreted as a measured DEM or a full 3D morphodynamic simulation.

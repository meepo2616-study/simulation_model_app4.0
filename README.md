# Cohesive Breach Rapid Assessment Streamlit Prototype

This folder contains a deployable Streamlit prototype for the SCI paper's field-oriented rapid assessment framework.

The app uses the mechanism-decoupled cohesive breach model as the numerical kernel. It does not use the thesis PE-XGBoost intelligent model.

## Main functions

- Required boundary inputs: levee/dam height, crest width, initial breach width and notch depth, upstream water level, reservoir area, available water volume and inflow.
- Descriptor-based parameter assignment: soil type, erosion-resistance class, surface condition and observed sidewall-collapse evidence.
- Optional advanced overrides for `Kd`, `Klat`, `tau_c`, Manning `n`, `lambda_h` and `Fscrit`.
- Outputs: `Qp`, `Tp`, `Q(t)`, `B(t)`, `hb(t)`, current stage label, instantaneous 3D breach geometry, longitudinal profile, transverse cross-section and predicted final geometry.
- Low/baseline/high scenarios for high-priority uncertainty sources identified from the Morris screening.

`Tp` denotes the elapsed time from the onset of overtopping simulation to the peak breach discharge.

## Files for Streamlit deployment

- `app.py`
- `breach_model.py`
- `parameter_library.py`
- `visualization.py`
- `requirements.txt`
- `runtime.txt`

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud

Upload this folder to a GitHub repository and set the main file path to:

```text
app.py
```

## Scientific positioning

This app is intended for preliminary field screening and scenario comparison. The 3D breach shape is reconstructed from model state variables and should not be interpreted as a measured DEM or a high-resolution morphodynamic simulation.


from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from breach_model import BoundaryCondition, run_breach_model
from parameter_library import (
    assign_parameters,
    descriptor_options,
    parameter_table,
    scenario_parameter_sets,
)
from visualization import (
    plot_3d_geometry,
    plot_final_geometry,
    plot_longitudinal_and_cross,
    plot_process,
)


st.set_page_config(
    page_title="Cohesive Breach Rapid Assessment",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_run(boundary_dict: dict[str, float], params_dict: dict[str, float]) -> dict[str, object]:
    boundary = BoundaryCondition(**boundary_dict)
    params = assign_parameters(
        "clayey silt",
        "moderate erodibility",
        "bare compacted earth",
        "possible tension cracks",
        "baseline",
        overrides=params_dict,
    )
    return run_breach_model(boundary, params)


def run_case(boundary: BoundaryCondition, params) -> dict[str, object]:
    return cached_run(asdict(boundary), asdict(params))


st.title("Field-oriented cohesive breach rapid assessment")
st.caption(
    "Mechanism-decoupled numerical model kernel with descriptor-based parameter assignment. "
    "Tp denotes the elapsed time from the onset of overtopping simulation to the peak breach discharge."
)

options = descriptor_options()

with st.sidebar:
    st.header("Field inputs")
    st.subheader("Boundary condition")
    hd = st.number_input("Levee/dam height, hd (m)", min_value=0.2, max_value=80.0, value=3.2, step=0.1)
    crest_width = st.number_input("Crest width (m)", min_value=0.2, max_value=80.0, value=3.0, step=0.1)
    up_slope = st.number_input("Upstream slope H:V", min_value=0.2, max_value=8.0, value=2.0, step=0.1)
    down_slope = st.number_input("Downstream slope H:V", min_value=0.2, max_value=8.0, value=1.3, step=0.1)
    b0 = st.number_input("Initial notch/breach width, B0 (m)", min_value=0.1, max_value=80.0, value=1.5, step=0.1)
    d0 = st.number_input("Initial notch depth, d0 (m)", min_value=0.0, max_value=float(hd * 0.9), value=min(0.5, float(hd * 0.4)), step=0.1)
    water_level = st.number_input("Upstream water level (m)", min_value=0.0, max_value=float(hd * 1.25), value=float(hd), step=0.1)
    reservoir_area = st.number_input("Reservoir area (m2)", min_value=10.0, max_value=1.0e8, value=50000.0, step=1000.0, format="%.0f")
    available_volume = st.number_input("Available water volume (m3)", min_value=10.0, max_value=1.0e10, value=120000.0, step=10000.0, format="%.0f")
    inflow = st.number_input("Inflow / pump supply (m3/s)", min_value=0.0, max_value=5000.0, value=3.36, step=0.1)

    st.subheader("Site descriptors")
    soil_type = st.selectbox("Soil type", options["soil_type"], index=1)
    erosion_class = st.selectbox("Erosion-resistance class", options["erosion_class"], index=1)
    surface_class = st.selectbox("Surface condition", options["surface_class"], index=1)
    collapse_evidence = st.selectbox("Sidewall-collapse evidence", options["collapse_evidence"], index=1)
    scenario_mode = st.selectbox("Scenario", ["baseline", "low", "high", "low / baseline / high"], index=0)

    st.subheader("Simulation control")
    total_time = st.number_input("Simulation duration (s)", min_value=60.0, max_value=86400.0, value=1200.0, step=60.0)
    dt = st.number_input("Time step (s)", min_value=0.1, max_value=30.0, value=0.5, step=0.1)

    advanced = st.checkbox("Advanced: override assigned parameters", value=False)
    overrides = {}
    if advanced:
        overrides["Kd"] = st.number_input("Kd (m s-1 Pa-1)", min_value=1e-7, max_value=2e-3, value=0.117e-3, format="%.7f")
        overrides["Klat"] = st.number_input("Klat (-)", min_value=0.001, max_value=0.2, value=0.02, format="%.4f")
        overrides["tau_c"] = st.number_input("tau_c (Pa)", min_value=1.0, max_value=200.0, value=27.56, step=0.5)
        overrides["manning_n"] = st.number_input("Manning n", min_value=0.01, max_value=0.12, value=0.035, step=0.001, format="%.3f")
        overrides["lambda_h"] = st.number_input("lambda_h", min_value=0.2, max_value=5.0, value=1.0, step=0.1)
        overrides["Fscrit"] = st.number_input("Fscrit", min_value=0.5, max_value=2.5, value=1.1, step=0.05)


boundary = BoundaryCondition(
    hd=hd,
    crest_width=crest_width,
    upstream_slope_hv=up_slope,
    downstream_slope_hv=down_slope,
    initial_breach_width=b0,
    initial_notch_depth=d0,
    upstream_water_level=water_level,
    reservoir_area=reservoir_area,
    available_volume=available_volume,
    inflow=inflow,
    total_time=total_time,
    dt=dt,
)

if scenario_mode == "low / baseline / high":
    params_by_scenario = scenario_parameter_sets(soil_type, erosion_class, surface_class, collapse_evidence, overrides)
else:
    params_by_scenario = {
        scenario_mode: assign_parameters(
            soil_type,
            erosion_class,
            surface_class,
            collapse_evidence,
            scenario_mode,
            overrides,
        )
    }

with st.spinner("Running breach simulation..."):
    scenario_results = {name: run_case(boundary, params) for name, params in params_by_scenario.items()}

main_name = "baseline" if "baseline" in scenario_results else list(scenario_results.keys())[0]
main_result = scenario_results[main_name]
summary = main_result["summary"]
series = main_result["series"]

assessment_time = st.slider(
    "Assessment time for instantaneous geometry (s)",
    min_value=float(series["time_s"].min()),
    max_value=float(series["time_s"].max()),
    value=float(series["time_s"].iloc[min(len(series) - 1, max(0, len(series) // 2))]),
    step=max(float(dt), 1.0),
)

current_row = series.iloc[(series["time_s"] - assessment_time).abs().argsort().iloc[0]]

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Qp", f"{summary['Qp']:.2f} m3/s")
col2.metric("Tp", f"{summary['Tp']:.0f} s")
col3.metric("Current Q", f"{current_row['Q_m3s']:.2f} m3/s")
col4.metric("Current B", f"{current_row['B_m']:.2f} m")
col5.metric("Current hb", f"{current_row['hb_m']:.2f} m")

st.info(f"Current stage: {current_row['stage']}")

tab_process, tab_geometry, tab_final, tab_params, tab_download = st.tabs(
    ["Process curves", "Instantaneous geometry", "Final geometry", "Parameters", "Downloads"]
)

with tab_process:
    st.pyplot(plot_process(main_result, scenario_results if len(scenario_results) > 1 else None), clear_figure=True)

with tab_geometry:
    left, right = st.columns([1.05, 1.0])
    with left:
        st.pyplot(plot_3d_geometry(main_result, assessment_time), clear_figure=True)
    with right:
        st.pyplot(plot_longitudinal_and_cross(main_result, assessment_time), clear_figure=True)
    st.caption("The 3D breach shape is reconstructed from model state variables, not from a measured DEM.")

with tab_final:
    st.pyplot(plot_final_geometry(main_result), clear_figure=True)
    st.write(
        pd.DataFrame(
            [
                {
                    "scenario": main_name,
                    "final bottom width Bfinal (m)": summary["B_final"],
                    "final top width (m)": summary["top_width_final"],
                    "final breach depth hbfinal (m)": summary["hb_final"],
                    "released volume (m3)": summary["released_volume"],
                }
            ]
        )
    )

with tab_params:
    st.write("Assigned model parameters")
    st.dataframe(parameter_table(params_by_scenario[main_name]), use_container_width=True)
    st.caption(
        "High-priority uncertainty sources follow the Section 4.3 Morris screening: "
        "Kd, Klat, Manning n and tau_c. Field users may keep assigned defaults when direct measurements are unavailable."
    )
    if len(scenario_results) > 1:
        rows = []
        for name, result in scenario_results.items():
            row = {"scenario": name}
            row.update(result["summary"])
            rows.append(row)
        st.write("Scenario summary")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab_download:
    st.download_button(
        "Download time series CSV",
        data=series.to_csv(index=False).encode("utf-8"),
        file_name="breach_time_series.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download assigned parameters CSV",
        data=parameter_table(params_by_scenario[main_name]).to_csv(index=False).encode("utf-8"),
        file_name="assigned_parameters.csv",
        mime="text/csv",
    )


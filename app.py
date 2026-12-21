from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from breach_model import run_breach_model
from breach_solver import BreachConfig
from parameter_library import (
    PAPER_PRESETS,
    assign_descriptor_soil_params,
    build_scenario_configs,
    descriptor_options,
    parameter_table,
)
from visualization import (
    plot_3d_geometry,
    plot_final_geometry,
    plot_longitudinal_and_cross,
    plot_process,
)


st.set_page_config(
    page_title="Quasi-1D Cohesive Breach Rapid Assessment",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def cached_run(cfg_dict: dict[str, object]) -> dict[str, object]:
    cfg = BreachConfig(**cfg_dict)
    return run_breach_model(cfg, n_snapshots=61)


def run_case(cfg: BreachConfig) -> dict[str, object]:
    return cached_run(asdict(cfg))


st.title("Quasi-one-dimensional cohesive embankment breach rapid assessment")
st.caption(
    "Unified quasi-1D physically consistent solver (Eqs. 1–19: trapezoidal broad-crested weir, exact Manning "
    "hydraulic radius, slope-weighted upwind headcut retreat, and Culmann cohesive bank stability). "
    "Tp denotes the elapsed time from overtopping onset to peak breach discharge."
)

mode_choices = list(PAPER_PRESETS.keys()) + ["Custom Field Rapid Assessment"]
options = descriptor_options()

with st.sidebar:
    st.header("Model Configuration")
    selected_mode = st.selectbox("Case preset / mode", mode_choices, index=0)

    is_custom = selected_mode == "Custom Field Rapid Assessment"
    preset_cfg = (
        dict(PAPER_PRESETS["3.2 m Field Test (Calibration Baseline)"]["config"])
        if is_custom
        else dict(PAPER_PRESETS[selected_mode]["config"])
    )

    if not is_custom:
        st.caption(str(PAPER_PRESETS[selected_mode]["description"]))
        st.caption(f"Reference: {PAPER_PRESETS[selected_mode]['reference']}")

    st.subheader("Embankment & breach geometry")
    hd = st.number_input("Embankment height, hd (m)", min_value=0.5, max_value=80.0, value=float(preset_cfg["dam_height"]), step=0.1, key=f"hd_{selected_mode}")
    crest_width = st.number_input("Crest width (m)", min_value=0.5, max_value=50.0, value=float(preset_cfg["crest_width"]), step=0.1, key=f"cw_{selected_mode}")
    up_slope = st.number_input("Upstream slope (H/V)", min_value=0.5, max_value=6.0, value=float(preset_cfg["slope_up_h_over_v"]), step=0.05, key=f"us_{selected_mode}")
    down_slope = st.number_input("Downstream slope (H/V)", min_value=0.5, max_value=6.0, value=float(preset_cfg["slope_down_h_over_v"]), step=0.05, key=f"ds_{selected_mode}")
    dam_length_axial = st.number_input("Embankment axial length, L_emb (m)", min_value=2.0, max_value=1000.0, value=float(preset_cfg["dam_length_axial"]), step=1.0, key=f"lemb_{selected_mode}")
    b0 = st.number_input("Initial notch width, B0 (m)", min_value=0.2, max_value=float(dam_length_axial), value=float(preset_cfg["initial_width"]), step=0.1, key=f"b0_{selected_mode}")
    d0 = st.number_input("Initial notch depth, d0 (m)", min_value=0.05, max_value=float(hd * 0.8), value=min(float(preset_cfg["pilot_depth"]), float(hd * 0.75)), step=0.05, key=f"d0_{selected_mode}")
    bed_floor = st.number_input("Non-erodible floor, z_floor (m)", min_value=0.0, max_value=float(hd - d0 - 0.1), value=min(float(preset_cfg["bed_floor"]), float(hd - d0 - 0.1)), step=0.1, key=f"bf_{selected_mode}")

    st.subheader("Reservoir & inflow boundary")
    water_level = st.number_input("Initial water level, Z_wl,0 (m)", min_value=float(hd - d0 + 0.01), max_value=float(hd * 1.15), value=max(float(preset_cfg["initial_wl"]), float(hd - d0 + 0.05)), step=0.05, key=f"wl_{selected_mode}")
    reservoir_area = st.number_input("Active reservoir area at Z_wl,0 (m2)", min_value=50.0, max_value=1.0e8, value=float(preset_cfg["reservoir_area"]), step=500.0, format="%.1f", key=f"ares_{selected_mode}")
    reservoir_power = st.number_input("Stage–area exponent, p (0=prismatic, 2=valley)", min_value=0.0, max_value=3.0, value=float(preset_cfg["reservoir_power"]), step=0.5, key=f"rpow_{selected_mode}")
    inflow = st.number_input("Steady inflow, Q_in (m3/s)", min_value=0.0, max_value=5000.0, value=float(preset_cfg["q_in"]), step=0.1, key=f"qin_{selected_mode}")
    z_res_bed = st.number_input("Upstream reservoir sill, z_res,bed (m)", min_value=0.0, max_value=float(hd - d0), value=min(float(preset_cfg["z_res_bed"]), float(hd - d0)), step=0.05, key=f"zrb_{selected_mode}")

    if is_custom:
        st.subheader("Site descriptors (rapid screening)")
        soil_type = st.selectbox("Soil type", options["soil_type"], index=1)
        erosion_class = st.selectbox("Erosion-resistance class", options["erosion_class"], index=1)
        surface_class = st.selectbox("Surface / crest condition", options["surface_class"], index=1)
        collapse_evidence = st.selectbox("Sidewall-collapse evidence", options["collapse_evidence"], index=1)
        soil_params = assign_descriptor_soil_params(soil_type, erosion_class, surface_class, collapse_evidence)
        preset_cfg.update(soil_params)

    st.subheader("Scenario & numerical control")
    scenario_mode = st.selectbox(
        "Uncertainty scenario (W05 dominant inputs)",
        ["baseline", "low", "high", "low / baseline / high"],
        index=0,
    )
    total_time = st.number_input("Simulation duration (s)", min_value=120.0, max_value=21600.0, value=float(preset_cfg["total_time"]), step=60.0, key=f"tt_{selected_mode}")
    dt = st.number_input("Time step, dt (s)", min_value=0.10, max_value=2.0, value=float(preset_cfg["dt"]), step=0.05, key=f"dt_{selected_mode}")

    advanced = st.checkbox("Advanced: override process parameters", value=False)
    if advanced:
        st.caption("Top 4 W05 dominant inputs (c_sat, k_col, K_d, C_h) plus secondary soil parameters:")
        preset_cfg["cohesion_sat"] = st.number_input("c_sat (kPa) [W05 #1]", min_value=0.1, max_value=30.0, value=float(preset_cfg["cohesion_sat"]), step=0.1, format="%.2f")
        preset_cfg["k_col"] = st.number_input("k_col (m/s) [W05 #2]", min_value=0.005, max_value=0.5, value=float(preset_cfg["k_col"]), step=0.005, format="%.4f")
        preset_cfg["kd"] = st.number_input("K_d (m3 N-1 s-1) [W05 #3]", min_value=1.0e-7, max_value=1.0e-4, value=float(preset_cfg["kd"]), format="%.7f")
        preset_cfg["c_headcut"] = st.number_input("C_h (s^-2/3) [W05 #4]", min_value=0.0005, max_value=0.05, value=float(preset_cfg["c_headcut"]), step=0.0005, format="%.4f")
        preset_cfg["k_lat"] = st.number_input("K_lat (-)", min_value=0.01, max_value=1.0, value=float(preset_cfg["k_lat"]), step=0.01, format="%.3f")
        preset_cfg["tau_c"] = st.number_input("tau_c (Pa)", min_value=0.05, max_value=100.0, value=float(preset_cfg["tau_c"]), step=0.5, format="%.2f")
        preset_cfg["manning_n"] = st.number_input("Manning n", min_value=0.015, max_value=0.10, value=float(preset_cfg["manning_n"]), step=0.001, format="%.3f")
        preset_cfg["cohesion_init"] = st.number_input("c_0 (kPa)", min_value=1.0, max_value=80.0, value=float(preset_cfg["cohesion_init"]), step=0.5, format="%.1f")
        preset_cfg["phi_deg"] = st.number_input("Friction angle, phi (deg)", min_value=5.0, max_value=45.0, value=float(preset_cfg["phi_deg"]), step=0.5, format="%.1f")

# Auto-adjust domain length cleanly when user changes embankment geometry
min_domain = float(preset_cfg["upstream_toe"]) + hd * (up_slope + down_slope) + crest_width + 3.0
domain_length = max(float(preset_cfg["domain_length"]), np.ceil(min_domain))

base_cfg = BreachConfig(
    dam_height=hd,
    crest_width=crest_width,
    slope_up_h_over_v=up_slope,
    slope_down_h_over_v=down_slope,
    dam_length_axial=dam_length_axial,
    upstream_toe=float(preset_cfg["upstream_toe"]),
    domain_length=domain_length,
    initial_width=b0,
    pilot_depth=d0,
    side_slope_z=float(preset_cfg["side_slope_z"]),
    reservoir_area=reservoir_area,
    reservoir_power=reservoir_power,
    q_in=inflow,
    initial_wl=water_level,
    z_res_bed=z_res_bed,
    bed_floor=bed_floor,
    manning_n=float(preset_cfg["manning_n"]),
    weir_cd=float(preset_cfg["weir_cd"]),
    rho_s=float(preset_cfg["rho_s"]),
    tau_c=float(preset_cfg["tau_c"]),
    kd=float(preset_cfg["kd"]),
    c_headcut=float(preset_cfg["c_headcut"]),
    k_lat=float(preset_cfg["k_lat"]),
    cohesion_init=float(preset_cfg["cohesion_init"]),
    cohesion_sat=float(preset_cfg["cohesion_sat"]),
    cohesion_decay=float(preset_cfg["cohesion_decay"]),
    phi_deg=float(preset_cfg["phi_deg"]),
    fs_crit=1.0,
    k_col=float(preset_cfg["k_col"]),
    z_s_relax_rate=float(preset_cfg["z_s_relax_rate"]),
    z_s_max=float(preset_cfg["z_s_max"]),
    dx=float(preset_cfg["dx"]),
    dt=dt,
    total_time=total_time,
)

scenario_configs = build_scenario_configs(base_cfg, scenario_mode)
with st.spinner("Running quasi-1D breach simulation..."):
    scenario_results = {name: run_case(cfg) for name, cfg in scenario_configs.items()}

main_name = "baseline" if "baseline" in scenario_results else list(scenario_results.keys())[0]
main_result = scenario_results[main_name]
summary = main_result["summary"]
series = main_result["series"]

default_t = float(min(series["time_s"].iloc[-1], max(series["time_s"].iloc[0], summary["Tp"])))
assessment_time = st.slider(
    "Assessment time for instantaneous geometry (s)",
    min_value=float(series["time_s"].min()),
    max_value=float(series["time_s"].max()),
    value=default_t,
    step=max(float(total_time) / 60.0, 1.0),
)

current_row = series.iloc[(series["time_s"] - assessment_time).abs().argsort().iloc[0]]

r1c1, r1c2, r1c3 = st.columns(3)
r1c1.metric("Peak discharge, Qp", f"{summary['Qp']:.2f} m3/s")
r1c2.metric("Time to peak, Tp", f"{summary['Tp']:.0f} s")
r1c3.metric("Current discharge, Q", f"{current_row['Q_m3s']:.2f} m3/s")

r2c1, r2c2, r2c3 = st.columns(3)
r2c1.metric("Current width, B_bot (B_top)", f"{current_row['B_m']:.2f} m ({current_row['B_top_m']:.2f} m)")
r2c2.metric("Current breach depth, hb", f"{current_row['hb_m']:.2f} m")
r2c3.metric("Bank stability, Fs", f"{current_row['Fs']:.2f}")

st.info(f"Active physical stage at t = {current_row['time_s']:.0f} s: {current_row['stage']}")

tab_process, tab_geometry, tab_final, tab_params, tab_download = st.tabs(
    ["Process curves", "Instantaneous geometry", "Final geometry", "Parameters & sensitivity", "Downloads"]
)

with tab_process:
    st.pyplot(plot_process(main_result, scenario_results if len(scenario_results) > 1 else None), clear_figure=True)

with tab_geometry:
    left, right = st.columns([1.0, 1.12])
    with left:
        st.pyplot(plot_3d_geometry(main_result, assessment_time), clear_figure=True)
    with right:
        st.pyplot(plot_longitudinal_and_cross(main_result, assessment_time), clear_figure=True)
    st.caption(
        "The 3D breach geometry is reconstructed from quasi-1D state variables (bed profile, bottom width, and "
        "trapezoidal bank slope) for rapid visual screening rather than a 3D morphodynamic DEM."
    )

with tab_final:
    st.pyplot(plot_final_geometry(main_result), clear_figure=True)
    st.dataframe(
        pd.DataFrame([
            {
                "Scenario": main_name,
                "Peak Qp (m3/s)": round(summary["Qp"], 2),
                "Tp (s)": round(summary["Tp"], 1),
                "Final B_bot (m)": round(summary["B_final"], 2),
                "Final B_ave (m)": round(summary["B_ave_final"], 2),
                "Final B_top (m)": round(summary["top_width_final"], 2),
                "Final hb (m)": round(summary["hb_final"], 2),
                "Released volume (m3)": round(summary["released_volume"], 1),
            }
        ]),
        use_container_width=True,
        hide_index=True,
    )

with tab_params:
    st.subheader("Active physical parameters")
    st.dataframe(parameter_table(scenario_configs[main_name]), use_container_width=True, hide_index=True)
    st.caption(
        "Global Morris screening and Sobol variance decomposition (Section 3.3) identify residual saturated cohesion "
        "(c_sat), collapse widening rate scale (k_col), bed erodibility (K_d), and headcut migration coefficient (C_h) "
        "as the dominant uncertainty controls on peak discharge and timing. Low/high envelopes perturb these four inputs."
    )
    if len(scenario_results) > 1:
        rows = []
        for name, res in scenario_results.items():
            s = res["summary"]
            rows.append({
                "Scenario": name,
                "Qp (m3/s)": round(s["Qp"], 2),
                "Tp (s)": round(s["Tp"], 1),
                "B_bot,final (m)": round(s["B_final"], 2),
                "B_ave,final (m)": round(s["B_ave_final"], 2),
                "hb,final (m)": round(s["hb_final"], 2),
                "Released volume (m3)": round(s["released_volume"], 1),
            })
        st.subheader("Low / baseline / high scenario comparison")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_download:
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Time series (CSV)",
        data=series.to_csv(index=False).encode("utf-8"),
        file_name="breach_time_series.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Parameters (CSV)",
        data=parameter_table(scenario_configs[main_name]).to_csv(index=False).encode("utf-8"),
        file_name="model_parameters.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d3.download_button(
        "BreachConfig (JSON)",
        data=json.dumps(asdict(scenario_configs[main_name]), indent=2).encode("utf-8"),
        file_name="breach_config.json",
        mime="application/json",
        use_container_width=True,
    )

from __future__ import annotations

import base64
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path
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
    render_3d_gif_bytes,
)


st.set_page_config(
    page_title="CohesiveBreach-1D v2.1 — Quasi-1D Breach Assessment",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Classic Windows XP / Win32 Engineering Software Stylesheet
RETRO_DESKTOP_CSS = """
<style>
/* Global classic Windows engineering font & zero rounded corners */
html, body, [class*="css"], .stApp {
    font-family: "Tahoma", "Segoe UI", "MS Sans Serif", Arial, sans-serif !important;
    font-size: 12px !important;
    color: #111111 !important;
    background-color: #ECE9D8 !important;
}

/* Hide Streamlit top decorative rainbow bar and reduce chrome */
div[data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] {
    background-color: #ECE9D8 !important;
    height: 1.9rem !important;
    border-bottom: 1px solid #ACA899 !important;
}
.block-container {
    padding-top: 2.1rem !important;
    padding-bottom: 0.9rem !important;
    padding-left: 1.1rem !important;
    padding-right: 1.1rem !important;
    max-width: 100% !important;
}

/* Classic Win32 Sidebar Panel */
section[data-testid="stSidebar"] {
    background-color: #ECE9D8 !important;
    border-right: 2px solid #ACA899 !important;
    box-shadow: inset -1px 0 0 #FFFFFF !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.45rem !important;
    padding-left: 0.65rem !important;
    padding-right: 0.65rem !important;
}
section[data-testid="stSidebar"] .stMarkdown h1,
section[data-testid="stSidebar"] .stMarkdown h2,
section[data-testid="stSidebar"] .stMarkdown h3 {
    font-family: "Tahoma", Arial, sans-serif !important;
    color: #003399 !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    text-transform: none !important;
    margin-top: 0.55rem !important;
    margin-bottom: 0.25rem !important;
    padding-bottom: 2px !important;
    border-bottom: 1px solid #C5C2B2 !important;
    box-shadow: 0 1px 0 #FFFFFF !important;
}

/* Classic Windows XP Window Title Bar + Menu Bar */
.win-chrome {
    border: 1px solid #003C74;
    background: #ECE9D8;
    margin-bottom: 8px;
    box-shadow: 1px 1px 0 #808080;
}
.win-titlebar {
    background: linear-gradient(180deg, #245EDC 0%, #1941A5 45%, #163B98 55%, #235CD7 100%);
    color: #FFFFFF;
    padding: 4px 8px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 0.2px;
    text-shadow: 1px 1px 0 #0B2158;
}
.win-title-left {
    display: flex;
    align-items: center;
    gap: 7px;
}
.win-app-icon {
    display: inline-block;
    width: 14px;
    height: 14px;
    background: linear-gradient(135deg, #D9ECFF 0%, #3B82B6 55%, #B83B2A 100%);
    border: 1px solid #FFFFFF;
    box-sizing: border-box;
}
.win-controls {
    display: flex;
    gap: 3px;
}
.win-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 18px;
    height: 17px;
    font-size: 11px;
    font-weight: 700;
    background: linear-gradient(180deg, #F8F8F8 0%, #D9D6C8 100%);
    color: #111111;
    border: 1px solid #FFFFFF;
    box-shadow: inset -1px -1px 0 #404040, inset 1px 1px 0 #FFFFFF;
    line-height: 1;
}
.win-btn-close {
    background: linear-gradient(180deg, #E87D6A 0%, #C63B25 100%);
    color: #FFFFFF;
    border-color: #F4B3A8;
}
.win-menubar {
    background: #ECE9D8;
    border-bottom: 1px solid #ACA899;
    padding: 2px 8px;
    font-size: 11.5px;
    color: #111111;
    display: flex;
    gap: 14px;
}
.win-menubar span {
    padding: 1px 4px;
}
.win-toolbar {
    background: #F4F2E8;
    border-top: 1px solid #FFFFFF;
    padding: 4px 10px;
    font-size: 11.2px;
    color: #222222;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
}
.win-toolbar-tag {
    background: #FFFFFF;
    border: 1px solid #7F9DB9;
    padding: 1px 6px;
    font-family: "Consolas", "Courier New", monospace;
    font-size: 11px;
    color: #0A246A;
}

/* Classic Win32 GroupBox styling for readout panel */
.win-groupbox {
    border: 1px solid #ACA899;
    box-shadow: inset 1px 1px 0 #FFFFFF;
    background: #F5F4EA;
    padding: 8px 10px 8px 10px;
    margin-bottom: 8px;
}
.win-group-title {
    font-size: 11.5px;
    font-weight: 700;
    color: #003399;
    margin-bottom: 6px;
    border-bottom: 1px solid #D6D3C4;
    padding-bottom: 2px;
}
.win-kpi-grid {
    display: grid;
    grid-template-columns: repeat(6, 1fr);
    gap: 6px;
}
@media (max-width: 1150px) {
    .win-kpi-grid { grid-template-columns: repeat(3, 1fr); }
}
.win-kpi-cell {
    background: #FFFFFF;
    border-top: 1px solid #808080;
    border-left: 1px solid #808080;
    border-right: 1px solid #FFFFFF;
    border-bottom: 1px solid #FFFFFF;
    box-shadow: inset 1px 1px 0 #D4D0C8;
    padding: 4px 7px;
}
.win-kpi-label {
    font-size: 10.5px;
    color: #444444;
    margin-bottom: 2px;
}
.win-kpi-val {
    font-family: "Consolas", "Tahoma", monospace;
    font-size: 14px;
    font-weight: 700;
    color: #0A246A;
}
.win-stage-strip {
    margin-top: 6px;
    background: #FFFFE1;
    border: 1px solid #999966;
    padding: 3px 8px;
    font-size: 11.5px;
    color: #111111;
}

/* Sunken white WinXP inputs, selectboxes & tight vertical density */
div[data-testid="stNumberInput"],
div[data-testid="stSelectbox"],
div[data-testid="stCheckbox"] {
    margin-bottom: -0.45rem !important;
}
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label {
    font-size: 11.5px !important;
    color: #111111 !important;
    margin-bottom: 1px !important;
}
div[data-testid="stNumberInputContainer"],
div[data-testid="stNumberInputContainer"] > div,
div[data-baseweb="base-input"],
div[data-baseweb="input"],
div[data-baseweb="select"] > div {
    border-radius: 0px !important;
    background-color: #FFFFFF !important;
    border: 1px solid #7F9DB9 !important;
    min-height: 26px !important;
    font-size: 11.8px !important;
}
div[data-testid="stNumberInputContainer"] > div,
div[data-baseweb="base-input"] {
    border: none !important;
}
div[data-testid="stNumberInput"] input,
div[data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    padding: 2px 6px !important;
    font-family: "Consolas", "Tahoma", monospace !important;
    font-size: 11.8px !important;
    color: #111111 !important;
}
button[data-testid="stNumberInputStepDown"],
button[data-testid="stNumberInputStepUp"] {
    border-radius: 0px !important;
    background: linear-gradient(180deg, #FFFFFF 0%, #DFDCD0 100%) !important;
    border-left: 1px solid #7F9DB9 !important;
    color: #111111 !important;
    width: 22px !important;
}

/* Classic Win32 3D Buttons */
div.stDownloadButton > button,
div.stButton > button {
    border-radius: 0px !important;
    background: linear-gradient(180deg, #FFFFFF 0%, #ECE9D8 82%, #D4D0C0 100%) !important;
    color: #111111 !important;
    border: 1px solid #003C74 !important;
    box-shadow: inset 1px 1px 0 #FFFFFF, inset -1px -1px 0 #ACA899 !important;
    font-family: "Tahoma", Arial, sans-serif !important;
    font-size: 11.8px !important;
    font-weight: 400 !important;
    padding: 4px 12px !important;
}
div.stDownloadButton > button:hover,
div.stButton > button:hover {
    background: linear-gradient(180deg, #FFFDF5 0%, #F4EFE0 85%, #E4D8B8 100%) !important;
    border-color: #E68B2C !important;
}

/* Classic Windows XP Folder Tabs */
div[data-baseweb="tab-list"] {
    gap: 2px !important;
    border-bottom: 1px solid #919B9C !important;
    background-color: transparent !important;
    padding-left: 2px !important;
}
button[data-baseweb="tab"] {
    border-radius: 0px !important;
    background: linear-gradient(180deg, #F8F7F2 0%, #E3DFCE 100%) !important;
    border: 1px solid #919B9C !important;
    border-bottom: none !important;
    color: #222222 !important;
    font-size: 11.8px !important;
    padding: 4px 12px !important;
    margin-bottom: -1px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: #FFFFFF !important;
    border-top: 2px solid #E68B2C !important;
    border-bottom: 1px solid #FFFFFF !important;
    color: #000000 !important;
    font-weight: 700 !important;
}
div[data-baseweb="tab-highlight"] { display: none !important; }
div[data-baseweb="tab-panel"] {
    background-color: #FFFFFF !important;
    border: 1px solid #919B9C !important;
    border-top: none !important;
    padding: 10px 12px !important;
}

/* Classic Status Bar at Bottom */
.win-statusbar {
    margin-top: 8px;
    background: #ECE9D8;
    border-top: 1px solid #ACA899;
    box-shadow: inset 0 1px 0 #FFFFFF;
    padding: 3px 4px;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    font-size: 11px;
    color: #222222;
}
.win-status-pane {
    border-top: 1px solid #ACA899;
    border-left: 1px solid #ACA899;
    border-right: 1px solid #FFFFFF;
    border-bottom: 1px solid #FFFFFF;
    padding: 1px 8px;
    background: #ECE9D8;
}

/* Compact slider styling */
div[data-testid="stSlider"] {
    background: #F5F4EA;
    border: 1px solid #ACA899;
    padding: 5px 10px 2px 10px;
    margin-bottom: 6px;
}
</style>
"""
st.markdown(RETRO_DESKTOP_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_run(cfg_dict: dict[str, object]) -> dict[str, object]:
    cfg = BreachConfig(**cfg_dict)
    return run_breach_model(cfg, n_snapshots=61)


_DEFAULT_32M_DICT = asdict(BreachConfig(**PAPER_PRESETS["3.2 m Field Test (Calibration Baseline)"]["config"]))
_PREBUILT_32M_GIF = Path(__file__).resolve().parent / "assets" / "breach_3p2m_3d.gif"


@st.cache_data(show_spinner=False)
def cached_3d_gif(cfg_dict: dict[str, object], asset_mtime: float = 0.0) -> bytes:
    if cfg_dict == _DEFAULT_32M_DICT and _PREBUILT_32M_GIF.exists():
        return _PREBUILT_32M_GIF.read_bytes()
    res = cached_run(cfg_dict)
    return render_3d_gif_bytes(res, n_frames=25, duration_ms=120)


def run_case(cfg: BreachConfig) -> dict[str, object]:
    return cached_run(asdict(cfg))


mode_choices = list(PAPER_PRESETS.keys()) + ["Custom Field Rapid Assessment"]
options = descriptor_options()

with st.sidebar:
    st.markdown("### Case Selection")
    selected_mode = st.selectbox("Case preset / mode", mode_choices, index=0)

    is_custom = selected_mode == "Custom Field Rapid Assessment"
    preset_cfg = (
        dict(PAPER_PRESETS["3.2 m Field Test (Calibration Baseline)"]["config"])
        if is_custom
        else dict(PAPER_PRESETS[selected_mode]["config"])
    )

    if not is_custom:
        st.caption(str(PAPER_PRESETS[selected_mode]["description"]))

    st.markdown("### 1. Embankment & Breach Geometry")
    hd = st.number_input("Embankment height, hd (m)", min_value=0.5, max_value=80.0, value=float(preset_cfg["dam_height"]), step=0.1, key=f"hd_{selected_mode}")
    crest_width = st.number_input("Crest width (m)", min_value=0.5, max_value=50.0, value=float(preset_cfg["crest_width"]), step=0.1, key=f"cw_{selected_mode}")
    up_slope = st.number_input("Upstream slope (H/V)", min_value=0.5, max_value=6.0, value=float(preset_cfg["slope_up_h_over_v"]), step=0.05, key=f"us_{selected_mode}")
    down_slope = st.number_input("Downstream slope (H/V)", min_value=0.5, max_value=6.0, value=float(preset_cfg["slope_down_h_over_v"]), step=0.05, key=f"ds_{selected_mode}")
    dam_length_axial = st.number_input("Embankment axial length, L_emb (m)", min_value=2.0, max_value=1000.0, value=float(preset_cfg["dam_length_axial"]), step=1.0, key=f"lemb_{selected_mode}")
    b0 = st.number_input("Initial notch width, B0 (m)", min_value=0.2, max_value=float(dam_length_axial), value=float(preset_cfg["initial_width"]), step=0.1, key=f"b0_{selected_mode}")
    d0 = st.number_input("Initial notch depth, d0 (m)", min_value=0.05, max_value=float(hd * 0.8), value=min(float(preset_cfg["pilot_depth"]), float(hd * 0.75)), step=0.05, key=f"d0_{selected_mode}")
    bed_floor = st.number_input("Non-erodible floor, z_floor (m)", min_value=0.0, max_value=float(hd - d0 - 0.1), value=min(float(preset_cfg["bed_floor"]), float(hd - d0 - 0.1)), step=0.1, key=f"bf_{selected_mode}")

    st.markdown("### 2. Reservoir & Inflow Boundary")
    water_level = st.number_input("Initial water level, Z_wl,0 (m)", min_value=float(hd - d0 + 0.01), max_value=float(hd * 1.15), value=max(float(preset_cfg["initial_wl"]), float(hd - d0 + 0.05)), step=0.05, key=f"wl_{selected_mode}")
    reservoir_area = st.number_input("Active reservoir area, A_res (m²)", min_value=50.0, max_value=1.0e8, value=float(preset_cfg["reservoir_area"]), step=500.0, format="%.1f", key=f"ares_{selected_mode}")
    reservoir_power = st.number_input("Stage–area exponent, p (0=prismatic, 2=valley)", min_value=0.0, max_value=3.0, value=float(preset_cfg["reservoir_power"]), step=0.5, key=f"rpow_{selected_mode}")
    inflow = st.number_input("Steady inflow, Q_in (m³/s)", min_value=0.0, max_value=5000.0, value=float(preset_cfg["q_in"]), step=0.1, key=f"qin_{selected_mode}")
    z_res_bed = st.number_input("Upstream reservoir sill, z_res,bed (m)", min_value=0.0, max_value=float(hd - d0), value=min(float(preset_cfg["z_res_bed"]), float(hd - d0)), step=0.05, key=f"zrb_{selected_mode}")

    if is_custom:
        st.markdown("### 3. Site Descriptors (Rapid Screening)")
        soil_type = st.selectbox("Soil type", options["soil_type"], index=1)
        erosion_class = st.selectbox("Erosion-resistance class", options["erosion_class"], index=1)
        surface_class = st.selectbox("Surface / crest condition", options["surface_class"], index=1)
        collapse_evidence = st.selectbox("Sidewall-collapse evidence", options["collapse_evidence"], index=1)
        soil_params = assign_descriptor_soil_params(soil_type, erosion_class, surface_class, collapse_evidence)
        preset_cfg.update(soil_params)

    st.markdown("### 3. Scenario & Solver Control" if not is_custom else "### 4. Scenario & Solver Control")
    scenario_mode = st.selectbox(
        "Sensitivity scenario (Section 3.3)",
        ["baseline", "low", "high", "low / baseline / high"],
        index=3,
    )
    total_time = st.number_input("Simulation duration (s)", min_value=120.0, max_value=21600.0, value=float(preset_cfg["total_time"]), step=60.0, key=f"tt_{selected_mode}")
    dt = st.number_input("Time step, dt (s)", min_value=0.10, max_value=2.0, value=float(preset_cfg["dt"]), step=0.05, key=f"dt_{selected_mode}")

    advanced = st.checkbox("Override process parameters", value=False)
    if advanced:
        st.caption("Dominant sensitivity controls (c_sat, k_col, K_d, C_h) and secondary parameters:")
        preset_cfg["cohesion_sat"] = st.number_input("c_sat (kPa) [dominant]", min_value=0.1, max_value=30.0, value=float(preset_cfg["cohesion_sat"]), step=0.1, format="%.2f")
        preset_cfg["k_col"] = st.number_input("k_col (m/s) [dominant]", min_value=0.005, max_value=0.5, value=float(preset_cfg["k_col"]), step=0.005, format="%.4f")
        preset_cfg["kd"] = st.number_input("K_d (m³ N⁻¹ s⁻¹) [dominant]", min_value=1.0e-7, max_value=1.0e-4, value=float(preset_cfg["kd"]), format="%.7f")
        preset_cfg["c_headcut"] = st.number_input("C_h (s⁻²/³) [dominant]", min_value=0.0005, max_value=0.05, value=float(preset_cfg["c_headcut"]), step=0.0005, format="%.4f")
        preset_cfg["k_lat"] = st.number_input("K_lat (-)", min_value=0.01, max_value=1.0, value=float(preset_cfg["k_lat"]), step=0.01, format="%.3f")
        preset_cfg["tau_c"] = st.number_input("tau_c (Pa)", min_value=0.05, max_value=100.0, value=float(preset_cfg["tau_c"]), step=0.5, format="%.2f")
        preset_cfg["manning_n"] = st.number_input("Manning n", min_value=0.015, max_value=0.10, value=float(preset_cfg["manning_n"]), step=0.001, format="%.3f")
        preset_cfg["cohesion_init"] = st.number_input("c_0 (kPa)", min_value=1.0, max_value=80.0, value=float(preset_cfg["cohesion_init"]), step=0.5, format="%.1f")
        preset_cfg["phi_deg"] = st.number_input("Friction angle, phi (deg)", min_value=5.0, max_value=45.0, value=float(preset_cfg["phi_deg"]), step=0.5, format="%.1f")

min_domain = float(preset_cfg["upstream_toe"]) + hd * (up_slope + down_slope) + crest_width + 3.0
domain_length = max(float(preset_cfg["domain_length"]), float(np.ceil(min_domain)))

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
with st.spinner("Computing quasi-1D breach evolution..."):
    scenario_results = {name: run_case(cfg) for name, cfg in scenario_configs.items()}

main_name = "baseline" if "baseline" in scenario_results else list(scenario_results.keys())[0]
main_result = scenario_results[main_name]
summary = main_result["summary"]
series = main_result["series"]

# Classic Windows Application Title Bar + Menu Bar + Toolbar
st.markdown(
    f"""
    <div class="win-chrome">
      <div class="win-titlebar">
        <div class="win-title-left">
          <span class="win-app-icon"></span>
          <span>CohesiveBreach-1D v2.1 — Quasi-One-Dimensional Cohesive Embankment Breach Assessment</span>
        </div>
        <div class="win-controls">
          <span class="win-btn">_</span>
          <span class="win-btn">&#9633;</span>
          <span class="win-btn win-btn-close">&times;</span>
        </div>
      </div>
      <div class="win-menubar">
        <span><u>F</u>ile</span>
        <span><u>C</u>ase</span>
        <span><u>G</u>eometry</span>
        <span><u>P</u>arameters</span>
        <span><u>S</u>cenario</span>
        <span><u>E</u>xport</span>
        <span><u>H</u>elp</span>
      </div>
      <div class="win-toolbar">
        <div>
          <b>Active Case:</b> <span class="win-toolbar-tag">{selected_mode}</span>
          &nbsp;&nbsp;<b>Scenario:</b> <span class="win-toolbar-tag">{scenario_mode}</span>
        </div>
        <div>
          <b>Kernel:</b> Exact Manning R=A/P &nbsp;|&nbsp; Upwind Headcut &nbsp;|&nbsp; Culmann Stability (Eqs. 1–19)
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

default_t = float(min(series["time_s"].iloc[-1], max(series["time_s"].iloc[0], summary["Tp"])))
assessment_time = st.slider(
    "Assessment time for instantaneous breach geometry, t (s)",
    min_value=float(series["time_s"].min()),
    max_value=float(series["time_s"].max()),
    value=default_t,
    step=max(float(total_time) / 60.0, 1.0),
)

current_row = series.iloc[(series["time_s"] - assessment_time).abs().argsort().iloc[0]]

# Classic Win32 GroupBox Computed Readout Panel
st.markdown(
    f"""
    <div class="win-groupbox">
      <div class="win-group-title">Computed Breach Summary (Tp measured from overtopping onset)</div>
      <div class="win-kpi-grid">
        <div class="win-kpi-cell">
          <div class="win-kpi-label">Peak discharge, Qp</div>
          <div class="win-kpi-val">{summary['Qp']:.2f} m&sup3;/s</div>
        </div>
        <div class="win-kpi-cell">
          <div class="win-kpi-label">Time to peak, Tp</div>
          <div class="win-kpi-val">{summary['Tp']:.0f} s</div>
        </div>
        <div class="win-kpi-cell">
          <div class="win-kpi-label">Current discharge, Q</div>
          <div class="win-kpi-val">{current_row['Q_m3s']:.2f} m&sup3;/s</div>
        </div>
        <div class="win-kpi-cell">
          <div class="win-kpi-label">Width B_bot (B_top)</div>
          <div class="win-kpi-val">{current_row['B_m']:.2f} ({current_row['B_top_m']:.2f}) m</div>
        </div>
        <div class="win-kpi-cell">
          <div class="win-kpi-label">Breach depth, hb</div>
          <div class="win-kpi-val">{current_row['hb_m']:.2f} m</div>
        </div>
        <div class="win-kpi-cell">
          <div class="win-kpi-label">Bank stability, Fs</div>
          <div class="win-kpi-val">{current_row['Fs']:.2f}</div>
        </div>
      </div>
      <div class="win-stage-strip">
        <b>Active physical stage at t = {current_row['time_s']:.0f} s:</b> {current_row['stage']}
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_process, tab_geometry, tab_final, tab_params, tab_download = st.tabs(
    ["Process Curves", "Instantaneous Geometry", "Final Geometry", "Parameters & Scenarios", "Export Data"]
)

with tab_process:
    st.pyplot(plot_process(main_result, scenario_results if len(scenario_results) > 1 else None), clear_figure=True)

with tab_geometry:
    left, right = st.columns([1.12, 1.0])
    with left:
        view_mode = st.radio(
            "3D Breach Display Mode",
            ["Animated 3D Evolution (GIF)", "Static 3D Snapshot at Selected t"],
            horizontal=True,
            index=0,
        )
        if view_mode == "Animated 3D Evolution (GIF)":
            with st.spinner("Rendering 3D breach evolution animation..."):
                mtime = _PREBUILT_32M_GIF.stat().st_mtime if _PREBUILT_32M_GIF.exists() else 0.0
                gif_bytes = cached_3d_gif(asdict(scenario_configs[main_name]), asset_mtime=mtime)
            b64_gif = base64.b64encode(gif_bytes).decode("ascii")
            st.markdown(
                f'<img src="data:image/gif;base64,{b64_gif}" '
                f'style="width:100%; height:auto; display:block; border:1px solid #D4D0C8;" '
                f'alt="Animated 3D cohesive breach evolution" />',
                unsafe_allow_html=True,
            )
        else:
            st.pyplot(plot_3d_geometry(main_result, assessment_time), clear_figure=True)
    with right:
        st.pyplot(plot_longitudinal_and_cross(main_result, assessment_time, vertical=True), clear_figure=True)
    st.caption(
        "Note: The 3D cohesive embankment and free water surface (matching Figure 5) are reconstructed from "
        "quasi-1D model state variables for rapid screening rather than a measured 3D DEM."
    )

with tab_final:
    st.pyplot(plot_final_geometry(main_result), clear_figure=True)
    st.dataframe(
        pd.DataFrame([
            {
                "Scenario": main_name,
                "Peak Qp (m³/s)": round(summary["Qp"], 2),
                "Tp (s)": round(summary["Tp"], 1),
                "Final B_bot (m)": round(summary["B_final"], 2),
                "Final B_ave (m)": round(summary["B_ave_final"], 2),
                "Final B_top (m)": round(summary["top_width_final"], 2),
                "Final hb (m)": round(summary["hb_final"], 2),
                "Released volume (m³)": round(summary["released_volume"], 1),
            }
        ]),
        use_container_width=True,
        hide_index=True,
    )

with tab_params:
    st.markdown("**Assigned physical parameters**")
    st.dataframe(parameter_table(scenario_configs[main_name]), use_container_width=True, hide_index=True)
    st.caption(
        "Global Morris screening and Sobol variance decomposition (Section 3.3) identify residual saturated cohesion "
        "(c_sat), collapse widening scale (k_col), bed erodibility (K_d), and headcut migration coefficient (C_h) "
        "as the dominant controls on peak discharge and timing. Low/high envelopes perturb these four inputs."
    )
    if len(scenario_results) > 1:
        rows = []
        for name, res in scenario_results.items():
            s = res["summary"]
            rows.append({
                "Scenario": name,
                "Qp (m³/s)": round(s["Qp"], 2),
                "Tp (s)": round(s["Tp"], 1),
                "B_bot,final (m)": round(s["B_final"], 2),
                "B_ave,final (m)": round(s["B_ave_final"], 2),
                "hb,final (m)": round(s["hb_final"], 2),
                "Released volume (m³)": round(s["released_volume"], 1),
            })
        st.markdown("**Low / baseline / high scenario comparison**")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_download:
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Export Time Series (.csv)",
        data=series.to_csv(index=False).encode("utf-8"),
        file_name="breach_time_series.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Export Parameters (.csv)",
        data=parameter_table(scenario_configs[main_name]).to_csv(index=False).encode("utf-8"),
        file_name="model_parameters.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d3.download_button(
        "Export BreachConfig (.json)",
        data=json.dumps(asdict(scenario_configs[main_name]), indent=2).encode("utf-8"),
        file_name="breach_config.json",
        mime="application/json",
        use_container_width=True,
    )

# Classic Win32 Sunken Status Bar
st.markdown(
    f"""
    <div class="win-statusbar">
      <div class="win-status-pane"><b>Status:</b> Converged (CFL max = {summary['max_cfl']:.3f})</div>
      <div class="win-status-pane">Grid: dx = {base_cfg.dx:.2f} m, dt = {base_cfg.dt:.2f} s</div>
      <div class="win-status-pane">Final: B_bot = {summary['B_final']:.2f} m, hb = {summary['hb_final']:.2f} m</div>
      <div class="win-status-pane">Archive: doi:10.5281/zenodo.25575167</div>
    </div>
    """,
    unsafe_allow_html=True,
)

"""Paper benchmark presets, field descriptor mapping, and rapid-assessment scenario generator."""
from __future__ import annotations

from dataclasses import asdict
import numpy as np
import pandas as pd

from breach_solver import BreachConfig


PAPER_PRESETS: dict[str, dict[str, object]] = {
    "3.2 m Field Test (Calibration Baseline)": {
        "description": "3.2 m compacted cohesive embankment overtopping field test (Section 3.1 baseline).",
        "reference": "Obs. Qp = 14.36 m³/s (smoothed), B_final = 6.89 m, drawdown = 0.84 m",
        "config": dict(
            dam_height=3.2,
            crest_width=3.0,
            slope_up_h_over_v=1.11,
            slope_down_h_over_v=1.23,
            dam_length_axial=10.0,
            upstream_toe=2.0,
            domain_length=16.0,
            initial_width=1.5,
            pilot_depth=0.5,
            side_slope_z=0.25,
            reservoir_area=5000.0,
            reservoir_power=0.0,
            q_in=3.36,
            initial_wl=3.20,
            z_res_bed=1.55,
            bed_floor=0.0,
            manning_n=0.035,
            weir_cd=0.544,
            rho_s=1800.0,
            tau_c=27.56,
            kd=7.50e-6,
            c_headcut=0.0058,
            k_lat=0.140,
            cohesion_init=20.0,
            cohesion_sat=3.7,
            cohesion_decay=0.0035,
            phi_deg=20.0,
            fs_crit=1.0,
            k_col=0.064,
            z_s_relax_rate=0.16,
            z_s_max=1.15,
            dx=0.10,
            dt=0.25,
            total_time=1200.0,
        ),
    },
    "NHRI#F2 Dam (9.7 m, Floor-Constrained)": {
        "description": "9.7 m homogeneous cohesive dam breach test with non-erodible floor at 5.6 m (Table S5; four calibrated coefficients transferred unchanged with published Kd).",
        "reference": "Reported Qp = 42.3 m3/s, B_ave = 10.35 m, hb = 4.1 m (Zhong et al., 2019)",
        "config": dict(
            dam_height=9.7,
            crest_width=3.0,
            slope_up_h_over_v=2.0,
            slope_down_h_over_v=2.5,
            dam_length_axial=120.0,
            upstream_toe=3.5,
            domain_length=54.0,
            initial_width=1.5,
            pilot_depth=1.3,
            side_slope_z=0.35,
            reservoir_area=17500.0,
            reservoir_power=2.0,
            q_in=0.0,
            initial_wl=8.45,
            z_res_bed=0.0,
            bed_floor=5.6,
            manning_n=0.035,
            weir_cd=0.544,
            rho_s=1900.0,
            tau_c=0.15,
            kd=8.90e-6,
            c_headcut=0.0058,
            k_lat=0.140,
            cohesion_init=7.5,
            cohesion_sat=3.7,
            cohesion_decay=0.0035,
            phi_deg=27.8,
            fs_crit=1.0,
            k_col=0.064,
            z_s_relax_rate=0.16,
            z_s_max=float(1.0 / np.tan(np.deg2rad(27.8))),
            dx=0.25,
            dt=0.50,
            total_time=5800.0,
        ),
    },
    "Laurel Run Dam (12.8 m, Unconstrained)": {
        "description": "12.8 m Laurel Run earthfill dam overtopping failure (1977, Table S7; four calibrated coefficients transferred unchanged, baseline Kd assumed).",
        "reference": "Reported slope-area Qp = 1,050 m3/s (1.6 km downstream), B_ave = 35.1 m (Wahl, 1998)",
        "config": dict(
            dam_height=12.8,
            crest_width=6.1,
            slope_up_h_over_v=3.0,
            slope_down_h_over_v=2.5,
            dam_length_axial=190.0,
            upstream_toe=4.0,
            domain_length=85.0,
            initial_width=1.0,
            pilot_depth=0.2,
            side_slope_z=0.25,
            reservoir_area=130078.125,
            reservoir_power=2.0,
            q_in=0.0,
            initial_wl=12.8,
            z_res_bed=0.0,
            bed_floor=0.0,
            manning_n=0.035,
            weir_cd=0.544,
            rho_s=1850.0,
            tau_c=2.0,
            kd=7.50e-6,
            c_headcut=0.0058,
            k_lat=0.140,
            cohesion_init=25.0,
            cohesion_sat=3.7,
            cohesion_decay=0.0035,
            phi_deg=28.8,
            fs_crit=1.0,
            k_col=0.064,
            z_s_relax_rate=0.16,
            z_s_max=1.15,
            dx=0.50,
            dt=0.50,
            total_time=5400.0,
        ),
    },
}

# Qualitative field-descriptor lookup anchored on locked R2 cohesive ranges
SOIL_BASE: dict[str, dict[str, float]] = {
    "silty clay (higher cohesion)": {
        "kd": 5.5e-6,
        "c_headcut": 0.0046,
        "k_lat": 0.11,
        "k_col": 0.050,
        "cohesion_init": 25.0,
        "cohesion_sat": 4.4,
        "tau_c": 32.0,
        "manning_n": 0.036,
        "phi_deg": 18.0,
    },
    "clayey silt (3.2 m baseline)": {
        "kd": 7.5e-6,
        "c_headcut": 0.0058,
        "k_lat": 0.14,
        "k_col": 0.064,
        "cohesion_init": 20.0,
        "cohesion_sat": 3.7,
        "tau_c": 27.56,
        "manning_n": 0.035,
        "phi_deg": 20.0,
    },
    "sandy silt (moderate cohesion)": {
        "kd": 1.05e-5,
        "c_headcut": 0.0072,
        "k_lat": 0.17,
        "k_col": 0.080,
        "cohesion_init": 14.0,
        "cohesion_sat": 2.9,
        "tau_c": 18.0,
        "manning_n": 0.033,
        "phi_deg": 24.0,
    },
    "silty sand (weakly cohesive)": {
        "kd": 1.40e-5,
        "c_headcut": 0.0088,
        "k_lat": 0.21,
        "k_col": 0.095,
        "cohesion_init": 9.0,
        "cohesion_sat": 2.2,
        "tau_c": 10.0,
        "manning_n": 0.031,
        "phi_deg": 27.0,
    },
}

EROSION_CLASS: dict[str, dict[str, float]] = {
    "low erodibility": {"kd": 0.70, "c_headcut": 0.75, "k_lat": 0.80, "tau_c": 1.20},
    "moderate erodibility": {"kd": 1.00, "c_headcut": 1.00, "k_lat": 1.00, "tau_c": 1.00},
    "high erodibility": {"kd": 1.45, "c_headcut": 1.35, "k_lat": 1.30, "tau_c": 0.80},
}

SURFACE_CLASS: dict[str, dict[str, float]] = {
    "dense grass / protected": {"manning_n": 1.18, "c_headcut": 0.85},
    "bare compacted earth": {"manning_n": 1.00, "c_headcut": 1.00},
    "cracked or weak surface": {"manning_n": 0.92, "c_headcut": 1.20},
}

COLLAPSE_CLASS: dict[str, dict[str, float]] = {
    "intact bank / no cracks": {"cohesion_sat": 1.18, "k_col": 0.80},
    "possible tension cracks": {"cohesion_sat": 1.00, "k_col": 1.00},
    "observed blocks / slumping": {"cohesion_sat": 0.82, "k_col": 1.30},
}

# Scenario envelope anchored to R2 Sobol/Morris dominant parameters:
# c_sat, k_col, K_d, and C_h govern Qp, Tp, and B_final (Section 3.3).
SCENARIO_MULTIPLIERS: dict[str, dict[str, float]] = {
    "low": {"cohesion_sat": 1.25, "k_col": 0.65, "kd": 0.65, "c_headcut": 0.65},
    "baseline": {"cohesion_sat": 1.00, "k_col": 1.00, "kd": 1.00, "c_headcut": 1.00},
    "high": {"cohesion_sat": 0.75, "k_col": 1.55, "kd": 1.55, "c_headcut": 1.55},
}

HIGH_PRIORITY_KEYS = {"cohesion_sat", "k_col", "kd", "c_headcut"}
SECONDARY_KEYS = {"k_lat", "tau_c", "manning_n"}

PARAMETER_META: dict[str, tuple[str, str]] = {
    "cohesion_sat": ("c_sat (residual saturated cohesion)", "kPa"),
    "k_col": ("k_col (collapse widening rate scale)", "m/s"),
    "kd": ("K_d (bed erodibility coefficient)", "m3/(N*s)"),
    "c_headcut": ("C_h (headcut migration coefficient)", "s^(-2/3)"),
    "k_lat": ("K_lat (sidewall-to-bed erosion ratio)", "-"),
    "tau_c": ("tau_c (critical shear stress)", "Pa"),
    "manning_n": ("n (Manning roughness)", "s/m^(1/3)"),
    "cohesion_init": ("c_0 (initial compacted cohesion)", "kPa"),
    "cohesion_decay": ("beta (wetting softening rate)", "s^-1"),
    "phi_deg": ("phi (internal friction angle)", "deg"),
    "fs_crit": ("Fs,crit (Culmann stability threshold)", "-"),
    "weir_cd": ("C_d (broad-crested weir coeff.)", "-"),
    "s_crit": ("S_crit (headcut slope threshold)", "-"),
    "s_min": ("S_min (min friction slope)", "-"),
    "z_s_relax_rate": ("alpha_zs (slope relaxation rate)", "m^-1"),
    "z_s_max": ("z_s,max (post-collapse bank slope H:V)", "-"),
}


def descriptor_options() -> dict[str, list[str]]:
    return {
        "soil_type": list(SOIL_BASE.keys()),
        "erosion_class": list(EROSION_CLASS.keys()),
        "surface_class": list(SURFACE_CLASS.keys()),
        "collapse_evidence": list(COLLAPSE_CLASS.keys()),
    }


def assign_descriptor_soil_params(
    soil_type: str,
    erosion_class: str,
    surface_class: str,
    collapse_evidence: str,
) -> dict[str, float]:
    params = dict(SOIL_BASE[soil_type])
    for table, choice in (
        (EROSION_CLASS, erosion_class),
        (SURFACE_CLASS, surface_class),
        (COLLAPSE_CLASS, collapse_evidence),
    ):
        for key, factor in table[choice].items():
            params[key] = float(params[key]) * factor
    return params


def build_scenario_configs(
    base_cfg: BreachConfig,
    scenario_mode: str,
) -> dict[str, BreachConfig]:
    """Create one or three (low / baseline / high) BreachConfig objects."""
    names = ("low", "baseline", "high") if scenario_mode == "low / baseline / high" else (scenario_mode,)
    base_dict = asdict(base_cfg)
    out: dict[str, BreachConfig] = {}
    for name in names:
        d = dict(base_dict)
        for key, factor in SCENARIO_MULTIPLIERS[name].items():
            d[key] = float(d[key]) * factor
        out[name] = BreachConfig(**d)
    return out


def parameter_table(cfg: BreachConfig) -> pd.DataFrame:
    d = asdict(cfg)
    rows = []
    for key, (label, unit) in PARAMETER_META.items():
        if key in HIGH_PRIORITY_KEYS:
            priority = "High (dominant, Sec. 3.3)"
        elif key in SECONDARY_KEYS:
            priority = "Secondary (tested, Sec. 3.3)"
        else:
            priority = "Fixed / structural"
        rows.append({
            "Symbol / Description": label,
            "Value": d[key],
            "Unit": unit,
            "Sensitivity Tier": priority,
        })
    return pd.DataFrame(rows)

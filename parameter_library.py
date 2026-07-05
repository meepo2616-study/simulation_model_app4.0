from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from breach_model import ModelParameters


SOIL_BASE = {
    "silty clay": {"Kd": 0.095e-3, "tau_c": 31.0, "manning_n": 0.036, "Klat": 0.016},
    "clayey silt": {"Kd": 0.117e-3, "tau_c": 27.56, "manning_n": 0.035, "Klat": 0.020},
    "sandy silt": {"Kd": 0.165e-3, "tau_c": 22.0, "manning_n": 0.033, "Klat": 0.027},
    "silty sand": {"Kd": 0.230e-3, "tau_c": 17.0, "manning_n": 0.031, "Klat": 0.035},
}

EROSION_CLASS = {
    "low erodibility": {"Kd": 0.70, "tau_c": 1.25, "Klat": 0.75},
    "moderate erodibility": {"Kd": 1.00, "tau_c": 1.00, "Klat": 1.00},
    "high erodibility": {"Kd": 1.45, "tau_c": 0.78, "Klat": 1.35},
}

SURFACE_CLASS = {
    "dense grass / protected": {"manning_n": 1.20, "lambda_h": 0.90},
    "bare compacted earth": {"manning_n": 1.00, "lambda_h": 1.00},
    "cracked or weak surface": {"manning_n": 0.92, "lambda_h": 1.18},
}

COLLAPSE_CLASS = {
    "not observed": {"Fscrit": 1.00, "Klat": 0.90},
    "possible tension cracks": {"Fscrit": 1.10, "Klat": 1.00},
    "observed blocks/slumps": {"Fscrit": 1.25, "Klat": 1.20},
}

SCENARIO_MULTIPLIERS = {
    "low": {"Kd": 0.65, "Klat": 0.70, "tau_c": 1.25, "manning_n": 1.15},
    "baseline": {"Kd": 1.00, "Klat": 1.00, "tau_c": 1.00, "manning_n": 1.00},
    "high": {"Kd": 1.55, "Klat": 1.45, "tau_c": 0.78, "manning_n": 0.88},
}

HIGH_PRIORITY = {"Kd", "Klat", "manning_n", "tau_c"}


def assign_parameters(
    soil_type: str,
    erosion_class: str,
    surface_class: str,
    collapse_evidence: str,
    scenario: str = "baseline",
    overrides: dict[str, float] | None = None,
) -> ModelParameters:
    base = dict(SOIL_BASE[soil_type])

    for key, factor in EROSION_CLASS[erosion_class].items():
        base[key] *= factor
    for key, factor in SURFACE_CLASS[surface_class].items():
        base[key] = base.get(key, 1.0) * factor
    for key, factor in COLLAPSE_CLASS[collapse_evidence].items():
        base[key] = base.get(key, 1.0) * factor
    for key, factor in SCENARIO_MULTIPLIERS[scenario].items():
        base[key] *= factor

    params = asdict(ModelParameters())
    params.update(base)
    if overrides:
        for key, value in overrides.items():
            if key in params and value is not None:
                params[key] = float(value)
    return ModelParameters(**params)


def scenario_parameter_sets(
    soil_type: str,
    erosion_class: str,
    surface_class: str,
    collapse_evidence: str,
    overrides: dict[str, float] | None = None,
) -> dict[str, ModelParameters]:
    return {
        scenario: assign_parameters(
            soil_type,
            erosion_class,
            surface_class,
            collapse_evidence,
            scenario,
            overrides,
        )
        for scenario in ("low", "baseline", "high")
    }


def parameter_table(params: ModelParameters) -> pd.DataFrame:
    rows = []
    for key, value in asdict(params).items():
        rows.append(
            {
                "parameter": key,
                "value": value,
                "priority": "high" if key in HIGH_PRIORITY else "scenario/empirical",
            }
        )
    return pd.DataFrame(rows)


def descriptor_options() -> dict[str, list[str]]:
    return {
        "soil_type": list(SOIL_BASE.keys()),
        "erosion_class": list(EROSION_CLASS.keys()),
        "surface_class": list(SURFACE_CLASS.keys()),
        "collapse_evidence": list(COLLAPSE_CLASS.keys()),
    }


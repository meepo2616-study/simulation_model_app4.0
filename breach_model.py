"""Adapter wrapping the canonical quasi-1D cohesive breach solver for Streamlit UI."""
from __future__ import annotations

from dataclasses import asdict
import numpy as np
import pandas as pd

from breach_solver import BreachConfig, run_breach_simulation


def top_width(bottom_width: float, depth: float, side_slope_z: float) -> float:
    return float(bottom_width + 2.0 * side_slope_z * max(depth, 0.0))


def classify_stage(
    hb: float,
    hd: float,
    z_ctrl: float,
    bed_floor: float,
    fs: float,
    fs_crit: float,
    e_col: float,
    q_out: float,
    q_peak: float,
) -> str:
    depth_ratio = hb / max(hd - bed_floor, 1e-6)
    if e_col > 1e-6 or (fs < fs_crit and depth_ratio >= 0.25):
        return "Lateral widening & Culmann bank collapse"
    if z_ctrl <= bed_floor + 0.08:
        if q_peak > 1e-3 and q_out < 0.75 * q_peak:
            return "Post-incision widening & drawdown recession"
        return "Floor-constrained lateral widening"
    if depth_ratio < 0.20:
        return "Initial overtopping & crest scour"
    return "Headcut-controlled vertical incision"


def run_breach_model(cfg: BreachConfig, n_snapshots: int = 61) -> dict[str, object]:
    """Execute the locked R2 quasi-1D solver and package outputs for interactive plots."""
    save_times = np.linspace(0.0, float(cfg.total_time), max(11, n_snapshots)).tolist()
    raw = run_breach_simulation(cfg, save_times=save_times)

    t = np.asarray(raw["t"], dtype=float)
    q = np.asarray(raw["Q"], dtype=float)
    b_bot = np.asarray(raw["B"], dtype=float)
    wl = np.asarray(raw["WL"], dtype=float)
    z_ctrl = np.asarray(raw["z_ctrl"], dtype=float)
    fs = np.asarray(raw["Fs"], dtype=float)
    e_col = np.asarray(raw["E_col"], dtype=float)
    e_hyd = np.asarray(raw["E_hyd"], dtype=float)
    z_s = np.asarray(raw["z_s"], dtype=float)
    hb = np.maximum(0.0, float(cfg.dam_height) - z_ctrl)
    b_top = b_bot + 2.0 * z_s * hb
    b_ave = 0.5 * (b_bot + b_top)

    qp = float(raw["Qp"])
    tp = float(raw["Tp"])
    released_volume = float(np.trapz(q, t))

    # Downsample time series for smooth, fast browser rendering (~600-1200 rows max)
    stride = max(1, len(t) // 800)
    idx = np.arange(0, len(t), stride)
    if idx[-1] != len(t) - 1:
        idx = np.append(idx, len(t) - 1)

    stages = [
        classify_stage(
            float(hb[i]),
            float(cfg.dam_height),
            float(z_ctrl[i]),
            float(cfg.bed_floor),
            float(fs[i]),
            float(cfg.fs_crit),
            float(e_col[i]),
            float(q[i]),
            qp,
        )
        for i in idx
    ]

    series = pd.DataFrame({
        "time_s": t[idx],
        "Q_m3s": q[idx],
        "B_m": b_bot[idx],
        "B_top_m": b_top[idx],
        "B_ave_m": b_ave[idx],
        "hb_m": hb[idx],
        "WL_m": wl[idx],
        "z_ctrl_m": z_ctrl[idx],
        "Fs": fs[idx],
        "z_s": z_s[idx],
        "E_hyd_ms": e_hyd[idx],
        "E_col_ms": e_col[idx],
        "stage": stages,
    })

    # Package saved profile snapshots for interactive geometry slider
    states: list[dict[str, object]] = []
    for ts in sorted(raw["profiles"].keys()):
        k = int(np.argmin(np.abs(t - ts)))
        states.append({
            "time_s": float(ts),
            "z": np.asarray(raw["profiles"][ts], dtype=float),
            "water_z": np.asarray(raw["water_profiles"][ts], dtype=float),
            "width": float(b_bot[k]),
            "top_width": float(b_top[k]),
            "depth": float(hb[k]),
            "z_ctrl": float(z_ctrl[k]),
            "side_slope_z": float(z_s[k]),
            "water_level": float(wl[k]),
            "Fs": float(fs[k]),
            "Q": float(q[k]),
            "stage": classify_stage(
                float(hb[k]),
                float(cfg.dam_height),
                float(z_ctrl[k]),
                float(cfg.bed_floor),
                float(fs[k]),
                float(cfg.fs_crit),
                float(e_col[k]),
                float(q[k]),
                qp,
            ),
        })

    summary = {
        "Qp": qp,
        "Tp": tp,
        "B_final": float(b_bot[-1]),
        "top_width_final": float(b_top[-1]),
        "B_ave_final": float(b_ave[-1]),
        "hb_final": float(hb[-1]),
        "WL_final": float(wl[-1]),
        "Fs_final": float(fs[-1]),
        "released_volume": released_volume,
        "max_widening_rate": float(raw["max_widening_rate"]),
        "max_cfl": float(raw["max_cfl"]),
    }

    return {
        "config": asdict(cfg),
        "x": np.asarray(raw["x"], dtype=float),
        "initial_z": np.asarray(raw["z0"], dtype=float),
        "notched_z": np.asarray(raw["z_init"], dtype=float),
        "dam_height": float(cfg.dam_height),
        "dam_length_axial": float(cfg.dam_length_axial),
        "bed_floor": float(cfg.bed_floor),
        "series": series,
        "states": states,
        "summary": summary,
    }


def nearest_state(states: list[dict[str, object]], time_s: float) -> dict[str, object]:
    if not states:
        raise ValueError("No geometry states are available.")
    return min(states, key=lambda item: abs(float(item["time_s"]) - time_s))


def reconstruct_surface(
    x: np.ndarray,
    initial_z: np.ndarray,
    state: dict[str, object],
    dam_length_axial: float | None = None,
    y_width: float | None = None,
    dy: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct a 3D trapezoidal embankment-breach surface from 1D state variables."""
    z_bed = np.asarray(state["z"], dtype=float)
    width = float(state["width"])
    side_slope_z = max(float(state["side_slope_z"]), 0.15)
    top_w = float(state.get("top_width", width + 2.0 * side_slope_z * float(state["depth"])))

    if y_width is not None:
        y_extent = y_width
    elif dam_length_axial is not None:
        y_extent = min(float(dam_length_axial), max(top_w * 1.45, width + 4.0))
    else:
        y_extent = max(top_w * 1.45, width + 4.0)

    y_step = dy if dy is not None else max(y_extent / 84.0, 0.08)
    y = np.arange(-0.5 * y_extent, 0.5 * y_extent + y_step, y_step)
    X, Y = np.meshgrid(x, y)

    bed = np.tile(z_bed, (len(y), 1))
    dam = np.tile(initial_z, (len(y), 1))
    side_raise = np.maximum((np.abs(Y) - 0.5 * width) / side_slope_z, 0.0)
    Z = np.minimum(bed + side_raise, dam)
    return X, Y, Z

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


G = 9.81
RHO_WATER = 1000.0
RHO_SOIL = 1800.0


@dataclass(frozen=True)
class BoundaryCondition:
    hd: float = 3.2
    crest_width: float = 3.0
    upstream_slope_hv: float = 2.0
    downstream_slope_hv: float = 1.3
    initial_breach_width: float = 1.5
    initial_notch_depth: float = 0.5
    upstream_water_level: float = 3.2
    reservoir_area: float = 50000.0
    available_volume: float = 120000.0
    inflow: float = 3.36
    total_time: float = 1200.0
    dt: float = 0.5
    dx: float | None = None


@dataclass(frozen=True)
class ModelParameters:
    Kd: float = 0.117e-3
    tau_c: float = 27.56
    manning_n: float = 0.035
    Klat: float = 0.02
    lambda_h: float = 1.0
    Fscrit: float = 1.1
    cohesion_initial: float = 20.0
    saturation_start_time: float = 600.0
    decay_rate: float = 0.004
    max_breach_width_factor: float = 2.65
    side_slope_initial: float = 0.55
    side_slope_max: float = 1.45
    discharge_coeff: float = 1.65


class CohesiveBreachModel:
    """Mechanism-decoupled cohesive breach simulator for field screening."""

    def __init__(self, boundary: BoundaryCondition, params: ModelParameters):
        self.boundary = boundary
        self.params = params

        self.hd = max(float(boundary.hd), 0.2)
        self.crest_width = max(float(boundary.crest_width), 0.2)
        self.upstream_slope_hv = max(float(boundary.upstream_slope_hv), 0.2)
        self.downstream_slope_hv = max(float(boundary.downstream_slope_hv), 0.2)

        self.upstream_toe = max(0.5 * self.hd, 0.5)
        self.crest_start = self.upstream_toe + self.hd * self.upstream_slope_hv
        self.crest_end = self.crest_start + self.crest_width
        self.downstream_toe = self.crest_end + self.hd * self.downstream_slope_hv
        self.dam_length = self.downstream_toe + max(0.5 * self.hd, 0.5)
        self.dx = float(boundary.dx) if boundary.dx else max(self.dam_length / 220.0, 0.05)

        self.x = np.arange(0.0, self.dam_length + self.dx, self.dx)
        self.z = np.zeros_like(self.x)
        self.initial_z = np.zeros_like(self.x)
        self.crest_index = int(np.argmin(np.abs(self.x - 0.5 * (self.crest_start + self.crest_end))))

        self.breach_width = max(float(boundary.initial_breach_width), 0.1)
        self.max_breach_width = max(
            self.breach_width * 1.2,
            min(self.dam_length * 0.75, self.breach_width + params.max_breach_width_factor * self.hd),
        )
        self.side_slope_z = params.side_slope_initial
        self.water_level = min(max(float(boundary.upstream_water_level), 0.0), self.hd * 1.25)
        self.time = 0.0
        self.released_volume = 0.0

        self._setup_dam_geometry()
        self._apply_initial_notch()

    def _setup_dam_geometry(self) -> None:
        for i, xi in enumerate(self.x):
            if xi < self.upstream_toe:
                self.z[i] = 0.0
            elif xi < self.crest_start:
                self.z[i] = (xi - self.upstream_toe) / self.upstream_slope_hv
            elif xi <= self.crest_end:
                self.z[i] = self.hd
            elif xi < self.downstream_toe:
                self.z[i] = max(0.0, self.hd - (xi - self.crest_end) / self.downstream_slope_hv)
            else:
                self.z[i] = 0.0
        self.initial_z = self.z.copy()

    def _apply_initial_notch(self) -> None:
        notch_depth = np.clip(float(self.boundary.initial_notch_depth), 0.0, 0.85 * self.hd)
        crest_mask = (self.x >= self.crest_start) & (self.x <= self.crest_end)
        self.z[crest_mask] = np.minimum(self.z[crest_mask], self.hd - notch_depth)

    def run(self) -> dict[str, object]:
        n_steps = max(1, int(float(self.boundary.total_time) / max(float(self.boundary.dt), 0.05)))
        state_interval = max(1, int(round(30.0 / max(float(self.boundary.dt), 0.05))))

        rows: list[dict[str, float | str]] = []
        states: list[dict[str, object]] = []
        self._append_state(states)

        previous_width = self.breach_width
        for step in range(n_steps):
            self.time += self.boundary.dt

            z_control = float(self.z[self.crest_index])
            available_fraction = max(0.0, 1.0 - self.released_volume / max(self.boundary.available_volume, 1.0))
            head = max(0.0, self.water_level - z_control) * np.sqrt(available_fraction)
            q_out = self.params.discharge_coeff * self.breach_width * head**1.5

            self.released_volume += q_out * self.boundary.dt
            d_volume = (self.boundary.inflow - q_out) * self.boundary.dt
            self.water_level += d_volume / max(self.boundary.reservoir_area, 1.0)
            self.water_level = float(np.clip(self.water_level, 0.0, self.hd * 1.25))

            self._update_bed(q_out)
            widening_rate = self._update_width()

            if step % state_interval == 0 or step == n_steps - 1:
                self._append_state(states)

            rows.append(
                {
                    "time_s": self.time,
                    "Q_m3s": q_out,
                    "B_m": self.breach_width,
                    "hb_m": self.breach_depth(),
                    "water_level_m": self.water_level,
                    "widening_rate_ms": (self.breach_width - previous_width) / max(self.boundary.dt, 1e-9),
                    "stage": classify_stage(
                        self.time,
                        self.breach_depth(),
                        self.hd,
                        self.breach_width,
                        self.boundary.initial_breach_width,
                        widening_rate,
                    ),
                }
            )
            previous_width = self.breach_width

        series = pd.DataFrame(rows)
        if len(series) == 0:
            raise RuntimeError("The simulation did not produce any time steps.")

        peak_idx = int(series["Q_m3s"].idxmax())
        final_depth = float(series["hb_m"].iloc[-1])
        final_bottom_width = float(series["B_m"].iloc[-1])
        summary = {
            "Qp": float(series.loc[peak_idx, "Q_m3s"]),
            "Tp": float(series.loc[peak_idx, "time_s"]),
            "B_final": final_bottom_width,
            "hb_final": final_depth,
            "top_width_final": top_width(final_bottom_width, final_depth, self.side_slope_z),
            "released_volume": float(self.released_volume),
            "final_stage": str(series["stage"].iloc[-1]),
        }
        return {
            "series": series,
            "states": states,
            "summary": summary,
            "x": self.x.copy(),
            "initial_z": self.initial_z.copy(),
            "dam_height": self.hd,
            "side_slope_z": self.side_slope_z,
            "dam_length": self.dam_length,
        }

    def _update_bed(self, q_out: float) -> None:
        dz_dx = np.gradient(self.z, self.dx)
        slope = np.clip(-dz_dx, 0.001, 2.0)
        q_unit = q_out / max(self.breach_width, 1e-6)
        h = (self.params.manning_n * q_unit / np.sqrt(slope)) ** 0.6
        h = np.clip(h, 0.0, max(self.hd, 0.3))
        v = q_unit / (h + 0.01)
        tau = (RHO_WATER * G * self.params.manning_n**2 * v**2) / (h ** (1 / 3) + 0.01)

        erodible = (tau > self.params.tau_c) & (self.z > 0.02) & (self.water_level > self.z)
        erosion = np.zeros_like(self.z)
        erosion[erodible] = self.params.Kd * (tau[erodible] - self.params.tau_c)

        headcut = (slope > 0.45) & erodible
        erosion[headcut] *= self.params.lambda_h

        max_step_erosion = min(0.012, 0.004 * self.hd) / max(self.boundary.dt, 1e-9)
        erosion = np.clip(erosion, 0.0, max_step_erosion)
        self.z -= erosion * self.boundary.dt

        if int(self.time / self.boundary.dt) % 12 == 0:
            sigma = max(0.6, min(1.2, 0.08 / self.dx))
            self.z = gaussian_filter1d(self.z, sigma=sigma)
        self.z = np.maximum(self.z, 0.0)
        self.z = np.minimum(self.z, self.initial_z)

    def _update_width(self) -> float:
        current_c = self.params.cohesion_initial
        if self.time > self.params.saturation_start_time:
            current_c = max(
                1.0,
                self.params.cohesion_initial
                * np.exp(-self.params.decay_rate * (self.time - self.params.saturation_start_time)),
            )

        depth = self.breach_depth()
        fs = (current_c * 1000.0) / (RHO_SOIL * G * max(depth, 0.2))

        hydraulic_rate = self.params.Klat * max(depth / max(self.hd, 1e-6), 0.05) * 0.004
        collapse_rate = 0.0
        if fs < self.params.Fscrit:
            deficit = (self.params.Fscrit - fs) / max(self.params.Fscrit, 1e-6)
            collapse_rate = 0.008 * (0.5 + deficit)
            self.side_slope_z = min(
                self.params.side_slope_max,
                self.side_slope_z + 0.00018 * self.boundary.dt * (1.0 + deficit),
            )

        total_rate = 2.0 * hydraulic_rate + collapse_rate
        self.breach_width = min(self.max_breach_width, self.breach_width + total_rate * self.boundary.dt)
        return total_rate

    def breach_depth(self) -> float:
        half_window = max(2, int(round(0.5 * self.crest_width / self.dx)))
        left = max(0, self.crest_index - half_window)
        right = min(len(self.z), self.crest_index + half_window + 1)
        return float(max(0.0, self.hd - np.min(self.z[left:right])))

    def _append_state(self, states: list[dict[str, object]]) -> None:
        depth = self.breach_depth()
        states.append(
            {
                "time_s": float(self.time),
                "z": self.z.copy(),
                "width": float(self.breach_width),
                "depth": depth,
                "side_slope_z": float(self.side_slope_z),
                "water_level": float(self.water_level),
                "stage": classify_stage(
                    self.time,
                    depth,
                    self.hd,
                    self.breach_width,
                    self.boundary.initial_breach_width,
                    0.0,
                ),
            }
        )


def classify_stage(
    time_s: float,
    depth: float,
    hd: float,
    width: float,
    initial_width: float,
    widening_rate: float,
) -> str:
    depth_ratio = depth / max(hd, 1e-6)
    width_gain = width - initial_width
    if depth_ratio < 0.18:
        return "initial overtopping incision"
    if depth_ratio < 0.55 and width_gain < max(0.8, 0.35 * hd):
        return "headcut-controlled downcutting"
    if widening_rate > 0.002 or width_gain >= max(0.8, 0.35 * hd):
        return "lateral widening / sidewall collapse"
    return "breach adjustment and recession"


def top_width(bottom_width: float, depth: float, side_slope_z: float) -> float:
    return float(bottom_width + 2.0 * side_slope_z * max(depth, 0.0))


def nearest_state(states: list[dict[str, object]], time_s: float) -> dict[str, object]:
    if not states:
        raise ValueError("No geometry states are available.")
    return min(states, key=lambda item: abs(float(item["time_s"]) - time_s))


def reconstruct_surface(
    x: np.ndarray,
    initial_z: np.ndarray,
    state: dict[str, object],
    y_width: float | None = None,
    dy: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_bed = np.asarray(state["z"], dtype=float)
    width = float(state["width"])
    side_slope_z = max(float(state["side_slope_z"]), 0.15)
    y_extent = y_width if y_width is not None else max(width + 4.0, 3.6 * width)
    y_step = dy if dy is not None else max(y_extent / 90.0, 0.08)
    y = np.arange(-0.5 * y_extent, 0.5 * y_extent + y_step, y_step)
    X, Y = np.meshgrid(x, y)

    bed = np.tile(z_bed, (len(y), 1))
    dam = np.tile(initial_z, (len(y), 1))
    y_abs = np.abs(Y)
    side_raise = np.maximum((y_abs - width / 2.0) / side_slope_z, 0.0)
    breached = bed + side_raise
    Z = np.minimum(breached, dam)
    return X, Y, Z


def run_breach_model(boundary: BoundaryCondition, params: ModelParameters) -> dict[str, object]:
    return CohesiveBreachModel(boundary, params).run()


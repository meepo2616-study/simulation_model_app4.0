from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap

from breach_model import nearest_state, reconstruct_surface, top_width


COLORS = {
    "q": "#247A8F",
    "b": "#C45A36",
    "h": "#5E8E3E",
    "axis": "#202124",
    "grid": "#D9DEE2",
    "fill": "#E8D7AF",
    "bank": "#B66A45",
    "water": "#2A7F94",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )


def style_axis(ax) -> None:
    ax.set_facecolor("white")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(1.35)
        ax.spines[spine].set_color(COLORS["axis"])
    ax.grid(True, color=COLORS["grid"], lw=0.8, alpha=0.8)
    ax.tick_params(axis="both", labelsize=10.5, width=1.2, length=4, colors=COLORS["axis"])


def terrain_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "field_breach_terrain",
        ["#1F6E78", "#4F9B91", "#AFCB99", "#D8C27A", "#C96C3F", "#8A563B"],
        N=256,
    )


def plot_process(result: dict[str, object], scenario_results: dict[str, dict[str, object]] | None = None):
    configure_style()
    fig, axes = plt.subplots(3, 1, figsize=(8.2, 7.2), sharex=True)
    labels = [("Q_m3s", "Discharge, Q (m3 s-1)", "q"), ("B_m", "Breach width, B (m)", "b"), ("hb_m", "Breach depth, hb (m)", "h")]

    if scenario_results and len(scenario_results) > 1:
        low = scenario_results["low"]["series"]
        high = scenario_results["high"]["series"]
        for ax, (column, _, key) in zip(axes, labels):
            ax.fill_between(
                low["time_s"],
                np.minimum(low[column], high[column]),
                np.maximum(low[column], high[column]),
                color=COLORS[key],
                alpha=0.16,
                linewidth=0,
                label="low-high scenario range",
            )

    series = result["series"]
    for ax, (column, ylabel, key) in zip(axes, labels):
        style_axis(ax)
        ax.plot(series["time_s"], series[column], color=COLORS[key], lw=2.6, label=column)
        ax.set_ylabel(ylabel, fontsize=11.5)

    summary = result["summary"]
    axes[0].scatter([summary["Tp"]], [summary["Qp"]], s=42, color="#111111", zorder=5)
    axes[0].annotate(
        f"Qp = {summary['Qp']:.2f} m3/s\nTp = {summary['Tp']:.0f} s",
        xy=(summary["Tp"], summary["Qp"]),
        xytext=(12, 10),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="#BCC3C8", boxstyle="square,pad=0.28", alpha=0.92),
    )
    axes[-1].set_xlabel("Time from overtopping onset, t (s)", fontsize=12)
    fig.tight_layout()
    return fig


def plot_longitudinal_and_cross(result: dict[str, object], time_s: float):
    configure_style()
    state = nearest_state(result["states"], time_s)
    x = result["x"]
    initial_z = result["initial_z"]
    z = np.asarray(state["z"], dtype=float)
    width = float(state["width"])
    depth = float(state["depth"])
    side_slope_z = float(state["side_slope_z"])
    top_b = top_width(width, depth, side_slope_z)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.25, 1.0]})
    style_axis(ax1)
    style_axis(ax2)

    ax1.fill_between(x, 0, initial_z, color=COLORS["fill"], alpha=0.42, linewidth=0)
    ax1.plot(x, initial_z, color="#7A6047", lw=1.9, ls=(0, (5, 3)), label="initial dam profile")
    ax1.plot(x, z, color=COLORS["bank"], lw=2.4, label=f"t = {float(state['time_s']):.0f} s")
    ax1.set_xlabel("Longitudinal distance (m)", fontsize=11.5)
    ax1.set_ylabel("Elevation (m)", fontsize=11.5)
    ax1.legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2)

    half_top = max(top_b / 2.0, width / 2.0 + 0.1)
    y = np.array([-half_top, -width / 2.0, width / 2.0, half_top])
    bed = max(result["dam_height"] - depth, 0.0)
    elev = np.array([result["dam_height"], bed, bed, result["dam_height"]])
    ax2.fill_between(y, 0, elev, color=COLORS["fill"], alpha=0.45, linewidth=0)
    ax2.plot(y, elev, color=COLORS["bank"], lw=2.5)
    ax2.hlines(bed, -width / 2.0, width / 2.0, color="#111111", lw=1.8)
    width_y = bed + max(0.13 * result["dam_height"], 0.22)
    ax2.annotate(
        "",
        xy=(-width / 2.0, width_y),
        xytext=(width / 2.0, width_y),
        arrowprops=dict(arrowstyle="<->", lw=1.25, color="#111111"),
    )
    ax2.text(
        0.0,
        width_y + max(0.035 * result["dam_height"], 0.06),
        f"B = {width:.2f} m",
        ha="center",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )
    depth_x = half_top * 0.88
    ax2.annotate(
        "",
        xy=(depth_x, bed),
        xytext=(depth_x, result["dam_height"]),
        arrowprops=dict(arrowstyle="<->", lw=1.25, color="#111111"),
    )
    ax2.text(
        depth_x + half_top * 0.08,
        bed + depth / 2.0,
        f"hb = {depth:.2f} m",
        va="center",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_xlabel("Transverse distance (m)", fontsize=11.5)
    ax2.set_ylabel("Elevation (m)", fontsize=11.5)
    ax2.set_xlim(-half_top * 1.28, half_top * 1.28)
    ax2.set_ylim(0, result["dam_height"] * 1.12)
    fig.tight_layout()
    return fig


def plot_3d_geometry(result: dict[str, object], time_s: float):
    configure_style()
    state = nearest_state(result["states"], time_s)
    X, Y, Z = reconstruct_surface(result["x"], result["initial_z"], state)
    light = LightSource(azdeg=305, altdeg=34)
    colors = light.shade(Z, cmap=terrain_cmap(), vert_exag=0.92, blend_mode="soft", fraction=1.15)

    fig = plt.figure(figsize=(8.2, 5.6), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        X,
        Y,
        Z,
        facecolors=colors,
        rstride=1,
        cstride=1,
        linewidth=0.05,
        edgecolor=(1, 1, 1, 0.10),
        antialiased=True,
        shade=False,
    )
    ax.contour(X, Y, Z, zdir="z", offset=0, levels=5, colors="#3A2B24", linewidths=0.24, alpha=0.18)
    ax.view_init(elev=27, azim=38)
    ax.set_xlabel("Longitudinal (m)", fontsize=10.5, labelpad=7)
    ax.set_ylabel("Transverse (m)", fontsize=10.5, labelpad=7)
    ax.set_zlabel("Elevation (m)", fontsize=10.5, labelpad=7)
    ax.set_xlim(float(np.min(X)), float(np.max(X)))
    ax.set_ylim(float(np.min(Y)), float(np.max(Y)))
    ax.set_zlim(0, result["dam_height"] * 1.10)
    ax.set_box_aspect((1.65, 1.0, 0.62))
    ax.grid(False)
    ax.text2D(
        0.03,
        0.94,
        f"t = {float(state['time_s']):.0f} s | {state['stage']}",
        transform=ax.transAxes,
        fontsize=11.5,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", boxstyle="square,pad=0.25", alpha=0.78),
    )
    fig.tight_layout()
    return fig


def plot_final_geometry(result: dict[str, object]):
    final_time = float(result["series"]["time_s"].iloc[-1])
    return plot_longitudinal_and_cross(result, final_time)

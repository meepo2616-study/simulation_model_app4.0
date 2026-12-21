"""Journal of Hydrology-aligned scientific visualizations for the Streamlit prototype."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap

from breach_model import nearest_state, reconstruct_surface, top_width


COLORS = {
    "q": "#1F4E79",       # Deep hydrology navy
    "b": "#B83B2A",       # Muted terracotta red
    "b_top": "#D48477",   # Soft terracotta for top width
    "h": "#2A7B6F",       # Forest teal
    "axis": "#1F2933",    # Charcoal slate
    "grid": "#E2E6EA",    # Subtle print grid
    "fill": "#EAD9BA",    # Compacted embankment soil
    "bank": "#7C4D33",    # Eroded bed / wall line
    "water": "#3B82B6",   # Free water surface
    "floor": "#5C6670",   # Non-erodible floor
}


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def style_axis(ax) -> None:
    ax.set_facecolor("white")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(1.15)
        ax.spines[spine].set_color(COLORS["axis"])
    ax.grid(True, color=COLORS["grid"], lw=0.75, alpha=0.9)
    ax.tick_params(axis="both", labelsize=9.5, width=1.0, length=3.5, colors=COLORS["axis"])


def terrain_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "jh_breach_terrain",
        ["#245B6E", "#4E8D88", "#A8C39C", "#D9C38A", "#C47448", "#7E4C34"],
        N=256,
    )


def plot_process(
    result: dict[str, object],
    scenario_results: dict[str, dict[str, object]] | None = None,
):
    configure_style()
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.8), sharex=True)
    panels = [
        ("Q_m3s", "Discharge, Q (m$^3$/s)", "q", "Breach discharge"),
        ("B_m", "Breach width, B (m)", "b", "Bottom width $B_{\\mathrm{bot}}$"),
        ("hb_m", "Breach depth, $h_b$ (m)", "h", "Breach depth $h_b$"),
    ]

    if scenario_results and "low" in scenario_results and "high" in scenario_results:
        low_s = scenario_results["low"]["series"]
        high_s = scenario_results["high"]["series"]
        t_common = result["series"]["time_s"].to_numpy()
        for ax, (col, _, key, _) in zip(axes, panels):
            y_lo = np.interp(t_common, low_s["time_s"].to_numpy(), low_s[col].to_numpy())
            y_hi = np.interp(t_common, high_s["time_s"].to_numpy(), high_s[col].to_numpy())
            ax.fill_between(
                t_common,
                np.minimum(y_lo, y_hi),
                np.maximum(y_lo, y_hi),
                color=COLORS[key],
                alpha=0.16,
                linewidth=0,
                label="Low–high scenario envelope",
            )

    series = result["series"]
    for idx, (ax, (col, ylabel, key, lbl)) in enumerate(zip(axes, panels)):
        style_axis(ax)
        ax.plot(series["time_s"], series[col], color=COLORS[key], lw=2.2, label=lbl)
        if idx == 1 and "B_top_m" in series.columns:
            ax.plot(
                series["time_s"],
                series["B_top_m"],
                color=COLORS["b_top"],
                lw=1.4,
                ls="--",
                label="Top width $B_{\\mathrm{top}}$",
            )
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.8, loc="upper left")

    summary = result["summary"]
    t_max = float(series["time_s"].iloc[-1])
    x_offset = -98 if summary["Tp"] > 0.72 * t_max else 14
    axes[0].scatter([summary["Tp"]], [summary["Qp"]], s=40, color="#111111", zorder=5)
    axes[0].annotate(
        f"Qp = {summary['Qp']:.2f} m$^3$/s\nTp = {summary['Tp']:.0f} s",
        xy=(summary["Tp"], summary["Qp"]),
        xytext=(x_offset, -14),
        textcoords="offset points",
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="#BCC3C8", boxstyle="square,pad=0.28", alpha=0.94),
        arrowprops=dict(arrowstyle="-", color="#52606D", lw=0.8),
    )
    axes[-1].set_xlabel("Time from overtopping onset, t (s)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_longitudinal_and_cross(result: dict[str, object], time_s: float):
    configure_style()
    state = nearest_state(result["states"], time_s)
    x = result["x"]
    initial_z = result["initial_z"]
    z = np.asarray(state["z"], dtype=float)
    water_z = np.asarray(state["water_z"], dtype=float)
    width = float(state["width"])
    depth = float(state["depth"])
    side_slope_z = float(state["side_slope_z"])
    top_b = top_width(width, depth, side_slope_z)
    dam_h = float(result["dam_height"])
    bed_floor = float(result.get("bed_floor", 0.0))
    wl = float(state["water_level"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    style_axis(ax1)
    style_axis(ax2)

    # Panel (a): Longitudinal profile with free water surface
    ax1.fill_between(x, 0.0, z, color=COLORS["fill"], alpha=0.65, linewidth=0)
    wet = water_z > z + 0.01
    if np.any(wet):
        ax1.fill_between(x, z, water_z, where=wet, color=COLORS["water"], alpha=0.28, linewidth=0)
        ax1.plot(x, water_z, color=COLORS["water"], lw=1.6, label="Water surface $Z_s(x,t)$")
    ax1.plot(x, initial_z, color="#7A6047", lw=1.5, ls="--", label="Initial embankment")
    ax1.plot(x, z, color=COLORS["bank"], lw=2.2, label=f"Bed profile (t = {float(state['time_s']):.0f} s)")
    if bed_floor > 0.01:
        ax1.axhline(bed_floor, color=COLORS["floor"], lw=1.2, ls=":", label=f"Non-erodible floor ({bed_floor:.1f} m)")
    ax1.set_xlabel("Longitudinal distance, x (m)", fontsize=10.5)
    ax1.set_ylabel("Elevation (m)", fontsize=10.5)
    ax1.set_ylim(0.0, max(dam_h, wl) * 1.12)
    ax1.legend(frameon=False, fontsize=8.3, loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2)

    # Panel (b): Transverse trapezoidal cross-section
    half_top = max(top_b / 2.0, width / 2.0 + 0.15)
    y_ext = max(half_top * 1.32, width / 2.0 + 1.0)
    bed = max(dam_h - depth, 0.0)
    y_prof = np.array([-y_ext, -half_top, -width / 2.0, width / 2.0, half_top, y_ext])
    z_prof = np.array([dam_h, dam_h, bed, bed, dam_h, dam_h])

    # Water fill inside trapezoidal opening
    if wl > bed + 0.01:
        w_lvl = min(wl, dam_h)
        h_w = w_lvl - bed
        half_w = width / 2.0 + side_slope_z * h_w
        y_w = np.array([-half_w, -width / 2.0, width / 2.0, half_w])
        z_w = np.array([w_lvl, bed, bed, w_lvl])
        ax2.fill(y_w, z_w, color=COLORS["water"], alpha=0.28, linewidth=0)
        ax2.plot([-half_w, half_w], [w_lvl, w_lvl], color=COLORS["water"], lw=1.6)

    ax2.fill_between(y_prof, 0.0, z_prof, color=COLORS["fill"], alpha=0.65, linewidth=0)
    ax2.plot(y_prof, z_prof, color=COLORS["bank"], lw=2.2)
    if bed_floor > 0.01:
        ax2.axhline(bed_floor, color=COLORS["floor"], lw=1.1, ls=":")

    # Width and depth annotations
    width_y = bed + max(0.11 * dam_h, 0.18)
    ax2.annotate(
        "",
        xy=(-width / 2.0, width_y),
        xytext=(width / 2.0, width_y),
        arrowprops=dict(arrowstyle="<->", lw=1.15, color=COLORS["axis"]),
    )
    ax2.text(
        0.0,
        width_y + max(0.03 * dam_h, 0.05),
        f"B_bot = {width:.2f} m\n(B_top = {top_b:.2f} m)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color=COLORS["axis"],
    )
    depth_x = min(y_ext * 0.86, half_top * 0.94)
    if depth > 0.05:
        ax2.annotate(
            "",
            xy=(depth_x, bed),
            xytext=(depth_x, dam_h),
            arrowprops=dict(arrowstyle="<->", lw=1.15, color=COLORS["axis"]),
        )
        ax2.text(
            depth_x + y_ext * 0.04,
            bed + depth / 2.0,
            f"hb = {depth:.2f} m",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color=COLORS["axis"],
        )

    ax2.set_xlabel("Transverse distance, y (m)", fontsize=10.5)
    ax2.set_ylabel("Elevation (m)", fontsize=10.5)
    ax2.set_xlim(-y_ext, y_ext * 1.18)
    ax2.set_ylim(0.0, max(dam_h, wl) * 1.12)
    ax2.set_title(f"Fs = {float(state['Fs']):.2f} | z_s = {side_slope_z:.2f}", fontsize=9.5, pad=6)
    fig.tight_layout()
    return fig


def plot_3d_geometry(result: dict[str, object], time_s: float):
    configure_style()
    state = nearest_state(result["states"], time_s)
    X, Y, Z = reconstruct_surface(
        result["x"],
        result["initial_z"],
        state,
        dam_length_axial=float(result.get("dam_length_axial", 10.0)),
    )
    light = LightSource(azdeg=305, altdeg=34)
    colors = light.shade(Z, cmap=terrain_cmap(), vert_exag=0.90, blend_mode="soft", fraction=1.12)

    fig = plt.figure(figsize=(8.0, 5.2), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        X,
        Y,
        Z,
        facecolors=colors,
        rstride=1,
        cstride=1,
        linewidth=0.04,
        edgecolor=(1, 1, 1, 0.08),
        antialiased=True,
        shade=False,
    )
    ax.contour(X, Y, Z, zdir="z", offset=0.0, levels=5, colors="#3A2B24", linewidths=0.25, alpha=0.20)
    ax.view_init(elev=27, azim=38)
    ax.set_xlabel("Longitudinal x (m)", fontsize=9.8, labelpad=6)
    ax.set_ylabel("Transverse y (m)", fontsize=9.8, labelpad=6)
    ax.set_zlabel("Elevation z (m)", fontsize=9.8, labelpad=6)
    ax.set_xlim(float(np.min(X)), float(np.max(X)))
    ax.set_ylim(float(np.min(Y)), float(np.max(Y)))
    ax.set_zlim(0.0, float(result["dam_height"]) * 1.10)
    ax.set_box_aspect((1.65, 1.0, 0.62))
    ax.grid(False)
    ax.text2D(
        0.02,
        0.94,
        f"t = {float(state['time_s']):.0f} s | {state['stage']}",
        transform=ax.transAxes,
        fontsize=10.2,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="#D9DEE2", boxstyle="square,pad=0.26", alpha=0.88),
    )
    fig.tight_layout()
    return fig


def plot_final_geometry(result: dict[str, object]):
    final_time = float(result["series"]["time_s"].iloc[-1])
    return plot_longitudinal_and_cross(result, final_time)

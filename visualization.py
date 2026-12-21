"""Journal of Hydrology-aligned scientific visualizations (with Fig. 5-style 3D water surface & GIF)."""
from __future__ import annotations

import io
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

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
    "water_dark": "#0A3161",  # Centerline free-surface profile (Fig. 5)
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


def earth_cmap() -> LinearSegmentedColormap:
    """Warm monochromatic earth relief matching Figure 5."""
    return LinearSegmentedColormap.from_list(
        "jh_fig5_earth",
        ["#EFE5D4", "#DFC6A1", "#BE9062", "#96613A", "#6B3E20"],
        N=256,
    )


def water_cmap() -> LinearSegmentedColormap:
    """Translucent hydrology blue ramp matching Figure 5 free water surface."""
    return LinearSegmentedColormap.from_list(
        "jh_fig5_water",
        ["#8CC7EA", "#58A3D6", "#2B7BBA", "#1C5D99"],
        N=256,
    )


def plot_process(
    result: dict[str, object],
    scenario_results: dict[str, dict[str, object]] | None = None,
):
    configure_style()
    fig, axes = plt.subplots(3, 1, figsize=(8.4, 6.6), sharex=True)
    panels = [
        ("Q_m3s", "Discharge, Q (m³/s)", "q", "Breach discharge, Q"),
        ("B_m", "Breach width, B (m)", "b", "Bottom width, B_bot"),
        ("hb_m", "Breach depth, hb (m)", "h", "Breach depth, hb"),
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
                label="Low-high scenario envelope",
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
                label="Top width, B_top",
            )
        ax.set_ylabel(ylabel, fontsize=10.5)
        ax.legend(frameon=False, fontsize=8.8, loc="upper left")

    summary = result["summary"]
    t_max = float(series["time_s"].iloc[-1])
    x_offset = -98 if summary["Tp"] > 0.72 * t_max else 14
    axes[0].scatter([summary["Tp"]], [summary["Qp"]], s=40, color="#111111", zorder=5)
    axes[0].annotate(
        f"Qp = {summary['Qp']:.2f} m³/s\nTp = {summary['Tp']:.0f} s",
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


def plot_longitudinal_and_cross(
    result: dict[str, object],
    time_s: float,
    vertical: bool = False,
):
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

    if vertical:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 6.2))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), gridspec_kw={"width_ratios": [1.3, 1.0]})
    style_axis(ax1)
    style_axis(ax2)

    # Longitudinal profile with free water surface
    ax1.fill_between(x, 0.0, z, color=COLORS["fill"], alpha=0.72, linewidth=0)
    wet = water_z > z + 0.01
    if np.any(wet):
        ax1.fill_between(x, z, water_z, where=wet, color=COLORS["water"], alpha=0.28, linewidth=0)
        ax1.plot(x, water_z, color=COLORS["water_dark"], lw=1.65, label="Water surface Z_s(x, t)")
    ax1.plot(x, initial_z, color="#7A6047", lw=1.45, ls="--", label="Initial embankment")
    ax1.plot(x, z, color=COLORS["bank"], lw=2.1, label=f"Bed profile (t = {float(state['time_s']):.0f} s)")
    if bed_floor > 0.01:
        ax1.axhline(bed_floor, color=COLORS["floor"], lw=1.2, ls=":", label=f"Non-erodible floor ({bed_floor:.1f} m)")
    ax1.set_xlabel("Longitudinal distance, x (m)", fontsize=10.0)
    ax1.set_ylabel("Elevation (m)", fontsize=10.0)
    ax1.set_ylim(0.0, max(dam_h, wl) * 1.24)
    ax1.set_title(f"Longitudinal profile (t = {float(state['time_s']):.0f} s)", fontsize=9.8, pad=5)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=2)

    # Transverse trapezoidal cross-section
    half_top = max(top_b / 2.0, width / 2.0 + 0.15)
    y_ext = max(half_top * 1.38, width / 2.0 + 1.2)
    bed = max(dam_h - depth, 0.0)
    y_prof = np.array([-y_ext, -half_top, -width / 2.0, width / 2.0, half_top, y_ext])
    z_prof = np.array([dam_h, dam_h, bed, bed, dam_h, dam_h])

    if wl > bed + 0.01:
        w_lvl = min(wl, dam_h)
        h_w = w_lvl - bed
        half_w = width / 2.0 + side_slope_z * h_w
        y_w = np.array([-half_w, -width / 2.0, width / 2.0, half_w])
        z_w = np.array([w_lvl, bed, bed, w_lvl])
        ax2.fill(y_w, z_w, color=COLORS["water"], alpha=0.28, linewidth=0)
        ax2.plot([-half_w, half_w], [w_lvl, w_lvl], color=COLORS["water_dark"], lw=1.65)

    ax2.fill_between(y_prof, 0.0, z_prof, color=COLORS["fill"], alpha=0.72, linewidth=0)
    ax2.plot(y_prof, z_prof, color=COLORS["bank"], lw=2.1)
    if bed_floor > 0.01:
        ax2.axhline(bed_floor, color=COLORS["floor"], lw=1.1, ls=":")

    width_y = bed + max(0.12 * dam_h, 0.20)
    ax2.annotate(
        "",
        xy=(-width / 2.0, width_y),
        xytext=(width / 2.0, width_y),
        arrowprops=dict(arrowstyle="<->", lw=1.15, color=COLORS["axis"]),
    )
    ax2.text(
        0.0,
        width_y + max(0.035 * dam_h, 0.06),
        f"B_bot = {width:.2f} m\n(B_top = {top_b:.2f} m)",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=COLORS["axis"],
    )
    depth_x = min(y_ext * 0.88, half_top + max(0.06 * y_ext, 0.25))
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
            fontsize=8.6,
            fontweight="bold",
            color=COLORS["axis"],
        )

    ax2.set_xlabel("Transverse distance, y (m)", fontsize=10.0)
    ax2.set_ylabel("Elevation (m)", fontsize=10.0)
    ax2.set_xlim(-y_ext, y_ext * 1.18)
    ax2.set_ylim(0.0, max(dam_h, wl) * 1.18)
    ax2.set_title(f"Transverse cross-section (Fs = {float(state['Fs']):.2f}, z_s = {side_slope_z:.2f})", fontsize=9.8, pad=5)
    fig.tight_layout(pad=1.2)
    return fig


def plot_3d_geometry(
    result: dict[str, object],
    time_s: float,
    figsize: tuple[float, float] = (6.8, 5.8),
    dpi: int = 150,
    coarse: bool = False,
):
    """Figure 5-style monochromatic warm-earth 3D breach + translucent water surface & centerline."""
    configure_style()
    state = nearest_state(result["states"], time_s)
    x_full = np.asarray(result["x"], dtype=float)
    init_full = np.asarray(result["initial_z"], dtype=float)
    water_full = np.asarray(state["water_z"], dtype=float)
    dam_h = float(result["dam_height"])
    l_emb = float(result.get("dam_length_axial", 10.0))

    if coarse and len(x_full) > 48:
        stride = max(1, len(x_full) // 46)
        x = x_full[::stride]
        init_z = init_full[::stride]
        z_bed = np.asarray(state["z"], dtype=float)[::stride]
        water_z = water_full[::stride]
        state_use = dict(state, z=z_bed)
        dy_val = max(min(l_emb, max(float(state["top_width"]) * 1.35, float(state["width"]) + 4.0)) / 36.0, 0.22)
    else:
        stride = max(1, len(x_full) // 85) if len(x_full) > 90 else 1
        x = x_full[::stride]
        init_z = init_full[::stride]
        z_bed = np.asarray(state["z"], dtype=float)[::stride]
        water_z = water_full[::stride]
        state_use = dict(state, z=z_bed)
        dy_val = max(min(l_emb, max(float(state["top_width"]) * 1.35, float(state["width"]) + 4.0)) / 56.0, 0.14)

    # Fixed transverse span across animation frames (based on final top width, bounded by L_emb)
    final_top = float(result["summary"]["top_width_final"])
    y_extent = min(l_emb, max(final_top * 1.15, float(state["width"]) + 4.0, 10.0))

    X, Y, Z_soil = reconstruct_surface(x, init_z, state_use, dam_length_axial=l_emb, y_width=y_extent, dy=dy_val)

    light = LightSource(azdeg=312, altdeg=36)
    soil_rgb = light.shade(Z_soil, cmap=earth_cmap(), vert_exag=0.90, blend_mode="soft", fraction=1.05)

    # Reconstruct 3D translucent free water surface matching Figure 5
    W_grid = np.tile(water_z, (Z_soil.shape[0], 1))
    wet_mask = W_grid > (Z_soil + 0.012)
    Z_water = np.where(wet_mask, W_grid, np.nan)

    # Water color mapped by elevation (deeper upstream pool -> lighter downstream sheet)
    w_norm = np.clip(W_grid / max(dam_h, 1e-6), 0.0, 1.0)
    water_rgba = water_cmap()(w_norm)
    water_rgba[..., 3] = 0.66

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="white")
    ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    ax.set_facecolor("white")

    # Split embankment at y = 0 for clean painter's-algorithm depth occlusion (matching Figure 5):
    # back bank (y <= 0) -> water surface -> front bank (y >= 0) -> centerline water profile
    mid_j = int(np.argmin(np.abs(Y[:, 0])))

    # 1. Back half of embankment (farther from viewer at azim=40)
    ax.plot_surface(
        X[: mid_j + 1, :], Y[: mid_j + 1, :], Z_soil[: mid_j + 1, :],
        facecolors=soil_rgb[: mid_j + 1, :],
        rstride=1, cstride=1,
        linewidth=0.04, edgecolor=(0.35, 0.22, 0.12, 0.08),
        antialiased=True, shade=False, zorder=1,
    )

    # 2. Translucent free water surface inside pool, breach chute & downstream floor
    if np.any(wet_mask):
        # Back-side & upstream water wall
        y_vec = Y[:, 0]
        w_up = float(water_z[0])
        if w_up > 0.05:
            Xu = np.full((2, len(y_vec)), float(x[0]))
            Yu = np.vstack([y_vec, y_vec])
            Zu = np.vstack([np.zeros_like(y_vec), np.full_like(y_vec, w_up)])
            ax.plot_surface(Xu, Yu, Zu, color="#3A83BC", alpha=0.45, linewidth=0.0, shade=False, zorder=2)
        ax.plot_surface(
            X, Y, Z_water,
            facecolors=water_rgba,
            rstride=1, cstride=1,
            linewidth=0.0, antialiased=True, shade=False, zorder=3,
        )

    # 3. Front half of embankment (ONLY dry bank rising above water occludes water behind shoulder,
    #    keeping downstream water sheet cleanly visible across full width just like Figure 5!)
    Z_front = np.where(Z_soil[mid_j:, :] >= W_grid[mid_j:, :] - 0.015, Z_soil[mid_j:, :], np.nan)
    ax.plot_surface(
        X[mid_j:, :], Y[mid_j:, :], Z_front,
        facecolors=soil_rgb[mid_j:, :],
        rstride=1, cstride=1,
        linewidth=0.04, edgecolor=(0.35, 0.22, 0.12, 0.08),
        antialiased=True, shade=False, zorder=4,
    )

    # 4. Signature Figure 5 centerline free-surface profile (y = 0) with crisp white halo
    y0_line = np.zeros_like(x)
    z_cl = np.maximum(water_z, np.asarray(state_use["z"], dtype=float)) + 0.035
    ax.plot(x, y0_line, z_cl, color="white", lw=3.2, alpha=0.92, zorder=10)
    ax.plot(x, y0_line, z_cl, color=COLORS["water_dark"], lw=1.75, zorder=11)

    ax.view_init(elev=30, azim=40)
    ax.set_xlabel("Longitudinal (m)", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Transverse (m)", fontsize=9.5, labelpad=6)
    ax.set_zlabel("Elevation (m)", fontsize=9.5, labelpad=5)
    ax.set_xlim(float(np.min(X)), float(np.max(X)))
    ax.set_ylim(float(np.min(Y)), float(np.max(Y)))
    ax.set_zlim(0.0, max(dam_h, float(state["water_level"])) * 1.12)
    ax.set_box_aspect((1.55, 1.0, 0.58))
    ax.tick_params(labelsize=8.5, pad=2)
    ax.grid(False)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.98, 0.985, 0.99, 0.5))
        pane.set_edgecolor("#DCE1E6")

    # Compact Figure 5 header readout + legend
    ax.text2D(
        0.02, 0.97,
        f"t = {float(state['time_s']):.0f} s  |  Z_wl = {float(state['water_level']):.2f} m, "
        f"z_crest = {float(state['z_ctrl']):.2f} m, B = {float(state['width']):.2f} m",
        transform=ax.transAxes,
        fontsize=9.0, fontweight="bold", color=COLORS["axis"], va="top",
        bbox=dict(facecolor="white", edgecolor="#CBD2D9", boxstyle="square,pad=0.25", alpha=0.94),
    )
    handles = [
        Patch(facecolor="#A67247", edgecolor="#6B3E20", label="Cohesive embankment"),
        Patch(facecolor="#58A3D6", edgecolor="#2B7BBA", alpha=0.75, label="Free water surface"),
        Line2D([0], [0], color=COLORS["water_dark"], lw=2.0, label="Centerline Z_s (y = 0)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.10)
    return fig


def render_3d_gif_bytes(
    result: dict[str, object],
    n_frames: int = 25,
    duration_ms: int = 120,
    figsize: tuple[float, float] = (5.6, 4.7),
    dpi: int = 96,
) -> bytes:
    """Render a silky-smooth Figure 5-style 3D breach + water evolution GIF with a shared palette."""
    states = result["states"]
    if not states:
        raise ValueError("No geometry snapshots available for GIF animation.")
    indices = np.linspace(0, len(states) - 1, min(n_frames, len(states))).round().astype(int)
    indices = list(dict.fromkeys(indices.tolist()))

    rgb_frames: list[Image.Image] = []
    for idx in indices:
        t_val = float(states[idx]["time_s"])
        fig = plot_3d_geometry(result, t_val, figsize=figsize, dpi=dpi, coarse=True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor="white")
        plt.close(fig)
        buf.seek(0)
        rgb_frames.append(Image.open(buf).convert("RGB"))

    # Build a single shared 128-color palette from a mid-breach frame so colors never flicker
    ref_img = rgb_frames[len(rgb_frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [im.quantize(palette=ref_img, dither=Image.Dither.NONE) for im in rgb_frames]

    durations = [duration_ms] * len(frames)
    if durations:
        durations[0] = 450
        durations[-1] = 1100

    out = io.BytesIO()
    frames[0].save(
        out,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out.getvalue()


def plot_final_geometry(result: dict[str, object]):
    final_time = float(result["series"]["time_s"].iloc[-1])
    return plot_longitudinal_and_cross(result, final_time, vertical=False)

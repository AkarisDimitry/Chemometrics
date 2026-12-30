"""Generate a reproducible four-way FAPV calibration and alignment gallery."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap

from chemometrics import (
    FAPV,
    Calibration,
    generate_chromatograms,
    rmse,
    spectral_selectivity,
)

BG = "#202b3e"
PANEL = "#29384f"
TEXT = "#edf1ff"
MINT = "#a8e6cf"
BLUE = "#a9d6f5"
LILAC = "#c8b9f5"
PINK = "#f8b3d1"
PEACH = "#ffc7ac"
COLORS = [MINT, BLUE, LILAC, PEACH]
PALETTE = LinearSegmentedColormap.from_list(
    "chromatograms", [BLUE, MINT, LILAC, PINK, PEACH]
)
HEAT = LinearSegmentedColormap.from_list(
    "spectral_intensity", [PANEL, "#5a7594", LILAC, PINK, PEACH]
)


def generate(output):
    data = generate_chromatograms(
        samples=48,
        analytes=3,
        interferents=1,
        spectral_sizes=(24, 18),
        time_points=180,
        calibration_count=32,
        shift=0.06,
        warp=0.25,
        overlap=0.72,
        noise=0.0005,
        seed=42,
    )
    count = data.calibration_count
    model = FAPV(area_mode="projection", n_analytes=3, remove_interferents=True)
    model.fit(data.tensor[:count], data.spectra, data.retention_time)
    result = model.transform(data.tensor)
    areas = result.areas[:, :3]
    actual = data.concentrations[count:, :3]
    estimated = (
        Calibration()
        .fit(areas[:count], data.concentrations[:count, :3])
        .predict(areas[count:])
    )
    error = rmse(actual, estimated)
    selectivity = spectral_selectivity(data.spectra)
    raw = data.tensor.sum(axis=(1, 2))
    aligned = result.aligned.sum(axis=(1, 2))
    time = data.retention_time
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": TEXT,
            "axes.titlecolor": TEXT,
            "axes.labelcolor": TEXT,
            "xtick.color": "#b8c9dd",
            "ytick.color": "#b8c9dd",
        }
    )
    figure = plt.figure(figsize=(13.4, 8.2), facecolor=BG)
    grid = figure.add_gridspec(
        2, 3, left=0.075, right=0.96, top=0.83, bottom=0.12, wspace=0.36, hspace=0.46
    )
    raw_ax, aligned_ax, heat_ax, pure_ax, prediction_ax, center_ax = [
        figure.add_subplot(grid[i, j]) for i in range(2) for j in range(3)
    ]
    for axis in figure.axes:
        axis.set_facecolor(PANEL)
        axis.grid(alpha=0.13, color=TEXT)
        for spine in axis.spines.values():
            spine.set_color("#465a72")
    figure.text(
        0.075, 0.955, "MULTIWAY CHEMOMETRICS", fontsize=10, weight="bold", color=MINT
    )
    figure.text(
        0.075,
        0.907,
        "Restoring chromatographic alignment with FAPV",
        fontsize=22,
        weight="bold",
    )
    status = figure.text(0.96, 0.925, "", ha="right", fontsize=10, color=PEACH)
    series_colors = PALETTE(np.linspace(0.05, 0.95, len(raw)))
    for index, color in enumerate(series_colors):
        raw_ax.plot(time, raw[index], color=color, lw=1, alpha=0.43)
        aligned_ax.plot(time, aligned[index], color=color, lw=1, alpha=0.43)
    raw_selected = raw_ax.plot(time, raw[count], color=TEXT, lw=2)[0]
    aligned_selected = aligned_ax.plot(time, aligned[count], color=TEXT, lw=2)[0]
    raw_marker = raw_ax.axvline(time[0], color=PEACH, ls="--", alpha=0.8)
    aligned_marker = aligned_ax.axvline(time[0], color=PEACH, ls="--", alpha=0.8)
    raw_ax.set(
        title="Before · shifted and warped",
        xlabel="Retention coordinate",
        ylabel="Summed intensity",
    )
    aligned_ax.set(
        title="After · aligned analytes",
        xlabel="Retention coordinate",
        ylabel="Summed intensity",
    )
    heat = heat_ax.imshow(
        result.aligned[count, :, :, time.size // 2],
        origin="lower",
        cmap=HEAT,
        aspect="auto",
        vmin=0,
        vmax=np.percentile(result.aligned, 99.7),
    )
    heat_ax.set(
        title="Excitation–emission slice",
        xlabel="Emission channel",
        ylabel="Excitation channel",
    )
    colorbar = figure.colorbar(heat, ax=heat_ax, fraction=0.045, pad=0.03)
    colorbar.set_label("Intensity", color=TEXT, fontsize=9)
    colorbar.ax.tick_params(labelsize=8, colors="#b8c9dd")
    pure_lines = []
    aligned_lines = []
    for component, color in enumerate(COLORS):
        pure_lines.append(
            pure_ax.plot(
                time,
                result.estimated_profiles[count, component],
                color=color,
                ls="--",
                lw=1.4,
                alpha=0.7,
                label=f"Component {component + 1}",
            )[0]
        )
        aligned_lines.append(
            pure_ax.plot(
                time, result.aligned_profiles[count, component], color=color, lw=2.1
            )[0]
        )
    pure_ax.set(
        title="Extracted pure profiles → aligned",
        xlabel="Retention coordinate",
        ylabel="Pure profile",
        ylim=(
            0,
            max(result.estimated_profiles.max(), result.aligned_profiles.max()) * 1.07,
        ),
    )
    pure_ax.legend(
        facecolor=PANEL, edgecolor="#465a72", labelcolor=TEXT, fontsize=8, ncol=2
    )
    bounds = [0, 2.05]
    prediction_ax.plot(bounds, bounds, color=TEXT, ls="--", lw=1, alpha=0.7)
    for component, color in enumerate(COLORS[:3]):
        prediction_ax.scatter(
            actual[:, component],
            estimated[:, component],
            s=32,
            color=color,
            edgecolor="#e9eef5",
            linewidth=0.3,
            label=f"A{component + 1}: {error[component]:.4f}",
        )
    prediction_ax.set(
        title="Independent test calibration",
        xlabel="True concentration",
        ylabel="Predicted concentration",
        xlim=bounds,
        ylim=bounds,
        aspect="equal",
    )
    prediction_ax.legend(
        facecolor=PANEL,
        edgecolor="#465a72",
        labelcolor=TEXT,
        title="Analyte · RMSE",
        fontsize=8,
    )
    center_values = result.centers.T.copy()
    center_values[3, :count] = np.nan
    center_map = center_ax.imshow(
        np.ma.masked_invalid(center_values),
        aspect="auto",
        origin="lower",
        cmap=PALETTE,
        vmin=0.15,
        vmax=0.85,
        extent=(0, len(raw), 0.5, 4.5),
    )
    center_ax.axvline(count, color=TEXT, ls=":", lw=1.3)
    center_marker = center_ax.axvline(count + 0.5, color=PEACH, lw=1.4)
    center_ax.set(
        title="Fitted retention centers",
        xlabel="Sample index (calibration | test)",
        ylabel="Component",
        yticks=[1, 2, 3, 4],
    )
    cbar = figure.colorbar(center_map, ax=center_ax, fraction=0.045, pad=0.03)
    cbar.set_label("Center", color=TEXT, fontsize=9)
    cbar.ax.tick_params(labelsize=8, colors="#b8c9dd")
    figure.text(
        0.075,
        0.035,
        f"48 samples · 24 × 18 spectral channels · 180 time points · 3 analytes + 1 test interferent · dashed = extracted · solid = aligned · spectral κ = {selectivity.condition_number:.1f}",
        fontsize=9,
        color="#b8c9dd",
    )

    def update(frame):
        sample = count + frame % (len(raw) - count)
        retention = round(frame * (len(time) - 1) / 63)
        status.set_text(
            f"TEST SAMPLE {sample - count + 1:02d}  ·  RETENTION {time[retention]:.2f}"
        )
        raw_selected.set_ydata(raw[sample])
        aligned_selected.set_ydata(aligned[sample])
        for marker in [raw_marker, aligned_marker]:
            marker.set_xdata([time[retention]] * 2)
        center_marker.set_xdata([sample + 0.5] * 2)
        heat.set_data(result.aligned[sample, :, :, retention])
        for component, (before, after) in enumerate(zip(pure_lines, aligned_lines)):
            before.set_ydata(result.estimated_profiles[sample, component])
            after.set_ydata(result.aligned_profiles[sample, component])
        return [
            raw_selected,
            aligned_selected,
            raw_marker,
            aligned_marker,
            center_marker,
            heat,
            *pure_lines,
            *aligned_lines,
            status,
        ]

    output.mkdir(parents=True, exist_ok=True)
    update(31)
    figure.savefig(output / "fapv_dashboard.png", dpi=125, facecolor=BG)
    animation = FuncAnimation(figure, update, frames=64, interval=120)
    animation.save(output / "fapv_alignment.gif", writer=PillowWriter(fps=10), dpi=92)
    plt.close(figure)
    print(
        "Held-out RMSE:", error, "relative spectral residual:", result.relative_residual
    )


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent / "results")

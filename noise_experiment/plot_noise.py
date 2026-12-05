"""Render the six panels and the vector paper figure from the final CSVs."""

import argparse
from collections import defaultdict
import csv
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pymupdf

from run_noise_experiments import CSV_NAME as SENSITIVITY_CSV, RELATIVE_ERROR_THRESHOLD
from run_snr_experiments import CSV_NAME as SNR_CSV


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "outputs"
SCHEMATIC = ROOT / "assets" / "noise_modeling.pdf"
DPI = 300
PANEL_MARGIN_PT = 2.52
LABEL_PT = 18
COLORS = ["#0070c0", "#f79646", "#70ad47", "#c00000",
          "#8064a2", "#8b5a2b", "#d45fa1", "#595959"]

SENSITIVITY_PANELS = [
    ("modulator", "b_modulator_magnitude_error",
     "Modulator Magnitude Error", r"Modulator noise std. $\sigma_{\mathrm{mod}}$",
     [0, .004, .008, .012], 3),
    ("mux_theta", "c_mzi_mux_theta_error",
     r"MZI-MUX $\theta$ Error", r"MZI-MUX $\theta$ error $\delta\theta$ (rad)",
     [0, .01, .02, .03, .04], 2),
    ("phase", "d_crossbar_psi_error",
     r"Crossbar $\psi$ Error", r"Crossbar phase error $\delta\psi$ (rad)",
     [0, .005, .01, .015, .02], 3),
    ("wdm_mux", "e_wdm_mzi_mux_theta_error",
     r"WDM MZI-MUX $\theta$ Error", r"WDM MZI-MUX $\theta$ error $\delta\theta_{\mathrm{WDM}}$ (rad)",
     [0, .03, .06, .09], 2),
    ("wdm_coupler", "f_wdm_crossbar_coupler_theta_c_error",
     r"WDM Crossbar Coupler $\theta_c$ Error", r"WDM coupler error $\delta\theta_c$ (rad)",
     [0, .01, .02, .03, .04], 2),
]


def read_series(path, series_key, x_key, y_key, parse_series=str):
    curves = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            curves[parse_series(row[series_key])].append((float(row[x_key]), float(row[y_key])))
    return {key: np.array(points).T for key, points in curves.items()}


def plot_style():
    family = "Calibri"
    bold = font_manager.FontProperties(family=family, weight="bold")
    try:
        bold_font = font_manager.findfont(bold, fallback_to_default=False)
    except ValueError:
        family = "DejaVu Sans"
        bold.set_family(family)
        bold_font = font_manager.findfont(bold, fallback_to_default=False)
    # DejaVu is wider than Calibri at the same point size. Keep the paper's
    # axis positions and make room for tick labels in a font-free environment.
    scale = 1 if family == "Calibri" else .80
    return bold_font, {
        "font.family": family, "font.weight": "bold", "font.size": 30 * scale,
        "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.labelsize": 30 * scale, "axes.titlesize": 32 * scale, "axes.linewidth": 1.6,
        "xtick.labelsize": 27 * scale, "ytick.labelsize": 27 * scale,
        "legend.fontsize": 22 * scale,
        "mathtext.fontset": "custom", "mathtext.rm": f"{family}:bold",
        "mathtext.it": "STIXGeneral:italic", "mathtext.bf": "STIXGeneral:bold",
        "mathtext.cal": family, "pdf.fonttype": 42, "axes.unicode_minus": True,
    }


def style_axis(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9d9d9", linewidth=.8, linestyle=(0, (6, 4)))
    ax.tick_params(length=0, pad=5)


def plot_sensitivity(ax, metadata, x, y):
    _, _, title, xlabel, ticks, precision = metadata
    style_axis(ax)
    ax.plot(x, y, color="#0070c0", linewidth=2.3)
    ax.axhline(RELATIVE_ERROR_THRESHOLD, color="#c00000",
               linestyle=(0, (5, 3)), linewidth=1.7)
    ax.axvline(0, color="#b0b0b0", linewidth=.8, zorder=0)
    ax.text(.97, RELATIVE_ERROR_THRESHOLD, "1/128", color="#c00000",
            ha="right", va="bottom", transform=ax.get_yaxis_transform(), fontsize=plt.rcParams["ytick.labelsize"],
            bbox={"facecolor": "white", "edgecolor": "none", "pad": .5})
    limit, peak = max(x), max(y)
    ax.set(xlim=(-limit * 1.04, limit * 1.04), ylim=(-peak * .025, peak * 1.075))
    ax.set_xticks([-.2, -.1, 0, .1, .2] if limit < .25 else [-.3, -.15, 0, .15, .3])
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter(f"%.{precision}f"))
    ax.set_title(title, pad=10)
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel("Relative error", labelpad=6)


def plot_snr(ax, series):
    style_axis(ax)
    for (bits, (t, snr)), color in zip(sorted(series.items()), COLORS):
        ax.plot(t, snr, color=color, linewidth=1.9, label=f"{bits}-bit")
    ax.set_title("Overall Noise Model", pad=10)
    ax.set_xlabel("Temporal accumulation length T", labelpad=8)
    ax.set_ylabel("SNR (dB)", labelpad=6)
    ax.set(xlim=(0, 530), ylim=(18, 57), xticks=[0, 256, 512], yticks=[20, 30, 40, 50])
    ax.legend(loc="lower right", ncols=2, frameon=True,
              facecolor="white", framealpha=.95, edgecolor="#aaaaaa",
              handlelength=1.5, columnspacing=.6, labelspacing=.15, borderpad=.3)


def fit_text(fig, text, width):
    """Shrink a long text label to fit its allotted horizontal space."""
    while text.get_window_extent(fig.canvas.get_renderer()).width > width:
        text.set_fontsize(text.get_fontsize() - 1)


def place_grid_labels(fig, axes, label_size):
    """Align each row's axis labels and place (b)-(g) just to their left."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for row, letters in zip(axes, ("bcd", "efg")):
        markers = [
            fig.text(ax.get_position().x0 - .060, 0, f"({letter})",
                     fontsize=label_size, ha="left", va="bottom")
            for ax, letter in zip(row, letters)
        ]
        baseline = min(ax.xaxis.label.get_window_extent(renderer).y0 for ax in row)
        for i, (ax, marker) in enumerate(zip(row, markers)):
            left = marker.get_window_extent(renderer).x1 + 10
            right = (markers[i + 1].get_window_extent(renderer).x0 - 10
                     if i < 2 else fig.bbox.width - 14)
            label = ax.xaxis.label
            fit_text(fig, label, right - left)
            label.set_verticalalignment("bottom")
            ax.xaxis.set_label_coords((left + right) / 2 / fig.bbox.width,
                                      baseline / fig.bbox.height, transform=fig.transFigure)
            marker.set_y((baseline - 3) / fig.bbox.height)
            # The longest title must also fit with the wider portable font.
            half_panel = min(ax.bbox.x0 + ax.bbox.width / 2,
                             fig.bbox.width - ax.bbox.x0 - ax.bbox.width / 2,
                             (row[1].bbox.x0 - row[0].bbox.x0) / 2)
            fit_text(fig, ax.title, 2 * half_panel - 12)


def save_standalone(plots, directory):
    for stem, draw in plots:
        fig, ax = plt.subplots(figsize=(8, 5.15), layout="constrained")
        draw(ax)
        for ext in ("pdf", "png"):
            fig.savefig(directory / f"{stem}.{ext}", dpi=DPI, facecolor="white")
        plt.close(fig)


def save_composite(plots, directory, schematic, bold_font):
    with pymupdf.open(schematic) as diagram, pymupdf.open() as output:
        bounds = diagram[0].rect
        chart_width = bounds.width - 2 * PANEL_MARGIN_PT
        fig, axes = plt.subplots(2, 3, figsize=(18, 8.1))
        fig.subplots_adjust(left=.09, right=.97, bottom=.136, top=.912, wspace=.36, hspace=.62)
        for ax, (_, draw) in zip(axes.flat, plots):
            draw(ax)
        place_grid_labels(fig, axes, LABEL_PT * fig.get_figwidth() * 72 / chart_width)

        data = BytesIO()
        fig.savefig(data, format="pdf", facecolor="white")
        plt.close(fig)
        with pymupdf.open(stream=data.getvalue(), filetype="pdf") as charts:
            chart_height = charts[0].rect.height * chart_width / charts[0].rect.width
            page = output.new_page(width=bounds.width,
                                   height=bounds.height + chart_height + PANEL_MARGIN_PT)
            page.show_pdf_page(bounds, diagram, 0)
            page.insert_text((17.289, bounds.height - 7.902), "(a)", fontsize=LABEL_PT,
                             fontname="ae_bold", fontfile=bold_font)
            page.show_pdf_page(pymupdf.Rect(
                PANEL_MARGIN_PT, bounds.height, bounds.width - PANEL_MARGIN_PT,
                bounds.height + chart_height,
            ), charts, 0)
        output.subset_fonts()
        output.set_metadata({"title": "Noise analysis"})
        output.save(directory / "exp_NoiseAnalysis.pdf", garbage=4, deflate=True)
        page.get_pixmap(dpi=DPI, alpha=False).save(directory / "exp_NoiseAnalysis.png")


def plot(data_dir: Path, output_dir: Path, schematic: Path = SCHEMATIC) -> None:
    sensitivity = read_series(data_dir / SENSITIVITY_CSV, "experiment", "x_value", "relative_error")
    snr = read_series(data_dir / SNR_CSV, "bits", "T", "snr_total_dB", int)
    if snr.keys() != set(range(1, 9)):
        raise ValueError("Expected SNR curves for DAC bits 1-8")

    def sensitivity_drawer(metadata):
        def draw(ax):
            plot_sensitivity(ax, metadata, *sensitivity[metadata[0]])
        return draw

    plots = [(panel[1], sensitivity_drawer(panel)) for panel in SENSITIVITY_PANELS]
    plots.append(("g_overall_noise_model", lambda ax: plot_snr(ax, snr)))
    output_dir.mkdir(parents=True, exist_ok=True)
    bold_font, style = plot_style()
    with plt.rc_context(style):
        save_standalone(plots, output_dir)
        save_composite(plots, output_dir, schematic, bold_font)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_OUTPUT / "data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT / "figures")
    parser.add_argument("--schematic", type=Path, default=SCHEMATIC)
    args = parser.parse_args()
    plot(args.data_dir, args.output_dir, args.schematic)
    print(f"Figures: {args.output_dir.resolve()}")

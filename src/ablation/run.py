import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import ScaledTranslation
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "ablation.yaml"
DEFAULT_OUT = ROOT / "outputs" / "ablation"
DEFAULT_REF = ROOT / "data" / "reference" / "ablation" / "ablation_expected.csv"

SUMMARY_TEXT_SIZE = 34.0
SUMMARY_TITLE_SIZE = 36.0
FIGURE_SIZE = (20.7, 6.7)
EXPORT_PADDING_INCH = 0.04
FRAME_LINEWIDTH = 1.8


def select_font(preferred, font_dir=None):
    if font_dir:
        for path in sorted(Path(font_dir).glob("*.[ot]tf")):
            try:
                font_manager.fontManager.addfont(str(path))
            except Exception:
                pass
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    return next((name for name in preferred if name in available), "DejaVu Sans")


def pick_existing(primary, fallback):
    return primary if primary.is_file() else fallback


def read_baseline_latency(path, cfg):
    w = cfg["workload"]
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["system"] == w["baseline_system"]
                and row["model"] == w["baseline_model"]
                and int(row["batch_size"]) == int(w["batch"])
                and row["dataset"].lower() == w["baseline_dataset"].lower()
            ):
                return float(row["ttft_ms"])
    raise ValueError(f"Baseline row not found in {path}")


def read_torch_latency(path, cfg):
    w = cfg["workload"]
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (
                row["model"] == w["torch_model"]
                and int(row["batch"]) == int(w["batch"])
                and row["dataset"] == w["dataset"]
            ):
                return float(row["latency_ms"]), float(row["service_Optical_ms"])
    raise ValueError(f"TORCH row not found in {path}")


def read_naive_latency(path, cfg):
    w = cfg["workload"]
    with gzip.open(path, "rt", encoding="utf-8") as f:
        payload = json.load(f)
    case = payload["cases"][w["naive_case"]]
    return float(case["latency_ms"]), float(case["resource_totals_ms"]["Optical"])


def read_thermal_ptp(path, cfg):
    w = cfg["workload"]
    bars = json.loads(path.read_text(encoding="utf-8"))
    found = {}
    for row in bars:
        if (
            row["panel"] == w["thermal_panel"]
            and int(row["tile"]) == int(w["thermal_tile"])
            and row["model"] == w["model"]
            and int(row["batch"]) == int(w["thermal_batch_id"])
            and row["layout"] in ("hom", "2x2")
        ):
            found[row["layout"]] = float(row["ptp_K"])
    if set(found) != {"hom", "2x2"}:
        raise ValueError(f"Missing thermal hom/2x2 rows in {path}")
    return found["hom"], found["2x2"]


def read_table4_pe(path, cfg):
    ee = cfg["energy_efficiency"]
    if path is not None and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        by_arch = {row["architecture"]: float(row["system_pe_tops_per_w"]) for row in data["architecture_comparison"]}
        return by_arch["TORCH Chip"], by_arch["TORCH Tile"], str(path.relative_to(ROOT))
    return float(ee["torch_chip_pe_tops_per_w"]), float(ee["torch_tile_pe_tops_per_w"]), "configs/ablation.yaml"


def compute_ablation(cfg, baseline_csv, torch_csv, naive_trace, thermal_bars, table4_json=None):
    b200_ms = read_baseline_latency(baseline_csv, cfg)
    torch_ms, torch_opt_ms = read_torch_latency(torch_csv, cfg)
    naive_ms, naive_opt_ms = read_naive_latency(naive_trace, cfg)
    foca_ms = naive_ms - (naive_opt_ms - torch_opt_ms)

    ee = cfg["energy_efficiency"]
    b200_pe = float(ee["dgx_b200_tops"]) / float(ee["dgx_b200_power_w"])
    chip_pe, tile_pe, pe_source = read_table4_pe(table4_json, cfg)
    naive_ee = chip_pe / b200_pe
    foca_ee = tile_pe / b200_pe

    hom_k, het_k = read_thermal_ptp(thermal_bars, cfg)
    thca_ratio = het_k / hom_k

    rows = [
        {
            "method": "DGX B200 4 TB/s",
            "performance": 1.0,
            "energy_efficiency": 1.0,
            "thermal_fluctuations": None,
        },
        {
            "method": "Naïve TORCH",
            "performance": b200_ms / naive_ms,
            "energy_efficiency": naive_ee,
            "thermal_fluctuations": 1.0,
        },
        {
            "method": "+ FOCA",
            "performance": b200_ms / foca_ms,
            "energy_efficiency": foca_ee,
            "thermal_fluctuations": 1.0,
        },
        {
            "method": "+ THCA",
            "performance": b200_ms / foca_ms,
            "energy_efficiency": foca_ee,
            "thermal_fluctuations": thca_ratio,
        },
        {
            "method": "+ DOCE",
            "performance": b200_ms / torch_ms,
            "energy_efficiency": foca_ee,
            "thermal_fluctuations": thca_ratio,
        },
    ]

    for i, row in enumerate(rows):
        for key in ("performance", "energy_efficiency", "thermal_fluctuations"):
            value = row[key]
            earlier = rows[i - 1][key] if i else None
            if earlier is not None and value is not None:
                ratio = (earlier / value) if key == "thermal_fluctuations" else (value / earlier)
            else:
                ratio = None
            row[f"incremental_{key}_gain"] = ratio
            if key == "thermal_fluctuations":
                row["incremental_thermal_fluctuations_change_percent"] = (
                    (value / earlier - 1.0) * 100.0 if ratio is not None else None
                )

    provenance = {
        "baseline_csv": str(baseline_csv.relative_to(ROOT)),
        "torch_csv": str(torch_csv.relative_to(ROOT)),
        "naive_trace": str(naive_trace.relative_to(ROOT)),
        "thermal_bars": str(thermal_bars.relative_to(ROOT)),
        "b200_4tb_ms": b200_ms,
        "naive_overall_ms": naive_ms,
        "naive_opt_gemm_ms": naive_opt_ms,
        "torch_opt_gemm_ms": torch_opt_ms,
        "foca_only_overall_ms": foca_ms,
        "torch_overall_ms": torch_ms,
        "b200_pe_tops_per_w": b200_pe,
        "torch_chip_pe_tops_per_w": chip_pe,
        "torch_tile_pe_tops_per_w": tile_pe,
        "pe_source": pe_source,
        "thermal_hom_ptp_K": hom_k,
        "thermal_2x2_ptp_K": het_k,
    }
    return rows, provenance


def write_csv(path, rows):
    fields = [
        "method",
        "performance",
        "energy_efficiency",
        "thermal_fluctuations",
        "incremental_performance_gain",
        "incremental_energy_efficiency_gain",
        "incremental_thermal_fluctuations_gain",
        "incremental_thermal_fluctuations_change_percent",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row[k] is None else row[k]) for k in fields})


def verify_against_reference(rows, ref_path, tol):
    with ref_path.open(encoding="utf-8-sig", newline="") as f:
        expected = list(csv.DictReader(f))
    if len(rows) != len(expected):
        raise ValueError(f"Row count mismatch: {len(rows)} vs {len(expected)}")
    for act, exp in zip(rows, expected):
        if act["method"] != exp["method"]:
            raise ValueError(f"Method mismatch: {act['method']} vs {exp['method']}")
        for col, exp_val in exp.items():
            if col == "method":
                continue
            act_val = act[col]
            if exp_val == "" and act_val is None:
                continue
            if exp_val == "" or act_val is None:
                raise ValueError(f"{act['method']} {col}: {act_val!r} vs {exp_val!r}")
            if not math.isclose(
                float(act_val),
                float(exp_val),
                abs_tol=float(tol["absolute_tolerance"]),
                rel_tol=float(tol["relative_tolerance"]),
            ):
                raise ValueError(f"{act['method']} {col}: {act_val} != {exp_val}")
    print(f"Verified {len(rows)} ablation rows against {ref_path.relative_to(ROOT)}.", flush=True)


def plot_ablation(rows, cfg, out_dir, font_dir=None):
    plot_cfg = cfg["plot"]
    family = select_font(plot_cfg["preferred_fonts"], font_dir)
    plt.rcParams.update({
        "font.family": family, "font.weight": "bold", "font.size": 32.0,
        "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.linewidth": 0.8,
        "text.color": "#202A35", "axes.labelcolor": "#202A35",
        "xtick.color": "#202A35", "ytick.color": "#202A35",
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.65,
    })
    fig = plt.figure(figsize=FIGURE_SIZE)
    gain_decimals = int(plot_cfg["gain_decimals"])
    red = "#C62828"
    renderer = fig.canvas.get_renderer()
    label_left_inch = 0.14
    prop = font_manager.FontProperties(family=plt.rcParams["font.family"], weight="bold", size=SUMMARY_TEXT_SIZE)
    method_width = max(renderer.get_text_width_height_descent(row["method"], prop, False)[0]
                       for row in rows) / fig.dpi
    left = label_left_inch + method_width + 12 / 72
    panel_gap = 0.45
    width_scale = (20.35 - left - 2 * panel_gap) / (6.3 + 4.40 + 4.35)
    metrics = [
        ("performance", "Performance", "Higher", 6.3, 4.3, "#DCEEF1"),
        ("energy_efficiency", "Energy efficiency", "Higher", 4.40, 12.0, "#E9F0DB"),
        ("thermal_fluctuations", "Thermal fluctuations", "Lower", 4.35, 2.65, "#F2DEDD"),
    ]
    for key, title, direction, base_width, xmax, color in metrics:
        width = base_width * width_scale
        decimals = int(plot_cfg["value_decimals"][key])
        ax = fig.add_axes((left / FIGURE_SIZE[0], 0.15 / FIGURE_SIZE[1],
                           width / FIGURE_SIZE[0], 3.35 / FIGURE_SIZE[1]))
        left += width + panel_gap
        ax.set_xlim(0, xmax)
        ax.set_ylim(4.65, -0.65)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LINEWIDTH)
        ax.text(0, 1.02, f"{title}\n({direction} is better)", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=SUMMARY_TITLE_SIZE, linespacing=1.05)
        value_labels = []
        for index, row in enumerate(rows):
            value = row[key]
            if value is None:
                ax.barh(index, 1.0, height=0.57, color="white", edgecolor="#72777C",
                        hatch="///", linewidth=0.85, zorder=2)
                label_x, label = 1.0, "N/A"
            else:
                ax.barh(index, value, height=0.57, color=color, edgecolor="#505961",
                        linewidth=0.85, zorder=2)
                label_x = value
                label = "1" if abs(value - 1.0) < 1e-9 else f"{value:.{decimals}f}"
            text = ax.text(label_x, index, label, va="center", ha="left", fontsize=SUMMARY_TEXT_SIZE,
                           transform=ax.transData + ScaledTranslation(4 / 72, 0, fig.dpi_scale_trans))
            value_labels.append(text)
            if key == "performance":
                label_x_axes = -12 * fig.dpi / 72 / ax.bbox.width
                ax.text(label_x_axes, index, row["method"], transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=SUMMARY_TEXT_SIZE)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for index in range(1, len(rows)):
            gain = rows[index][f"incremental_{key}_gain"]
            if gain is None or f"{gain:.2f}" == "1.00":
                continue
            before = value_labels[index - 1].get_window_extent(renderer)
            after = value_labels[index].get_window_extent(renderer)
            gap = 8 * fig.dpi / 72
            start_x = before.x1 + gap
            end_x = after.x1 + gap
            start_center = (before.y0 + before.y1) / 2
            end_center = (after.y0 + after.y1) / 2
            horizontal_step = (end_x - start_x) / fig.dpi
            departure = 0.25 if horizontal_step > 1e-6 else 0.14
            start_y = start_center - departure * fig.dpi
            head_length, head_width = 0.4, 0.2
            tip_retreat = (3.0 / 2 * math.hypot(head_length, head_width) / head_width * fig.dpi / 72)
            if horizontal_step >= -1e-6:
                right_x = max(start_x, end_x) + 0.33 * fig.dpi
                vertices = [
                    (start_x, start_y), (right_x, start_y), (right_x, end_center),
                    (end_x - tip_retreat, end_center),
                ]
                codes = [MplPath.MOVETO] + [MplPath.CURVE4] * 3
            else:
                control_x = start_x + 0.72 * fig.dpi
                control_y = (start_y + end_center) / 2
                dx, dy = end_x - control_x, end_center - control_y
                length = math.hypot(dx, dy)
                vertices = [
                    (start_x, start_y), (control_x, control_y),
                    (end_x + tip_retreat * dx / length, end_center + tip_retreat * dy / length),
                ]
                codes = [MplPath.MOVETO] + [MplPath.CURVE3] * 2
            vertices = ax.transData.inverted().transform(vertices)
            curve = MplPath(vertices, codes)
            arrow = FancyArrowPatch(path=curve, arrowstyle="-|>",
                                    mutation_scale=16, linewidth=3.0, color=red,
                                    shrinkA=0, shrinkB=0, zorder=4)
            ax.add_patch(arrow)
            curve_right = curve.get_extents(ax.transData).x1
            caption_x, caption_y = ax.transData.inverted().transform(
                (curve_right + 6 * fig.dpi / 72, (start_center + end_center) / 2))
            if key == "thermal_fluctuations":
                change_percent = rows[index]["incremental_thermal_fluctuations_change_percent"]
                caption = f"{change_percent:.{gain_decimals}f}%".replace("-", "\u2212")
            else:
                fmt_dec = 2 if abs(gain - 1.0) < 0.095 else gain_decimals
                caption = f"{gain:.{fmt_dec}f}×"
            ax.text(caption_x, caption_y, caption, color=red,
                    ha="left", va="center", fontsize=SUMMARY_TEXT_SIZE)

    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(EXPORT_PADDING_INCH)
    fig.savefig(out_dir / "ablation_opt175b_ae.pdf", bbox_inches=bbox, pad_inches=0, facecolor="white")
    fig.savefig(out_dir / "ablation_opt175b_ae.png", dpi=int(plot_cfg["preview_dpi"]),
                bbox_inches=bbox, pad_inches=0, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--baseline-csv", type=Path)
    parser.add_argument("--torch-csv", type=Path)
    parser.add_argument("--thermal-bars", type=Path, default=ROOT / "data/reference/thermal/fluctuations/bars.json")
    parser.add_argument("--table4-json", type=Path, default=ROOT / "outputs/power_breakdown/table4_summary.json")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REF)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(out_dir / ".matplotlib")

    baseline_csv = (args.baseline_csv or pick_existing(
        ROOT / "outputs/prefill/baseline_latency.csv",
        ROOT / "data/reference/prefill/baseline_latency.csv",
    )).resolve()
    torch_csv = (args.torch_csv or pick_existing(
        ROOT / "outputs/prefill/torch_latency.csv",
        ROOT / "data/reference/prefill/torch_latency.csv",
    )).resolve()
    naive_trace = (ROOT / cfg["workload"]["naive_trace"]).resolve()
    thermal_bars = args.thermal_bars.resolve()

    rows, provenance = compute_ablation(cfg, baseline_csv, torch_csv, naive_trace, thermal_bars, args.table4_json.resolve())
    write_csv(out_dir / "ablation_opt175b.csv", rows)
    (out_dir / "ablation_summary.json").write_text(
        json.dumps({"provenance": provenance, "rows": rows}, indent=2) + "\n", encoding="utf-8"
    )
    if not args.no_verify and args.reference.is_file():
        verify_against_reference(rows, args.reference, cfg["verification"])
    plot_ablation(rows, cfg, out_dir, args.font_dir)
    print(f"Generated ablation study figure and data in {out_dir.relative_to(ROOT)}.", flush=True)


if __name__ == "__main__":
    main()

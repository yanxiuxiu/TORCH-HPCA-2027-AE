from settings import config, select_font
import csv
import math
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pymupdf

MODELS = {
    "GPT3_76B": "GPT-3 76B",
    "GPT3_175B": "OPT 175B",
    "Deepseek_V2_236B": "Deepseek V2 236B",
}
TORCH_MODELS = dict(zip(("GPT76B", "GPT175B", "DS_MHA40"), MODELS))
SYSTEMS = {
    "dgx_h100_2x8": "DGX H100",
    "dgx_b200_1x8": "DGX B200",
    "wafer_b200_8": "2.5D B200",
    "wafer_lightening_16": "2.5D LT16",
    "dgx_b200_4tb": "B200 4TBps",
    "overlap_trace": "TORCH",
}
DATASETS = {"code": "Code", "conv": "Conv"}
PARTS = (
    ("electrical_gemm_ms", "Electrical GEMM", "#71bbd4"),
    ("electrical_nonlinear_ms", "Electrical nonlinear", "#357798"),
    ("optical_gemm_ms", "Optical GEMM", "#85beab"),
    ("comm_exposed_ms", "Comm. (exposed)", "#f5ae70"),
    ("hbm_exposed_ms", "Memory (exposed)", "#e7cc6b"),
)
FIELDS = tuple(p[0] for p in PARTS)
SPEED_COLOR = "#c00000"
LATENCY_BASELINE = "dgx_h100_2x8"
TORCH = "overlap_trace"
LT16 = "wafer_lightening_16"
STEM = "overall_performance_ae"


def check_close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1.1e-6):
        raise ValueError(f"{label}: {actual:.12g} != {expected:.12g}")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def case_key(row):
    return row["model"], row["dataset"], int(row["batch_size"]), row["system"]


def lt16_parts(baseline):

    sys.dont_write_bytecode = True
    from hpca27.generate_baseline_traces import BAR_FIELDS, build_case, load_systems

    systems = load_systems()
    plan_csv = config()["baseline"]["plans"]
    if len(plan_csv) != 60 or {case_key(r) for r in plan_csv} != set(baseline):
        raise ValueError("Baseline configurations and exported rows differ")
    split = {}
    for plan in plan_csv:
        key = case_key(plan)
        if key[-1] != LT16:
            continue
        schedule, _, bar, exposure, _, allocation, meta = build_case(plan, systems, config()["baseline"]["collective_chunks"])
        packed = baseline[key]
        check_close(meta["trace_total_ms"], float(packed["ttft_ms"]), key)
        for field in BAR_FIELDS:
            check_close(bar[field], float(packed[field]), (key, field))

        if int(plan["pp"]) != 1 or any(allocation.values()):
            raise ValueError(f"{key} cannot be split with the PP=1 mapping")
        segments = dict(
            electrical_gemm_ms=exposure["electrical"] / 1e6,
            electrical_nonlinear_ms=exposure["vector"] / 1e6,
            optical_gemm_ms=bar["compute_optical_ms"],
            comm_exposed_ms=bar["comm_exposed_ms"] + exposure["transfer"] / 1e6,
            hbm_exposed_ms=bar["hbm_exposed_ms"],
        )
        check_close(sum(segments.values()), schedule.cursor / 1e6, key)
        split[key] = segments | {"die_transfer_exposed_ms": exposure["transfer"] / 1e6}
    if len(split) != 12:
        raise ValueError("Expected 12 LT16 traces")
    return split


def compare(old_path, baseline_path, torch_path):
    old = {case_key(r): r for r in read_csv(old_path)}
    baseline = {case_key(r): r for r in read_csv(baseline_path)}
    torch = {}
    for row in read_csv(torch_path):
        key = (TORCH_MODELS[row["model"]], {"Code": "code", "Conversation": "conv"}[row["dataset"]],
               int(row["batch"]), TORCH)
        torch[key] = row
    expected = {(m, d, b, s) for m in MODELS for d in DATASETS for b in (16, 128) for s in SYSTEMS}
    if set(old) != expected or len(baseline) != 60 or len(torch) != 12 or (set(baseline) | set(torch)) != expected:
        raise ValueError("Expected the same 72 cases in the old and new data")
    lt16 = lt16_parts(baseline)
    records = []
    for model in MODELS:
        for dataset in DATASETS:
            for batch in (16, 128):
                group = model, dataset, batch
                old_h100 = float(old[group + (LATENCY_BASELINE,)]["ttft_ms"])
                new_h100 = float(baseline[group + (LATENCY_BASELINE,)]["ttft_ms"])
                for system in SYSTEMS:
                    key = group + (system,)
                    prev, nxt = old[key], (torch if system == TORCH else baseline)[key]
                    old_ttft = float(prev["ttft_ms"])
                    old_parts = {field: float(prev[field]) for field in FIELDS}
                    check_close(sum(old_parts.values()), old_ttft, (key, "old"))
                    die_transfer = ""
                    if system == TORCH:
                        new_ttft = float(nxt["latency_ms"])
                        new_parts = {field: float(nxt[field]) for field in FIELDS}
                        source, source_case = torch_path.name, nxt["source_case"]
                    else:
                        new_ttft = float(nxt["ttft_ms"])
                        source, source_case = baseline_path.name, nxt["plan"]
                        if system == LT16:
                            new_parts = {field: lt16[key][field] for field in FIELDS}
                            die_transfer = lt16[key]["die_transfer_exposed_ms"]
                        else:
                            lead = ("compute_gpu_linear_ms", "compute_gpu_nonlinear_ms", "compute_optical_ms")
                            new_parts = {field: float(nxt[name]) for field, name in zip(FIELDS, lead + FIELDS[3:])}
                            check_close(float(nxt["compute_electronic_exposed_ms"]), 0, key)
                    check_close(sum(new_parts.values()), new_ttft, (key, "new"))
                    if not all(v >= 0 for v in new_parts.values()):
                        raise ValueError(f"Negative new bar segment in {key}")
                    old_total, new_total = old_ttft / old_h100, new_ttft / new_h100
                    records.append(dict(
                        model=MODELS[model], dataset=DATASETS[dataset], batch=batch, system=SYSTEMS[system], system_id=system,
                        old_ttft_ms=old_ttft, new_ttft_ms=new_ttft, ttft_change_pct=100 * (new_ttft / old_ttft - 1),
                        old_normalized_ttft=old_total, new_normalized_ttft=new_total,
                        normalized_ttft_change_pct=100 * (new_total / old_total - 1),
                        old_speedup_vs_h100=1 / old_total, new_speedup_vs_h100=1 / new_total,
                        **{"old_" + k: v for k, v in old_parts.items()}, **{"new_" + k: v for k, v in new_parts.items()},
                        new_lt16_die_transfer_in_comm_ms=die_transfer, new_source=source, new_source_case=source_case,
                    ))
    return records


def chart(records, width, height, font_dir, target):
    family = select_font(font_dir)
    mpl.rcParams.update({
        "font.family": family, "font.weight": "bold", "font.size": 30,
        "axes.labelweight": "bold", "axes.linewidth": 2.5, "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })

    left, y_base, plot_w, plot_h = 85.56375, 228.72, 2074, 180
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes((left / width, y_base / height, plot_w / width, plot_h / height))
    perf = ax.twinx()
    ax.set(xlim=(-.5, 82.5), ylim=(0, 1.2), yticks=np.arange(0, 1.21, .2))
    perf.set(ylim=(0, 6), yticks=np.arange(7))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.set_ylabel("Latency", fontsize=32, labelpad=10)
    perf.set_ylabel("Speedup", fontsize=32, rotation=270, labelpad=36)
    ax.tick_params(axis="y", length=0, pad=9, labelsize=30)
    perf.tick_params(axis="y", length=0, pad=10, labelsize=30)
    ax.tick_params(axis="x", length=0, pad=5, labelsize=24)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9d9d9", linewidth=.8, linestyle=(0, (6, 4)))
    for spine in perf.spines.values():
        spine.set_visible(False)
    x0, x1 = 883.928497856024, 936.4031966259034
    y0, y1 = y_base - 163, y_base + plot_h - 2
    ax.add_patch(Rectangle((x0 / width, y0 / height), (x1 - x0) / width, (y1 - y0) / height,
                           transform=fig.transFigure, facecolor="#cfe3f3", lw=0, clip_on=False, zorder=.1))
    ticks, tick_labels, bars, annotations = [], [], [], []
    system_count = len(SYSTEMS)
    assert len(records) == 12 * system_count
    groups = [records[i:i + system_count] for i in range(0, len(records), system_count)]
    for g, group in enumerate(groups):
        x = 7 * g + np.arange(system_count)
        bottom = np.zeros(system_count)
        h100_ms = group[0]["new_ttft_ms"]
        for field, _, color in PARTS:
            heights = np.array([row["new_" + field] / h100_ms for row in group])
            container = ax.bar(x, heights, bottom=bottom, width=.82,
                               color=color, edgecolor="black", linewidth=2.2, zorder=3)
            bars.extend(zip(container.patches, heights))
            bottom += heights
        np.testing.assert_allclose(bottom, [row["new_normalized_ttft"] for row in group], atol=1e-9, rtol=0)
        speed = [r["new_speedup_vs_h100"] for r in group]
        perf.plot(x, speed, color=SPEED_COLOR, linewidth=3.25, marker="o", markersize=13,
                  markerfacecolor="white", markeredgewidth=3.25, zorder=4)
        label_y = min(5.6, max(speed[-1] + .95, 5 * np.max(bottom[1:5]) + .7))
        annotations.append(perf.annotate(
            f"{speed[-1]:.2f}x", xy=(x[-1], speed[-1]), xytext=(x[-1] - .55, label_y),
            ha="right", va="center", color=SPEED_COLOR, fontsize=30, fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=SPEED_COLOR, linewidth=1.2, shrinkA=1, shrinkB=9), zorder=5))
        ax.text(7 * g + 2.5, -142 / plot_h, f"B={group[0]['batch']}",
                transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=30)
        ticks.extend(x)
        tick_labels.extend(SYSTEMS.values())
    ax.set_xticks(ticks, tick_labels, rotation=90, ha="center", va="top")
    for i in range(6):
        ax.text(14 * i + 6, -174 / plot_h, groups[2 * i][0]["dataset"],
                transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=30)
    for i in range(3):
        ax.text(28 * i + 13, -212 / plot_h, groups[4 * i][0]["model"],
                transform=ax.get_xaxis_transform(), ha="center", va="center", fontsize=30)
    for i, x in enumerate([-.5] + [7*g - 1 for g in range(1, 12)] + [82.5]):
        depth = 228 if i % 4 == 0 else (188 if i % 2 == 0 else 154)
        ax.plot([x, x], [0, -depth / plot_h], transform=ax.get_xaxis_transform(),
                color="black", linewidth=2.5, clip_on=False, solid_capstyle="butt")
    handles = [Patch(facecolor=color, edgecolor="black", linewidth=2, label=label) for _, label, color in PARTS]
    handles.append(Line2D([], [], color=SPEED_COLOR, linewidth=3.25, marker="o", markersize=13,
                          markerfacecolor="white", markeredgewidth=3.25, label="Speedup"))
    ax.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(.5, 1.003),
              borderaxespad=0, frameon=False, fontsize=30, handlelength=1.4,
              handletextpad=.4, columnspacing=1.25)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    plot_bbox = perf.get_window_extent(renderer)
    for tag in annotations:
        box = plt.Text.get_window_extent(tag, renderer)
        overflow = box.y1 - (plot_bbox.y1 - 2)
        if overflow > 0:
            x, y = perf.transData.transform(tag.get_position())
            tag.set_position(perf.transData.inverted().transform((x, y-overflow)))
    fig.canvas.draw()
    for tag in annotations:
        box = plt.Text.get_window_extent(tag, renderer)
        assert plot_bbox.x0 <= box.x0 < box.x1 <= plot_bbox.x1 and box.y1 <= plot_bbox.y1
        assert not any(box.overlaps(p.get_window_extent(renderer)) for p, v in bars if v > 0), tag.get_text()
    if len(bars) != 360:
        raise ValueError("Expected 72 bars with 5 segments per bar")
    fig.savefig(target, format="pdf")
    plt.close(fig)


def locate_upper(page, doc):
    wrappers = []
    for xr, name, owner, bbox in page.get_xobjects():
        rect = pymupdf.Rect(bbox)
        if name == "fzFrm0" and owner and abs(rect.width - page.rect.width) < .05:
            if rect.height < .52 * page.rect.height and rect.y1 > page.rect.height - .01:
                wrappers.append((xr, rect))
    if len(wrappers) != 1 or doc.xref_stream(wrappers[0][0]) != b"/fullpage Do":
        raise ValueError("The overall performance template upper vector Form was not found")
    return wrappers[0]


def refresh(template, records, font_dir, out):
    with pymupdf.open(template) as doc:
        if len(doc) != 1:
            raise ValueError("Use the paper's standalone overall performance PDF")
        page = doc[0]
        wrapper, refbox = locate_upper(page, doc)
        bounds = pymupdf.Rect(0, 0, refbox.width, refbox.height)
        from io import BytesIO
        buffer = BytesIO()
        chart(records, bounds.width, bounds.height, font_dir, buffer)
        with pymupdf.open(stream=buffer.getvalue(), filetype="pdf") as new:
            contents = "[ " + " ".join(f"{i} 0 R" for i in page.get_contents()) + " ]"
            imported = page.show_pdf_page(bounds, new, 0, keep_proportion=False)


            doc.xref_set_key(wrapper, "Resources", f"<< /XObject << /fullpage {imported} 0 R >> >>")
            doc.xref_set_key(page.xref, "Contents", contents)
            doc.save(out / (STEM + ".pdf"), garbage=4, deflate=True)
    with pymupdf.open(out / (STEM + ".pdf")) as revised, pymupdf.open(template) as original:
        page, old = revised[0], original[0]
        assert page.rect == old.rect and not page.get_images()
        seam = pymupdf.Rect(0, 461, page.rect.width, page.rect.height)
        zoom = pymupdf.Matrix(1.5, 1.5)
        assert page.get_pixmap(matrix=zoom, clip=seam).samples == old.get_pixmap(matrix=zoom, clip=seam).samples
        names = Counter(s for s in page.get_text().splitlines() if s.endswith("x"))
        labels = Counter(f"{r['new_speedup_vs_h100']:.2f}x" for r in records if r["system_id"] == TORCH)
        assert names == labels, (names, labels)
        text = page.get_text()
        assert text.count("B=16") == text.count("B=128") == 6
        assert text.count("(a)") == text.count("(b)") == 1
        assert text.count("Time within layer (ms)") == 1
        page.get_pixmap(dpi=config()["plot"]["overall_performance_preview_dpi"]).save(out / (STEM + ".png"))
        points = [page.rect.width, page.rect.height]
    return dict(page_points=points, lower_raster_matches=True,
                has_embedded_raster=False, annotated_torch_speedup_count=sum(labels.values()))


def summarize(records, qa):
    group = lambda r: (r["model"], r["dataset"], r["batch"])
    speed = {}
    for v in ("old", "new"):
        torch = {group(r): r[f"{v}_ttft_ms"] for r in records if r["system_id"] == TORCH}
        table = [(r, r[f"{v}_ttft_ms"] / torch[group(r)]) for r in records if r["system_id"] != TORCH]
        peak = max(table, key=lambda pair: pair[1])
        speed[v] = {
            "arithmetic_average_torch_speedup_by_baseline": {
                label: mean(s for r, s in table if r["system"] == label)
                for key, label in SYSTEMS.items() if key != TORCH
            },
            "arithmetic_average_torch_speedup_dense": mean(s for r, s in table if not r["model"].startswith("Deepseek")),
            "arithmetic_average_torch_speedup_moe": mean(s for r, s in table if r["model"].startswith("Deepseek")),
            "peak_torch_speedup": dict(case=list(group(peak[0])) + [peak[0]["system"]], speedup=peak[1]),
        }
    exceptions = [dict(case=list(group(r)) + [r["system"]], ttft_change_pct=r["ttft_change_pct"],
                       normalized_ttft_change_pct=r["normalized_ttft_change_pct"])
                  for r in records if abs(r["normalized_ttft_change_pct"]) > 5]
    return dict(case_groups=12, bars=len(records), plot_qa=qa, speedup=speed, normalized_changes_over_5_pct=exceptions)

from settings import config, select_font
import csv
import json
import gzip
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch, FancyArrowPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from matplotlib.transforms import ScaledTranslation

HERE = Path(__file__).resolve().parent
DOMAINS = [
    "Optical", "Electrical", "Vector", "Mesh-Optical", "Mesh-Electrical",
    "HBM-Weight", "HBM-KV",
]
LABELS = [
    "Opt. GEMM", "Elec. GEMM", "Elec. nonlinear",
    "Comm: Opt. GEMM", "Comm: Elec. GEMM",
    "HBM weight read", "HBM KV write",
]
COLORS = ["#2868BB", "#EDBE38", "#CB5E9D", "#4CBEBB", "#267A82", "#6BBB82", "#EB974E"]
ROW_PITCH = 1.4
RESOURCE_Y = [index * ROW_PITCH for index in range(7)]
RESOURCE_HEIGHT = 1.15
OVERALL_Y = 7 * ROW_PITCH
OVERALL_HEIGHT = RESOURCE_HEIGHT
TEXT_SIZE = 32.0
TITLE_SIZE = 34.0
SUMMARY_TEXT_SIZE = 34.0
SUMMARY_TITLE_SIZE = 36.0
FIGURE_SIZE = (20.7, 6.7)
COLUMN_WIDTHS = (6.5, 9.1)
EXPORT_PADDING_INCH = 0.04
FRAME_LINEWIDTH = 1.8
ARROW_LINEWIDTH = 3.0
ARROW_HEAD_SCALE = 11.0

ARROW_STYLE = "-|>,head_length=0.5,head_width=0.14"

def priority_breakdown(payload, case):

    spans = [
        (payload["domains"][e[0]], float(e[3]), float(e[4]))
        for e in case["events"] if e[4] > e[3]
    ]
    assert all(domain in DOMAINS for domain, _, _ in spans)
    points = sorted({0.0, *[time for _, start, end in spans for time in (start, end)]})
    totals = dict.fromkeys(DOMAINS + ["Idle"], 0.0)
    for start, end in zip(points, points[1:]):
        middle = (start + end) / 2.0
        active = {domain for domain, a, b in spans if a <= middle < b}
        chosen = next((domain for domain in DOMAINS if domain in active), "Idle")
        totals[chosen] += end - start
    assert abs(sum(totals.values()) - points[-1]) < 1e-9
    assert abs(points[-1] - case["latency_ms"]) < 2e-6
    assert totals["Idle"] < 1e-9, "New idle time must be represented explicitly."
    return {domain: totals[domain] for domain in DOMAINS}


def reduction_arrow(ax, comparison, y, xmax, overall=False):

    y_arrow = y + ROW_PITCH / 2
    before, after = comparison["naive_ms"], comparison["torch_ms"]
    color = "#28604E"
    ax.annotate("", xy=(after, y_arrow), xytext=(before, y_arrow),
                arrowprops={"arrowstyle": ARROW_STYLE, "color": color, "linewidth": ARROW_LINEWIDTH,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": ARROW_HEAD_SCALE},
                zorder=5)
    ax.plot([before, before], [y_arrow - 0.075, y_arrow + 0.075],
            color=color, linewidth=2.2, zorder=5)
    between_pt = (before-after) / xmax * ax.get_position().width * ax.figure.get_figwidth() * 72
    offset_pt = max(1.5, text_width_pt(ax, f"{after:.1f}")+12-between_pt)
    ax.text(before, y,
            f"\u2212{comparison['reduction_percent']:.1f}%", color=color,
            va="center", ha="left", fontsize=TEXT_SIZE, fontweight="bold", zorder=5,
            transform=ax.transData + ScaledTranslation(offset_pt / 72, 0, ax.figure.dpi_scale_trans))


def prepare_exposed(data):

    for values in data["panels"]:
        regions = {}
        for domain in DOMAINS:
            total = values["resource_service_ms"][domain]
            exposed = values["overall_attribution_ms"][domain]

            assert 0 <= exposed <= total + 5e-6, (domain, exposed, total)
            start = max(0.0, total - exposed)
            regions[domain] = {"start_ms": start, "end_ms": total,
                               "width_ms": total - start, "attributed_ms": exposed}
        values["exposed_regions"] = regions

    exposed_reductions = []
    for row in sorted({p["row"] for p in data["panels"]}):
        naive, torch = [p for p in data["panels"] if p["row"] == row]
        domain = "Mesh-Optical"

        if any(r["row"] == row and r["domain"] == domain for r in data["reductions"]):
            continue
        before = naive["overall_attribution_ms"][domain]
        after = torch["overall_attribution_ms"][domain]
        if before - after > max(5e-6, before * 1e-9):
            exposed_reductions.append({
                "row": row, "display_model": naive["display_model"], "domain": domain,
                "naive_exposed_ms": before, "torch_exposed_ms": after,
                "reduction_percent": 100 * (before - after) / before,
                "naive_region_start_ms": naive["exposed_regions"][domain]["start_ms"],
                "torch_region_start_ms": torch["exposed_regions"][domain]["start_ms"],
                "label_anchor_ms": max(naive["resource_service_ms"][domain],
                                       torch["resource_service_ms"][domain]),
            })
    data["exposed_reductions"] = exposed_reductions
    data["exposed_rule"] = (
        "Hatch every Overall stack segment and an equal-duration right-aligned region of its "
        "resource bar. Exposed means existing optical-first priority attribution, not an "
        "independent causal bottleneck measurement. Right alignment is a visual convention, "
        "not the actual chronological location. Only <=5e-6 ms endpoint-rounding excess is clipped."
    )
    data["reduction_rule"] = (
        "On TORCH, use a total-duration reduction arrow first. If the optical-operator mesh "
        "has no total-duration reduction, show its exposed-duration reduction instead. "
        "Each percentage uses the corresponding Naive duration as denominator."
    )


def hatch_bar(ax, y, left, width, height):
    if width > 1e-10:
        ax.barh(y, width, left=left, height=height, facecolor="none",
                edgecolor="#172B42", hatch="///", linewidth=0,
                alpha=0.62, zorder=3.5)


def text_width_pt(ax, text, fontsize=TEXT_SIZE):

    renderer = ax.figure.canvas.get_renderer()
    prop = font_manager.FontProperties(family=plt.rcParams["font.family"], weight="bold", size=fontsize)
    width, _, _ = renderer.get_text_width_height_descent(text, prop, ismath=False)
    return width * 72 / ax.figure.dpi


def exposed_arrow(ax, comparison, y, xmax):

    start = comparison["naive_region_start_ms"]
    end = comparison["torch_region_start_ms"]
    y_arrow = y + ROW_PITCH / 2
    color = "#7D3E84"
    ax.annotate("", xy=(end, y_arrow), xytext=(start, y_arrow),
                arrowprops={"arrowstyle": ARROW_STYLE, "color": color, "linewidth": ARROW_LINEWIDTH,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": ARROW_HEAD_SCALE}, zorder=5)
    ax.plot([start, start], [y_arrow - 0.065, y_arrow + 0.065],
            color=color, linewidth=2.2, zorder=5)
    ax.plot([end, end], [y + RESOURCE_HEIGHT / 2, y_arrow],
            color=color, linewidth=2.0, zorder=5)

    total_label = f"{comparison['label_anchor_ms']:.1f}"
    offset_pt = 4 + text_width_pt(ax, total_label) + 9
    ax.text(comparison["label_anchor_ms"], y,
            f"Exposed \u2212{comparison['reduction_percent']:.1f}%", color=color,
            va="center", ha="left", fontsize=TEXT_SIZE, fontweight="bold", zorder=5,
            transform=ax.transData + ScaledTranslation(offset_pt / 72, 0, ax.figure.dpi_scale_trans))


def panel(ax, data, letter, reductions, exposed_reductions=None):
    xmax = data["xmax_ms"]
    service = [data["resource_service_ms"][d] for d in DOMAINS]
    components = [data["overall_attribution_ms"][d] for d in DOMAINS]
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MultipleLocator(data["tick_step_ms"] * 2))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="x", color="#E6E9ED", linewidth=0.7)
    ax.barh(RESOURCE_Y, service, height=RESOURCE_HEIGHT, color=COLORS, zorder=3)
    exposed_view = exposed_reductions is not None
    if exposed_view:
        for y, domain in zip(RESOURCE_Y, DOMAINS):
            region = data["exposed_regions"][domain]
            hatch_bar(ax, y, region["start_ms"], region["width_ms"], RESOURCE_HEIGHT)
    for y, domain, value in zip(RESOURCE_Y, DOMAINS, service):
        ax.text(value, y, f"{value:.1f}", ha="left", va="center", fontsize=TEXT_SIZE,
                transform=ax.transData + ScaledTranslation(4 / 72, 0, ax.figure.dpi_scale_trans))

    overall_y = OVERALL_Y
    ax.axhline(overall_y - ROW_PITCH / 2, color="#C9CED5", linewidth=0.85)
    ax.axhspan(overall_y - ROW_PITCH / 2, overall_y + 1.1, color="#F3F5F8", zorder=0)
    left = 0.0
    for index, (value, color) in enumerate(zip(components, COLORS)):
        if value > 1e-10:
            ax.barh(overall_y, value, left=left, height=OVERALL_HEIGHT, color=color,
                    edgecolor="white", linewidth=0.65, zorder=3)
            if exposed_view:
                hatch_bar(ax, overall_y, left, value, OVERALL_HEIGHT)
            label = f"{value:.1f}"
            segment_width_pt = value / xmax * ax.get_position().width * ax.figure.get_figwidth() * 72
            required_hbm_label = (data["row"] == 1 and data["column"] == 1
                                  and DOMAINS[index] == "HBM-Weight")

            if segment_width_pt >= text_width_pt(ax, label) + 4 or required_hbm_label:
                text_color = "white" if index in (0, 2, 4) else "#17212B"
                annotation = ax.text(left + value / 2, overall_y, label,
                                     color=text_color, ha="center", va="center", fontsize=TEXT_SIZE, zorder=4)
                if required_hbm_label:
                    annotation.set_gid("overall-hbm-weight-e")
        left += value
    ax.text(left, overall_y, f"{data['overall_latency_ms']:.1f}",
            va="center", ha="left", fontsize=TEXT_SIZE, fontweight="bold",
            transform=ax.transData + ScaledTranslation(4 / 72, 0, ax.figure.dpi_scale_trans))

    if data["mode"] == "TORCH":
        for comparison in reductions:
            if comparison["row"] != data["row"]:
                continue
            overall = comparison["domain"] == "Overall"
            y = overall_y if overall else RESOURCE_Y[DOMAINS.index(comparison["domain"])]
            reduction_arrow(ax, comparison, y, xmax, overall)
        if exposed_view:
            for comparison in exposed_reductions:
                if comparison["row"] == data["row"]:
                    exposed_arrow(ax, comparison, RESOURCE_Y[DOMAINS.index(comparison["domain"])], xmax)

    ax.set_yticks(RESOURCE_Y + [overall_y], LABELS + ["Overall"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(overall_y + 1.3, -2.2)
    ax.set_xlim(0, xmax)
    ax.tick_params(axis="y", length=0, labelsize=TEXT_SIZE, pad=9,
                   labelleft=data["column"] == 0)
    ax.tick_params(axis="x", labelsize=TEXT_SIZE, length=3, color="#747D88")
    if data["row"] == 1:
        ax.set_xlabel("Time (ms)", fontsize=TEXT_SIZE, labelpad=4)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#A5ADB6")
    if data["column"] == 0:

        renderer = ax.figure.canvas.get_renderer()
        labels = ax.get_yticklabels()
        for label in labels:
            label.set_ha("right")
            label.set_x(0.0)
        label_left = min(label.get_window_extent(renderer).x0 for label in labels)
        letter_x = (label_left - ax.bbox.x0) / ax.bbox.width
    else:
        letter_x = -0.68 / (ax.figure.get_figwidth() * ax.get_position().width)
    panel_letter = ax.text(letter_x, 0.992,
            f"({letter})",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=TITLE_SIZE, fontweight="bold", clip_on=False)
    panel_letter.set_gid(f"panel-{letter}-label")
    display_mode = "Naïve" if data["mode"] == "Naive" else data["mode"]
    ax.text(0.0, 0.992, f"{data['display_model']}  |  {display_mode}",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=TITLE_SIZE, fontweight="bold", clip_on=False)




def build(ae_csv, inputs, reference):
    setup = config()["execution"]
    with ae_csv.open(newline="", encoding="utf-8-sig") as source:
        rows = [r for r in csv.DictReader(source)
                if (int(r["batch"]), r["dataset"]) == (setup["batch"], setup["dataset"])]
    data = dict(batch_size=setup["batch"], dataset=setup["dataset"],
                prompt_length=setup["sequence_length"], units="ms", panels=[],
                previous_torch=[], reductions=[],
                naive_provenance="Original paper-matched Naive traces; the new prefill model supplies TORCH only.")
    for panel_row, model in enumerate(setup["models"]):
        [row] = [r for r in rows if r["model"] == model["id"]]
        assert row["scope"] == "aggregate_operator_template"
        input_path = inputs / model["naive_trace"]
        with gzip.open(input_path, "rt", encoding="utf-8") as source:
            payload = json.load(source)
        key = model["naive_case"]
        case = payload["cases"][key]
        assert (case["dataset"], case["sequence"], case["method"], case["hbm_aggregate_only"]) == (
            setup["dataset"], setup["sequence_length"], "m1", False)
        previous = json.loads((reference / model["original"]).read_text(encoding="utf-8"))
        assert previous["row"] == panel_row
        naive = dict(previous, column=0, mode="Naive", source_file=input_path.name, source_case=key,
                     resource_service_ms={d: case["resource_totals_ms"][d] for d in DOMAINS},
                     overall_attribution_ms=priority_breakdown(payload, case),
                     overall_latency_ms=case["latency_ms"])
        torch = dict(previous, source_file=row["source_file"], source_case=row["source_case"],
                     resource_service_ms={d: float(row[f"service_{d}_ms"]) for d in DOMAINS},
                     overall_attribution_ms={d: float(row[f"exposed_{d}_ms"]) for d in DOMAINS},
                     overall_latency_ms=float(row["latency_ms"]))
        assert abs(torch["overall_latency_ms"] - float(row["source_latency_ms"])) < 1e-6
        data["panels"].extend([naive, torch])
        data["previous_torch"].append(previous)
        for domain in DOMAINS + ["Overall"]:
            a, b = (p["overall_latency_ms"] if domain == "Overall" else p["resource_service_ms"][domain]
                    for p in (naive, torch))
            if a - b > 1e-5:
                data["reductions"].append(dict(row=panel_row, domain=domain, naive_ms=a, torch_ms=b,
                                               reduction_percent=100*(a-b)/a))
    prepare_exposed(data)
    return data


def write_comparison(data,destination):
    rows=[]
    for i,old in enumerate(data["previous_torch"]):
        naive,new=data["panels"][2*i:2*i+2]
        for group in ("resource_service_ms","overall_attribution_ms","overall_latency_ms"):
            for d in DOMAINS if group!="overall_latency_ms" else ["Overall"]:
                n,a,b=(p[group] if d=="Overall" else p[group][d] for p in (naive,old,new))
                rows.append([old["display_model"],group,d,n,a,b,b-a,
                             100*(b-a)/a if a else None,100*(1-a/n) if n else None,
                             100*(1-b/n) if n else None])
    with destination.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f)
        writer.writerow(("model","metric","category","naive_ms_unchanged","old_torch_ms",
                         "ae_torch_ms","ae_minus_old_ms","ae_minus_old_pct",
                         "old_reduction_vs_naive_pct","ae_reduction_vs_naive_pct"))
        writer.writerows(rows)


def save(fig, out, filename):
    fig.canvas.draw()
    bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(EXPORT_PADDING_INCH)
    fig.savefig(out / (filename + ".pdf"), bbox_inches=bbox, pad_inches=0, facecolor="white")
    fig.savefig(out / (filename + ".png"), dpi=config()["plot"]["execution_time_preview_dpi"], bbox_inches=bbox, pad_inches=0, facecolor="white")
    plt.close(fig)


def render(data, out, font_dir=None):
    family = select_font(font_dir)
    plt.rcParams.update({
        "font.family": family, "font.weight": "bold", "font.size": TEXT_SIZE,
        "axes.labelweight": "bold", "axes.titleweight": "bold", "axes.linewidth": 0.8,
        "text.color": "#202A35", "axes.labelcolor": "#202A35",
        "xtick.color": "#202A35", "ytick.color": "#202A35",
        "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.65,
    })
    exec_width, exec_height = 21.0, 12.57
    fig = plt.figure(figsize=(exec_width, exec_height))
    axes = {}
    for p, letter in zip(data["panels"], "abcd", strict=True):
        row,col=p["row"],p["column"]
        left,width=(4.1,11.55)[col],COLUMN_WIDTHS[col]
        bottom=(6.40,0.89)[row]
        assert abs(sum(p["overall_attribution_ms"].values()) - p["overall_latency_ms"]) < 2e-6
        ax = fig.add_axes((left / exec_width, bottom / exec_height,
                           width / exec_width, 4.6 / exec_height))
        axes[row,col]=ax
        panel(ax, p, letter, data["reductions"], data["exposed_reductions"])
    handles = [Patch(facecolor=c, label=l) for c,l in zip(COLORS,LABELS)]
    handles.append(Patch(facecolor="white", edgecolor="#172B42", hatch="///",
                         label="Exposed time", linewidth=0.6))
    legend = fig.legend(handles=[handles[i] for i in (0,4,1,5,2,6,3,7)],
                        loc="upper center", bbox_to_anchor=(0.5, 12.48 / exec_height),
                        ncol=4, frameon=True, fancybox=False, framealpha=1.0,
                        edgecolor="black", facecolor="white", borderpad=0.25,
                        borderaxespad=0.15, labelspacing=0.3, fontsize=TEXT_SIZE,
                        handlelength=0.95, columnspacing=0.85, handletextpad=0.38)
    legend.get_frame().set_linewidth(FRAME_LINEWIDTH)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert legend.get_window_extent(renderer).y0 > max(
        x.get_window_extent(renderer).y1 for ax in fig.axes for x in ax.texts)
    assert all(axes[0,col].get_tightbbox(renderer).y0 > axes[1,col].get_tightbbox(renderer).y1
               for col in (0,1))
    for row in (0,1):
        def visible_tick_boxes(ax):
            lo, hi = ax.get_xlim()
            return [tick.get_window_extent(renderer) for tick in ax.get_xticklabels()
                    if lo <= tick.get_position()[0] <= hi]
        left, right = (visible_tick_boxes(axes[row,col]) for col in (0,1))
        assert min(box.x0 for box in right)-max(box.x1 for box in left) > 10*fig.dpi/72
    save(fig,out,"execution_time_ae")



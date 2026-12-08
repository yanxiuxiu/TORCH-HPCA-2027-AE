import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
import sys
from time import monotonic

from settings import ROOT, config, configure


REF = ROOT / "data" / "reference" / "prefill"
INPUT = ROOT / "data" / "inputs" / "prefill"
FIGURES = ROOT / "figures" / "prefill"
OUTPUT = ROOT / "outputs" / "prefill"
sys.path.extend([str(Path(__file__).resolve().parent / name) for name in ("baseline", "torch_model")])


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def matches(actual, expected, keys, columns=None):
    indexed = lambda rs: {tuple(str(r[k]) for k in keys): r for r in rs}
    a, b = indexed(actual), indexed(expected)
    if len(a) != len(actual) or len(b) != len(expected) or a.keys() != b.keys():
        raise ValueError(f"Different records for keys {keys}")
    tol = config()["verification"]
    for key, row in a.items():
        for name in columns if columns is not None else b[key]:
            x, y = row[name], b[key][name]
            if str(x if x is not None else "") == str(y if y is not None else ""):
                continue
            try:
                ok = math.isclose(float(x), float(y), abs_tol=tol["absolute_tolerance_ms"],
                                  rel_tol=tol["relative_tolerance"])
            except (TypeError, ValueError):
                ok = False
            if not ok:
                raise ValueError(f"{key}: {name}: {x!r} != {y!r}")
    print(f"Verified {len(a)} records against reference ({', '.join(keys)}).", flush=True)


def baseline_rows():
    from hpca27.generate_baseline_traces import build_case, load_systems

    settings = config()["baseline"]
    systems = load_systems()
    for plan in settings["plans"]:
        _, _, parts, _, _, _, meta = build_case(plan, systems, settings["collective_chunks"])
        yield {**{name: meta[name] for name in ("system", "model", "batch_size", "dataset", "plan")},
               "ttft_ms": meta["trace_total_ms"], **parts}


def partition(spans, domains):
    changes = defaultdict(list)
    changes[0.0] = []
    for domain, start, end in spans:
        if end > start:
            changes[start].append((domain, 1))
            changes[end].append((domain, -1))
    counts = dict.fromkeys(domains, 0)
    parts = dict.fromkeys(domains, 0.0)
    previous = 0.0
    for time, deltas in sorted(changes.items()):
        if time > previous:
            owner = next((domain for domain in domains if counts[domain]), None)
            if owner is None:
                raise ValueError(f"Unassigned time interval: {previous} to {time}")
            parts[owner] += time - previous
        for domain, delta in deltas:
            counts[domain] += delta
        previous = time
    if any(counts.values()):
        raise ValueError("Unclosed trace events")
    return previous, parts


def torch_rows(reference, out):
    from generate_batch128_eightblock_trace import EightBlockSchedule, m, ov, base
    from generate_ds_eightblock_trace import main as generate_ds
    from generate_gpt175_four_sub_trace import main as generate_opt
    from generate_gpt76_four_sub_trace import main as generate_gpt

    by_case = {(r["mode"], r["model"], r["dataset"]): r for r in reference}
    settings = config()["torch"]
    domains = m.DOMAINS

    def build(original, desc, spans):
        latency, parts = partition(spans, domains)
        if not math.isclose(latency, desc["latency_ms"], abs_tol=1e-6):
            raise ValueError("Event endpoints do not match the case latency")
        rounding = config()["verification"]["trace_attribution_rounding_ms"]
        for domain in domains:
            declared = desc["critical_parts_ms"][domain]
            if not math.isclose(parts[domain], declared, abs_tol=rounding):
                raise ValueError(f"Event attribution differs: {domain}: {parts[domain]} vs {declared}")
        return dict(original, latency_ms=latency, source_latency_ms=desc["latency_ms"],
                    electrical_gemm_ms=parts["Electrical"], electrical_nonlinear_ms=parts["Vector"],
                    optical_gemm_ms=parts["Optical"],
                    comm_exposed_ms=parts["Mesh-Optical"]+parts["Mesh-Electrical"],
                    hbm_exposed_ms=parts["HBM-Weight"]+parts["HBM-KV"],
                    **{f"exposed_{d}_ms": parts[d] for d in domains},
                    **{f"service_{d}_ms": desc["resource_totals_ms"][d] for d in domains})

    trace_dir = out / "batch16_trace"
    trace_dir.mkdir(exist_ok=True)
    for model, generator in (("GPT76B", generate_gpt), ("GPT175B", generate_opt), ("DS_MHA40", generate_ds)):
        generator(trace_dir)
        path, = (p for p in trace_dir.glob("*.json") if model.lower() in p.name.lower())
        with path.open(encoding="utf-8") as source:
            raw = json.load(source)
        for dataset, case in raw["cases"].items():
            yield build(by_case["B16", model, dataset], case,
                        ((raw["domains"][e[0]], e[3], e[4]) for e in case["events"]))
    small = m.rows_for_batch(settings["microbatch"])
    large = m.rows_for_batch(settings["batch_large"])
    policy = {"comm_mode": settings["comm_mode"], "priority": settings["priority"]}
    for original, (_, model) in ov.VARIANTS.items():
        for dataset in base.DATASETS:
            def pick(rows):
                return [r for r in rows if r.model == original and r.dataset == dataset]

            schedule = EightBlockSchedule(pick(small), pick(large), policy=policy,
                                          workspace_bytes=settings["workspace_bytes"]).run()
            yield build(by_case["B128", model, dataset], schedule.describe(),
                        ((e["domain"], round(e["start_us"]/1000, 9), round(e["end_us"]/1000, 9))
                         for e in schedule.events))


def reproduce(out, full, font_dir):
    import overall_performance
    import execution_time

    baseline_ref = read_csv(REF / "baseline_latency.csv")
    torch_ref = read_csv(REF / "torch_latency.csv")
    baseline_path = REF / "baseline_latency.csv"
    torch_path = REF / "torch_latency.csv"
    if full:
        baseline = list(baseline_rows())
        matches(baseline, baseline_ref, ("system", "model", "batch_size", "dataset"))
        baseline_path = out / "baseline_latency.csv"
        write_csv(baseline_path, baseline)
        torch = list(torch_rows(torch_ref, out))
        matches(torch, torch_ref, ("mode", "model", "dataset"))
        torch_path = out / "torch_latency.csv"
        write_csv(torch_path, torch)

    records = overall_performance.compare(REF / "overall_performance_original.csv", baseline_path, torch_path)
    matches(records, read_csv(REF / "overall_performance_expected.csv"), ("model", "dataset", "batch", "system_id"),
            [k for k in records[0] if k != "new_source"])
    figure_qa = overall_performance.refresh(FIGURES / "overall_performance_ae.pdf", records, font_dir, out)
    overall_performance.write_csv(out / "overall_performance_before_after.csv", records)
    summary = overall_performance.summarize(records, figure_qa)
    (out / "overall_performance_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")

    data = execution_time.build(torch_path, INPUT, REF)
    comparison = out / "execution_time_before_after.csv"
    execution_time.write_comparison(data, comparison)
    matches(read_csv(comparison), read_csv(REF / "execution_time_expected.csv"), ("model", "metric", "category"))
    execution_time.render(data, out, font_dir)
    print(f"Reproduced and verified overall performance and execution-time breakdown figures in {out.relative_to(ROOT)}.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "prefill.yaml")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT)
    parser.add_argument("--font-dir", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    out = args.out_dir.resolve()
    if not out.is_relative_to(OUTPUT.resolve()) or not out.is_relative_to((ROOT/"outputs").resolve()):
        parser.error("Output directory must be within outputs/prefill")
    out.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(out / ".matplotlib")
    configure(args.config)
    started = monotonic()
    reproduce(out, args.full, args.font_dir)
    print(f"Runtime: {monotonic() - started:.1f} s", flush=True)


if __name__ == "__main__":
    main()

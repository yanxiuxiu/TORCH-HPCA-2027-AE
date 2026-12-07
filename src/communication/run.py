import argparse
from collections import Counter
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import yaml

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / "data/reference/communication"
OUTPUT = ROOT / "outputs/communication"
FS_PER_US = 10**9
BYTES_PER_MB = 10**6
HARDWARE = {
    "packet": "packet_bytes",
    "buffer": "buffer_bytes_per_core",
    "linkRate": "link_bytes_per_second_per_direction",
    "sramRate": "sram_shared_bytes_per_second",
    "capacity": "sram_capacity_bytes_per_core",
    "hop": "fixed_hop_fs",
    "queuePackets": "output_queue_limit_packets",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def point_key(row):
    return row["task_id"], int(row["bytes_per_core"])


def reference_rows(cfg, mode):
    rows = read_csv(REF / f"{mode}.csv")
    keys = []
    for task, spec in cfg["tasks"].items():
        if mode == "representative_9points":
            sizes = cfg["representative_bytes_per_core"]
        else:
            scan = spec["sweep"]
            sizes = [scan["first_bytes"] + i * scan["step_bytes"] for i in range(scan["points"])]
        keys.extend((task, n) for n in sizes)
    require([point_key(r) for r in rows] == keys, f"Unexpected grid in {mode}.csv")
    for row in rows:
        task, size = point_key(row)
        ticks = int(row["completion_time_fs"])
        us = Decimal(ticks) / FS_PER_US
        require(ticks > 0 and Decimal(row["data_MB_per_core"]) * BYTES_PER_MB == size,
                f"{mode}: invalid size/time for {task} {size}")
        require(us == Decimal(row["simulation_us"]), f"{mode}: fs/us mismatch for {task} {size}")
        for param in ("packet_bytes", "buffer_bytes_per_core"):
            require(int(row[param]) == cfg["hardware"][param], f"{mode}: {param} mismatch")
        if mode == "representative_9points":
            require(us.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) == Decimal(row["reference_us"]),
                    f"{mode}: Table III Ref. rounding mismatch for {task} {size}")
        else:
            payload = size * len(cfg["tasks"][task]["paths"])
            require(int(row["total_payload_bytes"]) == payload and
                    math.isclose(float(row["effective_GBps"]), payload * 10**6 / ticks, rel_tol=1e-12),
                    f"{mode}: payload/throughput mismatch for {task} {size}")
    return rows


def make_header(cfg, path):
    hw = cfg["hardware"]
    chip_w, chip_h = map(int, hw["cores_per_chip"])
    chips_x, chips_y = map(int, hw["chips"])
    lines = [f"inline constexpr int {key} = {value};" for key, value in {
        "ChipWidth": chip_w, "ChipHeight": chip_h, "MeshWidth": chip_w * chips_x,
        "MeshHeight": chip_h * chips_y,
    }.items()]
    lines += [
        "inline constexpr int CoreCount = MeshWidth * MeshHeight;",
        f"struct ConfigDefaults {{ {' '.join(f'static constexpr Bytes {k} = {int(hw[v])}ULL;' for k, v in HARDWARE.items())} }};",
        "TaskSpec Spec(const std::string& id) {",
    ]
    for task, spec in cfg["tasks"].items():
        mapping = {"global_first_row": "true", "local_chip0": "false"}[spec["mapping"]]
        routes = json.dumps([[int(n) for n in route] for route in spec["paths"]]).replace("[", "{").replace("]", "}")
        preloads = json.dumps(list(map(int, spec["preloaded_cores"]))).replace("[", "{").replace("]", "}")
        lines.append(f"  if (id == {json.dumps(task)}) return "
                     f"{{{json.dumps(spec['name'])}, {routes}, {preloads}, {mapping}}};")
    lines.extend(['  throw std::runtime_error("unsupported task ID; use TE, GA, or RA");', "}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build(cfg, out, ns3_root):
    version = cfg["ns3_version"]
    version_file = ns3_root / "VERSION"
    include = ns3_root / "build/include"
    library = ns3_root / "build/lib" / f"libns{version}-core.so"
    require(version_file.is_file() and version_file.read_text().strip() == version and
            (include / "ns3/simulator.h").is_file() and library.is_file(),
            f"NS3_ROOT must be the source directory of a release build of ns-{version} (core)")
    make_header(cfg, out / "communication_config.h")
    binary = out / "communication-bench"
    compiler = os.environ.get("CXX", "c++")
    subprocess.run([compiler, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Wpedantic",
                    "-isystem", str(include), "-I", str(out), str(Path(__file__).with_name("communication_bench.cpp")),
                    str(library), f"-Wl,-rpath,{library.parent}", "-o", str(binary)], check=True)
    return binary


def validate_simulation(directory, cfg, row):
    task, size = point_key(row)
    spec = cfg["tasks"][task]
    width = cfg["hardware"]["cores_per_chip"][0]
    paths = spec["paths"]
    context = f"{task} {size} B/core"

    def check(condition, field):
        require(condition, f"{context}: {field}")

    def label(node):
        return f"C[{node}:0]" if spec["mapping"] == "global_first_row" else f"C[{node % width}:{node // width}]"

    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    check((summary["task_id"], summary["tensor_bytes_parameter"]) == (task, size), "task/size")
    check(summary["completion_time_fs"] == int(row["completion_time_fs"]),
          f"expected {row['completion_time_fs']} fs; measured {summary['completion_time_fs']} fs")
    check(summary["completion_definition"] == "last_destination_SRAM_write", "completion definition")
    check(summary["total_payload_bytes"] == summary["received_payload_bytes"] == size * len(paths),
          "total payload")
    check(summary["packet_bytes"] == int(row["packet_bytes"]) and
          summary["forwarding_buffer_bytes_per_core"] == int(row["buffer_bytes_per_core"]), "P/B settings")

    flows = read_csv(directory / "flows.csv")
    exact = read_csv(directory / "flow-completion-exact.csv")
    routes = read_csv(directory / "routes.csv")
    check(len(flows) == len(exact) == len(routes) == len(paths), "flow count")
    expected_links = Counter()
    for i, (flow, stamp, route, path) in enumerate(zip(flows, exact, routes, paths)):
        check(int(flow["flow"]) == int(stamp["flow"]) == int(route["flow"]) == i, "flow IDs")
        check((flow["source"], flow["destination"]) == (label(path[0]), label(path[-1])) and
              list(map(int, route["path_visual_ids"].split())) == path, "route and endpoints")
        check(int(flow["expected_bytes"]) == int(flow["received_bytes"]) == size, "per-flow payload")
        for u, v in zip(path, path[1:]):
            expected_links[label(u), label(v)] += size

    check(max(int(r["completion_fs"]) for r in exact) == summary["completion_time_fs"],
          "last destination SRAM write")
    actual_links = {(r["source"], r["destination"]): int(r["bytes"])
                    for r in read_csv(directory / "links.csv") if int(r["bytes"])}
    check(actual_links == dict(expected_links), "directed link traffic")
    hop_payload = sum(expected_links.values())
    check(summary["sram_read_bytes_total"] == summary["sram_write_bytes_total"] == hop_payload,
          "per-hop SRAM accounting")
    if task == "RA":
        check(all(len(path) == 2 for path in paths) and
              summary["peak_forwarding_reserved_bytes"] == 0, "independent one-hop RA flows")
    return summary


def simulate(binary, cfg, rows, out, dataset):
    verified = []
    for row in rows:
        task, size = point_key(row)
        directory = out / dataset / task / str(size)
        subprocess.run([str(binary), "--case", task, "--bytes", str(size), "--out", str(directory)],
                       check=True, stdout=subprocess.DEVNULL)
        result = validate_simulation(directory, cfg, row)
        measured = {**row, "completion_time_fs": result["completion_time_fs"],
                    "simulation_us": str(Decimal(result["completion_time_fs"]) / FS_PER_US)}
        if dataset == "main":
            measured["effective_GBps"] = result["effective_GBps"]
        verified.append(measured)
    return verified


def main():
    parser = argparse.ArgumentParser(description="Reproduce the Table III ns-3 communication validation.")
    parser.add_argument("--full", action="store_true", help="also simulate all 300 archived curve points")
    args = parser.parse_args()
    ns3_root = os.environ.get("NS3_ROOT")
    require(ns3_root, "Set NS3_ROOT to a built ns-3.47 source directory (see the communication provenance notes).")
    cfg = yaml.safe_load((ROOT / "configs/communication.yaml").read_text(encoding="utf-8"))
    representatives = reference_rows(cfg, "representative_9points")
    main_curve = reference_rows(cfg, "communication_300points")
    by_point = {point_key(row): row["completion_time_fs"] for row in main_curve}
    overlap = set(by_point) & {point_key(row) for row in representatives}
    require(overlap == {point_key(row) for row in representatives} - {("TE", 500000)},
            "Unexpected representative/sweep overlap")
    require(all(row["completion_time_fs"] == by_point[point_key(row)]
                for row in representatives if point_key(row) in overlap), "Representative and sweep times disagree")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=OUTPUT))
    print(f"Writing communication outputs to {out.relative_to(ROOT)}", flush=True)
    started = perf_counter()
    binary = build(cfg, out, Path(ns3_root).resolve())
    build_seconds = perf_counter() - started
    checked = simulate(binary, cfg, representatives, out, "representative")
    write_csv(out / "representative_9points.csv", checked)
    if args.full:
        write_csv(out / "communication_300points.csv", simulate(binary, cfg, main_curve, out, "main"))
    report = {
        "ns3_version_used": cfg["ns3_version"],
        "reference_ns3_version": "3.47",
        "representative_points_verified": len(checked),
        "curve_points_verified": len(main_curve) if args.full else 0,
        "exact_completion_time_match": True,
        "benchmark_build_seconds": round(build_seconds, 2),
        "total_seconds": round(perf_counter() - started, 2),
    }
    print(json.dumps(report, indent=2))
    (out / "run_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Communication verification failed: {error}") from None

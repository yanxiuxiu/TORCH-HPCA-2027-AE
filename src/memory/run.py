import argparse
import csv
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

import yaml

from analytical import peak_gbps, predict_us
from native import require, simulate


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "memory"
GOLD = ROOT / "data" / "reference" / "memory" / "table_iii.csv"
DIRECTIONS = ("write", "read")


def load_reference():
    with GOLD.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    keyed = {(r["direction"], int(r["bytes_per_core"])): r for r in rows}
    require(len(rows) == len(keyed), "Duplicate Table III reference rows")
    return keyed


def check_close(value, expected, tolerance, label):
    require(math.isclose(value, float(expected), rel_tol=0, abs_tol=tolerance),
            f"{label}: got {value}, expected {expected} (absolute tolerance {tolerance})")


def check_path(path, label):
    require(path.exists(), f"Missing {label}: {path}")
    return path


def logged(command, output, name):
    log = output / f"{name}.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=output, stdout=handle, stderr=subprocess.STDOUT)
    require(result.returncode == 0, f"{name} failed; see {log}")


def compile_ramulator(root, output, commit):
    ram_lib = check_path(root / "libramulator.so", "built Ramulator library")
    current = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    require(current == commit, f"Ramulator checkout must be at {commit}; found {current}")
    plugin = output / "calibrated_trace.so"
    logged([os.getenv("CXX", "g++"), "-std=c++20", "-O2", "-shared", "-fPIC",
            SRC / "calibrated_drain_trace.cpp", "-o", plugin,
            *[f"-I{root / include}" for include in ("src", "ext/fmt/include", "ext/yaml-cpp/include")],
            f"-L{root}", "-lramulator", f"-Wl,-rpath,{ram_lib.parent}"], output, "build_ramulator_frontend")
    return plugin


def compile_mesh(root, output, release):
    build = root / "build"
    lib = f"ns{release}-core-default"
    check_path(build / "lib" / f"lib{lib}.so", f"built ns-{release} core (default profile)")
    for direction in DIRECTIONS:
        logged([os.getenv("CXX", "g++"), "-std=c++23", "-O2", SRC / f"mesh_{direction}.cc",
                "-o", output / f"mesh_{direction}", f"-I{build / 'include'}", f"-L{build / 'lib'}",
                f"-l{lib}", f"-Wl,-rpath,{build / 'lib'}"], output, f"build_mesh_{direction}")


def mesh_result(direction, size, hbm_rate, cfg, output):
    mesh = cfg["mesh"]
    read = direction == "read"
    name = f"mesh_{direction}_{size}"
    result_file = output / f"{name}.json"
    flags = {
        "output": result_file, "rowCores": cfg["row_cores"], "bytesPerCore": size,
        "lines": 1, "frames": 1, "warmup": 0, "coldNs": mesh["extra_hbm_startup_ns"],
        "buffer": mesh["buffer_bytes"], "sramBytes": mesh["sram_bytes"], "sramGBps": mesh["sram_GBps"],
        "hopNs": mesh["hop_ns"], "linkGBps": mesh["link_GBps"],
    }
    if read:
        flags.update(axes=1, flit=mesh["chunk_bytes"], sourceGBps=hbm_rate, computeUs=0)
    else:
        flags.update(chunk=mesh["chunk_bytes"], hbmGBps=hbm_rate)
    logged([output / f"mesh_{direction}", *[f"--{key}={value}" for key, value in flags.items()]],
           output, name)
    result = json.loads(result_file.read_text())
    require(len(result["frames"]) == 1 and result["received_bytes"] == cfg["row_cores"] * size,
            f"{name}: incomplete ns-3 payload")
    return result["frames"][0]["request_to_last_core_us" if read else "request_to_last_write_us"]


def native_job(direction, size, cfg, root, plugin, output):
    result = simulate(direction, size, cfg, root, plugin)
    (output / f"native_{direction}_{size}.json").write_text(json.dumps(result, indent=2) + "\n")
    return result["native_us"], result["effective_GBps"]


def check_row(direction, size, native_us, rate, ref_us, expected, cfg):
    label = f"{direction} {size / 1e6:g} MB/core"
    torch_us = predict_us(direction, size, cfg)
    error = 100 * abs(torch_us - ref_us) / ref_us
    actual = {"torch_us": torch_us, "native_us": native_us, "effective_GBps": rate,
              "ref_us": ref_us, "error_pct": error}
    tolerance = cfg["verification"]
    limits = dict(zip(actual, (tolerance["analytical_tolerance_us"], tolerance["native_tolerance_us"],
                               tolerance["rate_tolerance_GBps"], tolerance["reference_tolerance_us"],
                               tolerance["error_tolerance_pct"])))
    for field, value in actual.items():
        check_close(value, expected[field], limits[field], f"{label} {field}")
    check_close(rate, cfg["row_cores"] * size / (1000 * native_us), limits["effective_GBps"], f"{label} rate")
    require(0 < rate <= peak_gbps(cfg["hbm"]), f"{label}: rate outside physical bounds")

    deltas = {}
    for field in ("torch_us", "ref_us", "error_pct"):
        rounded = Decimal(f"{actual[field]:.2f}")
        paper_value = Decimal(expected[f"paper_{field}"])
        limit = Decimal(str(tolerance["paper_latency_tolerance_us"])) if field != "error_pct" else 0
        require(abs(rounded - paper_value) <= limit, f"{label}: published {field} does not match archive")
        if rounded != paper_value:
            deltas[field] = {"rounded": str(rounded), "paper": str(paper_value)}
    return actual, deltas


def main():
    parser = argparse.ArgumentParser(description="Verify the eight Table III Memory cases.")
    parser.add_argument("--config", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full", action="store_true", help="Rerun Ramulator and calibrated ns-3")
    modes.add_argument("--mesh-only", action="store_true", help="Rerun ns-3 using the archived native rates")
    parser.add_argument("--ramulator-root", type=Path, help="Built checkout at the pinned commit")
    parser.add_argument("--ns3-root", type=Path, help="Built ns-3.47 source tree")
    parser.add_argument("--jobs", type=int, default=3, help="Parallel native simulations")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if (args.full or args.mesh_only) and args.ns3_root is None:
        parser.error("--full and --mesh-only require --ns3-root")
    if args.full and args.ramulator_root is None:
        parser.error("--full requires --ramulator-root")

    begin = time.monotonic()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    jobs = [(direction, size) for direction in DIRECTIONS for size in cfg["payload_bytes_per_core"]]
    gold = load_reference()
    require(set(jobs) == set(gold) and len(jobs) == len(gold), "Reference and configured case sets differ")
    for field in ("read_queue_entries", "write_queue_entries", "request_bytes"):
        require(all(cfg["hbm"][field] == int(row[field]) for row in gold.values()),
                f"{field} differs from the Table III archive")

    mode = "full" if args.full else "mesh-only" if args.mesh_only else "quick"
    output = ROOT / "outputs" / "memory" / mode
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").unlink(missing_ok=True)
    if mode != "quick":
        compile_mesh(args.ns3_root.resolve(), output, cfg["versions"]["ns3_release"])
    native = {}
    if args.full:
        root = args.ramulator_root.resolve()
        plugin = compile_ramulator(root, output, cfg["versions"]["ramulator_commit"])
        start = time.monotonic()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {(direction, size): pool.submit(native_job, direction, size, cfg, root, plugin, output)
                       for direction, size in jobs}
            native = {key: futures[key].result() for key in jobs}
        native_wall = time.monotonic() - start

    rows = []
    paper_deltas = []
    for direction, size in jobs:
        expected = gold[direction, size]
        native_us, rate = (native[direction, size] if args.full
                           else (float(expected["native_us"]), float(expected["effective_GBps"])))
        ref_us = (float(expected["ref_us"]) if mode == "quick"
                  else mesh_result(direction, size, rate, cfg, output))
        actual, deltas = check_row(direction, size, native_us, rate, ref_us, expected, cfg)
        rows.append({"direction": direction, "bytes_per_core": size, **actual})
        if deltas:
            paper_deltas.append({"direction": direction, "bytes_per_core": size, **deltas})

    with (output / "table_iii.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"mode": mode, "verified_cases": len(rows), "versions": cfg["versions"],
              "native_source": "rerun" if args.full else "archive",
              "reference_source": "archive" if mode == "quick" else "ns-3 rerun",
              "paper_display_differences": paper_deltas,
              "wall_seconds": time.monotonic() - begin}
    if args.full:
        report["native_wall_seconds"] = native_wall
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Table III Memory: verified {len(rows)} cases ({mode}, {report['wall_seconds']:.3f} s).")
    for row in paper_deltas:
        for field, values in row.items():
            if isinstance(values, dict):
                print(f"Paper display: {row['direction']} {row['bytes_per_core'] / 1e6:g} MB/core "
                      f"{field}: {values['paper']} vs {values['rounded']} rounded from archive.")


if __name__ == "__main__":
    main()

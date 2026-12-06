"""Replay the fixed-input Fig.17(c) HotSpot case, without temperature scaling."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hotspot",
        type=Path,
        default=ROOT.parent / "thermal_tools/simulation/solver/hotspot",
        help="Path to the compiled HotSpot binary (built via thermal_tools/simulation/solver)",
    )
    parser.add_argument("--inputs", type=Path, default=ROOT / "simulation/inputs",
                        help="Directory of fixed-input traces and HotSpot floorplans")
    parser.add_argument("--reference", type=Path, default=ROOT / "reference/mzm_temperature.csv",
                        help="Optional author-archived CSV for sample-by-sample comparison")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/simulation")
    args = parser.parse_args()
    hotspot = args.hotspot.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    case = ROOT / "simulation"
    inputs = args.inputs.resolve()
    if not (inputs / "workload.ptrace.gz").is_file():
        parser.error(f"Archived input is missing from {inputs}; supply --inputs (see README).")
    meta = json.loads((case / "settings.json").read_text())
    env = {k: v for k, v in os.environ.items() if not k.startswith("TORCH_")}
    env.update(meta["environment"])
    with tempfile.TemporaryDirectory(prefix="torch-fig17-") as tmp:
        wd = Path(tmp)
        shutil.copytree(inputs, wd / "inputs", ignore=shutil.ignore_patterns("*.gz"))
        shutil.copyfile(case / "wafer_hotspot.config", wd / "wafer_hotspot.config")
        with gzip.open(inputs / "workload.ptrace.gz", "rb") as src, (wd / "inputs/workload.ptrace").open("wb") as dst:
            shutil.copyfileobj(src, dst)
        (wd / "outputs").mkdir()
        with (out / "hotspot.log").open("w") as log:
            subprocess.run([str(hotspot), *meta["command"]], cwd=wd, env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        with (wd / "outputs/workload.transient").open() as f:
            idx = f.readline().split().index(meta["probe"])
            all_temperatures = np.loadtxt(f, usecols=idx)
    n = meta["steps_per_layer"]
    first, last = n * (meta["first_plot_layer"] - 1), n * meta["layer_count"]
    if all_temperatures.shape != (last,) or not np.isfinite(all_temperatures).all():
        raise ValueError(f"Invalid trace size or temperature: {all_temperatures.shape}")
    y = all_temperatures[first:last]
    t = np.arange(first + 1, last + 1) * meta["actual_dt_us"] / 1000
    output = np.column_stack((t,y))
    np.savetxt(out / "mzm_temperature.csv", output, delimiter=",", comments="",
               header="time_ms,sim_MZM_K", fmt="%.12f")
    metrics=json.loads((ROOT / "reference/metrics.json").read_text())
    np.testing.assert_allclose([y.min(),y.max(),np.ptp(y)],
                               [metrics["mzm_min_K"],metrics["mzm_max_K"],metrics["mzm_ptp_K"]],
                               rtol=0,atol=2e-5)
    print(f"{len(y)} samples; P2P = {np.ptp(y):.9f} K")
    if args.reference.is_file():
        ref=np.loadtxt(args.reference,delimiter=",",skiprows=1)
        np.testing.assert_allclose(t,ref[:,0],rtol=0,atol=1e-11)
        np.testing.assert_allclose(y,ref[:,1],rtol=0,atol=2e-5)
        print(f"Max absolute reference error = {max(abs(y-ref[:,1])):.3g} K")


if __name__ == "__main__":
    main()

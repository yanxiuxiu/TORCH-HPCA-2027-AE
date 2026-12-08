import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import eval_opt as opt
from opt_smoothing import run_scaled_worker
from tablev_device import B16_PROJECTION_STAGES

LOGS = opt.ROOT / "outputs/accuracy/logs"
REFERENCE = opt.ROOT / "data/reference/accuracy"
RECORDS = json.loads((REFERENCE / "table-v.json").read_text(encoding="utf-8"))
SELECTION = json.loads((REFERENCE / "lambada-selection.json").read_text(encoding="utf-8"))
WORKER_STAGE = {"fp16": "fp16-smooth", "ideal": "ideal", "oa": "oa", "homo": "blue", "aware": "orange"}


def worker(task, stage, rank, directory, world):
    spec = RECORDS[f"opt/{task}"]["smoothquant"][stage]
    indices = SELECTION["documents"] if task == "lambada" else None
    tasks = tuple(indices) if indices else (task,)
    run_scaled_worker(rank, world, directory, tasks, None, WORKER_STAGE[stage],
                      spec["profile"], spec["v_alpha"], device_index=0,
                      document_indices=indices, thermal_stages=B16_PROJECTION_STAGES)


def replay(task, stage):
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("OPT replay requires CUDA.")
    row = RECORDS[f"opt/{task}"]
    spec = row["smoothquant"][stage]
    destination = LOGS / row["output_files"][stage]
    if destination.exists():
        raise FileExistsError(destination)
    selected = task == "lambada"
    world = 1 if selected else 4
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = devices.split(",") if devices else list(map(str, range(torch.cuda.device_count())))
    width = min(len(visible), world)
    LOGS.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".opt-replay-", dir=LOGS) as tmp:
        for start in range(0, world, width):
            processes = []
            try:
                for index, rank in enumerate(range(start, min(start + width, world))):
                    env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible[index]}
                    argv = [sys.executable, "-B", __file__, task, stage,
                            "--worker", str(rank), str(world), tmp]
                    processes.append(subprocess.Popen(argv, env=env))
                for process in processes:
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode, process.args)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                        process.wait()

        limit = row["count"] if selected else None
        suffix = "selected64" if selected else "b16-full"
        variant = f"-{suffix}-{spec['profile']}-a{spec['v_alpha']:.2f}"
        mode = {"fp16": "fp16", "ideal": opt.METHOD2_SMOOTH}.get(stage, opt.METHOD2_SMOOTH_OA)
        metadata = {"smoothquant": spec.copy()}
        if selected:
            metadata["selection_file"] = "data/reference/accuracy/lambada-selection.json"
        opt.summarize(tmp, (task,), mode, world, limit, variant=variant,
                      allow_missing_ideal=True, metadata=metadata)
        if selected:
            suffix = f"-smoke{limit}{variant}"
            if stage in ("oa", "homo", "aware"):
                device_stage = {"oa": "oa", "homo": B16_PROJECTION_STAGES[0],
                                "aware": B16_PROJECTION_STAGES[1]}[stage]
                suffix += f"-sv-fp16-direct-{device_stage}"
            generated = LOGS / f"opt175b-{task}-{mode}{suffix}.json"
            generated.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=tuple(opt.DATA))
    parser.add_argument("stage", choices=tuple(WORKER_STAGE))
    parser.add_argument("--worker", nargs=3, metavar=("RANK", "WORLD", "DIRECTORY"))
    args = parser.parse_args()
    if args.worker:
        rank, world, directory = args.worker
        worker(args.task, args.stage, int(rank), Path(directory), int(world))
    else:
        replay(args.task, args.stage)


if __name__ == "__main__":
    main()

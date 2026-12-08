import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data/reference/accuracy"
LOGS = ROOT / "outputs/accuracy/logs"
TABLE = json.loads((REFERENCE / "table-v.json").read_text(encoding="utf-8"))
STAGES = ("fp16", "ideal", "oa", "homo", "aware")
DEVICE_STAGES = {
    "oa": "oa",
    "homo": "homo-int8-proj-oa-sv-b16-layermean",
    "aware": "aware-int8-proj-oa-sv-b16-layermean",
}
MODELS = {"llama": "Llama-2-7b-hf", "qwen": "Qwen3-30B-A3B"}


def command(script, *options):
    return [sys.executable, "-B", "src/accuracy/" + script, *options]


def display(argv):
    print(shlex.join(argv), flush=True)


def projection_commands(model, task, stage, spec):
    if stage in ("fp16", "ideal"):
        scripts = {
            "wikitext2": ("eval_ppl.py", "wikitext2", "--context", "2048", "--stride", "2048"),
            "c4-cherryq": ("c4_cherryq.py",),
            "hellaswag": ("eval_accuracy.py", "hellaswag"),
        }
        precision = spec["floating_dtype"] if stage == "fp16" else "w8a8"
        args = ["--model", "models/" + MODELS[model], "--precision", precision]
        if stage == "ideal" and model == "qwen":
            args += ["--w8a8-base", "fp16"]
        yield command(*scripts[task], *args), None
        return
    args = (model, task, "--device-stage", DEVICE_STAGES[stage])
    if task == "hellaswag":
        out = Path(spec["output_files"][stage])
        for shard in range(8):
            yield (command("eval_projection_noise.py", *args, "--shards", "8", "--shard", str(shard)),
                   out.with_suffix(f".part{shard}of8.json").name)
        yield command("eval_projection_noise.py", *args, "--shards", "8", "--merge"), None
    else:
        yield command("eval_projection_noise.py", *args), None


def run(args):
    rows = [key for key in TABLE if key.startswith(args.model + "/")]
    if args.task:
        key = args.model + "/" + args.task
        if key not in rows:
            raise SystemExit(f"Invalid model/task. Choose from {', '.join(rows)}.")
        rows = [key]
    env = os.environ.copy()
    env.pop("TABLEV_PAPER", None)
    if args.gpus:
        env["CUDA_VISIBLE_DEVICES"] = args.gpus
    for key in rows:
        model, task = key.split("/")
        spec = TABLE[key]
        for stage in args.stages:
            destination = LOGS / spec["output_files"][stage]
            if destination.is_file() and not args.dry_run:
                print(f"Existing result: {destination.name}")
                continue
            if stage in DEVICE_STAGES and model in MODELS and not args.dry_run:
                prerequisite = LOGS / spec["output_files"]["ideal"]
                if not prerequisite.is_file():
                    raise SystemExit(f"Run the ideal stage first to produce {prerequisite.name}.")
            if model == "opt":
                argv = command("replay_opt.py", task, stage)
                commands = [(argv, None)]
            else:
                commands = projection_commands(model, task, stage, spec)
            for argv, part in commands:
                if part and (LOGS / part).is_file() and not args.dry_run:
                    continue
                display(argv)
                if not args.dry_run:
                    LOGS.mkdir(parents=True, exist_ok=True)
                    subprocess.run(argv, cwd=ROOT, env=env, check=True)
            if model == "llama" and task == "wikitext2" and stage in ("fp16", "ideal"):
                mode = "fp16" if stage == "fp16" else "w8a8"
                generated = LOGS / f"llama2-7b-wikitext2-{mode}.json"
                if not args.dry_run:
                    generated.replace(destination)
            if not args.dry_run and not destination.is_file():
                raise SystemExit(f"Missing output {destination.name}.")


def table(reference):
    print("| Model/task | Scope | Metric | FP/BF16 | Ideal | O/A | Homo. | Thermal-Aware |")
    print("| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for key, row in TABLE.items():
        metric = row["metric"]
        cells = []
        for stage in STAGES:
            value = row["results"][stage] if reference else None
            path = LOGS / row["output_files"][stage]
            if not reference and path.is_file():
                value = json.loads(path.read_text(encoding="utf-8"))[metric]
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite metric in {path}")
            cells.append("—" if value is None else f"{value:.2%}" if metric.startswith("acc") else f"{value:.3f}")
        print(f"| {key} | {row['count']} {row['units']} | {metric} | " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("table", help="Show the reference values or the new run logs").add_argument(
        "--reference", action="store_true")
    replay = sub.add_parser("run", help="Execute selected cells or print the commands")
    replay.add_argument("model", choices=(*MODELS, "opt"))
    replay.add_argument("--task", help="Task key in the reference table")
    replay.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    replay.add_argument("--gpus", help="Comma-separated CUDA device IDs")
    replay.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    else:
        table(args.reference)


if __name__ == "__main__":
    main()

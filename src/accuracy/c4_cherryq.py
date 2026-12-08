import argparse
import gzip
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer

from eval_ppl import run_evaluations

ROOT = Path(__file__).resolve().parents[2]
SHARD = ROOT / "data/inputs/accuracy/c4-validation.00000-of-00008.json.gz"
EXPECTED = "1f25b6af12da84115301d4ee93ea5246c8fea5bb4a2008472794d95b917cc97f"
REVISION = "733fb5d4affaa53cbae5220a4e8dc3f78ca83aa5"
CONTEXT = 2048
BLOCKS = 256


def sample(model_path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False,
                                              local_files_only=True, padding_side="right")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0
    with gzip.open(SHARD, "rt", encoding="utf-8") as f:
        documents = [json.loads(line)["text"] for line in f]
    rng = random.Random(0)
    windows = []
    for _ in range(BLOCKS):
        while True:
            index = rng.randint(0, len(documents) - 1)
            tokens = tokenizer(documents[index], return_tensors="pt").input_ids[0]
            if len(tokens) > CONTEXT:
                break
        offset = rng.randint(0, len(tokens) - CONTEXT - 1)
        windows.append(tokens[offset:offset + CONTEXT])
    return torch.stack(windows), len(documents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("fp16", "bf16", "w8a8", "both"), default="both")
    parser.add_argument("--model", type=Path, default=ROOT / "models/Llama-2-7b-hf")
    parser.add_argument("--w8a8-base", choices=("fp16", "bf16"),
                        help="Floating-point arithmetic for W8A8 and its paired baseline.")
    args = parser.parse_args()
    if args.w8a8_base and args.precision not in ("w8a8", "both"):
        parser.error("--w8a8-base requires --precision w8a8 or both.")
    args.model = args.model.resolve()
    args.task = "c4-cherryq"
    ids, rows = sample(args.model)
    input_hash = hashlib.sha256(ids.numpy().astype("<i4").tobytes()).hexdigest()
    model = "llama" if args.model.name == "Llama-2-7b-hf" else "qwen"
    table = json.loads((ROOT / "data/reference/accuracy/table-v.json").read_text(encoding="utf-8"))
    if input_hash != table[f"{model}/c4-cherryq"]["token_windows_sha256"]:
        raise ValueError(f"Wrong C4 token windows for {args.model.name}: {input_hash}")
    shard_hash = hashlib.sha256(SHARD.read_bytes()).hexdigest()
    print(f"Selected {len(ids)} blocks, input SHA256 {input_hash}", flush=True)

    def score(model):
        reference_nll = []
        existing_loss = []
        for i, window in enumerate(ids, 1):
            batch = window.unsqueeze(0).to(model.device)
            output = model(batch, labels=batch, use_cache=False)
            existing_loss.append(output.loss.item())
            logits = output.logits[:, :-1, :].contiguous()
            ce = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)),
                                                   batch[:, 1:].reshape(-1))
            reference_nll.append(ce.float() * CONTEXT)
            if i % 32 == 0:
                print(f"{i}/{BLOCKS} blocks", flush=True)
        official_ppl = torch.exp(torch.stack(reference_nll).sum() / (BLOCKS * CONTEXT)).item()
        return dict(ppl=math.exp(math.fsum(existing_loss) / BLOCKS),
                    ppl_cherryq_formula=official_ppl, blocks=BLOCKS, rows=rows,
                    seed=0, stride=CONTEXT, context=CONTEXT, targets=BLOCKS*(CONTEXT-1),
                    input_tokens=BLOCKS*CONTEXT, input_int32le_sha256=input_hash,
                    source_shard_sha256=shard_hash,
                    protocol="CherryQ C4 random within-document windows",
                    upstream_revision=REVISION, tokenizer="slow", eval_batch_size=1)

    run_evaluations(args, shard_hash, score, save_logs=True)


if __name__ == "__main__":
    main()

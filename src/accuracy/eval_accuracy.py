import argparse
import hashlib
import math
import re
import sys

from eval_ppl import DATA_DIR, add_model_arguments, run_evaluations


HELLASWAG_SHA256 = "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"


def clean(text):
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


def prepare_choices(row, tokenizer):
    context = clean(f'{row["activity_label"]}: {row["ctx_a"]} {row["ctx_b"].capitalize()}')
    choices = [clean(ending) for ending in row["endings"]]
    prefix = tokenizer.encode(context.rstrip(), add_special_tokens=False)
    sequences = tokenizer([context + " " + s for s in choices], add_special_tokens=False).input_ids
    encoded = [prefix + s[len(prefix):] for s in sequences]
    if not prefix or any(len(s) <= len(prefix) for s in encoded) or not all(choices):
        raise ValueError(f'Invalid context/continuation for question {row["ind"]}')
    return encoded, len(prefix), [len(s) for s in choices], int(row["label"])


def score_choices(model, sequences, prefix_len, pad_id):
    import torch
    from torch.nn import functional as F

    width = max(map(len, sequences)) - 1
    inputs = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    mask = torch.zeros_like(inputs)
    for i, seq in enumerate(sequences):
        size = len(seq) - 1
        inputs[i, :size] = torch.tensor(seq[:-1])
        mask[i, :size] = 1
        targets[i, prefix_len - 1:size] = torch.tensor(seq[prefix_len:])
    logits = model(input_ids=inputs.to(model.device), attention_mask=mask.to(model.device),
                   use_cache=False).logits
    nll = F.cross_entropy(logits.float().transpose(1, 2), targets.to(model.device),
                          ignore_index=-100, reduction="none")
    scores = (-nll.sum(dim=1)).tolist()
    if not all(map(math.isfinite, scores)):
        raise ValueError("Non-finite HellaSwag score")
    return scores


def hellaswag_result(model, questions, pad_id):
    correct = normalized = 0
    for i, (seqs, prefix_len, lengths, label) in enumerate(questions, 1):
        scores = score_choices(model, seqs, prefix_len, pad_id)
        correct += max(range(4), key=scores.__getitem__) == label
        normalized += max(range(4), key=lambda j: scores[j] / lengths[j]) == label
        if i % 500 == 0:
            print(f"HellaSwag: {i}/{len(questions)} questions", file=sys.stderr, flush=True)
    return {"protocol": "0-shot validation, raw and per-character normalized loglikelihood",
            "add_bos_token": False, "questions": len(questions),
            "correct": correct, "correct_norm": normalized,
            "acc": correct / len(questions), "acc_norm": normalized / len(questions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("hellaswag",), nargs="?", default="hellaswag")
    add_model_arguments(parser)
    parser.add_argument("--limit", type=int, help="Smoke test: number of questions")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.precision is None:
        args.precision = "both" if args.model.name == "Llama-2-7b-hf" else "fp16"

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    path = DATA_DIR / "hellaswag-valid.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != HELLASWAG_SHA256:
        parser.error(f"Data checksum mismatch for {path}")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    rows = pq.read_table(path).to_pylist()
    cases = [prepare_choices(r, tok) for r in rows[:args.limit]]
    run_evaluations(args, HELLASWAG_SHA256,
                    lambda model: hellaswag_result(model, cases, tok.eos_token_id),
                    save_logs=True, smoke_suffix=f"-smoke{args.limit}" if args.limit else "")


if __name__ == "__main__":
    main()

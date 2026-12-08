import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/inputs/accuracy"
LOGS_DIR = ROOT / "outputs/accuracy/logs"
C4_SHA256 = "c6ce140dc058c96f67775256736508b130aad2484b75df195aec03b554c18880"


def add_model_arguments(parser):
    parser.add_argument("--model", type=Path, default=Path("models/Llama-2-7b-hf"))
    parser.add_argument("--precision", choices=("fp16", "bf16", "w8a8", "both"),
                        help="both runs the baseline and projection W8A8 (BF16 for Qwen3 MoE, FP16 for Llama).")


def windows(token_count, length, stride):
    if stride == length:
        for start in range(0, token_count - length + 1, length):
            yield start, start + length, start + 1
        return
    previous_stop = 1
    for start in range(0, token_count - 1, stride):
        stop = min(start + length, token_count)
        yield start, stop, previous_stop
        previous_stop = stop
        if stop == token_count:
            break


def fake_int8_rows(values):
    import torch

    x = values.float()
    peak = x.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(peak > 0, peak / 127, 1.0)
    return ((x / scale).round().clamp(-127, 127) * scale).to(values.dtype)


def apply_projection_w8a8(model):
    import torch

    kind = model.config.model_type
    if kind not in ("llama", "qwen3_moe"):
        raise ValueError(f"Unsupported W8A8 architecture: {kind}")

    def quantize_input(module, args):
        return (fake_int8_rows(args[0]), *args[1:])

    n_attn = n_mlp = 0
    with torch.no_grad():
        for block in model.model.layers:
            attn = block.self_attn
            projections = [attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj]
            n_attn += len(projections)
            experts = block.mlp.experts if hasattr(block.mlp, "experts") else (block.mlp,)
            if kind == "qwen3_moe" and len(experts) != model.config.num_experts:
                raise ValueError("Unexpected number of MoE experts")
            for expert in experts:
                projections.extend((expert.gate_proj, expert.up_proj, expert.down_proj))
                n_mlp += 3
            for proj in projections:
                proj.weight.copy_(fake_int8_rows(proj.weight))
                proj.register_forward_pre_hook(quantize_input)
    arithmetic = "BF16" if model.dtype == torch.bfloat16 else "FP16"
    return {
        "scope": "decoder attention and expert MLP projections; router unchanged" if kind == "qwen3_moe" else "decoder attention and MLP linear projections",
        "linear_layers": n_attn + n_mlp, "attention_projections": n_attn, "mlp_projections": n_mlp,
        "weights": "symmetric int8 per output channel", "inputs": "dynamic symmetric int8 per token",
        "range": [-127, 127], "arithmetic": f"dequantized {arithmetic} linear", "optical_thermal_noise": False,
    }


def run_evaluations(args, data_hash, score, *, save_logs, smoke_suffix=""):
    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise SystemExit("PyTorch cannot see a CUDA device.")
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    paired_dtype = "bf16" if config.model_type == "qwen3_moe" else "fp16"
    explicit_base = getattr(args, "w8a8_base", None)
    paired_dtype = explicit_base or paired_dtype
    base = paired_dtype if args.precision in ("w8a8", "both") else args.precision
    if base == "bf16" and not torch.cuda.is_bf16_supported():
        raise SystemExit("The selected CUDA device does not support BF16.")
    compute_dtype = torch.bfloat16 if base == "bf16" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, torch_dtype=compute_dtype
    ).to("cuda").eval()
    modes = (base, "w8a8") if args.precision == "both" else (args.precision,)
    for mode in modes:
        print(f"Running {args.task} {mode}", file=sys.stderr, flush=True)
        quantization = apply_projection_w8a8(model) if mode == "w8a8" else None
        with torch.inference_mode():
            result = score(model)
        result.update(task=args.task, run="smoke" if smoke_suffix else "full",
                      model_dir=str(args.model.resolve()), dtype=str(compute_dtype).split(".")[-1],
                      precision=mode, quantization=quantization, data_sha256=data_hash,
                      torch=str(torch.__version__), transformers=transformers.__version__,
                      gpu=torch.cuda.get_device_name())
        line = json.dumps(result, allow_nan=False, ensure_ascii=False)
        if save_logs:
            tag = "llama2-7b" if args.model.name == "Llama-2-7b-hf" else args.model.name
            mode_tag = f"w8a8-{explicit_base}" if mode == "w8a8" and explicit_base else mode
            dest = LOGS_DIR / f"{tag}-{args.task}-{mode_tag}{smoke_suffix}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=dest.parent, encoding="utf-8", delete=False) as out:
                out.write(line + "\n")
            os.replace(out.name, dest)
            print(f"Saved {dest}", file=sys.stderr, flush=True)
        print(line, flush=True)


def score_ppl(model, ids, context, stride):
    num_tokens = ids.shape[1]
    full_blocks = stride == context
    block_count, remainder = divmod(num_tokens, context)
    if num_tokens < 2:
        raise ValueError("The supplied text has too few tokens.")
    if full_blocks and not block_count:
        raise ValueError("Independent-block evaluation requires at least one full context of tokens.")
    if context > model.config.max_position_embeddings:
        raise ValueError("Context exceeds the model context limit.")
    expected_targets = block_count * (context - 1) if full_blocks else num_tokens - 1
    nlls = []
    total_targets = 0
    for start, stop, target in windows(num_tokens, context, stride):
        inputs = ids[:, start:stop].to(model.device)
        labels = inputs.clone()
        labels[:, :target - start] = -100
        count = stop - target
        loss = model(input_ids=inputs, labels=labels, use_cache=False).loss.item()
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite loss at token {target}.")
        nlls.append(loss * count)
        total_targets += count
        if full_blocks and len(nlls) % 32 == 0:
            print(f"{len(nlls)}/{block_count} blocks", file=sys.stderr, flush=True)
    if total_targets != expected_targets:
        raise RuntimeError("Target count mismatch.")
    return {
        "targets": total_targets, "context": context, "stride": stride,
        "protocol": "independent_full_blocks" if full_blocks else "sliding_window",
        "input_tokens": num_tokens, "dropped_tail_tokens": remainder if full_blocks else 0,
        "ppl": math.exp(math.fsum(nlls) / total_targets),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("wikitext2", "c4"), nargs="?", default="wikitext2")
    add_model_arguments(parser)
    parser.add_argument("--w8a8-base", choices=("fp16","bf16"),
                        help="Floating-point arithmetic for W8A8 and its paired baseline.")
    parser.add_argument("--data", type=Path, help="Override the default dataset file")
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--stride", type=int, help="Window step (WikiText-2 default 1024, C4 fixed 2048)")
    parser.add_argument("--max-tokens", type=int, help="WikiText-2 smoke-test token limit")
    parser.add_argument("--limit", type=int, help="C4 smoke-test block limit")
    args = parser.parse_args()
    if args.w8a8_base and args.precision not in ("both","w8a8"):
        parser.error("--w8a8-base requires --precision both or w8a8.")
    c4 = args.task == "c4"
    if args.precision is None:
        args.precision = "both" if c4 and args.model.name == "Llama-2-7b-hf" else "fp16"
    if args.stride is None:
        args.stride = 2048 if c4 else 1024
    if not 0 < args.stride <= args.context or args.context < 2:
        parser.error("Expected context >= 2 and 0 < stride <= context.")
    if c4 and (args.context != 2048 or args.stride != 2048 or args.max_tokens is not None):
        parser.error("The C4-new protocol uses 2048-token full blocks. Use --limit for smoke tests.")
    if args.limit is not None and (not c4 or args.limit < 1):
        parser.error("--limit requires C4 and a positive number of blocks.")
    if args.max_tokens is not None and args.max_tokens < 2:
        parser.error("Expected at least two tokens.")
    data = args.data or DATA_DIR / ("c4-en-valid-first1100.parquet" if c4 else "wikitext2-test.parquet")
    if not data.is_file() or not args.model.is_dir():
        parser.error("Check the local dataset file and model directory paths.")

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    data_hash = hashlib.sha256(data.read_bytes()).hexdigest()
    if c4 and data_hash != C4_SHA256:
        parser.error("C4 data checksum mismatch.")
    rows = pq.read_table(data, columns=["text"]).column("text").to_pylist()
    separator = " " if c4 else "\n\n"
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, use_fast=True)
    ids = tok(separator.join(rows), return_tensors="pt", add_special_tokens=True, verbose=False).input_ids
    if c4:
        blocks = min(256, ids.shape[1] // 2048, args.limit or 256)
        ids = ids[:, :blocks * 2048]
    elif args.max_tokens is not None:
        ids = ids[:, :args.max_tokens]

    def score(model):
        result = score_ppl(model, ids, args.context, args.stride)
        result.update(rows=len(rows), separator=separator)
        if c4:
            result.update(protocol="c4-new, space joined, independent full blocks", blocks=blocks,
                          input_int32le_sha256=hashlib.sha256(ids.numpy().astype("<i4", copy=False).tobytes()).hexdigest())
        return result

    limit = args.limit or args.max_tokens
    run_evaluations(args, data_hash, score, save_logs=True,
                    smoke_suffix=f"-smoke{limit}" if limit else "")


if __name__ == "__main__":
    main()

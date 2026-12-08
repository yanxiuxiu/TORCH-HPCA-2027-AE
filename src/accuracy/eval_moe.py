import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

import eval_optical_noise as optical
import eval_ppl
import task_specs


ROOT = task_specs.ROOT
MODEL = ROOT / "models/Qwen3-30B-A3B"
LOGS = ROOT / "outputs/accuracy/logs"
TASKS = ("wikitext2", "c4-cherryq")
LEAKAGE = 0.00075
READOUT = 0.001
PROFILE = "all-nominal"
SOURCE_NAMES = ("eval_ppl.py", "c4_cherryq.py", "eval_attention_int8.py", "eval_optical_noise.py")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def result_path(task, noisy):
    suffix = "oa-method2-leak0.00009375rad-read8fA" if noisy else "ideal-sv-int8"
    return LOGS / f"{MODEL.name}-{task}-w8a8-{suffix}.json"


def save(data, destination):
    LOGS.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=LOGS, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False)
            stream.write("\n")
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.link(temp, destination)
    finally:
        temp.unlink(missing_ok=True)


def tensor_to(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(tensor_to(item, device) for item in value)
    return value


def setup_model(model, noisy, stack, device_stage=None):
    cfg = model.config
    blocks = model.model.layers
    if (cfg.model_type, cfg._attn_implementation, len(blocks), cfg.num_experts,
        cfg.num_experts_per_tok, cfg.num_attention_heads, cfg.num_key_value_heads) != (
            "qwen3_moe", "sdpa", 48, 128, 8, 32, 4):
        raise ValueError("Unexpected model, MoE layout or actual attention backend")
    shards = torch.cuda.device_count() if noisy else 1
    if noisy and shards < 3:
        raise ValueError("O/A weight-derived tensors require three free 80 GiB GPUs")
    first = torch.device("cuda", 0)
    for part in (model.model.embed_tokens, model.model.rotary_emb, model.model.norm, model.lm_head):
        part.to(first)
    devices = [torch.device("cuda", i * shards // len(blocks)) for i in range(len(blocks))]
    for block, device in zip(blocks, devices):
        block.to(device)
    proj = eval_ppl.apply_projection_w8a8(model)
    if (proj["attention_projections"], proj["mlp_projections"], proj["linear_layers"]) != (192, 18432, 18624):
        raise ValueError(f"Projection coverage mismatch: {proj}")
    chips = {}
    if noisy:
        chips = {dev: optical.OpticalChip(optical.PARAMS["seed"], dev) for dev in dict.fromkeys(devices)}
        if device_stage:
            import tablev_device
            for chip in chips.values():
                tablev_device.setup_chip(chip, device_stage)
        for chip in chips.values():
            if not torch.equal(chip.gain.to(first), chips[first].gain) or not torch.equal(chip.coupler.to(first), chips[first].coupler):
                raise ValueError("Static chip sample differs across GPU partitions")
    calls = [0] * len(blocks)
    last_chip = None
    def before_layer(index, device):
        def move_inputs(layer, args, kwargs):
            nonlocal last_chip
            calls[index] += 1
            if noisy:
                chip = chips[device]
                if last_chip is not None and last_chip is not chip:
                    chip.rng.set_offset(last_chip.rng.get_offset())
                last_chip = chip
            return (tuple(tensor_to(v, device) for v in args),
                    {k: tensor_to(v, device) for k, v in kwargs.items()})
        return move_inputs
    for i, (block, device) in enumerate(zip(blocks, devices)):
        stack.callback(block.register_forward_pre_hook(before_layer(i, device), with_kwargs=True).remove)
        if noisy:
            chip = chips[device]
            att = block.self_attn
            modules = [att.q_proj, att.k_proj, att.v_proj, att.o_proj]
            for expert in block.mlp.experts:
                modules.extend((expert.gate_proj, expert.up_proj, expert.down_proj))
            roles = ["qk_proj","qk_proj","v_proj","out"] + ["up","up","down"] * len(block.mlp.experts)
            for linear, role in zip(modules, roles):
                hook = (tablev_device.projection(chip, linear, role, READOUT, LEAKAGE) if device_stage
                        else chip.linear_hook(linear, READOUT, LEAKAGE))
                stack.callback(linear.register_forward_hook(hook).remove)
    if shards > 1:
        stack.callback(model.model.norm.register_forward_pre_hook(
            lambda layer, args: (args[0].to(first),)).remove)
    return proj, calls, chips

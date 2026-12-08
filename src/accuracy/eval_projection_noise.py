import argparse
from contextlib import ExitStack
import importlib
import json
import math
import os
import statistics
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, __version__ as transformers_version

import eval_moe as moe
import eval_optical_noise as optical
import tablev_device as device_model
import task_specs as ATT

NATIVE_SDPA = F.scaled_dot_product_attention
BEST = moe.ROOT / "data/reference/accuracy/oa-parameters.json"
LABEL = "w8a8-oa-method2-sv-fp16"

def native_fp16_attention(chip, q, k, v, *args, **kwargs):
    if any(t.dtype != torch.float16 for t in (q, k, v)):
        raise ValueError("Expected FP16 attention operands")
    if chip is not None:
        groups = (k.size(-2) + optical.WAVES - 1) // optical.WAVES
        torch.randn((*q.shape[:-1], groups), device=q.device, generator=chip.rng)
    out = NATIVE_SDPA(q, k, v, *args, **kwargs)
    if chip is not None:
        chip.normal(out)
    return out


def paths(model, task, stage=None):
    if model == "qwen":
        tag, weights = moe.MODEL.name, moe.MODEL
        reference = f"{tag}-{task}-w8a8-fp16"
    else:
        tag, weights = "llama2-7b", ATT.MODEL
        reference = f"{tag}-{ATT.TASKS[task][2]}"
    label = f"w8a8-sv-fp16-direct-{stage}" if stage else LABEL
    return weights, moe.LOGS / (reference + ".json"), moe.LOGS / f"{tag}-{task}-{label}.json"


def piece(destination, shard, count):
    return destination.with_suffix(f".part{shard}of{count}.json") if count > 1 else destination


def run(model_name, task, shard, count, stage=None):
    weights, refpath, full_dest = paths(model_name, task, stage)
    dest = piece(full_dest, shard, count)
    if dest.exists():
        raise FileExistsError(dest)
    ref = json.loads(refpath.read_text())
    best = json.loads(BEST.read_text())
    if ref["run"] != "full" or ref["precision"] != "w8a8" or ref["dtype"] != "float16" or ref["quantization"]["optical_thermal_noise"]:
        raise ValueError("Expected the full projection-only FP16 Ideal")
    if (best["device_profile"], best["projection_readout_amplitude"], best["projection_leakage_amplitude"]) != (moe.PROFILE, moe.READOUT, moe.LEAKAGE):
        raise ValueError("Noise settings differ from the selected prior run")
    module_name, options, _ = ATT.TASKS[task]
    module = importlib.import_module(module_name)
    metric = "acc_norm" if task == "hellaswag" else "ppl"

    def evaluate(args, data_hash, score, **kwargs):
        if data_hash != ref["data_sha256"] or not best["noise"]:
            raise ValueError("Reference data or noise record mismatch")
        model = AutoModelForCausalLM.from_pretrained(weights, torch_dtype=torch.float16,
            use_safetensors=True, local_files_only=True, attn_implementation="sdpa").eval()
        with ExitStack() as stack, torch.inference_mode(), optical.profile_parameters(moe.PROFILE):
            if dict(optical.PARAMS) != best["params"]:
                raise ValueError("Device parameters differ from the selected Llama record")
            if model_name == "qwen":
                projections, layer_calls, chips = moe.setup_model(model, True, stack, stage)
            else:
                model.to("cuda")
                projections = moe.eval_ppl.apply_projection_w8a8(model)
                chip = optical.OpticalChip(optical.PARAMS["seed"], model.device)
                chips = {model.device: chip}
                if stage:
                    device_model.setup_chip(chip, stage)
                for block in model.model.layers:
                    a, m = block.self_attn, block.mlp
                    for linear, role in zip((a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj),
                                            ("qk_proj","qk_proj","v_proj","out","up","up","down")):
                        hook = (device_model.projection(chip, linear, role, moe.READOUT, moe.LEAKAGE)
                                if stage else chip.linear_hook(linear, moe.READOUT, moe.LEAKAGE))
                        stack.callback(linear.register_forward_hook(hook).remove)
            if any(projections.get(k) != v for k, v in ref["quantization"].items()):
                raise ValueError(f"Projection quantizer changed from {ref['quantization']} to {projections}")
            calls = 0
            def native_attention(q, k, v, *args, **kw):
                nonlocal calls
                if q.device not in chips:
                    raise ValueError("Unexpected attention operands")
                calls += 1
                if stage:
                    return device_model.attention(NATIVE_SDPA, chips[q.device], moe.READOUT, moe.LEAKAGE,
                                                  q, k, v, *args, **kw)
                return native_fp16_attention(chips[q.device], q, k, v, *args, **kw)
            if task == "hellaswag":
                scorer = module.hellaswag_result
                def part(model, cases, pad_id):
                    return optical.hellaswag_part(scorer, chip, model, cases, pad_id, shard, count)
                stack.enter_context(patch.object(module, "hellaswag_result", part))
            stack.enter_context(patch.object(F, "scaled_dot_product_attention", native_attention))
            print("SCORING",model_name,task, "shard",shard,count,flush=True)
            if stage and task != "hellaswag" and "TABLEV_PAPER" in os.environ:
                target = float(os.environ["TABLEV_PAPER"])
                losses = []
                check_each_block = stage in device_model.B16_PROJECTION_STAGES
                if check_each_block and ref["context"] != ref["stride"]:
                    raise ValueError("Each monitored PPL block must contain the same number of targets")
                def partial_ppl(_, inputs, output):
                    loss = getattr(output,"loss",None)
                    if loss is None:
                        return
                    losses.append(float(loss.detach()))
                    if check_each_block:
                        estimate = math.exp(math.fsum(losses) / len(losses))
                        deviation = abs(estimate / target - 1)
                        if len(losses) == 1 or len(losses) % 32 == 0:
                            print("PARTIAL", len(losses), "PPL", estimate, "paper", target, flush=True)
                        if deviation > .20:
                            moe.save(dict(run="early_stop", metric="ppl", estimate=estimate, paper=target,
                                relative_deviation=deviation, model=model_name, task=task, stage=stage,
                                blocks=len(losses), block_losses=losses, temperature_K=device_model.TEMPERATURE[stage]),
                                full_dest.with_suffix(".partial.json"))
                            raise SystemExit(20)
                        return
                    if len(losses)%32:
                        return
                    means=[statistics.mean(losses[j:j+8]) for j in range(0,len(losses),8)]
                    center=statistics.mean(means)
                    bound=4*statistics.stdev(means)/math.sqrt(len(means))
                    estimate=math.exp(center)
                    print("PARTIAL",len(losses),"PPL",estimate,"paper",target,flush=True)
                    if len(means)>=8:
                        recent=[statistics.mean(means[-8:-4]),statistics.mean(means[-4:])]
                        high=math.log(target*1.2)
                        low=math.log(target*.8)
                        if (min(recent)>high and center-bound>high) or (max(recent)<low and center+bound<low):
                            moe.save(dict(run="early_stop", metric="ppl", estimate=estimate, paper=target,
                                model=model_name, task=task, stage=stage, blocks=len(losses),
                                block_losses=losses, log_ppl_margin=bound), full_dest.with_suffix(".partial.json"))
                            raise SystemExit(20)
                stack.callback(model.register_forward_hook(partial_ppl).remove)
            result = score(model)
            for key in ("targets","blocks","context","stride","rows","protocol","input_int32le_sha256","add_bos_token","questions"):
                actual = result.get("total_questions", result.get(key)) if key=="questions" else result.get(key)
                if key in ref and actual != ref[key]:
                    raise ValueError(f"Reference mismatch for {key}: {actual} versus {ref[key]}")
            batches = result["questions"] if task == "hellaswag" else result["targets"] // (result["context"] - 1)
            linear_calls = sum(c.linear_calls for c in chips.values())
            if (not math.isfinite(result[metric]) or calls != batches * len(model.model.layers)
                    or linear_calls != batches * projections["linear_layers"]
                    or sum(getattr(c,"sv_dispatches",0) for c in chips.values()) != (calls if stage else 0)):
                raise ValueError(f"Invalid score or coverage: {calls} attention, {linear_calls} projections, {batches} batches")
            if model_name == "qwen" and any(n != batches for n in layer_calls):
                raise ValueError("MoE block coverage mismatch")
            result.update(task=task, model_dir=str(weights), run="part" if count>1 else "full",
                dtype="float16", method=2, noise=True, thermal=False, projection_quantization=projections,
                attention="native FP16 SDPA; unquantized QK and SV; no optical or analog noise on attention",
                noisy_projection_calls=linear_calls, attention_calls=calls, noisy_sv_calls=0, sv_quantized=False,
                data_sha256=data_hash, reference=refpath.name, reference_sha256=moe.digest(refpath),
                reference_metric=ref[metric], noise_reference_sha256=moe.digest(BEST),
                params=dict(optical.PARAMS), first_order_leakage_rad=best["linear_leakage_sigma_rad"],
                equivalent_tia_A_sqrt_Hz=best["equivalent_tia_A_sqrt_Hz"],
                readout_amplitude=moe.READOUT, leakage_amplitude=moe.LEAKAGE,
                sources={p.name: moe.digest(p) for p in map(Path, (__file__, moe.__file__, optical.__file__,
                    moe.eval_ppl.__file__, module.__file__))}, torch=str(torch.__version__),
                transformers=transformers_version)
            if stage:
                result.update(method="W8A8 projections and FP16 SV with direct O/A", thermal=stage!="oa",
                              stage=stage, temperature_K=device_model.TEMPERATURE[stage],
                              thermal_phase_rad_per_K=device_model.KAPPA, attention="native FP16 QK; FP16 SV with direct O/A",
                              noisy_sv_calls=calls, device_source_sha256=moe.digest(Path(device_model.__file__)))
                if stage in (*device_model.PROJECTION_ONLY_STAGES, *device_model.B16_PROJECTION_STAGES):
                    if any(c.sv_half_phase is not None or "sv" in c.thermal_luts for c in chips.values()):
                        raise ValueError("SV temperature must be disabled")
                    result.update(projection_post_thermal_integer_decision=True, sv_thermal=False,
                                  sv_oa="native FP16 attention output plus O/A perturbation")
                if stage in device_model.B16_PROJECTION_STAGES:
                    source = device_model.B16_TEMPERATURE_SOURCE
                    result.update(temperature_source={**source, "column": source["columns"][stage]})
            moe.save(result, dest)
            print("RESULT",dest.name, result[metric], "Ideal",ref[metric],flush=True)
    with patch.object(module, "run_evaluations", evaluate), patch.object(sys,"argv",
            [module_name,*options,"--model",str(weights),"--precision","w8a8"]):
        module.main()


def merge(count, stage=None):
    _, refpath, dest = paths("llama","hellaswag",stage)
    if dest.exists():
        raise FileExistsError(dest)
    records = [json.loads(piece(dest,i,count).read_text()) for i in range(count)]
    total = json.loads(refpath.read_text())["questions"]
    joint = records[0].copy()
    for i,r in enumerate(records):
        lo,hi = i*total//count,(i+1)*total//count
        if r["question_range"] != [lo,hi] or r["questions"] != hi-lo or r["total_questions"]!=total:
            raise ValueError("Incomplete HellaSwag coverage")
        for key in ("reference_sha256","noise_reference_sha256","sources","data_sha256","attention","params",
                    "sv_quantized","stage","device_source_sha256","sv_thermal","temperature_K"):
            if r.get(key)!=joint.get(key):
                raise ValueError(f"Partition mismatch: {key}")
    for key in ("correct","correct_norm","questions","attention_calls","noisy_projection_calls","noisy_sv_calls"):
        joint[key]=sum(r[key] for r in records)
    joint.update(run="full", acc=joint["correct"]/total, acc_norm=joint["correct_norm"]/total,
                 question_range=[0,total],question_partitions=[r["question_range"] for r in records])
    moe.save(joint,dest)
    print("RESULT",dest.name,joint["acc_norm"],"Ideal",joint["reference_metric"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("llama","qwen"))
    p.add_argument("task", choices=ATT.TASKS)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--merge",action="store_true")
    p.add_argument("--device-stage",choices=device_model.STAGES)
    a=p.parse_args()
    if not 0<=a.shard<a.shards<=10042 or (a.shards>1 or a.merge) and (a.model,a.task)!=("llama","hellaswag"):
        p.error("Invalid partition")
    if a.model=="qwen" and a.task=="hellaswag":
        p.error("HellaSwag is outside the Qwen Table V tasks")
    if a.merge:
        merge(a.shards,a.device_stage)
    else:
        run(a.model,a.task,a.shard,a.shards,a.device_stage)

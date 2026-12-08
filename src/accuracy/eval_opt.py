import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
from transformers import GPT2TokenizerFast, OPTConfig, OPTForCausalLM
from transformers.models.opt.modeling_opt import OPTDecoderLayer

from eval_accuracy import prepare_choices
from eval_ppl import fake_int8_rows

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "third_party") not in sys.path:
    sys.path.insert(0, str(ROOT / "third_party"))
MODEL = ROOT / "models/OPT-175B"
DATA = {
    "wiki": ("wikitext2-doc-test.parquet", "e7fc7d4c385d027e0360f7eb320866df61adb68f385986e5c7f4f3911d62f4eb"),
    "lambada": ("lambada-openai-en-test.parquet", "99d8a9e54cda761c6340ddd4fa6feda7f846ffb0e716afa52968dea75495eea7"),
    "hellaswag": ("hellaswag-valid.parquet", "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd"),
    "winogrande": ("winogrande-xl-valid.parquet", "f9d914d1818c0aba98cabdf8af2bc4bd943c462b9c5e7062647e05c2ce3315d1"),
}
MODEL_REV = "26deb19db2bf947a840668042c97c48ab2fd52ad"
CONTEXT = 2048
SMOOTHQUANT_MODE = "smoothquant-o1-w8a8"
METHOD2_IDEAL = "w8a8-method2-ideal"
METHOD2_OA = "w8a8-method2-oa"
METHOD2_SMOOTH = "w8a8-method2-ideal-smooth"
METHOD2_SMOOTH_OA = "w8a8-method2-oa-smooth"
SMOOTH_METHODS = (METHOD2_SMOOTH, METHOD2_SMOOTH_OA)
NOISY_METHODS = (METHOD2_OA, METHOD2_SMOOTH_OA)
METHOD2_MODES = (METHOD2_IDEAL, METHOD2_OA, *SMOOTH_METHODS)
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
               "self_attn.out_proj", "fc1", "fc2")
SCALE_HASH = "6c37f55e4cb8bf6a5d487510d90b65c75fd436a121e51e51c2506bd9dd2fde86"
SMOOTHQUANT_REV = "c61476d728e42ae0d8a35e7e78494edcac3237b5"


def detokenize(s):
    s = re.sub(r"/' [0-9]/", r"/'[0-9]/", s.replace("s '", "s'"))
    for a, b in [(" @-@ ", "-"), (" @,@ ", ","), (" @.@ ", ".")]:
        s = s.replace(a, b)
    for c in ":;.!?,":
        s = s.replace(" " + c + " ", c + " ")
    for left, right in [("(", ")"), ("[", "]"), ("{", "}"), ('"', '"'), ("'", "'")]:
        pattern = re.escape(left) + r"\s*([^" + re.escape(right) + r"]*?)\s*" + re.escape(right)
        s = re.sub(pattern, lambda m: left + m[1] + right, s)
    for a, b in [("= = = =", "===="), ("= = =", "==="), ("= =", "=="), (" \u00b0 ", "\u00b0"),
                 (" \n", "\n"), ("\n ", "\n"), (" N ", " 1 "), (" 's", "'s")]:
        s = s.replace(a, b)
    return s


@dataclass
class Case:
    task: str
    idx: int
    opt: int
    label: int
    denom: int
    ids: list
    targets: list
    offset: int


def cases_for(rank, world, tasks, limit, screen=False, document_indices=None):
    import pyarrow.parquet as pq
    tok = GPT2TokenizerFast.from_pretrained(str(MODEL / "tokenizer"), local_files_only=True)
    assert tok.eos_token_id == 2 and tok.pad_token_id == 1
    encode = lambda s: tok.encode(s, add_special_tokens=False, verbose=False)
    result = []
    for task in tasks:
        name, checksum = DATA[task]
        path = ROOT / "data/inputs/accuracy" / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksum, name
        rows = pq.read_table(path).to_pylist()
        indices=range(rank, min(limit or len(rows), len(rows)), world)
        if document_indices is not None:
            indices = document_indices[task][rank::world]
        elif screen:
            count=min(24 if task=="wiki" else 768,len(rows))
            selected=np.random.default_rng(20260613).choice(len(rows),count,replace=False)
            indices=sorted(map(int, selected))[rank::world]
        for idx in indices:
            r = rows[idx]
            def add(opt, label, denom, ctx, tail):
                assert ctx and 0 < len(tail) <= CONTEXT, (task, idx)
                ids = (ctx + tail[:-1])[-CONTEXT:]
                result.append(Case(task, idx, opt, label, denom, ids, tail, len(ids)-len(tail)))
            if task == "wiki":
                raw = r["page"]
                ids = encode(detokenize(raw))
                words = len(re.split(r"\s+", raw))
                for start in range(0, len(ids), CONTEXT):
                    end = min(start + CONTEXT, len(ids))
                    ctx = ([2] + ids[max(0, start-CONTEXT):start])
                    add(start, 0, words if start == 0 else 0, ctx, ids[start:end])
            elif task == "lambada":
                ctx, target = r["text"].rsplit(" ", 1)
                add(0, 0, 1, encode(ctx), encode(" " + target))
            elif task == "winogrande":
                left, right = r["sentence"].split("_", 1)
                for j in range(2):
                    add(j, int(r["answer"])-1, 1, encode(left+r["option"+str(j+1)]), encode(" "+right.strip()))
            else:
                seqs, prefix, lengths, gold = prepare_choices(r, tok)
                for j, seq in enumerate(seqs):
                    add(j, gold, lengths[j], seq[:prefix], seq[prefix:])
    return sorted(result, key=lambda c: len(c.ids))


def group(cases):
    batch = []
    for case in cases:
        if batch and (len(batch) >= 128 or (len(batch)+1)*len(case.ids) > 4096):
            yield batch
            batch = []
        batch.append(case)
    if batch:
        yield batch


def matrix(name, device):
    a = np.load(MODEL / "weights" / ("decoder."+name), mmap_mode="c", allow_pickle=False)
    if a.dtype != np.float16:
        raise ValueError((name, a.dtype))
    return torch.from_numpy(a).to(device)


def quantize_projection(module):
    for rows in module.weight.split(128):
        rows.copy_(fake_int8_rows(rows))
    module.register_forward_pre_hook(lambda mod, args: (fake_int8_rows(args[0]),))


def layer_for(config, i, mode, device):
    with torch.device("meta"):
        layer = OPTDecoderLayer(config, layer_idx=i).half()
    for name, ref in list(layer.named_parameters()):
        v = matrix(f"layers.{i}.{name}", device)
        if v.shape != ref.shape:
            raise ValueError((i, name, v.shape, ref.shape))
        module, key = name.rsplit(".", 1)
        parent = layer.get_submodule(module)
        setattr(parent, key, torch.nn.Parameter(v, requires_grad=False))
        if mode in ("w8a8", METHOD2_IDEAL, METHOD2_OA) and isinstance(parent, torch.nn.Linear) and key == "weight":
            quantize_projection(parent)
    return layer.eval()


class Method2:
    def __init__(self, stack, mode, device, rank):
        import eval_projection_noise as method

        self.method = method
        self.device_stage = os.environ.get("TABLEV_OPT_STAGE") if mode == METHOD2_SMOOTH_OA else None
        self.chip = None
        self.projections = self.attentions = 0
        self.settings = {"method": 2, "dtype": "float16", "noise": mode in NOISY_METHODS,
                         "thermal": False, "qk_quantized": False, "sv_quantized": False,
                         "noisy_sv_calls": 0, "weight_quant": "symmetric int8 per output channel",
                         "activation_quant": "symmetric int8 per token", "quant_range": [-127,127],
                         "qkv_output_quant": False, "smoothing": False, "bias": "digital",
                         "projection_modules": list(PROJECTIONS), "linear_layers": 576,
                         "arithmetic": "dequantized FP16 linear and native FP16 SDPA",
                         "sources": {p.name: method.moe.digest(p) for p in map(Path, (
                             __file__, method.__file__, method.optical.__file__, method.moe.__file__,
                             method.moe.eval_ppl.__file__))}}
        if mode in SMOOTH_METHODS:
            self.settings.update(smoothing=True, alpha=0.5, scale_sha256=SCALE_HASH,
                                 smoothed_inputs=["self_attn.q_proj/k_proj/v_proj", "fc1"])
        if mode in NOISY_METHODS:
            moe, optical = method.moe, method.optical
            stack.enter_context(optical.profile_parameters(moe.PROFILE))
            params = dict(optical.PARAMS)
            best = json.loads(method.BEST.read_text())
            for key, val in {"device_profile": moe.PROFILE, "params": params,
                             "projection_readout_amplitude": moe.READOUT,
                             "projection_leakage_amplitude": moe.LEAKAGE}.items():
                if best[key] != val:
                    raise ValueError(f"Noise reference mismatch: {key}")
            self.chip = optical.OpticalChip(params["seed"], device)
            if self.device_stage:
                method.device_model.setup_chip(self.chip, self.device_stage)
                self.settings.update(device_stage=self.device_stage, thermal=self.device_stage!="oa",
                    direct_sv_oa=True, temperature_K=method.device_model.TEMPERATURE[self.device_stage],
                    thermal_phase_rad_per_K=method.device_model.KAPPA,
                    device_source_sha256=moe.digest(Path(method.device_model.__file__)))
            self.chip.rng.manual_seed(params["seed"] + 1 + rank)
            self.settings.update(params=params, device_profile=moe.PROFILE,
                readout_amplitude=moe.READOUT, leakage_amplitude=moe.LEAKAGE,
                first_order_leakage_rad=best["linear_leakage_sigma_rad"],
                equivalent_tia_A_sqrt_Hz=best["equivalent_tia_A_sqrt_Hz"],
                noise_reference_sha256=moe.digest(method.BEST),
                dynamic_seed_rule="device seed + 1 + data-parallel rank")
        stack.enter_context(patch.object(F, "scaled_dot_product_attention", self.attention))

    def attention(self, q, k, v, *args, **kwargs):
        self.attentions += 1
        if self.device_stage:
            return self.method.device_model.attention(self.method.NATIVE_SDPA, self.chip, self.method.moe.READOUT,
                                                      self.method.moe.LEAKAGE, q,k,v,*args,**kwargs)
        return self.method.native_fp16_attention(self.chip, q, k, v, *args, **kwargs)

    def configure(self, layer):
        names = {n for n, op in layer.named_modules() if isinstance(op, torch.nn.Linear)}
        if names != set(PROJECTIONS):
            raise ValueError(f"Unexpected OPT projections: {names}")
        for name in PROJECTIONS:
            op = layer.get_submodule(name)
            if len(op._forward_pre_hooks) != 1 or op.weight.dtype != torch.float16:
                raise ValueError(f"Projection quantization missing: {name}")
            op.register_forward_hook(self.count_projection)
            if self.chip is not None:
                moe = self.method.moe
                if self.device_stage:
                    roles = dict(zip(PROJECTIONS, ("qk_proj","qk_proj","v_proj","out","up","down")))
                    hook = self.method.device_model.projection(self.chip,op,roles[name],moe.READOUT,moe.LEAKAGE,digital_bias=True)
                else:
                    hook = self.chip.linear_hook(op, moe.READOUT, moe.LEAKAGE, digital_bias=True)
                op.register_forward_hook(hook)

    def count_projection(self, module, args, output):
        self.projections += 1

    def record(self, stage, rank, expected):
        noisy = self.chip.linear_calls if self.chip is not None else 0
        if (self.attentions != expected or self.projections != 6*expected or
            noisy != (self.projections if self.chip is not None else 0)):
            raise ValueError(f"Invalid attention/projection/noise coverage: {self.attentions}/{self.projections}/{noisy}")
        record = dict(settings=self.settings, attention_calls=self.attentions,
                      projection_calls=self.projections, noisy_projection_calls=noisy)
        if self.device_stage:
            assert self.chip.sv_dispatches == self.attentions
            record["noisy_sv_calls"] = self.chip.sv_dispatches
        (Path(stage)/f"coverage{rank}.json").write_text(json.dumps(record))


def load_smoothquant_scales():
    path = MODEL / "smoothquant" / "opt-175b.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SCALE_HASH:
        raise ValueError("OPT-175B calibration file checksum mismatch")
    scales = torch.load(path, map_location="cpu", weights_only=True)
    for i in range(96):
        for name in ("self_attn.q_proj", "fc1"):
            values = scales[f"model.decoder.layers.{i}.{name}"]
            if values.shape != (12288,) or not values.isfinite().all() or (values < 0).any():
                raise ValueError(f"Invalid calibration entries in layer {i}: {name}")
    return scales


def smooth_layer(layer, i, scales, probe=None, *, alpha=0.5, ffn_alpha=None):
    from smoothquant.smooth import smooth_ln_fcs

    prefix = f"model.decoder.layers.{i}."
    attn = layer.self_attn
    qkv = [attn.q_proj, attn.k_proj, attn.v_proj]
    if probe is not None:
        before = layer(probe, use_cache=False)[0].float()
    smooth_ln_fcs(layer.self_attn_layer_norm, qkv, scales[prefix+"self_attn.q_proj"], alpha=alpha)
    smooth_ln_fcs(layer.final_layer_norm, layer.fc1, scales[prefix+"fc1"],
                  alpha=alpha if ffn_alpha is None else ffn_alpha)
    if probe is not None:
        after = layer(probe, use_cache=False)[0].float()
        relative_error = (after-before).norm() / before.norm()
        if not torch.isfinite(relative_error) or relative_error.item() > 0.01:
            raise ValueError(f"Smoothing-only equivalence check failed: {relative_error}")
        print(f"Layer {i} smoothing-only relative L2 error {relative_error.item():.6g}", flush=True)

def apply_smoothquant(layer, i, scales, probe=None):
    from smoothquant.fake_quant import W8A8Linear, quantize_opt
    smooth_layer(layer, i, scales, probe)
    with torch.device("meta"):
        quantize_opt(SimpleNamespace(model=layer), weight_quant="per_tensor",
                     act_quant="per_token", quantize_bmm_input=True)
    quantized = [m for m in layer.modules() if isinstance(m, W8A8Linear)]
    if (len(quantized) != 6 or sum(m.output_quant_name == "per_token" for m in quantized) != 3
            or any(not m.weight.is_cuda for m in quantized)):
        raise RuntimeError(f"SmoothQuant failed to configure decoder layer {i}")


def config_for(dim, heads, layers):
    cfg = OPTConfig(hidden_size=dim, num_attention_heads=heads, num_hidden_layers=layers,
                    ffn_dim=4*dim, word_embed_proj_dim=dim, vocab_size=50272,
                    do_layer_norm_before=True, activation_function="relu", dropout=0., attention_dropout=0.)
    cfg._attn_implementation = "sdpa"
    return cfg


def reference_check(device):
    torch.manual_seed(7)
    cfg = config_for(128, 4, 2)
    cfg.vocab_size = 256
    m = OPTForCausalLM(cfg).half().to(device).eval()
    ids = torch.tensor([[2, 11, 9, 7, 5], [2, 23, 18, 1, 1]], device=device)
    d = m.model.decoder
    mask = ids.ne(1)
    ref = m(ids, attention_mask=mask, use_cache=False).logits
    x = d.embed_tokens(ids) + d.embed_positions.weight[2:2+ids.shape[1]]
    for layer in d.layers:
        x = layer(x, use_cache=False)[0]
    logits = F.linear(d.final_layer_norm(x), d.embed_tokens.weight)
    torch.testing.assert_close(logits[mask], ref[mask], atol=.004, rtol=.005)
    alt = ids.clone()
    alt[:, -1] = 57
    assert torch.allclose(m(alt, attention_mask=mask, use_cache=False).logits[:, :2], ref[:, :2], atol=.002)


def score_batch(x, cases, embed, norm):
    x = F.layer_norm(x, (x.shape[-1],), *norm)
    scores = []
    for c, row in zip(cases, x):
        h = row[c.offset:c.offset+len(c.targets)]
        scores.append(h)
    selected = torch.cat(scores)
    target = torch.tensor([t for c in cases for t in c.targets], device=x.device)
    losses, hits = [], []
    for h, t in zip(selected.split(256), target.split(256)):
        logits = F.linear(h, embed).float()
        losses.append(F.cross_entropy(logits,t,reduction="none"))
        hits.append(logits.argmax(-1).eq(t))
    nll, exact = torch.cat(losses).cpu().numpy(), torch.cat(hits).cpu().numpy()
    if not np.isfinite(nll).all():
        raise ValueError("Non-finite log likelihood")
    start = 0
    for c in cases:
        end = start + len(c.targets)
        yield [c.task,c.idx,c.opt,c.label,c.denom,float(nll[start:end].sum(dtype=np.float64)),bool(exact[start:end].all()),len(c.targets)]
        start = end


@torch.inference_mode()
def worker(rank, world, stage, tasks, limit, mode, screen=False, *, device_index=None, align_batches=False,
           document_indices=None, fp16_smoothing=False):
    if fp16_smoothing and mode != "fp16":
        raise ValueError("FP16-only smoothing requires FP16 evaluation")
    device = torch.device("cuda", rank if device_index is None else device_index)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    reference_check(device)
    cfg = config_for(12288, 96, 96)
    embed = matrix("embed_tokens.weight",device)
    pos = matrix("embed_positions.weight",device)
    assert embed.shape == (50272,12288) and pos.shape == (2050,12288)
    states = []
    scales = load_smoothquant_scales() if fp16_smoothing or mode in (SMOOTHQUANT_MODE, *SMOOTH_METHODS) else None
    gpu_budget = torch.cuda.mem_get_info()[0] - (32 if mode in NOISY_METHODS else 16) * 2**30
    distribute_batches = (mode == METHOD2_SMOOTH_OA or align_batches) and world > 1
    case_rank, case_world = (0, 1) if distribute_batches else (rank, world)
    for index, batch in enumerate(group(cases_for(case_rank, case_world, tasks, limit, screen, document_indices))):
        if distribute_batches and index % world != rank:
            continue
        width = len(batch[-1].ids)
        ids = torch.tensor([c.ids + [1]*(width-len(c.ids)) for c in batch],device=device)
        x = F.embedding(ids,embed) + pos[2:2+width]
        size = x.numel()*x.element_size()
        if gpu_budget >= size:
            gpu_budget -= size
        else:
            x = x.cpu()
        states.append([batch,x])
    print(f"{mode} GPU{rank} ready: {len(states)} batches", flush=True)
    with ExitStack() as stack:
        method = Method2(stack, mode, device, rank) if mode in METHOD2_MODES else None
        for i in range(96):
            layer = layer_for(cfg,i,mode,device)
            if scales is not None:
                probe = states[0][1][:1, :32].to(device) if i == 0 and rank == 0 and states else None
                if fp16_smoothing:
                    smooth_layer(layer, i, scales, probe)
                elif mode in SMOOTH_METHODS:
                    with patch.object(F, "scaled_dot_product_attention", method.method.NATIVE_SDPA):
                        smooth_layer(layer, i, scales, probe)
                    for name in PROJECTIONS:
                        quantize_projection(layer.get_submodule(name))
                else:
                    apply_smoothquant(layer, i, scales, probe=probe)
            if method:
                method.configure(layer)
            for pair in states:
                origin = pair[1].device
                pair[1] = layer(pair[1].to(device),use_cache=False)[0].to(origin)
            del layer
            torch.cuda.synchronize()
            if (rank == 0 or align_batches) and (i < 2 or (i+1)%4 == 0):
                print(time.strftime("%H:%M:%S"), mode, "layer",i+1,"/ 96",flush=True)
        if method:
            method.record(stage, rank, len(states)*96)
    norm = [matrix("layer_norm."+k,device) for k in ("weight","bias")]
    with (Path(stage)/f"rank{rank}.jsonl").open("w") as f:
        for batch,x in states:
            for item in score_batch(x.to(device),batch,embed,norm):
                print(json.dumps(item),file=f)


def summarize(stage, tasks, mode, world, limit, *, variant="", gpu_name=None, allow_missing_ideal=False,
              metadata=None):
    import transformers
    grouped = defaultdict(lambda: defaultdict(list))
    coverage = None
    if mode in METHOD2_MODES:
        ranks = [json.loads((Path(stage)/f"coverage{i}.json").read_text()) for i in range(world)]
        if any(r["settings"] != ranks[0]["settings"] for r in ranks):
            raise ValueError("Worker settings differ")
        coverage = dict(ranks[0]["settings"], **{k:sum(r[k] for r in ranks) for k in
                        ("attention_calls","projection_calls","noisy_projection_calls")})
        if coverage.get("direct_sv_oa"):
            coverage["noisy_sv_calls"]=sum(r["noisy_sv_calls"] for r in ranks)
    for rank in range(world):
        for line in (Path(stage)/f"rank{rank}.jsonl").read_text().splitlines():
            task,idx,*rest = json.loads(line)
            grouped[task][idx].append(rest)
    for task in tasks:
        docs = grouped[task]
        expected = {"wiki": None,"hellaswag":10042,"winogrande":1267,"lambada":5153}[task]
        if expected:
            assert len(docs)==min(limit or expected,expected)
        assert docs
        if task=="wiki":
            import pyarrow.parquet as pq
            count = pq.ParquetFile(ROOT/"data/inputs/accuracy"/DATA[task][0]).metadata.num_rows
            assert len(docs)==min(limit or count,count)
            words = sum(e[2] for d in docs.values() for e in d)
            tokens = sum(e[5] for d in docs.values() for e in d)
            nll = math.fsum(e[3] for d in docs.values() for e in d)
            metrics={"words":words,"tokens":tokens,"word_perplexity":math.exp(nll/words),"token_perplexity":math.exp(nll/tokens)}
        elif task=="lambada":
            correct=sum(d[0][4] for d in docs.values())
            metrics={"correct":correct,"acc":correct/len(docs)}
        else:
            for d in docs.values():
                d.sort(key=lambda e:e[0])
                assert len(d)==(4 if task=="hellaswag" else 2)
            correct=sum(min(d,key=lambda e:e[3])[0]==d[0][1] for d in docs.values())
            metrics={"correct":correct,"acc":correct/len(docs)}
            if task=="hellaswag":
                metrics["acc_norm"]=sum(min(d,key=lambda e:e[3]/e[2])[0]==d[0][1] for d in docs.values())/len(docs)
        log=dict(model="OPT-175B",model_revision=MODEL_REV,tokenizer="facebook/opt-66b@7259969061237fe940036d22bea0fd349e4485e9",
                 task=task,precision=mode,quantization=("W8 per output channel; A8 per token; symmetric [-127,127]; 576 decoder projections; dequantized FP16 linear, no optical noise" if mode=="w8a8" else None),
                 data_sha256=DATA[task][1],documents=len(docs),context=CONTEXT,shots=0,
                 run="smoke" if limit else "full",torch=str(torch.__version__),transformers=transformers.__version__,
                 gpu=gpu_name or torch.cuda.get_device_name(0),gpus=world,**metrics)
        if metadata:
            log.update(metadata)
        if mode == SMOOTHQUANT_MODE:
            log["quantization"] = {
                "method": "SmoothQuant O1-style W8A8 accuracy simulation", "alpha": 0.5,
                "weight": "per tensor", "activation": "per token dynamic",
                "quantize_qkv_outputs": True, "linear_layers": 576,
                "arithmetic": "dequantized FP16 linear and SDPA", "optical_noise": False,
                "implementation_revision": SMOOTHQUANT_REV, "scale_sha256": SCALE_HASH,
                "scale_source": "mit-han-lab/smoothquant@8bb6cf70676c58152f9b95d0f51f81ba24318a75/act_scales/opt-175b.pt",
            }
        suffix=(f"-smoke{limit}" if limit else "") + variant
        if coverage is not None:
            log["quantization"] = coverage
            if mode in NOISY_METHODS:
                reference_mode = METHOD2_SMOOTH if mode == METHOD2_SMOOTH_OA else METHOD2_IDEAL
                refpath = ROOT/"outputs/accuracy/logs"/f"opt175b-{task}-{reference_mode}{suffix}.json"
                if allow_missing_ideal and not refpath.is_file():
                    log["reference_status"] = "same_alpha_ideal_unavailable"
                else:
                    ref = json.loads(refpath.read_text())
                    for k in ("data_sha256","documents","context","shots","run","model_revision","tokenizer","precision"):
                        if ref[k] != (reference_mode if k == "precision" else log[k]):
                            raise ValueError(f"Mismatched OPT Ideal reference: {k}")
                    for k in ("weight_quant","activation_quant","quant_range","qk_quantized","sv_quantized",
                              "qkv_output_quant","smoothing","bias","arithmetic","projection_modules","linear_layers"):
                        if ref["quantization"][k] != coverage[k]:
                            raise ValueError(f"Mismatched OPT Ideal quantizer: {k}")
                    if mode == METHOD2_SMOOTH_OA:
                        for k in ("alpha", "scale_sha256", "smoothed_inputs", "projection_calls", "attention_calls"):
                            if coverage[k] != ref["quantization"][k]:
                                raise ValueError(f"Mismatched smoothed Ideal: {k}")
                    if variant and coverage["v_smoothing"] != ref["quantization"]["v_smoothing"]:
                        raise ValueError("Mismatched V scaling reference")
                    key = "word_perplexity" if task == "wiki" else "acc"
                    log.update(reference=refpath.name, reference_sha256=hashlib.sha256(refpath.read_bytes()).hexdigest(),
                               reference_metric=ref[key])
        if coverage and coverage.get("direct_sv_oa"):
            suffix+=f"-sv-fp16-direct-{coverage['device_stage']}"
        (ROOT/"outputs/accuracy/logs").mkdir(parents=True, exist_ok=True)
        out=ROOT/"outputs/accuracy/logs"/f"opt175b-{task}-{mode}{suffix}.json"
        if (variant or (coverage and coverage.get("direct_sv_oa"))) and out.exists():
            raise FileExistsError(out)
        tmp=out.with_suffix(".tmp")
        tmp.write_text(json.dumps(log,indent=2)+"\n")
        tmp.replace(out)
        print(out.name,metrics,flush=True)

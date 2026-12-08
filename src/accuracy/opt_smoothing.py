import os
from unittest.mock import patch

import torch

import eval_opt as opt
from tablev_device import PROJECTION_ONLY_STAGES

SCREEN_LAYERS = (1, 3, 7, 15, 31, 47, 63, 79, 95)
OUTLIER_MULTIPLIER = 10
BLUE, AWARE = PROJECTION_ONLY_STAGES


def weight_sample(w):
    stride=max(1,w.shape[0]//96)
    return w[::stride].clone()


def calibration(layer, index, scales):
    attention = layer.self_attn
    projections = (attention.q_proj, attention.k_proj, attention.v_proj)
    a = scales[f"model.decoder.layers.{index}.self_attn.q_proj"].to(projections[0].weight).float()
    b = torch.stack([m.weight.abs().amax(0) for m in projections]).amax(0).float().clamp_min(1e-5)
    return a, b


def relative_scale(a, b, profile, alpha, baseline_alpha=.5):
    baseline = (a.sqrt()/b.sqrt() if baseline_alpha == .5 else
                a.pow(baseline_alpha)/b.pow(1-baseline_alpha)).clamp_min(1e-5)
    calibration_peak = a / baseline
    outliers = calibration_peak > OUTLIER_MULTIPLIER * calibration_peak.median()
    exponent = torch.where(outliers, 1.0, alpha) if profile == "split" else alpha
    proposed = (a.pow(exponent) / b.pow(1-exponent)).clamp_min(1e-5)
    ratio = proposed / baseline
    if profile == "outliers":
        ratio = torch.where(outliers, ratio, 1)
    return ratio


def tensor_rows(x):
    rows = x.reshape(-1, x.shape[-1])
    return rows[::max(1, rows.shape[0] // 64)]


def zero_pct(x):
    return 100*(x == 0).float().mean().item()


def smoothing_alphas(profile, v_alpha):
    name, _, bases = profile.partition("@")
    attention, _, ffn = bases.partition("+")
    attention_alpha = v_alpha if name == "uniform" else float(attention or .5)
    return attention_alpha, float(ffn) if ffn else attention_alpha


def run_scaled_worker(rank, world, directory, tasks, limit, stage, profile, alpha, *, device_index=None,
                      document_indices=None, thermal_stages=(BLUE, AWARE)):
    smooth_only = stage == "fp16-smooth"
    opt_mode = "fp16" if smooth_only else opt.METHOD2_SMOOTH if stage == "ideal" else opt.METHOD2_SMOOTH_OA
    blue, orange = thermal_stages
    device_stage = {"blue": blue, "orange": orange}.get(stage, "oa")
    baseline_alpha, ffn_alpha = smoothing_alphas(profile, alpha)
    profile = profile.partition("@")[0]
    smooth = opt.smooth_layer
    quantize = opt.quantize_projection
    record_coverage = opt.Method2.record
    v_projection = ratio = layer_index = None
    measurements = []

    def smooth_v(layer, index, scales, probe=None):
        nonlocal v_projection, ratio, layer_index
        if profile != "uniform":
            a, b = calibration(layer, index, scales)
            ratio = relative_scale(a,b,profile,alpha,baseline_alpha)
            if not bool(torch.isfinite(ratio).all() & (ratio > 0).all()):
                raise ValueError(f"Invalid V scaling at layer {index+1}")
        smooth(layer, index, scales, probe, alpha=baseline_alpha, ffn_alpha=ffn_alpha)
        v_projection = layer.self_attn.v_proj
        layer_index = index
        if smooth_only and ratio is not None:
            prepare_v(v_projection, quantized=False)

    def prepare_v(module, *, quantized):
        for rows in module.weight.split(128):
            w = rows if ratio is None else (rows.float()*ratio).to(rows.dtype)
            rows.copy_(opt.fake_int8_rows(w) if quantized else w)
        v_ratio = ratio
        index = layer_index
        w_zero = zero_pct(weight_sample(module.weight)) if quantized and index in SCREEN_LAYERS else None
        recorded = False

        def prepare_input(projection, args):
            nonlocal recorded
            x = args[0] if v_ratio is None else (args[0].float()/v_ratio).to(args[0].dtype)
            qx = opt.fake_int8_rows(x) if quantized else x
            if w_zero is not None and not recorded:
                measurements.append(dict(layer=index+1, x_zero=zero_pct(tensor_rows(qx)), w_zero=w_zero))
                recorded = True
            return (qx, *args[1:])

        module.register_forward_pre_hook(prepare_input, prepend=True)

    def quantize_v(module):
        if module is v_projection:
            prepare_v(module, quantized=True)
        else:
            quantize(module)

    def record(method, scratch, worker_rank, expected):
        method.settings["alpha"] = baseline_alpha
        method.settings["ffn_alpha"] = ffn_alpha
        outlier_alpha = {"uniform": None, "split": 1.0}.get(profile,alpha)
        method.settings["v_smoothing"] = dict(profile=profile, outlier_alpha=outlier_alpha,
                                              baseline_alpha=baseline_alpha,
                                              calibrated_peak_over_median=OUTLIER_MULTIPLIER if profile in ("outliers", "split") else None)
        if profile == "split":
            method.settings["v_smoothing"]["ordinary_v_alpha"] = alpha
        record_coverage(method, scratch, worker_rank, expected)

    with (patch.object(opt, "smooth_layer", smooth_v), patch.object(opt, "quantize_projection", quantize_v),
          patch.object(opt.Method2, "record", record), patch.dict(os.environ, {"TABLEV_OPT_STAGE": device_stage})):
        opt.worker(rank, world, directory, tasks, limit, opt_mode, device_index=device_index, align_batches=True,
                   document_indices=document_indices, fp16_smoothing=smooth_only)
    return measurements

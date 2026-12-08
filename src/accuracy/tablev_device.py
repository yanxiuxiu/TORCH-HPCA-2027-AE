import math

import torch
import eval_optical_noise as optical


PROJECTION_ONLY_STAGES = ("homo-int8-proj-oa-sv", "aware-int8-proj-oa-sv")
B16_PROJECTION_STAGES = tuple(stage + "-b16-layermean" for stage in PROJECTION_ONLY_STAGES)
FLOAT_SV_STAGES = ("homo-fp16-sv", "aware-fp16-sv", "homo-int8-proj-fp16-sv", "aware-int8-proj-fp16-sv")
INT8_PROJECTION_STAGES = (*FLOAT_SV_STAGES[2:], *PROJECTION_ONLY_STAGES, *B16_PROJECTION_STAGES)
CONTINUOUS_PROJECTION_STAGES = ("homo-continuous", "aware-continuous", "homo-fp16-sv", "aware-fp16-sv")
STAGES = ("oa", "homo", "aware", *CONTINUOUS_PROJECTION_STAGES, *INT8_PROJECTION_STAGES)
OPERATIONS = ("qk_proj", "v_proj", "sv", "out", "up", "down")
TEMPERATURE = {
    "oa": dict.fromkeys(OPERATIONS, 0.0),
    "homo": dict(zip(OPERATIONS, (.479938275, 1.123491564, .606052903, .339185294, -.161686278, -.519013547))),
    "aware": dict(zip(OPERATIONS, (-.242909088, .00586249, .185096621, .250466486, .132718152, -.095959962))),
}
KAPPA = .01378
for layout in ("homo","aware"):
    TEMPERATURE[layout+"-continuous"] = TEMPERATURE[layout]
    TEMPERATURE[layout+"-fp16-sv"] = TEMPERATURE[layout]
    TEMPERATURE[layout+"-int8-proj-fp16-sv"] = TEMPERATURE[layout]
    TEMPERATURE[layout+"-int8-proj-oa-sv"] = dict(TEMPERATURE[layout], sv=0.0)

B16_TEMPERATURE_SOURCE = {
    "workbook": "OPT175B_per_op_thermal_fluctuation.xlsx",
    "sha256": "cc66db99b3ae0e4c237b5b94a8f4448a0263351269818023ae8daa18470bbe83",
    "sheet": "relative_layer_mean_temp",
    "columns": dict(zip(B16_PROJECTION_STAGES, ("E", "K"))),
    "rows": {"qk_proj": 10, "v_proj": 12, "out": 15, "up": 18, "down": 20},
}
for stage, time_means_mK in zip(B16_PROJECTION_STAGES, (
        (637.257850143858, 1403.8606582499128, 0, 480.2053115213849, -154.45207886959616, -726.3803639620185),
        (-178.72646152270255, -155.70256138670214, 0, 37.551044611043515, 144.13353292254325, -16.486715827863737))):
    TEMPERATURE[stage] = dict(zip(OPERATIONS, (value / 1000 for value in time_means_mK)))


def decisions(dt):
    return tuple(round(127 * min(1., max(0., math.sin(math.asin(q/127) + KAPPA*dt/2)))) - q
                 for q in range(128))


def continuous_shifts(dt):
    half_phase = KAPPA * dt / 2
    return tuple(q * (math.cos(half_phase)-1)
                 + math.sqrt((127-q)*(127+q)) * math.sin(half_phase) for q in range(128))


def setup_chip(chip, stage):
    chip.tablev_stage = stage
    chip.sv_dispatches = 0
    chip.sv_half_phase = KAPPA * TEMPERATURE[stage]["sv"] / 2 if stage in FLOAT_SV_STAGES else None
    chip.thermal_luts = {}
    shift_function = continuous_shifts if stage in CONTINUOUS_PROJECTION_STAGES else decisions
    for op, dt in TEMPERATURE[stage].items():
        if op == "sv" and chip.sv_half_phase is not None:
            continue
        shifts = shift_function(dt)
        if any(shifts):
            chip.thermal_luts[op] = torch.tensor(shifts, dtype=torch.float32, device=chip.gain.device)


def remap(x, lut, peak):
    scale = peak.float() / 127
    fp = x.float()
    code = (fp.abs() / optical.fullscale(scale)).round().clamp_(0, 127).long()
    return (fp + torch.where(fp < 0, -scale, scale) * lut[code]).to(x.dtype)


def requantize_projection(x, lut, peak):
    scale = peak.float() / 127
    fp = x.float()
    code = (fp.abs() / optical.fullscale(scale)).round().clamp_(0,127).long()
    hot = code + lut[code]
    signed_code = torch.where(fp < 0, -hot, hot).to(torch.int8)
    return (signed_code.float() * scale).to(x.dtype)


def drift_float(x, peak, half_phase):
    fp = x.float()
    peak = peak.float()
    amplitude = (fp.abs() / optical.fullscale(peak)).clamp_max_(1)
    change = amplitude * (math.cos(half_phase)-1)
    change += (1-amplitude.square()).clamp_min_(0).sqrt_() * math.sin(half_phase)
    return fp + torch.where(fp < 0, -peak, peak) * change


def projection(chip, linear, op, readout, leakage, *, digital_bias=False):
    lut = chip.thermal_luts.get(op)
    if lut is not None:
        warm = requantize_projection if chip.tablev_stage in INT8_PROJECTION_STAGES else remap
        for rows in linear.weight.split(128):
            rows.copy_(warm(rows, lut, rows.abs().amax(-1, keepdim=True)))
        def warm_input(module, args):
            x = args[0]
            return (warm(x, lut, x.abs().amax(-1, keepdim=True)), *args[1:])
        linear.register_forward_pre_hook(warm_input)
    return chip.linear_hook(linear, readout, leakage, digital_bias=digital_bias)


def attention(native, chip, readout, leakage, q, k, v, attn_mask=None, dropout_p=0.,
              is_causal=False, scale=None, enable_gqa=False):
    if dropout_p or q.dtype != torch.float16 or any(t.dtype != q.dtype for t in (k,v)):
        raise ValueError("Expected FP16 inference attention")
    b, heads, n, d = q.shape
    if k.shape[-2] != n or v.shape[-2] != n or is_causal and attn_mask is not None:
        raise ValueError("Unexpected cached attention or simultaneous masks")
    kwargs = dict(attn_mask=attn_mask, dropout_p=0., is_causal=is_causal, scale=scale)
    if enable_gqa:
        kwargs["enable_gqa"] = True
    clean = native(q,k,v,**kwargs)
    if heads != k.size(1):
        if heads % k.size(1) or not enable_gqa and k.size(1) != 1:
            raise ValueError("Unexpected GQA configuration")
        k = k.repeat_interleave(heads // k.size(1),1)
        v = v.repeat_interleave(heads // v.size(1),1)
    out = torch.empty_like(clean)
    step = max(1, min(heads, 8_388_608 // (b*n*n)))
    causal = torch.ones((n,n),device=q.device,dtype=torch.bool).tril_() if is_causal else None
    lut = chip.thermal_luts.get("sv")
    for lo in range(0, heads, step):
        hi = min(heads,lo+step)
        vpart = v[:,lo:hi]
        scores = q[:,lo:hi].float() @ k[:,lo:hi].float().transpose(-2,-1)
        scores.mul_(d**-.5 if scale is None else scale)
        mask = attn_mask
        if mask is not None and mask.ndim == 4 and mask.size(1) != 1:
            mask = mask[:,lo:hi]
        valid = causal if mask is None else (mask if mask.dtype == torch.bool else mask > -1e4)
        if mask is not None and mask.dtype != torch.bool:
            scores.add_(mask)
        if valid is not None:
            scores.masked_fill_(~valid, float("-inf"))
        s = scores.softmax(-1).nan_to_num_(nan=0.).to(q.dtype)
        del scores
        ideal = clean[:,lo:hi]
        if lut is not None or chip.sv_half_phase is not None:
            peak = s.amax(-1, keepdim=True)
            sh = (remap(s, lut, peak) if chip.sv_half_phase is None
                  else drift_float(s, peak, chip.sv_half_phase))
            if valid is not None:
                sh.masked_fill_(~valid, 0)
            out[:,lo:hi] = thermal_sv(chip, ideal, s, sh, vpart, lut, valid, lo, readout, leakage)
        else:
            out[:,lo:hi] = chip.sv(s, vpart, mask, is_causal, first_head=lo, ideal=ideal,
                                  readout_residual=readout, leakage_residual=leakage)
    chip.sv_dispatches += 1
    return out


def thermal_sv(chip, ideal, s, sh, v, lut, valid, first_head, readout, leakage):
    b,h,n,d = v.shape
    if valid is None:
        valid = torch.ones((1,1,n,n),device=v.device,dtype=torch.bool)
    valid = valid.expand(b,h,n,n)
    lengths = valid.sum(-1,keepdim=True)
    if not chip.sv_calls and not torch.equal(valid,torch.arange(n,device=v.device)<lengths):
        raise ValueError("Thermal V requires a visible prefix")
    peaks = v.abs().cummax(-2).values.gather(-2,(lengths-1).clamp_min(0).expand(b,h,n,d))
    half_phase = chip.sv_half_phase
    xp = optical.fullscale((sh if half_phase is None else s).float().amax(-1,keepdim=True))
    lane = torch.arange(first_head*d,(first_head+h)*d,device=v.device).reshape(h,d) % optical.LANES
    wave = torch.arange(n,device=v.device) % optical.WAVES
    c = (chip.coupler[lane] * leakage)[...,wave].transpose(-2,-1)
    gain = chip.gain[lane][...,wave].transpose(-2,-1)
    phase, z = chip.phase(sh), chip.normal(ideal)
    out = torch.empty_like(ideal)
    stride = max(1, 4_194_304 // (b*h*n*d))
    vf=v.float().unsqueeze(2)
    for i in range(0,n,stride):
        sl=slice(i,min(i+stride,n))
        peak=peaks[:,:,sl].unsqueeze(-2)
        vh = (remap(v.unsqueeze(2), lut, peak).float() if half_phase is None
              else drift_float(v.unsqueeze(2), peak, half_phase))
        a=sh[:,:,sl].float().unsqueeze(-1)
        x2=(a/xp[:,:,sl].unsqueeze(-1)).square()
        y2=(vh/optical.fullscale(peak.float())).square()
        support=valid[:,:,sl].unsqueeze(-1)
        delta=((a-s[:,:,sl].float().unsqueeze(-1))*vf + a*(vh-vf)).sum(-2)
        delta+=(a * vh * (gain.unsqueeze(1) + phase[:,:,sl].unsqueeze(-1))).sum(-2)
        leak=((x2-y2)*c.unsqueeze(1)*support).sum(-2)*.5
        variance=optical.MOD*(x2*y2).sum(-2)
        variance+=readout**2*(optical.SHOT*((x2+y2)*support).sum(-2) +
                             optical.READ*((lengths[:,:,sl]+7)//8))
        scale=xp[:,:,sl]*optical.fullscale(peak.squeeze(-2).float())
        out[:,:,sl]=(ideal[:,:,sl].float()+delta+scale*(leak+z[:,:,sl]*variance.clamp_min_(0).sqrt_())).to(ideal.dtype)
    chip.sv_calls+=1
    return out

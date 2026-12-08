import math
import sys
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F


PARAMS = dict(sigma_mod=0.133, theta=0.088, phase=0.125, wdm=0.088, coupler=0.125,
              wavelengths=8, lanes=512, seed=20260613, responsivity=1.0, power_W=1e-5,
              dark_A=20e-9, tia_A_sqrt_Hz=8e-12, slot_rate_Hz=12e9)
QE = 1.602176634e-19
LANES, WAVES = PARAMS["lanes"], PARAMS["wavelengths"]
SLOT = 1 / PARAMS["slot_rate_Hz"]
UNIT = 2 * PARAMS["responsivity"] * PARAMS["power_W"] * SLOT
SHOT = QE * PARAMS["responsivity"] * PARAMS["power_W"] * SLOT / UNIT**2
READ = (2 * QE * PARAMS["dark_A"] + PARAMS["tia_A_sqrt_Hz"]**2 / 2) * SLOT / UNIT**2
MOD = 2 * PARAMS["sigma_mod"]**2

NOMINAL_ANGLES = dict(theta=.02, phase=.02, wdm=.03, coupler_gain_sigma=.01)
DEVICE_PROFILES = {
    "previous": {},
    "mod-nominal": {"sigma_mod": .003},
    "angles-nominal": NOMINAL_ANGLES,
    "all-nominal": dict(NOMINAL_ANGLES, sigma_mod=.003),
    **{f"{key}-nominal": {key: value} for key, value in NOMINAL_ANGLES.items()},
}


@contextmanager
def profile_parameters(name):
    with patch.dict(PARAMS, DEVICE_PROFILES[name]), patch.object(
        sys.modules[__name__], "MOD", 2 * PARAMS["sigma_mod"]**2
    ):
        yield


def fullscale(peak):
    return torch.where(peak > 0, peak, 1.0)


def wave_sums(x):
    padding = (-x.size(-1)) % WAVES
    if padding:
        x = F.pad(x, (0, padding))
    return x.unflatten(-1, (-1, WAVES)).sum(-2)


class OpticalChip:
    def __init__(self, seed, device):
        static = torch.Generator(device=device).manual_seed(seed)
        self.rng = torch.Generator(device=device).manual_seed(seed + 1)
        def sample(shape):
            return torch.randn(shape, device=device, generator=static)
        setting = sample((LANES, 1, 8)) * PARAMS["theta"]
        dispersion = sample((LANES, WAVES, 8)) * PARAMS["wdm"]
        coupler_draw = sample((LANES, WAVES))
        self.coupler = coupler_draw * PARAMS["coupler"]
        quadratic_angle = coupler_draw * PARAMS.get("coupler_gain_sigma", PARAMS["coupler"])
        self.gain = -(setting + dispersion).square().sum(-1) / 8 - quadratic_angle.square() / 2
        self.linear_calls = self.sv_calls = 0
        self.clean_sv_calls = 0

    def phase(self, x):
        shape = (*x.shape[:-1], (x.shape[-1] + WAVES - 1) // WAVES)
        angle = torch.randn(shape, device=x.device, generator=self.rng) * PARAMS["phase"]
        return (-0.5 * angle.square()).repeat_interleave(WAVES, -1)[..., :x.size(-1)]

    def normal(self, ref):
        return torch.randn(ref.shape, device=ref.device, generator=self.rng)

    def clean_sv(self, s, v):
        groups = (s.size(-1) + WAVES - 1) // WAVES
        torch.randn((*s.shape[:-1], groups), device=s.device, generator=self.rng)
        result = s @ v
        self.normal(result)
        self.clean_sv_calls += 1
        return result

    def linear_hook(self, layer, readout_residual=1.0, leakage_residual=1.0, *, digital_bias=False):
        w = layer.weight.detach()
        if layer.bias is not None and not digital_bias:
            raise ValueError("Expected bias-free Llama projection")
        channels, width = w.shape
        lane = torch.arange(channels, device=w.device) % LANES
        wave = torch.arange(width, device=w.device) % WAVES
        c = self.coupler[lane] * leakage_residual
        shot_variance = SHOT * readout_residual**2
        read_variance = READ * readout_residual**2
        wpeak = fullscale(w.abs().amax(-1).float())
        w2 = (w.float() / wpeak[:, None]).square()
        wy = wave_sums(w2)
        y_leak = (wy * c).sum(-1)
        energy = wy.sum(-1)
        squared_w = w2.to(w.dtype)
        gain_w = (w * self.gain[lane][:, wave]).to(w.dtype)
        def add_noise(module, args, output):
            x = args[0]
            xp = fullscale(x.abs().amax(-1, keepdim=True).float())
            x2 = (x.float() / xp).square()
            wx = wave_sums(x2)
            scale = xp * wpeak
            variance = MOD * F.linear(x2.to(w.dtype), squared_w).float()
            variance += shot_variance * (wx.sum(-1, keepdim=True) + energy) + read_variance * math.ceil(width / WAVES)
            leakage = (F.linear(wx, c) - y_leak) * 0.5
            delta = F.linear(x, gain_w).float()
            delta += F.linear((x * self.phase(x)).to(w.dtype), w).float()
            self.linear_calls += 1
            return (output.float() + delta + scale * (leakage + self.normal(output) *
                    variance.clamp_min_(0).sqrt_())).to(output.dtype)
        return add_noise

    def sv(self, s, v, mask, causal, *, first_head=0, ideal=None,
           readout_residual=1.0, leakage_residual=1.0):
        b, h, q, k = s.shape
        d = v.size(-1)
        if q != k:
            raise ValueError("Only full-sequence evaluation is supported")
        valid = torch.ones((b, 1, q, k), device=s.device, dtype=torch.bool)
        if causal:
            valid = valid.tril_()
        if mask is not None:
            valid = valid & (mask if mask.dtype == torch.bool else mask.float() > -1e4)
        valid = valid.float()
        lengths = valid.sum(-1, keepdim=True).long()
        if not self.sv_calls:
            prefix = torch.arange(k, device=s.device) < lengths
            if not torch.equal(prefix, valid.bool()):
                raise ValueError("Expected a prefix mask with right padding")
        idx = (lengths - 1).clamp_min(0).expand(b, h, q, d)
        vf = v.float()
        yp = fullscale(vf.abs().cummax(-2).values.gather(-2, idx))
        xp = fullscale(s.abs().amax(-1, keepdim=True).float())
        x = s.float() / xp
        x2 = x.square()
        lane = (torch.arange(h*d, device=s.device).reshape(h,d) + first_head*d) % LANES
        wave = torch.arange(k, device=s.device) % WAVES
        c = self.coupler[lane] * leakage_residual
        g = self.gain[lane]
        ck = c[..., wave].transpose(-2, -1)
        gk = g[..., wave].transpose(-2, -1)
        y2 = vf.square()
        def visible_sum(array):
            summed = array.cumsum(-2).gather(-2, idx)
            return torch.where(lengths > 0, summed, 0.0)
        ey = visible_sum(y2) / yp.square()
        x_leak = wave_sums(x2) @ c.transpose(-2, -1)
        y_leak = visible_sum(y2 * ck) / yp.square()
        leakage = 0.5 * (x_leak - y_leak)
        variance = MOD * ((x2 @ y2) / yp.square())
        variance += readout_residual**2 * (SHOT * (x2.sum(-1, keepdim=True) + ey) + READ * ((lengths + 7) // 8))
        delta = s.float() @ (vf * gk)
        delta += (s.float() * self.phase(s)) @ vf
        self.sv_calls += 1
        clean = s @ v if ideal is None else ideal
        return (clean.float() + delta + xp * yp * (leakage + self.normal(clean) *
                variance.clamp_min_(0).sqrt_())).to(clean.dtype)


def hellaswag_part(scorer, chip, model, cases, pad_id, shard, shards):
    begin, end = len(cases)*shard//shards, len(cases)*(shard+1)//shards
    correct = norm = 0
    for index in range(begin, end):
        chip.rng.manual_seed(PARAMS["seed"] + 2 + index)
        item = scorer(model, cases[index:index+1], pad_id)
        correct += item["correct"]
        norm += item["correct_norm"]
        if (index-begin+1) % 250 == 0:
            print(f"HellaSwag {index-begin+1}/{end-begin}", flush=True)
    n = end-begin
    return dict(protocol=item["protocol"], questions=n, correct=correct, correct_norm=norm,
                acc=correct/n, acc_norm=norm/n, add_bos_token=item["add_bos_token"],
                question_range=[begin,end], total_questions=len(cases), questions_per_batch=1)

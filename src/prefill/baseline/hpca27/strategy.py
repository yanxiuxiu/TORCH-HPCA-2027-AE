from __future__ import annotations

from dataclasses import dataclass, field

from .hardware import SystemSpec, dtype_bytes
from .models import ModelView
from .units import bytes_to_gb


MEMORY_HEADROOM = 0.9


@dataclass(frozen=True)
class ParallelPlan:
    tp: int = 1
    dp: int = 1
    pp: int = 1
    expert_parallel: bool = False
    n_microbatches: int = 1

    @property
    def world(self) -> int:
        return self.tp * self.dp * self.pp

    @property
    def ep(self) -> int:

        return self.tp * self.dp if self.expert_parallel else 1

    @property
    def label(self) -> str:
        s = f'tp{self.tp}dp{self.dp}pp{self.pp}'
        if self.expert_parallel:
            s += f'ep{self.ep}'
        if self.pp > 1:
            s += f'mb{self.n_microbatches}'
        return s

    def replace(self, **kw) -> 'ParallelPlan':
        from dataclasses import replace as _replace
        return _replace(self, **kw)


@dataclass
class Feasibility:
    ok: bool
    per_chip_gb: float
    notes: list[str] = field(default_factory=list)


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def per_chip_memory_bytes(model: ModelView, system: SystemSpec,
                          plan: ParallelPlan, total_tokens: int) -> float:


    b = dtype_bytes(system.gemm_precision)
    layer_shards = plan.tp * plan.pp

    non_expert = (model.layers * model.attn_params_per_layer
                  + 2 * model.vocab * model.hidden
                  + model.dense_layers * model.dense_ffn_params_per_layer)
    weights = non_expert / layer_shards

    if model.is_moe:
        expert_params = model.sparse_layers * model.moe_ffn_params_per_layer
        expert_shards = plan.ep * plan.pp if plan.expert_parallel else layer_shards
        weights += expert_params / expert_shards
    else:
        weights += (model.sparse_layers * model.dense_ffn_params_per_layer
                    / layer_shards)


    from .blocks import shard_attention
    sh = shard_attention(model, plan.tp)
    tokens_per_group = total_tokens / plan.dp
    layers_per_stage = model.layers / plan.pp
    kv = 2 * tokens_per_group * layers_per_stage * sh.kv_dim_local * b

    return weights * b + kv


def check(model: ModelView, system: SystemSpec, plan: ParallelPlan,
          total_tokens: int) -> Feasibility:
    notes: list[str] = []
    ok = True

    if plan.world != system.n_chips:
        return Feasibility(False, 0.0,
                           [f'world {plan.world} != {system.n_chips} chips'])

    if model.heads % plan.tp:
        ok = False
        notes.append(f'heads {model.heads} not divisible by tp {plan.tp}')
    if model.layers % plan.pp:
        ok = False
        notes.append(f'layers {model.layers} not divisible by pp {plan.pp}')

    ffn_dim = model.moe_inter if model.is_moe and not model.dense_layers else model.inter
    if plan.expert_parallel:

        if model.routed_experts % plan.ep:
            ok = False
            notes.append(f'experts {model.routed_experts} not divisible '
                         f'by ep {plan.ep}')
    elif ffn_dim % plan.tp:
        ok = False
        notes.append(f'ffn dim {ffn_dim} not divisible by tp {plan.tp}')

    if model.kv_heads % plan.tp and model.kv_heads >= plan.tp:
        notes.append(f'kv_heads {model.kv_heads} not divisible by tp {plan.tp}')
        ok = False
    elif model.kv_heads < plan.tp:
        notes.append(f'kv heads replicated ({model.kv_heads} kv < tp {plan.tp})')


    if model.heads % plan.tp:
        return Feasibility(False, 0.0, notes)

    per_chip = per_chip_memory_bytes(model, system, plan, total_tokens)
    budget = system.chip.hbm_cap_gb * MEMORY_HEADROOM
    per_chip_gb = bytes_to_gb(per_chip)
    if per_chip_gb > budget:
        ok = False
        notes.append(f'needs {per_chip_gb:.1f} GB/chip > {budget:.1f} GB budget')

    return Feasibility(ok, per_chip_gb, notes)


def enumerate_plans(model: ModelView, system: SystemSpec, batch_size: int,
                    total_tokens: int, max_pp: int | None = None
                    ) -> list[tuple[ParallelPlan, Feasibility]]:


    n = system.n_chips
    out: list[tuple[ParallelPlan, Feasibility]] = []
    dense_dp = {16: 2, 128: 1}.get(batch_size)
    if not model.is_moe and dense_dp is None:
        raise ValueError(
            f'dense DP constraint is only defined for batch 16/128, got '
            f'{batch_size}')


    ep_options = (True,) if model.is_moe else (False,)
    if max_pp is None:


        max_pp = system.topology.n_slow_groups

    for tp in _divisors(n):
        for pp in _divisors(n // tp):
            if pp > max_pp:
                continue
            dp = n // (tp * pp)
            if batch_size % dp:
                continue
            if not model.is_moe and dp != dense_dp:
                continue

            n_mb = 1 if pp == 1 else max(1, batch_size // dp)
            for ep in ep_options:
                plan = ParallelPlan(tp=tp, dp=dp, pp=pp, expert_parallel=ep,
                                    n_microbatches=n_mb)
                out.append((plan, check(model, system, plan, total_tokens)))
    return out


def feasible_plans(model: ModelView, system: SystemSpec, batch_size: int,
                   total_tokens: int, **kw) -> list[ParallelPlan]:
    return [p for p, f in enumerate_plans(model, system, batch_size,
                                          total_tokens, **kw) if f.ok]

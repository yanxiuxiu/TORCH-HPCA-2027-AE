from __future__ import annotations
from settings import config
from collections import defaultdict
from dataclasses import dataclass
BATCH = config()['torch']['batch_small']
DATASETS = {n: config()['workloads'][n] for n in ('Conversation', 'Code')}
DEEPSEEK_MHA40_NAME = 'DeepSeek-V2 236B (MHA-40 equivalent)'
MODEL_ORDER = ['GPT-like 76.1B', 'GPT-3 175B', DEEPSEEK_MHA40_NAME]
CHIP_ARRAY_SIDE = config()['torch']['chip_array_side']
CORES_PER_CHIP_SIDE = config()['torch']['cores_per_chip_side']
CORE_LINK_BIDIRECTIONAL_BW = config()['torch']['core_link_bytes_per_s']
CORE_LINK_DIRECTIONAL_BW = CORE_LINK_BIDIRECTIONAL_BW / 2
CORE_HOP_LATENCY_S = config()['torch']['core_hop_latency_s']
HBM_STACKS_PER_EXTERIOR_CHIP_SIDE = config()['torch']['hbm_stacks_per_edge_chip']
WEIGHT_FRACTION_PER_TILE_EDGE = config()['torch']['weight_fraction_per_edge']
HBM_TRANSFER_PACKET_BYTES = config()['torch']['hbm_packet_bytes']
WEIGHT_ROUTING_POLICY = 'four_edges_straight_rows_columns_near_to_far_cut_through'
GEMM_COMM_RESOURCE = 'ElectricalMesh'
GEMM_COMM_RESOURCE_CAPACITY = 1
GEMM_COMM_RESOURCE_POLICY = 'exclusive_optical_and_electrical_gemm_communication'
PEAK = config()['torch']['peak_ops_per_s']
HBM_TOTAL_BW = config()['torch']['hbm_bandwidth_bytes_per_s']
HBM_IO_POLICY = 'serialized_full_bandwidth_read_write'
HBM_BW = {'HBM-Weight': HBM_TOTAL_BW, 'HBM-KV': HBM_TOTAL_BW}

def hbm_bulk_seconds_per_byte(domain: str) -> float:
    side = CHIP_ARRAY_SIDE * CORES_PER_CHIP_SIDE
    mesh_seconds_per_byte = (side - 1) / (4 * side * side * CORE_LINK_DIRECTIONAL_BW)
    return max(1.0 / HBM_BW[domain], mesh_seconds_per_byte)
GEMM_COMM_BW = config()['torch']['gemm_comm_bytes_per_s']
QK_COMM_BW = config()['torch']['qk_comm_bytes_per_s']

@dataclass
class TraceRow:
    model: str
    dataset: str
    sequence: int
    order: int
    stage: str
    operator: str
    kind: str
    domain: str
    repeat: int
    ops_per_repeat: float = 0.0
    bytes_per_repeat: float = 0.0
    note: str = ''
    comm_model: str = 'none'
    comm_input_bytes: float = 0.0
    comm_weight_bytes: float = 0.0
    comm_shared_8tb_bytes: float = 0.0
    comm_stage2_500gb_bytes: float = 0.0
    is_moe_ffn_gemm: bool = False

    @property
    def throughput(self) -> float:
        if self.domain in PEAK:
            return PEAK[self.domain] * 1.0
        if self.kind == 'Communication':
            return GEMM_COMM_BW
        return HBM_BW[self.domain]

    @property
    def base_time_per_repeat_us(self) -> float:
        work = self.ops_per_repeat if self.domain in PEAK else self.bytes_per_repeat
        return work / self.throughput * 1000000.0

    @property
    def time_per_repeat_us(self) -> float:
        if self.kind == 'Communication':
            return self.comm_time_per_repeat_us
        if self.domain in HBM_BW:
            hbm_bulk_seconds_per_byte(self.domain)
            return self.base_time_per_repeat_us * 1.0
        return self.base_time_per_repeat_us * 1.0

    @property
    def total_ops(self) -> float:
        return self.ops_per_repeat * self.repeat

    @property
    def total_bytes(self) -> float:
        return self.bytes_per_repeat * self.repeat

    @property
    def total_time_us(self) -> float:
        return self.time_per_repeat_us * self.repeat

    @property
    def base_total_time_us(self) -> float:
        return self.base_time_per_repeat_us * self.repeat

    @property
    def weight_mesh_service_us(self) -> float:
        side = CHIP_ARRAY_SIDE * CORES_PER_CHIP_SIDE
        busiest_link_bytes = self.bytes_per_repeat * (side - 1) / (4 * side * side)
        return busiest_link_bytes / CORE_LINK_DIRECTIONAL_BW * 1000000.0

    @property
    def weight_propagation_tail_us(self) -> float:
        return (CHIP_ARRAY_SIDE * CORES_PER_CHIP_SIDE - 1) * CORE_HOP_LATENCY_S * 1000000.0

    @property
    def weight_to_cores_us(self) -> float:
        return max(self.time_per_repeat_us, self.weight_mesh_service_us) + self.weight_propagation_tail_us

    @property
    def comm_lane(self) -> str:
        if self.kind == 'Communication':
            return self.domain
        if self.kind != 'Linear GEMM':
            return 'none'
        return 'Mesh-Optical' if self.domain == 'Optical' else 'Mesh-Electrical'

    @property
    def comm_base_time_per_repeat_us(self) -> float:
        return (self.comm_shared_8tb_bytes / GEMM_COMM_BW + self.comm_stage2_500gb_bytes / QK_COMM_BW) * 1000000.0

    @property
    def comm_time_per_repeat_us(self) -> float:
        return (1.4 if self.layer_major and self.model == 'GPT-like 76.1B' and (self.domain == 'Optical') and (self.kind == 'Linear GEMM') else 1.0) * self.comm_base_time_per_repeat_us

    @property
    def comm_total_time_us(self) -> float:
        return self.comm_time_per_repeat_us * self.repeat

    @property
    def overlap_time_per_repeat_us(self) -> float:
        compute_us = self.time_per_repeat_us if self.domain in PEAK else 0.0
        return max(compute_us, self.comm_time_per_repeat_us)

    @property
    def overlap_total_time_us(self) -> float:
        return self.overlap_time_per_repeat_us * self.repeat
    layer_major: bool = False

class Builder:

    def __init__(self, model: str, dataset: str, sequence: int):
        self.model = model
        self.dataset = dataset
        self.sequence = sequence
        self.rows: list[TraceRow] = []
        self.order = 0

    def add(self, stage: str, operator: str, kind: str, domain: str, repeat: int, ops_per_repeat: float, note: str='', comm_model: str='none', comm_input_bytes: float=0.0, comm_weight_bytes: float=0.0, comm_shared_8tb_bytes: float=0.0, comm_stage2_500gb_bytes: float=0.0, is_moe_ffn_gemm: bool=False) -> None:
        self.order += 1
        self.rows.append(TraceRow(model=self.model, dataset=self.dataset, sequence=self.sequence, order=self.order, stage=stage, operator=operator, kind=kind, domain=domain, repeat=repeat, ops_per_repeat=ops_per_repeat, note=note, comm_model=comm_model, comm_input_bytes=comm_input_bytes, comm_weight_bytes=comm_weight_bytes, comm_shared_8tb_bytes=comm_shared_8tb_bytes, comm_stage2_500gb_bytes=comm_stage2_500gb_bytes, is_moe_ffn_gemm=is_moe_ffn_gemm))

    def add_gemm(self, stage: str, operator: str, domain: str, repeat: int, m: int, k: int, n: int, note: str='', *, is_moe_ffn_gemm: bool=False) -> None:
        input_bytes = m * k
        weight_bytes = k * n
        self.add(stage, operator, 'Linear GEMM', domain, repeat, gemm(m, k, n), note, comm_model='generic_0.75_max_input_weight_8TBps', comm_input_bytes=input_bytes, comm_weight_bytes=weight_bytes, comm_shared_8tb_bytes=0.75 * max(input_bytes, weight_bytes), is_moe_ffn_gemm=is_moe_ffn_gemm)

    def add_sxv(self, stage: str, operator: str, domain: str, repeat: int, ops: int, v_bytes: int, note: str='') -> None:
        self.add(stage, operator, 'Linear GEMM', domain, repeat, ops, note, comm_model='sxv_0.75_V_8TBps', comm_input_bytes=v_bytes, comm_shared_8tb_bytes=0.75 * v_bytes)

    def add_qk(self, stage: str, operator: str, repeat: int, ops: int, q_bytes: int, k_bytes: int, note: str='') -> None:
        self.add(stage, operator, 'Linear GEMM', 'Electrical', repeat, ops, note, comm_model='qk', comm_input_bytes=q_bytes, comm_weight_bytes=k_bytes, comm_shared_8tb_bytes=0.75 * k_bytes, comm_stage2_500gb_bytes=k_bytes / 16 * 0.6 * 4)

    def add_transfer(self, stage: str, operator: str, kind: str, domain: str, repeat: int, bytes_per_repeat: float, note: str='') -> None:
        self.order += 1
        self.rows.append(TraceRow(model=self.model, dataset=self.dataset, sequence=self.sequence, order=self.order, stage=stage, operator=operator, kind=kind, domain=domain, repeat=repeat, bytes_per_repeat=bytes_per_repeat, note=note))

    def add_moe_dispatch(self, stage: str, repeat: int, input_bytes: int) -> None:
        self.order += 1
        self.rows.append(TraceRow(model=self.model, dataset=self.dataset, sequence=self.sequence, order=self.order, stage=stage, operator='MoE route-to-FFN input dispatch (electrical mesh)', kind='Communication', domain='Mesh-Optical', repeat=repeat, bytes_per_repeat=0.75 * input_bytes, note='additional standalone transfer after Top-k; INT8 BSd input, no top-k multiplier', comm_model='moe_dispatch_0.75_input_8TBps', comm_input_bytes=input_bytes, comm_shared_8tb_bytes=0.75 * input_bytes))

def causal_pairs(s: int) -> int:
    return s * (s + 1) // 2

def gemm(m: int, k: int, n: int) -> int:
    return 2 * m * k * n

def dense_gpt_layer_weight_bytes(d: int) -> int:
    return 12 * d * d + 13 * d

def add_dense_gpt_layer(b: Builder, *, repeat: int, d: int, h: int) -> None:
    m, s, t = (BATCH * b.sequence, b.sequence, causal_pairs(b.sequence))
    dh = d // h
    stage = f'Transformer block ×{repeat}'
    b.add_transfer(stage, 'Layer weight prefetch (INT8)', 'HBM read', 'HBM-Weight', repeat, dense_gpt_layer_weight_bytes(d), 'one full block; double-buffer candidate')
    b.add(stage, 'Attention LayerNorm', 'Nonlinear', 'Vector', repeat, 8 * m * d)
    b.add_gemm(stage, 'Fused QKV projection', 'Optical', repeat, m, d, 3 * d)
    b.add_qk(stage, 'Q×Kᵀ', repeat, 2 * BATCH * h * t * dh, m * d, m * d, 'causal lower triangle')
    b.add(stage, 'Scale + causal softmax', 'Nonlinear', 'Vector', repeat, 10 * BATCH * h * t, '10 equivalent vector ops/valid score')
    b.add_sxv(stage, 'Attention probability × V', 'Optical', repeat, 2 * BATCH * h * t * dh, m * d, 'causal lower triangle')
    b.add_transfer(stage, 'Layer KV cache store (FP16)', 'HBM write', 'HBM-KV', repeat, BATCH * s * (2 * h * dh) * 2, 'store K and V after attention use')
    b.add_gemm(stage, 'Attention output projection', 'Optical', repeat, m, d, d)
    b.add(stage, 'Attention residual add', 'Nonlinear', 'Vector', repeat, m * d)
    b.add(stage, 'FFN LayerNorm', 'Nonlinear', 'Vector', repeat, 8 * m * d)
    b.add_gemm(stage, 'FFN up projection', 'Optical', repeat, m, d, 4 * d)
    b.add(stage, 'GELU', 'Nonlinear', 'Vector', repeat, 8 * m * 4 * d, '8 equivalent vector ops/element')
    b.add_gemm(stage, 'FFN down projection', 'Optical', repeat, m, 4 * d, d)
    b.add(stage, 'FFN residual add', 'Nonlinear', 'Vector', repeat, m * d)

def trace_gpt(name: str, layers: int, d: int, h: int, vocab: int, dataset: str, s: int) -> list[TraceRow]:
    m = BATCH * s
    b = Builder(name, dataset, s)
    b.add('Input', 'Token + position embedding add', 'Nonlinear', 'Vector', 1, m * d, 'embedding lookup traffic excluded')
    add_dense_gpt_layer(b, repeat=layers, d=d, h=h)
    b.add('Output', 'Final LayerNorm', 'Nonlinear', 'Vector', 1, 8 * m * d)
    b.add_gemm('Output', 'LM head (last token/sequence)', 'Optical', 1, BATCH, d, vocab)
    return b.rows

def add_deepseek_ffn(b: Builder, repeat: int, stage: str, moe: bool) -> None:
    m, d, active_width = (BATCH * b.sequence, 5120, 12288)
    if moe:
        experts, topk = (160, 6)
        b.add_gemm(stage, 'MoE gate/router linear', 'Optical', repeat, m, d, experts, 'provisional generic communication model')
        b.add(stage, 'Grouped router softmax + Top-k', 'Nonlinear', 'Vector', repeat, 10 * m * experts + 4 * m * topk)
        b.add_moe_dispatch(stage, repeat, m * d)
    b.add_gemm(stage, 'SwiGLU gate projection(s)', 'Optical', repeat, m, d, active_width, 'active width = 12,288; provisional generic communication model for MoE layers', is_moe_ffn_gemm=moe)
    b.add_gemm(stage, 'SwiGLU up projection(s)', 'Optical', repeat, m, d, active_width, 'provisional generic communication model for MoE layers', is_moe_ffn_gemm=moe)
    b.add(stage, 'SiLU + element-wise multiply', 'Nonlinear', 'Vector', repeat, 8 * m * active_width)
    b.add_gemm(stage, 'SwiGLU down projection(s)', 'Optical', repeat, m, active_width, d, 'provisional generic communication model for MoE layers', is_moe_ffn_gemm=moe)
    if moe:
        b.add(stage, 'Gate-weight reduce + shared-expert add', 'Nonlinear', 'Vector', repeat, 12 * m * d)
    b.add(stage, 'FFN residual add', 'Nonlinear', 'Vector', repeat, m * d)

def add_deepseek_mha40_attention(b: Builder, repeat: int, stage: str) -> None:
    m, t = (BATCH * b.sequence, causal_pairs(b.sequence))
    d, h, dh = (5120, 40, 128)
    b.add(stage, 'Attention RMSNorm', 'Nonlinear', 'Vector', repeat, 6 * m * d)
    b.add_gemm(stage, 'Fused QKV projection (MHA-40)', 'Optical', repeat, m, d, 3 * d, 'surrogate standard MHA; 40 heads x 128')
    b.add(stage, 'Q/K RoPE (MHA-40)', 'Nonlinear', 'Vector', repeat, 3 * m * (d + d), 'surrogate: full 128-d RoPE per head')
    b.add_qk(stage, 'Q×Kᵀ (40-head MHA)', repeat, 2 * BATCH * h * t * dh, m * d, m * d, 'causal lower triangle; standard MHA Q/K')
    b.add(stage, 'Scale + causal softmax', 'Nonlinear', 'Vector', repeat, 10 * BATCH * h * t, '40 query heads')
    b.add_sxv(stage, 'Attention probability × V', 'Optical', repeat, 2 * BATCH * h * t * dh, m * d, '40 V heads x 128')
    b.add_transfer(stage, 'Layer KV cache store (FP16)', 'HBM write', 'HBM-KV', repeat, m * (2 * h * dh) * 2, 'standard MHA K+V; no MLA latent cache')
    b.add_gemm(stage, 'Attention output projection', 'Optical', repeat, m, d, d)
    b.add(stage, 'Attention residual add', 'Nonlinear', 'Vector', repeat, m * d)
    b.add(stage, 'FFN/MoE RMSNorm', 'Nonlinear', 'Vector', repeat, 6 * m * d)

def trace_deepseek(dataset: str, s: int) -> list[TraceRow]:
    name = DEEPSEEK_MHA40_NAME
    d, vocab = (5120, 102400)
    m = BATCH * s
    b = Builder(name, dataset, s)
    attention_weights = 4 * d * d + 2 * d
    attention = add_deepseek_mha40_attention
    dense_ffn_weights = 3 * d * 12288
    moe_ffn_weights = 160 * 3 * d * 1536 + 2 * 3 * d * 1536 + d * 160
    b.add_transfer('Dense block 0 ×1', 'Layer weight prefetch (INT8)', 'HBM read', 'HBM-Weight', 1, attention_weights + dense_ffn_weights, 'dense first block; cold-start load')
    attention(b, 1, 'Dense block 0 ×1')
    add_deepseek_ffn(b, 1, 'Dense block 0 ×1', moe=False)
    b.add_transfer('MoE block ×59', 'Layer weight prefetch (INT8)', 'HBM read', 'HBM-Weight', 59, attention_weights + moe_ffn_weights, 'all routed/shared experts; double-buffer candidate')
    attention(b, 59, 'MoE block ×59')
    add_deepseek_ffn(b, 59, 'MoE block ×59', moe=True)
    b.add('Output', 'Final RMSNorm', 'Nonlinear', 'Vector', 1, 6 * m * d)
    b.add_gemm('Output', 'LM head (last token/sequence)', 'Optical', 1, BATCH, d, vocab)
    return b.rows

def all_traces() -> list[TraceRow]:
    rows: list[TraceRow] = []
    for dataset, s in DATASETS.items():
        rows.extend(trace_gpt('GPT-like 76.1B', 60, 10240, 80, 51200, dataset, s))
        rows.extend(trace_gpt('GPT-3 175B', 96, 12288, 96, 51200, dataset, s))
        rows.extend(trace_deepseek(dataset, s))
    return rows

def aggregate_template_schedule(rows: list[TraceRow]) -> dict[tuple[str, str, int], dict[str, float]]:
    cursors: dict[tuple[str, str], float] = defaultdict(float)
    mesh_free: dict[tuple[str, str], float] = defaultdict(float)
    result = {}
    for r in rows:
        if r.domain not in PEAK and r.kind != 'Communication':
            continue
        key = (r.dataset, r.model)
        has_comm = r.comm_lane != 'none'
        start = max(cursors[key], mesh_free[key]) if has_comm else cursors[key]
        comm_duration = r.comm_total_time_us
        compute_end = start + (r.total_time_us if r.domain in PEAK else 0.0)
        comm_end = start + comm_duration
        if has_comm:
            mesh_free[key] = comm_end
        cursors[key] = max(compute_end, comm_end)
        result[r.dataset, r.model, r.order] = {'start_us': start, 'compute_end_us': compute_end, 'comm_end_us': comm_end, 'op_end_us': cursors[key]}
    return result
RESOURCE_TOTAL_COLUMNS = [('optical_gemm_ms', 'Optical GEMM', 'Optical'), ('electrical_gemm_ms', 'Electrical GEMM', 'Electrical'), ('electrical_nonlinear_ms', 'Electrical nonlinear', 'Vector'), ('optical_operator_electrical_comm_ms', 'Optical GEMM communication', 'Mesh-Optical'), ('electrical_gemm_electrical_comm_ms', 'Electrical GEMM communication', 'Mesh-Electrical'), ('hbm_weight_read_ms', 'HBM weight read', 'HBM-Weight'), ('hbm_kv_write_ms', 'HBM KV write', 'HBM-KV')]

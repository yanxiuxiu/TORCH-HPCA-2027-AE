from __future__ import annotations
from settings import config
import math
from dataclasses import dataclass
import generate_prefill_trace as base
from generate_gpt175_fixed_baseline_trace import D, EPS, HEADS, IOJob, LAYERS, RESOURCE_ORDER, VOCAB, FixedBaselineSchedule
MODEL = 'GPT-3 175B (8-block QKV-QK pipeline)'
BLOCKS = config()['torch']['head_blocks']
HEADS_PER_BLOCK = HEADS // BLOCKS

@dataclass(frozen=True)
class DensePipelineModel:
    name: str
    layers: int
    hidden: int
    heads: int
    vocab: int = 51200
GPT175_CONFIG = DensePipelineModel('GPT-3 175B', LAYERS, D, HEADS, VOCAB)
GPT76_CONFIG = DensePipelineModel('GPT-like 76.1B', *config()['torch']['model_dimensions']['gpt76b'])

class HeadPipelineSchedule(FixedBaselineSchedule):

    def __init__(self, dataset: str, sequence: int, comm_mode: str='reuse-original-budget', priority: str='optical-first', relaxed_groups: frozenset[str]=frozenset(), optical_subparts: int=1, model_config: DensePipelineModel=GPT175_CONFIG, source_rows=None):
        assert optical_subparts in (1, 4)
        self.model_config = model_config
        LAYERS, D, HEADS, VOCAB = (model_config.layers, model_config.hidden, model_config.heads, model_config.vocab)
        assert HEADS % BLOCKS == 0 and D % HEADS == 0
        HEADS_PER_BLOCK = HEADS // BLOCKS
        self.layer_repeats = LAYERS
        self.dataset, self.sequence = (dataset, sequence)
        self.optical_subparts = optical_subparts
        self.sub_groups = {}
        self.comm_mode, self.priority = (comm_mode, priority)
        self.relaxed_groups = relaxed_groups
        self.rows = list(source_rows) if source_rows is not None else base.trace_gpt(model_config.name, LAYERS, D, HEADS, VOCAB, dataset, sequence)
        lookup = {r.operator: r for r in self.rows if r.domain in base.PEAK}
        self.original_rows = lookup
        original = base.aggregate_template_schedule(self.rows)
        self.reference_end_us = max((s['op_end_us'] for s in original.values()))
        self.events, self.operations, self.jobs = ([], [], [])
        self.mesh_free = 0.0

        def normal(r, ready: float):
            comm = r.comm_total_time_us
            if r.domain == 'Optical' and self.optical_subparts == 4:
                parts = []
                for index in range(4):
                    part_comm = comm / 3 if index < 3 else 0.0
                    start = max(ready, self.mesh_free) if part_comm else ready
                    part = self.add_op(f'{r.operator} [sub {index + 1}/4]', r.domain, r.total_time_us / 4, part_comm, r.comm_lane, start, r.repeat, parent_operator=r.operator, sub_index=index + 1, compute_fraction=0.25, comm_fraction=1 / 3 if index < 3 else 0.0, phase='Optical 4-sub')
                    parts.append(part)
                    ready = part['op_end_us']
                self.sub_groups[r.operator] = parts
                return parts[-1]
            start = max(ready, self.mesh_free) if comm else ready
            return self.add_op(r.operator, r.domain, r.total_time_us, comm, r.comm_lane, start, r.repeat)
        now = 0.0
        for name in ('Token + position embedding add', 'Attention LayerNorm'):
            if name in lookup:
                now = normal(lookup[name], now)['op_end_us']
        qkv = lookup['Fused QKV projection']
        qk = lookup['Q×Kᵀ']
        original_gen_comm = qkv.comm_total_time_us
        score_comm = qk.comm_total_time_us
        self.qk_gen, self.v_gen, self.score_ops = ([], [], [])
        generation_index = score_index = 0
        gen_available, score_available = (now, now)
        while generation_index < 2 * BLOCKS or score_index < BLOCKS:
            gen_ready = gen_available if generation_index < 2 * BLOCKS else math.inf
            score_ready = max(self.qk_gen[score_index]['op_end_us'], score_available) if score_index < len(self.qk_gen) and score_index < BLOCKS else math.inf
            start = max(self.mesh_free, min(gen_ready, score_ready))
            assert math.isfinite(start)
            ready_gen, ready_score = (gen_ready <= start + EPS, score_ready <= start + EPS)
            choose_gen = ready_gen and (not ready_score or priority == 'optical-first')
            if choose_gen:
                is_qk = generation_index < BLOCKS
                block = generation_index if is_qk else generation_index - BLOCKS
                fraction = (2 / 3 if is_qk else 1 / 3) / BLOCKS
                width = (2 * D if is_qk else D) // BLOCKS
                if comm_mode == 'reuse-original-budget':
                    comm_us = original_gen_comm * fraction
                else:
                    m = base.BATCH * sequence
                    comm_us = 1.0 * 0.75 * max(m * D, D * width) / base.GEMM_COMM_BW * 1000000.0 * LAYERS
                token = f'Q{block + 1}K{block + 1}' if is_qk else f'V{block + 1}'
                name = f'{token} generation (heads {block * HEADS_PER_BLOCK}-{(block + 1) * HEADS_PER_BLOCK - 1})'
                op = self.add_op(name, 'Optical', qkv.total_time_us * fraction, comm_us, 'Mesh-Optical', start, LAYERS, head_block=block + 1, phase='QK generation' if is_qk else 'V generation')
                (self.qk_gen if is_qk else self.v_gen).append(op)
                gen_available = op['op_end_us']
                generation_index += 1
            else:
                name = f'QxK{score_index + 1} ({HEADS_PER_BLOCK} heads)'
                op = self.add_op(name, 'Electrical', qk.total_time_us / BLOCKS, score_comm / BLOCKS, 'Mesh-Electrical', start, LAYERS, head_block=score_index + 1, phase='QK scores')
                self.score_ops.append(op)
                score_available = op['op_end_us']
                score_index += 1
        self.generation_end_us = self.v_gen[-1]['op_end_us']
        self.score_end_us = self.score_ops[-1]['op_end_us']
        now = max(self.generation_end_us, self.score_end_us)
        for r in self.rows:
            if r.domain not in base.PEAK or r.operator in ('Token + position embedding add', 'Attention LayerNorm', 'Fused QKV projection', 'Q×Kᵀ'):
                continue
            now = normal(r, now)['op_end_us']
        self.baseline_end_us = now
        self.optical_end_us = max((o['compute_end_us'] for o in self.operations if o['domain'] == 'Optical'))
        self.by_operator = {o['operator']: o for o in self.operations}
        for name, parts in self.sub_groups.items():
            self.by_operator[name] = {'operator': name, 'domain': 'Optical', 'repeat': parts[0]['repeat'], 'start_us': parts[0]['start_us'], 'op_end_us': parts[-1]['op_end_us'], 'compute_end_us': parts[-1]['compute_end_us'], 'comm_end_us': parts[2]['comm_end_us']}
        self.by_operator['Fused QKV projection'] = {'start_us': self.qk_gen[0]['start_us'], 'op_end_us': self.generation_end_us, 'compute_end_us': self.v_gen[-1]['compute_end_us']}
        self.by_operator['Q×Kᵀ'] = {'start_us': self.score_ops[0]['start_us'], 'op_end_us': self.score_end_us, 'compute_end_us': self.score_ops[-1]['compute_end_us']}
        self.fixed_mesh = sorted(((e['start_us'], e['end_us']) for e in self.events if e['kind'] == 'GEMM communication'))
        self.gaps = []
        cursor = 0.0
        for start, end in self.fixed_mesh:
            if start > cursor + EPS:
                self.gaps.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < now - EPS:
            self.gaps.append((cursor, now))
        requests = [('Attention LN', 'Attention LayerNorm', 2 * D), ('FFN LN', 'FFN LayerNorm', 2 * D), ('O', 'Attention output projection', D * D + D), ('Up', 'FFN up projection', 4 * D * D + 4 * D), ('Down', 'FFN down projection', 4 * D * D + D)]
        for op in self.qk_gen + self.v_gen:
            width = (2 * D if op['phase'] == 'QK generation' else D) // BLOCKS
            requests.append((op['operator'], op['operator'], D * width + width))
        for group, operator, n in requests:
            op = self.by_operator[operator]
            preferred = op['compute_end_us']
            release = op['start_us'] if group in relaxed_groups else preferred
            self.jobs.append(IOJob(f'W:{group}', group, 'HBM-Weight', n * LAYERS, n * LAYERS, release, preferred))
        release_kv = max(self.score_end_us, self.generation_end_us)
        n = 4 * base.BATCH * sequence * D * LAYERS
        self.jobs.append(IOJob('KV', 'KV', 'HBM-KV', n, n, release_kv, release_kv))

    def add_op(self, name, domain, compute, comm, lane, start, repeat, **extra):
        compute_end, comm_end = (start + compute, start + comm)
        op = {'operator': name, 'domain': domain, 'repeat': repeat, 'compute_us': compute, 'comm_us': comm, 'comm_lane': lane, 'start_us': start, 'compute_end_us': compute_end, 'comm_end_us': comm_end, 'op_end_us': max(compute_end, comm_end), **extra}
        self.operations.append(op)
        scope = -2 if repeat == self.layer_repeats else -1
        self.event(name, domain, start, compute_end, 'Compute', scope=scope, repeat=repeat, resources=f'{domain}Compute', frozen_baseline=True, frozen_original_template=False, **extra)
        if comm:
            assert start >= self.mesh_free - EPS
            self.event(name, lane, start, comm_end, 'GEMM communication', scope=scope, repeat=repeat, resources='ElectricalMesh', frozen_baseline=True, frozen_original_template=False, **extra)
            self.mesh_free = comm_end
        return op

    def validate(self):
        super().validate()
        for name, parts in self.sub_groups.items():
            row = self.original_rows[name]
            expected_comm = row.comm_total_time_us
            assert len(parts) == 4
            assert all((abs(p['compute_us'] - row.total_time_us / 4) < EPS for p in parts))
            assert all((abs(p['comm_us'] - expected_comm / 3) < EPS for p in parts[:3]))
            assert parts[-1]['comm_us'] == 0
            assert all((abs(b['start_us'] - max(a['compute_end_us'], a['comm_end_us'])) < EPS for a, b in zip(parts, parts[1:])))
            duration = parts[-1]['op_end_us'] - parts[0]['start_us']
            expected = 3 * max(row.total_time_us / 4, expected_comm / 3) + row.total_time_us / 4
            assert abs(duration - expected) < EPS
        assert sum((j.total_bytes for j in self.jobs if j.domain == 'HBM-Weight')) == self.layer_repeats * base.dense_gpt_layer_weight_bytes(self.model_config.hidden)
        for scores, generation in zip(self.score_ops, self.qk_gen):
            assert scores['start_us'] >= generation['op_end_us'] - EPS
        ordered = self.qk_gen + self.v_gen
        assert all((b['start_us'] >= a['op_end_us'] - EPS for a, b in zip(ordered, ordered[1:])))
        for domain in ('Optical', 'Electrical', 'Vector'):
            spans = sorted(((e['start_us'], e['end_us']) for e in self.events if e['domain'] == domain))
            assert all((b[0] >= a[1] - EPS for a, b in zip(spans, spans[1:])))
            expected = sum((r.total_time_us for r in self.rows if r.domain == domain))
            assert abs(sum((b - a for a, b in spans)) - expected) < EPS
        if self.comm_mode == 'reuse-original-budget':
            for domain in ('Mesh-Optical', 'Mesh-Electrical'):
                value = sum((e['end_us'] - e['start_us'] for e in self.events if e['domain'] == domain))
                expected = sum((r.comm_total_time_us for r in self.rows if r.comm_lane == domain))
                assert abs(value - expected) < EPS
        for e in self.events:
            if e['domain'] == 'HBM-KV':
                assert e['start_us'] >= max(self.score_end_us, self.generation_end_us) - EPS

    def describe(self):
        totals = {d: 0.0 for d in RESOURCE_ORDER}
        for e in self.events:
            totals[e['domain']] += e.get('hbm_service_us', e['end_us'] - e['start_us']) / 1000
        endpoints = sorted(set([0.0, self.latency_us] + [t for e in self.events for t in (e['start_us'], e['end_us'])]))
        parts = {d: 0.0 for d in RESOURCE_ORDER}
        for a, b in zip(endpoints, endpoints[1:]):
            midpoint = (a + b) / 2
            active = [e['domain'] for e in self.events if e['start_us'] <= midpoint < e['end_us']]
            assert active
            winner = min(active, key=RESOURCE_ORDER.index)
            parts[winner] += (b - a) / 1000
        assert abs(sum(parts.values()) - self.latency_us / 1000) < EPS
        overlap = sum((max(0.0, min(a['compute_end_us'], b['compute_end_us']) - max(a['start_us'], b['start_us'])) for a in self.qk_gen + self.v_gen for b in self.score_ops))
        io_mesh_ms = sum((e['end_us'] - e['start_us'] for e in self.events if e['kind'] == 'HBM pipeline')) / 1000
        windows = {'qkv': [self.qk_gen[0]['start_us'] / 1000, self.generation_end_us / 1000], 'qk': [self.score_ops[0]['start_us'] / 1000, self.score_end_us / 1000], 'ffn_up': [self.by_operator['FFN up projection']['start_us'] / 1000, self.by_operator['FFN up projection']['op_end_us'] / 1000], 'ffn_down': [self.by_operator['FFN down projection']['start_us'] / 1000, self.by_operator['FFN down projection']['op_end_us'] / 1000]}
        return {'dataset': self.dataset, 'sequence': self.sequence, 'source_model': self.model_config.name, 'batch': base.BATCH, 'layer_count': self.layer_repeats, 'hidden_size': self.model_config.hidden, 'heads': self.model_config.heads, 'heads_per_block': self.model_config.heads // BLOCKS, 'head_dim': self.model_config.hidden // self.model_config.heads, 'scope': '8_head_block_pipeline_on_aggregate_operator_template', 'comm_mode': self.comm_mode, 'priority': self.priority, 'baseline_locked': False, 'baseline_latency_ms': self.reference_end_us / 1000, 'pipeline_skeleton_ms': self.baseline_end_us / 1000, 'latency_ms': self.latency_us / 1000, 'io_spill_ms': (self.latency_us - self.baseline_end_us) / 1000, 'resource_totals_ms': totals, 'critical_parts_ms': parts, 'overlap_compute_ms': overlap / 1000, 'generation_end_ms': self.generation_end_us / 1000, 'qk_end_ms': self.score_end_us / 1000, 'kv_release_ms': max(self.score_end_us, self.generation_end_us) / 1000, 'io_mesh_busy_ms': io_mesh_ms, 'all_mesh_busy_ms': io_mesh_ms + totals['Mesh-Optical'] + totals['Mesh-Electrical'], 'relaxed_groups': sorted(self.relaxed_groups), 'operator_windows_ms': windows, 'prefetch_deadline_misses': len(self.late_jobs())}

def with_io(dataset, sequence, mode, priority, optical_subparts=1, *, model_config=GPT175_CONFIG):
    strict = HeadPipelineSchedule(dataset, sequence, mode, priority, optical_subparts=optical_subparts, model_config=model_config).run()
    late = frozenset((j.group for j in strict.late_jobs() if j.domain == 'HBM-Weight'))
    if late:
        adaptive = HeadPipelineSchedule(dataset, sequence, mode, priority, late, optical_subparts=optical_subparts, model_config=model_config).run()
        if adaptive.latency_us <= strict.latency_us + EPS:
            return adaptive
    return strict

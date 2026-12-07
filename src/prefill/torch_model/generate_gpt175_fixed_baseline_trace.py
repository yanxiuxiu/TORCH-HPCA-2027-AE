from __future__ import annotations
from settings import config
import math
from dataclasses import dataclass
import generate_prefill_trace as base
REAL_MODEL = 'GPT-3 175B (real pipeline)'
LAYERS, D, HEADS, VOCAB = config()['torch']['model_dimensions']['opt175b']
EPS = 1e-07
RESOURCE_ORDER = ['Optical', 'Electrical', 'Vector', 'Mesh-Optical', 'Mesh-Electrical', 'HBM-Weight', 'HBM-KV']
WEIGHTS_PER_LAYER = {'Attention LN': ('Attention LayerNorm', 2 * D), 'QKV': ('Fused QKV projection', 3 * D * D + 3 * D), 'O': ('Attention output projection', D * D + D), 'FFN LN': ('FFN LayerNorm', 2 * D), 'Up': ('FFN up projection', 4 * D * D + 4 * D), 'Down': ('FFN down projection', 4 * D * D + D)}

@dataclass
class IOJob:
    job_id: str
    group: str
    domain: str
    total_bytes: int
    remaining_bytes: int
    release_us: float
    preferred_release_us: float
    finish_us: float | None = None

class FixedBaselineSchedule:
    layer_repeats = LAYERS

    def __init__(self, dataset: str, sequence: int, relaxed_groups: frozenset[str]=frozenset()):
        self.dataset, self.sequence = (dataset, sequence)
        self.relaxed_groups = relaxed_groups
        self.rows = base.trace_gpt('GPT-3 175B', LAYERS, D, HEADS, VOCAB, dataset, sequence)
        self.frozen = base.aggregate_template_schedule(self.rows)
        self.events: list[dict] = []
        self.operations: list[dict] = []
        self.jobs: list[IOJob] = []
        for r in self.rows:
            if r.domain not in base.PEAK:
                continue
            times = self.frozen[dataset, r.model, r.order]
            compute_us = r.total_time_us
            comm_us = r.comm_total_time_us
            self.operations.append({'operator': r.operator, 'domain': r.domain, 'repeat': r.repeat, 'compute_us': compute_us, 'comm_us': comm_us, 'comm_lane': r.comm_lane, **times})
            scope = -2 if r.repeat == LAYERS else -1
            self.event(r.operator, r.domain, times['start_us'], times['compute_end_us'], 'Compute', scope=scope, repeat=r.repeat, resources=f'{r.domain}Compute', frozen_baseline=True)
            if comm_us > 0:
                self.event(r.operator, r.comm_lane, times['start_us'], times['comm_end_us'], 'GEMM communication', scope=scope, repeat=r.repeat, resources='ElectricalMesh', frozen_baseline=True)
        self.by_operator = {o['operator']: o for o in self.operations}
        self.baseline_end_us = max((o['op_end_us'] for o in self.operations))
        self.optical_end_us = max((o['compute_end_us'] for o in self.operations if o['domain'] == 'Optical'))
        self.fixed_mesh = sorted(((e['start_us'], e['end_us']) for e in self.events if e['kind'] == 'GEMM communication'))
        self.gaps: list[tuple[float, float]] = []
        cursor = 0.0
        for start, end in self.fixed_mesh:
            if start > cursor + EPS:
                self.gaps.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < self.baseline_end_us - EPS:
            self.gaps.append((cursor, self.baseline_end_us))
        for group, (operator, n) in WEIGHTS_PER_LAYER.items():
            op = self.by_operator[operator]
            preferred = op['compute_end_us']
            release = op['start_us'] if group in relaxed_groups else preferred
            total = n * LAYERS
            self.jobs.append(IOJob(f'W:{group}', group, 'HBM-Weight', total, total, release, preferred))
        qk_end = self.by_operator['Q×Kᵀ']['op_end_us']
        total_kv = 4 * base.BATCH * sequence * D * LAYERS
        self.jobs.append(IOJob('KV', 'KV', 'HBM-KV', total_kv, total_kv, qk_end, qk_end))

    def event(self, operator: str, domain: str, start: float, end: float, kind: str, scope: int=-2, **extra) -> None:
        if end <= start + 1e-10:
            return
        self.events.append({'layer': scope, 'operator': operator, 'domain': domain, 'start_us': start, 'end_us': end, 'kind': kind, 'bytes': 0, **extra})

    @property
    def tail_us(self) -> float:
        return (base.CHIP_ARRAY_SIDE * base.CORES_PER_CHIP_SIDE - 1) * base.CORE_HOP_LATENCY_S * 1000000.0

    def transfer(self, job: IOJob, start: float, amount: int, gap_index: int) -> float:
        start = max(start, job.release_us)
        assert amount > 0 and amount <= job.remaining_bytes
        hbm_base_us = amount / base.HBM_BW[job.domain] * 1000000.0
        hbm_us = 1.0 * hbm_base_us
        bulk_us = amount * base.hbm_bulk_seconds_per_byte(job.domain) * 1000000.0
        end = start + bulk_us + self.tail_us
        self.event(f'Weight load {job.group}' if job.domain == 'HBM-Weight' else 'KV cache store', job.domain, start, end, 'HBM pipeline', repeat=self.layer_repeats, io_job_id=job.job_id, hbm_service_us=hbm_us, hbm_base_service_us=hbm_base_us, hbm_end_us=start + hbm_us, mesh_tail_us=self.tail_us, release_us=job.release_us, preferred_release_us=job.preferred_release_us, restriction_relaxed=start < job.preferred_release_us - EPS, gap_index=gap_index, spill_after_baseline=gap_index < 0, resources='HBM|ElectricalMesh', frozen_baseline=False)
        self.events[-1]['bytes'] = amount
        job.remaining_bytes -= amount
        if not job.remaining_bytes:
            job.finish_us = end
        return end

    def ready_jobs(self, now: float) -> list[IOJob]:
        ready = [j for j in self.jobs if j.remaining_bytes and j.release_us <= now + EPS]
        return sorted(ready, key=lambda j: (0 if j.domain == 'HBM-KV' else 1, j.release_us, self.jobs.index(j)))

    def run(self) -> 'FixedBaselineSchedule':
        for gap_index, (lo, hi) in enumerate(self.gaps):
            now = lo
            while now + self.tail_us < hi - EPS:
                ready = self.ready_jobs(now)
                if not ready:
                    later = [j.release_us for j in self.jobs if j.remaining_bytes and now + EPS < j.release_us < hi - self.tail_us]
                    if not later:
                        break
                    now = min(later)
                    continue
                available = hi - now
                selected, amount = (None, 0)
                for job in ready:
                    seconds_per_byte = base.hbm_bulk_seconds_per_byte(job.domain)
                    full_us = job.remaining_bytes * seconds_per_byte * 1000000.0 + self.tail_us
                    if full_us <= available + EPS:
                        selected, amount = (job, job.remaining_bytes)
                        break
                    capacity = int((available - self.tail_us) / 1000000.0 / seconds_per_byte)
                    capacity = capacity // base.HBM_TRANSFER_PACKET_BYTES * base.HBM_TRANSFER_PACKET_BYTES
                    if capacity:
                        selected, amount = (job, min(capacity, job.remaining_bytes))
                        break
                if selected is None:
                    break
                now = self.transfer(selected, now, amount, gap_index)
                assert now <= hi + EPS
        now = self.baseline_end_us
        for job in sorted(self.jobs, key=lambda j: (j.release_us, self.jobs.index(j))):
            if job.remaining_bytes:
                now = self.transfer(job, max(now, job.release_us), job.remaining_bytes, -1)
        self.latency_us = max(self.baseline_end_us, now, max((e['end_us'] for e in self.events)))
        self.validate()
        return self

    def late_jobs(self) -> list[IOJob]:
        return [j for j in self.jobs if (j.finish_us or math.inf) > self.optical_end_us + EPS]

    def validate(self) -> None:
        assert sum((n for _, n in WEIGHTS_PER_LAYER.values())) == base.dense_gpt_layer_weight_bytes(D)
        for op in self.operations:
            records = [e for e in self.events if e['operator'] == op['operator'] and e['frozen_baseline']]
            compute = next((e for e in records if e['kind'] == 'Compute'))
            assert compute['start_us'] == op['start_us']
            assert compute['end_us'] == op['compute_end_us']
            if op['comm_us']:
                comm = next((e for e in records if e['kind'] == 'GEMM communication'))
                assert comm['start_us'] == op['start_us']
                assert comm['end_us'] == op['comm_end_us']
        mesh = sorted(((e['start_us'], e['end_us']) for e in self.events if 'ElectricalMesh' in e['resources']))
        assert all((b[0] >= a[1] - EPS for a, b in zip(mesh, mesh[1:]))), 'shared-mesh overlap'
        qk_end = self.by_operator['Q×Kᵀ']['op_end_us']
        for e in self.events:
            if e['kind'] != 'HBM pipeline':
                continue
            assert e['start_us'] >= e['release_us'] - EPS
            if e['domain'] == 'HBM-KV':
                assert e['start_us'] >= qk_end - EPS
            if e['gap_index'] >= 0:
                lo, hi = self.gaps[e['gap_index']]
                assert e['start_us'] >= lo - EPS and e['end_us'] <= hi + EPS
            if e['restriction_relaxed']:
                assert e['io_job_id'].removeprefix('W:') in self.relaxed_groups
        for job in self.jobs:
            assert job.remaining_bytes == 0
            assert sum((e['bytes'] for e in self.events if e.get('io_job_id') == job.job_id)) == job.total_bytes

    def describe(self) -> dict:
        totals = {d: 0.0 for d in RESOURCE_ORDER}
        parts = {d: 0.0 for d in RESOURCE_ORDER}
        for e in self.events:
            duration = e.get('hbm_service_us', e['end_us'] - e['start_us'])
            totals[e['domain']] += duration / 1000
            if e['kind'] == 'HBM pipeline' and e['end_us'] > self.baseline_end_us:
                parts[e['domain']] += max(0.0, e['end_us'] - max(e['start_us'], self.baseline_end_us)) / 1000
        for op in self.operations:
            winner = op['comm_lane'] if op['comm_us'] > op['compute_us'] else op['domain']
            parts[winner] += (op['op_end_us'] - op['start_us']) / 1000
        assert abs(sum(parts.values()) - self.latency_us / 1000) < EPS
        io = [e for e in self.events if e['kind'] == 'HBM pipeline']
        io_mesh_ms = sum((e['end_us'] - e['start_us'] for e in io)) / 1000
        late = self.late_jobs()
        windows = {name: [self.by_operator[operator]['start_us'] / 1000, self.by_operator[operator]['op_end_us'] / 1000] for name, operator in (('qkv', 'Fused QKV projection'), ('qk', 'Q×Kᵀ'), ('ffn_up', 'FFN up projection'), ('ffn_down', 'FFN down projection'))}
        return {'dataset': self.dataset, 'sequence': self.sequence, 'scope': 'fixed_original_aggregate_operator_template', 'baseline_locked': True, 'baseline_latency_ms': self.baseline_end_us / 1000, 'kv_release_operator': 'Q×Kᵀ', 'kv_release_ms': self.by_operator['Q×Kᵀ']['op_end_us'] / 1000, 'latency_ms': self.latency_us / 1000, 'io_spill_ms': (self.latency_us - self.baseline_end_us) / 1000, 'relaxed_groups': sorted(self.relaxed_groups), 'resource_totals_ms': totals, 'critical_parts_ms': parts, 'io_mesh_busy_ms': io_mesh_ms, 'all_mesh_busy_ms': io_mesh_ms + totals['Mesh-Optical'] + totals['Mesh-Electrical'], 'late_jobs': [j.job_id for j in late], 'prefetch_deadline_misses': len(late), 'max_prefetch_tail_us': max(((j.finish_us or 0.0) - self.optical_end_us for j in late), default=0.0), 'operator_windows_ms': windows, 'io_segments': len(io), 'baseline_intervals_changed': 0}

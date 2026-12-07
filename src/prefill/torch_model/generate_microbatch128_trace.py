from __future__ import annotations
from settings import config
import math
from dataclasses import dataclass, replace
import generate_prefill_trace as base
import generate_qkv_qk_overlap_trace as ov
BATCH = config()['torch']['batch_large']
SRAM = config()['torch']['sram_bytes']
CAPACITY_POLICY = 'enforce_modeled_sram_ignore_hbm_capacity'
DOMAINS = ov.DOMAINS
EPS = 1e-06
TAIL_US = (base.CHIP_ARRAY_SIDE * base.CORES_PER_CHIP_SIDE - 1) * base.CORE_HOP_LATENCY_S * 1000000.0

def rows_for_batch(batch):
    previous = base.BATCH
    try:
        base.BATCH = batch
        return [replace(r, layer_major=True) for r in base.all_traces() if r.model in ov.VARIANTS]
    finally:
        base.BATCH = previous

@dataclass
class Job:
    operator: str
    domain: str
    layer: int
    micro: int
    total: int
    remaining: int
    release: float
    order: int
    start: float | None = None
    finish: float | None = None

def priority_parts(events, end_us):
    changes = [(0.0, 0, 0), (end_us, 0, 0)]
    for e in events:
        d = DOMAINS.index(e['domain'])
        changes.extend(((e['start_us'], d, 1), (e['end_us'], d, -1)))
    changes.sort()
    counts = [0] * len(DOMAINS)
    parts = dict.fromkeys(DOMAINS + ['Idle'], 0.0)
    previous = 0.0
    for time, domain, delta in changes:
        winner = next((d for d, n in enumerate(counts) if n), None)
        parts[DOMAINS[winner] if winner is not None else 'Idle'] += (time - previous) / 1000
        counts[domain] += delta
        previous = time
    assert math.isclose(sum(parts.values()), end_us / 1000, abs_tol=1e-06)
    return parts

class MicroSchedule:

    def __init__(self, small, large, naive=False, workspace_bytes=0):
        self.microbatch = config()['torch']['microbatch']
        self.groups, remainder = divmod(BATCH, self.microbatch)
        if remainder:
            raise ValueError('Batch must be divisible by the microbatch size')
        self.capacity_policy = CAPACITY_POLICY
        if workspace_bytes < 0 or not math.isfinite(workspace_bytes):
            raise ValueError('workspace_bytes must be finite and nonnegative')
        transform = ov.naive_rows if naive else ov.overlap_rows
        self.rows, self.large = (transform(small), transform(large))
        self.original, self.dataset = (small[0].model, small[0].dataset)
        self.sequence, self.naive = (small[0].sequence, naive)
        self.model = (ov.NAIVE_VARIANTS if naive else ov.VARIANTS)[self.original][0]
        self.is_moe = self.original == base.DEEPSEEK_MHA40_NAME
        self.d = 5120 if self.is_moe else 10240 if '76.1' in self.original else 12288
        self.input_bytes = BATCH * self.sequence * self.d
        self.activation_bytes = self.microbatch * self.sequence * (77860 if self.is_moe else 10 * self.d)
        self.kv_bytes = 4 * self.microbatch * self.sequence * self.d
        if any((int(r.bytes_per_repeat) != self.kv_bytes for r in self.rows if r.domain == 'HBM-KV')):
            raise ValueError('row batch size must match the execution configuration')
        self.workspace = int(workspace_bytes)
        self.fixed = self.input_bytes + self.activation_bytes + self.kv_bytes + self.workspace
        self.resident, self.peak = (0, self.fixed)
        self.events, self.layers, self.micros, self.memory, self.jobs = ([], [], [], [], [])
        self.templates, self.layer_stages, self.weights = ({}, [], {})
        for r in self.rows:
            if r.domain != 'HBM-Weight':
                continue
            stage = r.stage
            group = [x for x in self.rows if x.stage == stage]
            self.weights[stage] = [(x.operator, int(n), x.order) for x, n in ov.weight_groups(group)]
            operators = [replace(x, repeat=1) for x in group if not x.domain.startswith('HBM')]
            self.templates[stage] = self.make_template(operators)
            self.layer_stages.extend([stage] * r.repeat)
            if self.fixed + int(r.bytes_per_repeat) > SRAM:
                raise ValueError(f'{self.original} {self.dataset}: fixed reserve + layer weight exceeds SRAM')
        self.latency_us = 0.0

    def make_template(self, rows):
        return ov.OverlapSchedule(rows, self.model).run()

    def validate_readiness(self, timing):
        assert math.isclose(timing['qk_ready_us'], timing['qkv_start_us'] + timing['qkv_compute_us'] / 8, abs_tol=EPS)

    def memory_change(self, time, delta, reason, layer):
        self.resident += delta
        used = self.fixed + self.resident
        assert self.resident >= 0 and used <= SRAM, (used, reason)
        self.peak = max(self.peak, used)
        self.memory.append(dict(time_us=time, layer_id=layer, delta_weight_bytes=delta, resident_weight_bytes=self.resident, reserved_sram_bytes=used, reason=reason))

    def make_weights(self, layer, release):
        jobs = [Job(name, 'HBM-Weight', layer, -1, n, n, release, order) for name, n, order in self.weights[self.layer_stages[layer]]]
        self.jobs.extend(jobs)
        return jobs

    def transfer(self, job, time, amount, active_layer, micro, prefetch=False):
        assert amount > 0 and amount <= job.remaining and (time + EPS >= job.release)
        if job.domain == 'HBM-Weight':
            self.memory_change(time, amount, 'reserve incoming weight bytes', job.layer)
        duration = amount * base.hbm_bulk_seconds_per_byte(job.domain) * 1000000.0 + TAIL_US
        service = amount / base.HBM_BW[job.domain] * 1.0 * 1000000.0
        self.events.append(dict(domain=job.domain, operator=job.operator, kind='HBM transfer', layer_id=active_layer, target_layer_id=job.layer, microbatch_id=micro, start_us=time, end_us=time + duration, duration_us=duration, bytes=amount, hbm_service_us=service, release_us=job.release, order=job.order, is_prefetch=prefetch, ops=0, phase=''))
        job.start = time if job.start is None else job.start
        job.remaining -= amount
        if job.remaining == 0:
            job.finish = time + duration
        return time + duration

    def blocking_weights(self, jobs, time, layer):
        for job in jobs:
            if job.remaining:
                time = self.transfer(job, time, job.remaining, layer, -1)
        return time

    def add_template(self, template, offset, layer, micro):
        for e in template.events:
            self.events.append(dict(domain=e['domain'], operator=e['operator'], kind=e['kind'], layer_id=layer, target_layer_id=layer, microbatch_id=micro, order=e['order'], start_us=offset + e['start_us'], end_us=offset + e['end_us'], duration_us=e['duration_us'], bytes=0, hbm_service_us=0, release_us=offset, is_prefetch=False, ops=e.get('ops', 0), phase=e.get('comm_phase', '')))
            for key in ('head_block', 'sub_index', 'parent_operator', 'compute_fraction', 'comm_fraction'):
                if key in e:
                    self.events[-1][key] = e[key]

    def edge_stage(self, stage, time, layer):
        rows = [r for r in self.large if r.stage == stage]
        if not rows:
            return time
        template = self.make_template(rows)
        self.add_template(template, time, layer, -1)
        return time + template.latency_us

    def run(self):
        time = self.edge_stage('Input', 0.0, -1)
        current = self.make_weights(0, time)
        for layer, stage in enumerate(self.layer_stages):
            layer_start = time
            prefetched = sum((j.total - j.remaining for j in current))
            time = self.blocking_weights(current, time, layer)
            compute_start = time
            next_jobs = self.make_weights(layer + 1, time) if self.is_moe and layer + 1 < len(self.layer_stages) else []
            template = self.templates[stage]
            kv_row = next((r for r in self.rows if r.stage == stage and r.domain == 'HBM-KV'))
            pv = next((r for r in template.rows if 'probability' in r.operator and 'V' in r.operator))
            kv_tail = 0.0
            for micro in range(self.groups):
                begin = time
                self.add_template(template, begin, layer, micro)
                end = begin + template.latency_us
                release = begin + template.times[pv.order]['op_end_us']
                kv = Job('KV cache store', 'HBM-KV', layer, micro, int(kv_row.bytes_per_repeat), int(kv_row.bytes_per_repeat), release, kv_row.order)
                self.jobs.append(kv)
                frees = sorted(((begin + template.times[o]['op_end_us'], n) for _, n, o in self.weights[stage])) if micro == self.groups - 1 else []
                free_index = 0

                def advance_frees(t):
                    nonlocal free_index
                    while free_index < len(frees) and frees[free_index][0] <= t + EPS:
                        ft, n = frees[free_index]
                        self.memory_change(ft, -n, f'last use in microbatch {self.groups - 1}', layer)
                        free_index += 1

                def fill_gap(start, stop):
                    cursor = start
                    while cursor < stop - EPS:
                        advance_frees(cursor)
                        candidates = [kv] if kv.remaining and kv.release <= cursor + EPS else []
                        candidates += [j for j in next_jobs if j.remaining]
                        job = next((j for j in candidates if j.domain == 'HBM-KV' or SRAM - self.fixed - self.resident > 0), None)
                        milestones = [stop]
                        if kv.remaining and kv.release > cursor + EPS:
                            milestones.append(kv.release)
                        if free_index < len(frees):
                            milestones.append(frees[free_index][0])
                        limit = min(milestones)
                        if job is None:
                            cursor = limit
                            continue
                        room = SRAM - self.fixed - self.resident if job.domain == 'HBM-Weight' else job.remaining
                        rate = base.hbm_bulk_seconds_per_byte(job.domain) * 1000000.0
                        available = max(0, int((limit - cursor - TAIL_US) / rate))
                        amount = min(job.remaining, room, available)
                        if amount < job.remaining:
                            amount = amount // base.HBM_TRANSFER_PACKET_BYTES * base.HBM_TRANSFER_PACKET_BYTES
                        if amount <= 0:
                            cursor = limit
                            continue
                        cursor = self.transfer(job, cursor, amount, layer, micro, job.domain == 'HBM-Weight')
                    advance_frees(stop)
                mesh = sorted(((begin + e['start_us'], begin + e['end_us']) for e in template.events if e['domain'].startswith('Mesh-')))
                cursor = begin
                for a, b in mesh:
                    if a > cursor:
                        fill_gap(cursor, a)
                    cursor = max(cursor, b)
                if cursor < end:
                    fill_gap(cursor, end)
                advance_frees(end)
                time = end
                if kv.remaining:
                    time = self.transfer(kv, time, kv.remaining, layer, micro)
                kv_tail += time - end
                pair = template.pairs[0]
                timing = {k: v + begin if k.endswith('_us') and k not in ('qkv_compute_us', 'mesh_wait_us', 'compute_overlap_us', 'rope_budget_us', 'qkv_pre_comm_us') else v for k, v in pair.items()}
                self.micros.append(dict(layer_id=layer, microbatch_id=micro, start_us=begin, compute_end_us=end, end_us=time, kv_release_us=release, kv_finish_us=kv.finish, kv_tail_us=time - end, **timing))
            self.layers.append(dict(layer_id=layer, stage=stage, start_us=layer_start, weight_ready_us=compute_start, compute_start_us=compute_start, end_us=time, weight_bytes=sum((j.total for j in current)), prefetched_bytes=prefetched, blocking_weight_us=compute_start - layer_start, kv_tail_us=kv_tail))
            if layer + 1 < len(self.layer_stages):
                current = next_jobs if self.is_moe else self.make_weights(layer + 1, time)
        self.latency_us = self.edge_stage('Output', time, len(self.layer_stages))
        self.validate()
        return self

    def validate(self):
        assert all((j.remaining == 0 for j in self.jobs))
        assert self.resident == 0
        assert self.peak <= SRAM
        for domains in (DOMAINS[3:], ['Optical'], ['Electrical'], ['Vector']):
            spans = sorted(((e['start_us'], e['end_us']) for e in self.events if e['domain'] in domains))
            assert all((b[0] >= a[1] - EPS for a, b in zip(spans, spans[1:]))), domains
        expected_ops = sum((r.total_ops for r in self.large))
        assert math.isclose(sum((e['ops'] for e in self.events)), expected_ops, rel_tol=1e-12)
        for domain in ('HBM-Weight', 'HBM-KV'):
            assert sum((e['bytes'] for e in self.events if e['domain'] == domain)) == sum((r.total_bytes for r in self.large if r.domain == domain))
        for job in self.jobs:
            if job.domain == 'HBM-Weight':
                assert job.finish <= self.layers[job.layer]['compute_start_us'] + EPS
                if job.layer and (not self.is_moe):
                    assert job.start >= self.layers[job.layer - 1]['end_us'] - EPS
        for m in self.micros:
            assert m['kv_release_us'] >= max(m['qk_op_end_us'], m['qkv_compute_end_us']) - EPS
            assert m['kv_finish_us'] <= m['end_us'] + EPS
            self.validate_readiness(m)
        assert all((b['start_us'] >= a['end_us'] - EPS for a, b in zip(self.micros, self.micros[1:])))

    def describe(self):
        totals = {d: sum((e['hbm_service_us'] if d.startswith('HBM') else e['duration_us'] for e in self.events if e['domain'] == d)) / 1000 for d in DOMAINS}
        return dict(model=self.model, original_model=self.original, dataset=self.dataset, sequence=self.sequence, batch=BATCH, microbatch=self.microbatch, microbatches_per_layer=self.groups, capacity_policy=self.capacity_policy, scope=f'explicit_layers_{self.groups}_sequential_microbatches_each', latency_ms=self.latency_us / 1000, resource_totals_ms=totals, critical_parts_ms=priority_parts(self.events, self.latency_us), blocking_weight_ms=sum((x['blocking_weight_us'] for x in self.layers)) / 1000, cold_weight_ms=self.layers[0]['blocking_weight_us'] / 1000, kv_tail_ms=sum((x['kv_tail_us'] for x in self.layers)) / 1000, io_spill_ms=sum((x['kv_tail_us'] + x['blocking_weight_us'] for x in self.layers)) / 1000, prefetched_weight_bytes=sum((x['prefetched_bytes'] for x in self.layers)), sram_peak_bytes=self.peak, sram_capacity_bytes=SRAM, fixed_reserve_bytes=self.fixed, input_bytes=self.input_bytes, activation_reserve_bytes=self.activation_bytes, kv_buffer_reserve_bytes=self.kv_bytes, workspace_bytes=self.workspace, layer_count=len(self.layers), layers=self.layers, overlap_compute_ms=sum((x['compute_overlap_us'] for x in self.micros)) / 1000, qk_mesh_wait_ms=sum((x['mesh_wait_us'] for x in self.micros)) / 1000, weight_policy='capacity_limited_next_layer_prefetch' if self.is_moe else 'load_after_previous_layer_end')
EVENT_FIELDS = ['model', 'dataset', 'batch', 'microbatch', 'layer_id', 'target_layer_id', 'microbatch_id', 'domain', 'operator', 'kind', 'order', 'start_us', 'end_us', 'duration_us', 'bytes', 'ops', 'phase', 'is_prefetch', 'hbm_service_us', 'release_us']

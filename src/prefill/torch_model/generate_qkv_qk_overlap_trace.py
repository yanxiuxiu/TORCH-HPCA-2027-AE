from __future__ import annotations
import csv
import math
from dataclasses import replace
import generate_prefill_trace as base
from generate_gpt175_fixed_baseline_trace import FixedBaselineSchedule, IOJob
QK_READY_FRACTION = 1 / 8
VARIANTS = {'GPT-like 76.1B': ('GPT-like 76.1B (QKV-QK 1/8 overlap)', 'GPT76B'), 'GPT-3 175B': ('GPT-3 175B (QKV-QK 1/8 overlap)', 'GPT175B'), base.DEEPSEEK_MHA40_NAME: ('DeepSeek-V2 236B (MHA-40 QKV-QK 1/8 overlap)', 'DS_MHA40')}
NAIVE_VARIANTS = {original: (name + ' naive', slug) for original, (name, slug) in VARIANTS.items()}

def naive_rows(rows):
    raise ValueError('This package contains TORCH scenarios only')

def overlap_rows(rows):
    return [replace(r) for r in rows]
DOMAINS = [domain for _, _, domain in base.RESOURCE_TOTAL_COLUMNS]
EPS = 1e-07

class OverlapSchedule:

    def __init__(self, rows: list[base.TraceRow], variant_name=None):
        self.rows, = (rows,)
        first = rows[0]
        self.original_model = first.model
        self.model = variant_name or VARIANTS[first.model][0]
        self.is_naive = self.model in {name for name, _ in NAIVE_VARIANTS.values()}
        self.dataset, self.sequence = (first.dataset, first.sequence)
        self.baseline = base.aggregate_template_schedule(rows)
        self.baseline_end_us = max((t['op_end_us'] for t in self.baseline.values()))
        self.events, self.pairs = ([], [])
        self.times = {}
        self.mesh_free_us = 0.0
        self.cursor_us = 0.0

    def add(self, row, ready_us, *, accounting_only=False):
        comm_us = row.comm_total_time_us
        op_start = max(ready_us, self.mesh_free_us) if comm_us else ready_us
        optical_gemm = row.domain == 'Optical' and row.kind == 'Linear GEMM'
        pre_comm_us = 0.0 * comm_us if optical_gemm else 0.0
        start = op_start + pre_comm_us
        compute_us = row.total_time_us if row.domain in base.PEAK else 0.0
        compute_end, comm_end = (start + compute_us, op_start + comm_us)
        end = max(compute_end, comm_end)
        self.times[row.order] = dict(start_us=start, compute_end_us=compute_end, comm_end_us=comm_end, op_end_us=end)
        if self.is_naive and optical_gemm:
            self.times[row.order]['op_start_us'] = op_start
        original = self.baseline[row.dataset, row.model, row.order]
        metadata = dict(model=self.model, original_model=self.original_model, dataset=self.dataset, sequence=self.sequence, batch=base.BATCH, order=row.order, stage=row.stage, repeat=row.repeat, operator=row.operator, layer=-2 if row.repeat > 1 else -1, accounting_only=accounting_only, original_start_us=original['start_us'], original_op_end_us=original['op_end_us'], qk_ready_fraction=QK_READY_FRACTION)
        if self.is_naive and optical_gemm:
            metadata.update(pre_comm_time_us=pre_comm_us, overlap_comm_time_us=comm_us - pre_comm_us, op_start_us=op_start, compute_start_us=start, comm_start_us=op_start)
        if compute_us:
            self.events.append(dict(metadata, domain=row.domain, kind='Compute', start_us=start, end_us=compute_end, duration_us=compute_us, ops=row.total_ops, base_duration_us=row.base_total_time_us))
        if comm_us:
            if pre_comm_us:
                self.events.append(dict(metadata, domain=row.comm_lane, kind='Operator communication', start_us=op_start, end_us=start, duration_us=pre_comm_us, comm_phase='pre_compute', resources=base.GEMM_COMM_RESOURCE))
            if comm_us > pre_comm_us:
                item = dict(metadata, domain=row.comm_lane, kind='Operator communication', start_us=start, end_us=comm_end, duration_us=comm_us - pre_comm_us, resources=base.GEMM_COMM_RESOURCE)
                if self.is_naive and optical_gemm:
                    item['comm_phase'] = 'with_compute'
                self.events.append(item)
            self.mesh_free_us = comm_end
        return self.times[row.order]

    def run(self):
        ops = [r for r in self.rows if r.domain in base.PEAK or r.kind == 'Communication']
        i = 0
        while i < len(ops):
            row = ops[i]
            if not row.operator.startswith('Fused QKV projection'):
                self.cursor_us = self.add(row, self.cursor_us)['op_end_us']
                i += 1
                continue
            qkv = self.add(row, self.cursor_us)
            j = i + 1
            between = []
            while j < len(ops) and (not ops[j].operator.startswith('Q×K')):
                between.append(ops[j])
                j += 1
            assert j < len(ops) and all(('RoPE' in r.operator for r in between))
            qk_row = ops[j]
            assert qk_row.stage == row.stage and qk_row.repeat == row.repeat
            ready = qkv['start_us'] + QK_READY_FRACTION * row.total_time_us
            qk = self.add(qk_row, ready)
            self.cursor_us = max(qkv['op_end_us'], qk['op_end_us'])
            for rope in between:
                self.cursor_us = self.add(rope, self.cursor_us, accounting_only=True)['op_end_us']
            overlap = max(0.0, min(qkv['compute_end_us'], qk['compute_end_us']) - qk['start_us'])
            self.pairs.append(dict(stage=row.stage, repeat=row.repeat, qkv_order=row.order, qk_order=qk_row.order, qkv_start_us=qkv['start_us'], qkv_compute_us=row.total_time_us, qkv_compute_end_us=qkv['compute_end_us'], qkv_comm_end_us=qkv['comm_end_us'], qk_ready_us=ready, qk_start_us=qk['start_us'], qk_compute_end_us=qk['compute_end_us'], qk_op_end_us=qk['op_end_us'], mesh_wait_us=qk['start_us'] - ready, compute_overlap_us=overlap, join_end_us=self.cursor_us, rope_budget_us=sum((r.total_time_us for r in between))))
            if self.is_naive:
                self.pairs[-1].update(qkv_op_start_us=qkv.get('op_start_us', qkv['start_us']), qkv_pre_comm_us=qkv['start_us'] - qkv.get('op_start_us', qkv['start_us']))
            i = j + 1
        self.latency_us = self.cursor_us
        io_cursor = 0.0
        for domain in ('HBM-Weight', 'HBM-KV'):
            for row in self.rows:
                if row.domain != domain:
                    continue
                duration = row.total_time_us
                self.events.append(dict(model=self.model, original_model=self.original_model, dataset=self.dataset, sequence=self.sequence, batch=base.BATCH, order=row.order, stage=row.stage, operator=row.operator, layer=-2, repeat=row.repeat, domain=domain, kind='HBM aggregate service', accounting_only=True, start_us=io_cursor, end_us=io_cursor + duration, duration_us=duration, bytes=row.total_bytes, base_duration_us=row.base_total_time_us))
                io_cursor += duration
        self.hbm_service_us = io_cursor
        self.validate()
        return self

    def validate(self):
        for domain in ('Optical', 'Electrical', 'Vector', 'Mesh-Optical', 'Mesh-Electrical'):
            actual = sum((e['duration_us'] for e in self.events if e['domain'] == domain))
            expected = sum((r.total_time_us for r in self.rows if r.domain == domain)) if domain in base.PEAK else sum((r.comm_total_time_us for r in self.rows if r.comm_lane == domain))
            assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=EPS)
        for domains in (('Mesh-Optical', 'Mesh-Electrical'), ('Optical',), ('Electrical',), ('Vector',)):
            spans = sorted(((e['start_us'], e['end_us']) for e in self.events if e['domain'] in domains))
            assert all((b[0] >= a[1] - EPS for a, b in zip(spans, spans[1:]))), domains
        for pair in self.pairs:
            assert math.isclose(pair['qk_ready_us'], pair['qkv_start_us'] + pair['qkv_compute_us'] / 8)
            assert math.isclose(pair['qk_start_us'], max(pair['qk_ready_us'], pair['qkv_comm_end_us']))
            assert pair['qk_start_us'] >= pair['qk_ready_us'] - EPS
            assert pair['join_end_us'] >= max(pair['qkv_compute_end_us'], pair['qk_op_end_us']) - EPS
        for row in (r for r in self.rows if r.domain == 'Optical' and r.kind == 'Linear GEMM'):
            compute = next((e for e in self.events if e['order'] == row.order and e['kind'] == 'Compute'))
            comm = [e for e in self.events if e['order'] == row.order and e['kind'] == 'Operator communication']
            duration = row.comm_total_time_us
            pre = sum((e['duration_us'] for e in comm if e.get('comm_phase') == 'pre_compute'))
            assert math.isclose(pre, 0.0 * duration, abs_tol=EPS)
            if comm:
                begin = min((e['start_us'] for e in comm))
                assert math.isclose(compute['start_us'], begin + pre, abs_tol=EPS)
                assert math.isclose(self.times[row.order]['op_end_us'] - begin, pre + max(row.total_time_us, (1 - 0.0) * duration), abs_tol=EPS)
            for e in comm:
                if e.get('comm_phase') == 'pre_compute':
                    assert e['end_us'] <= compute['start_us'] + EPS
                else:
                    assert math.isclose(e['start_us'], compute['start_us'], abs_tol=EPS)
        assert self.latency_us <= self.baseline_end_us + EPS

    def describe(self):
        totals = {d: sum((e['duration_us'] for e in self.events if e['domain'] == d)) / 1000 for d in DOMAINS}
        active_events = [e for e in self.events if e['kind'] != 'HBM aggregate service']
        points = sorted(set([0.0, self.latency_us] + [t for e in active_events for t in (e['start_us'], e['end_us'])]))
        parts = {d: 0.0 for d in DOMAINS}
        for start, end in zip(points, points[1:]):
            middle = (start + end) / 2
            active = [e['domain'] for e in active_events if e['start_us'] <= middle < e['end_us']]
            assert active, 'unaccounted gap'
            parts[min(active, key=DOMAINS.index)] += (end - start) / 1000
        assert math.isclose(sum(parts.values()), self.latency_us / 1000, abs_tol=1e-09)
        focus_pair = max(self.pairs, key=lambda p: p['repeat'])
        windows = {'qkv': [focus_pair.get('qkv_op_start_us', focus_pair['qkv_start_us']) / 1000, focus_pair['join_end_us'] / 1000], 'qk': [focus_pair['qk_start_us'] / 1000, focus_pair['qk_op_end_us'] / 1000]}
        for key, operator in (('ffn_up', 'FFN up projection'), ('ffn_down', 'FFN down projection')):
            row = next((r for r in self.rows if r.operator == operator), None)
            if row is None:
                ds_operator = 'SwiGLU up projection(s)' if key == 'ffn_up' else 'SwiGLU down projection(s)'
                row = next((r for r in self.rows if r.operator == ds_operator and r.repeat > 1), None)
            if row:
                t = self.times[row.order]
                windows[key] = [t.get('op_start_us', t['start_us']) / 1000, t['op_end_us'] / 1000]
        desc = dict(model=self.model, original_model=self.original_model, dataset=self.dataset, sequence=self.sequence, scope='idealized_qkv_qk_1of8_aggregate_overlap', qk_ready_fraction=QK_READY_FRACTION, baseline_latency_ms=self.baseline_end_us / 1000, latency_ms=self.latency_us / 1000, savings_ms=(self.baseline_end_us - self.latency_us) / 1000, overlap_compute_ms=sum((p['compute_overlap_us'] for p in self.pairs)) / 1000, qk_mesh_wait_ms=sum((p['mesh_wait_us'] for p in self.pairs)) / 1000, hbm_aggregate_only=True, hbm_service_ms=self.hbm_service_us / 1000, resource_totals_ms=totals, critical_parts_ms=parts, overview_attribution='observed_timeline_allocation_optical_first_not_causal_proof', rope_budget_policy='post_join_accounting_only_first_block_ready_assumed', pairs=self.pairs, operator_windows_ms=windows)
        if self.is_naive:
            desc.update(optical_pre_comm_ms=sum((e['duration_us'] for e in self.events if e.get('comm_phase') == 'pre_compute')) / 1000, optical_overlap_comm_ms=sum((e['duration_us'] for e in self.events if e.get('comm_phase') == 'with_compute')) / 1000, optical_gemm_comm_ms=sum((r.comm_total_time_us for r in self.rows if r.domain == 'Optical' and r.kind == 'Linear GEMM')) / 1000)
        return desc

def weight_groups(rows):
    model = rows[0].model
    is_ds = model == base.DEEPSEEK_MHA40_NAME
    d = 5120 if is_ds else 10240 if model == 'GPT-like 76.1B' else 12288
    groups = []
    for row in rows:
        if row.stage in ('Input', 'Output'):
            continue
        name, n = (row.operator, 0)
        if name.startswith('Attention LayerNorm') or name == 'FFN LayerNorm':
            n = 2 * d
        elif name == 'Attention RMSNorm' or name == 'FFN/MoE RMSNorm':
            n = d
        elif name.startswith('Fused QKV projection'):
            n = 3 * d * d + (0 if is_ds else 3 * d)
        elif name == 'Attention output projection':
            n = d * d + (0 if is_ds else d)
        elif name == 'FFN up projection':
            n = 4 * d * d + 4 * d
        elif name == 'FFN down projection':
            n = 4 * d * d + d
        elif name == 'MoE gate/router linear':
            n = d * 160
        elif name in ('SwiGLU gate projection(s)', 'SwiGLU up projection(s)', 'SwiGLU down projection(s)'):
            n = d * (162 * 1536 if row.repeat > 1 else 12288)
        if n:
            groups.append((row, n))
    for weight in (r for r in rows if r.domain == 'HBM-Weight'):
        assert sum((n for r, n in groups if r.stage == weight.stage)) == weight.bytes_per_repeat
    return groups

class OverlapIOOverlay(FixedBaselineSchedule):

    def __init__(self, template, relaxed_groups=frozenset()):
        self.template = template
        self.rows, self.times, self.pairs = (template.rows, template.times, template.pairs)
        self.dataset, self.sequence = (template.dataset, template.sequence)
        self.model, self.original_model = (template.model, template.original_model)
        self.relaxed_groups = relaxed_groups
        self.frozen_events = [dict(e) for e in template.events if e['kind'] != 'HBM aggregate service']
        self.events = [dict(e, frozen_overlap_template=True) for e in self.frozen_events]
        self.baseline_end_us = template.latency_us
        self.optical_end_us = max((e['end_us'] for e in self.events if e['domain'] == 'Optical'))
        self.fixed_mesh = sorted(((e['start_us'], e['end_us']) for e in self.events if e['domain'].startswith('Mesh-')))
        self.comm_end_us = max((end for _, end in self.fixed_mesh), default=0.0)
        self.gaps = []
        cursor = 0.0
        for start, end in self.fixed_mesh:
            if start > cursor + EPS:
                self.gaps.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < self.baseline_end_us - EPS:
            self.gaps.append((cursor, self.baseline_end_us))
        self.jobs, self.job_rows = ([], {})
        for row, n in weight_groups(self.rows):
            group = f'{row.stage} / {row.operator}'
            op = self.times[row.order]
            preferred = op['compute_end_us']
            release = op['start_us'] if group in relaxed_groups else preferred
            total = n * row.repeat
            job = IOJob(f'W:{group}', group, 'HBM-Weight', total, total, release, preferred)
            self.jobs.append(job)
            self.job_rows[job.job_id] = row
        for row in (r for r in self.rows if r.domain == 'HBM-KV'):
            pair = next((p for p in self.pairs if p['stage'] == row.stage))
            release = max(pair['qk_op_end_us'], pair['qkv_compute_end_us'], pair['join_end_us'])
            total = int(row.total_bytes)
            job = IOJob(f'KV:{row.stage}', row.stage, 'HBM-KV', total, total, release, release)
            self.jobs.append(job)
            self.job_rows[job.job_id] = row

    def transfer(self, job, start, amount, gap_index):
        end = super().transfer(job, start, amount, gap_index)
        row = self.job_rows[job.job_id]
        e = self.events[-1]
        e.update(model=self.model, original_model=self.original_model, dataset=self.dataset, sequence=self.sequence, batch=base.BATCH, order=row.order, stage=row.stage, repeat=row.repeat, layer=-2 if row.repeat > 1 else -1, accounting_only=False, duration_us=e['end_us'] - e['start_us'], base_duration_us=e['hbm_base_service_us'], operator=f"{('Weight load ' + row.operator if job.domain == 'HBM-Weight' else 'KV cache store')} [{row.stage}]", frozen_overlap_template=False)
        return end

    def validate(self):
        self.template.validate()
        actual = [e for e in self.events if e.get('frozen_overlap_template')]
        keys = ('order', 'domain', 'kind', 'start_us', 'end_us', 'duration_us')
        assert [tuple((e[k] for k in keys)) for e in actual] == [tuple((e[k] for k in keys)) for e in self.frozen_events]
        mesh = sorted(((e['start_us'], e['end_us']) for e in self.events if e['domain'].startswith('Mesh-') or e['kind'] == 'HBM pipeline'))
        assert all((b[0] >= a[1] - EPS for a, b in zip(mesh, mesh[1:]))), 'HBM/compute-comm mesh overlap'
        for job in self.jobs:
            segments = [e for e in self.events if e.get('io_job_id') == job.job_id]
            assert job.remaining_bytes == 0 and sum((e['bytes'] for e in segments)) == job.total_bytes
            assert all((e['start_us'] >= job.release_us - EPS for e in segments))
            for e in segments:
                assert e['mesh_tail_us'] == self.tail_us
                expected = e['bytes'] * base.hbm_bulk_seconds_per_byte(job.domain) * 1000000.0 + self.tail_us
                assert math.isclose(e['duration_us'], expected, abs_tol=EPS)
                if e['gap_index'] >= 0:
                    lo, hi = self.gaps[e['gap_index']]
                    assert e['start_us'] >= lo - EPS and e['end_us'] <= hi + EPS
                else:
                    assert e['start_us'] >= self.baseline_end_us - EPS
                if e['restriction_relaxed']:
                    assert job.group in self.relaxed_groups
        for row in (r for r in self.rows if r.domain in base.HBM_BW):
            segments = [e for e in self.events if e['kind'] == 'HBM pipeline' and e['domain'] == row.domain and (e['stage'] == row.stage)]
            assert sum((e['bytes'] for e in segments)) == row.total_bytes
            assert math.isclose(sum((e['hbm_service_us'] for e in segments)), row.total_time_us, abs_tol=EPS)

    def describe(self):
        desc = self.template.describe()
        io = [e for e in self.events if e['kind'] == 'HBM pipeline']
        totals = {d: sum((e.get('hbm_service_us', e['duration_us']) for e in self.events if e['domain'] == d)) / 1000 for d in DOMAINS}
        points = sorted(set([0.0, self.latency_us] + [t for e in self.events for t in (e['start_us'], e['end_us'])]))
        parts = {d: 0.0 for d in DOMAINS}
        for start, end in zip(points, points[1:]):
            middle = (start + end) / 2
            active = [e['domain'] for e in self.events if e['start_us'] <= middle < e['end_us']]
            assert active
            parts[min(active, key=DOMAINS.index)] += (end - start) / 1000
        assert math.isclose(sum(parts.values()), self.latency_us / 1000, abs_tol=1e-09)
        io_end = max((e['end_us'] for e in io))
        releases = {j.group: j.release_us / 1000 for j in self.jobs if j.domain == 'HBM-KV'}
        return dict(desc, scope='locked_1of8_overlap_template_with_operator_hbm_gap_insertion', overlap_without_io_ms=self.baseline_end_us / 1000, latency_ms=self.latency_us / 1000, savings_ms=desc['baseline_latency_ms'] - self.latency_us / 1000, optical_end_ms=self.optical_end_us / 1000, operator_comm_end_ms=self.comm_end_us / 1000, hbm_end_ms=io_end / 1000, io_spill_ms=(self.latency_us - self.baseline_end_us) / 1000, io_tail_after_optical_ms=max(0, io_end - self.optical_end_us) / 1000, io_tail_after_optical_and_comm_ms=max(0, io_end - max(self.optical_end_us, self.comm_end_us)) / 1000, hbm_aggregate_only=False, baseline_intervals_changed=0, io_mesh_busy_ms=sum((e['duration_us'] for e in io)) / 1000, all_mesh_busy_ms=sum((e['duration_us'] for e in io)) / 1000 + totals['Mesh-Optical'] + totals['Mesh-Electrical'], resource_totals_ms=totals, critical_parts_ms=parts, io_segments=len(io), relaxed_groups=sorted(self.relaxed_groups), kv_release_ms=releases, io_insertion_policy=getattr(self, 'insertion_policy', 'strict'), io_policy='KV_first_in_locked_mesh_gaps_then_append_remainder')

def write_csv(path, records):
    fields = list(dict.fromkeys((k for r in records for k in r)))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

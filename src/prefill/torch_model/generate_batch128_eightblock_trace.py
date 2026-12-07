from __future__ import annotations
from settings import config
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
import generate_prefill_trace as base
import generate_qkv_qk_overlap_trace as ov
import generate_microbatch128_trace as m
from generate_gpt175_head_pipeline import HeadPipelineSchedule, GPT175_CONFIG, GPT76_CONFIG
from generate_gpt175_head_pipeline import DensePipelineModel
from ds_eightblock_schedule import DSTemplate
CONFIGS = {'GPT-like 76.1B': GPT76_CONFIG, 'GPT-3 175B': GPT175_CONFIG}
PIPELINE_CONFIGS = {**CONFIGS, base.DEEPSEEK_MHA40_NAME: DensePipelineModel(base.DEEPSEEK_MHA40_NAME, *config()['torch']['model_dimensions']['deepseek_v2'])}
NAMES = {'GPT-like 76.1B': 'GPT3 76B 8-block 4-sub', 'GPT-3 175B': 'GPT3 175B 8-block 4-sub', base.DEEPSEEK_MHA40_NAME: 'DS MHA40 8-block 4-sub'}
PREFIX = 'Prefill_8Block_4Sub_B128'
SETTINGS = dict(parts=4, tag='8Block_4Sub', label='8-block 4-sub', names=NAMES)
EXTRA_FIELDS = ['head_block', 'sub_index', 'parent_operator', 'compute_fraction', 'comm_fraction']

def comm_time(row):
    return row.comm_total_time_us

def event(row, name, domain, start, end, compute_fraction=0, comm_fraction=0, **extra):
    return dict(operator=name, parent_operator=row.operator, domain=domain, kind='Compute' if domain in base.PEAK else 'GEMM communication', order=row.order, start_us=start, end_us=end, duration_us=end - start, ops=row.total_ops * compute_fraction, compute_fraction=compute_fraction, comm_fraction=comm_fraction, **extra)

class FourSubTemplate:

    def __init__(self, rows, model_config, policy):
        self.rows, self.events, self.times, self.pairs = (rows, [], {}, [])
        self.head = None
        lookup = {r.operator: r for r in rows}
        if 'Fused QKV projection' not in lookup:
            now = 0.0
            for row in rows:
                if row.domain not in base.PEAK:
                    continue
                c, a = (row.total_time_us, comm_time(row))
                parts = 4 if row.domain == 'Optical' else 1
                for i in range(parts):
                    cp = c / parts
                    ap = (a / 3 if i < 3 else 0) if parts == 4 else a
                    name = f'{row.operator} [sub {i + 1}/4]' if parts == 4 else row.operator
                    detail = dict(sub_index=i + 1 if parts == 4 else None, head_block=None)
                    self.events.append(event(row, name, row.domain, now, now + cp, 1 / parts, **detail))
                    if ap:
                        e = event(row, name, row.comm_lane, now, now + ap, comm_fraction=1 / 3 if parts == 4 else 1, **detail)
                        self.events.append(e)
                    now += max(cp, ap)
            self.latency_us = now
            return
        self.head = h = HeadPipelineSchedule(rows[0].dataset, rows[0].sequence, policy['comm_mode'], policy['priority'], optical_subparts=4, model_config=replace(model_config, layers=1), source_rows=rows)
        for e in h.events:
            if e.get('phase') in ('QK generation', 'V generation'):
                row = lookup['Fused QKV projection']
                fraction = (2 / 3 if e['phase'] == 'QK generation' else 1 / 3) / 8
            elif e.get('phase') == 'QK scores':
                row, fraction = (lookup['Q×Kᵀ'], 1 / 8)
            else:
                row = lookup[e.get('parent_operator', e['operator'])]
                fraction = e.get('compute_fraction', 1)
            compute = e['domain'] in base.PEAK
            cf = e.get('comm_fraction', fraction)
            record = event(row, e['operator'], e['domain'], e['start_us'], e['end_us'], fraction if compute else 0, 0 if compute else cf, head_block=e.get('head_block'), sub_index=e.get('sub_index'))
            self.events.append(record)
        self.times = {r.order: dict(h.by_operator[r.operator]) for r in rows}
        self.latency_us = h.baseline_end_us
        qkv, qk = (lookup['Fused QKV projection'], lookup['Q×Kᵀ'])
        overlap = sum((max(0.0, min(a['compute_end_us'], b['compute_end_us']) - max(a['start_us'], b['start_us'])) for a in h.qk_gen + h.v_gen for b in h.score_ops))
        mesh_wait = sum((b['start_us'] - max(a['op_end_us'], h.score_ops[i - 1]['op_end_us'] if i else 0) for i, (a, b) in enumerate(zip(h.qk_gen, h.score_ops))))
        self.pairs = [dict(stage=qkv.stage, repeat=1, qkv_order=qkv.order, qk_order=qk.order, qkv_start_us=h.qk_gen[0]['start_us'], qkv_compute_us=qkv.total_time_us, qkv_compute_end_us=h.v_gen[-1]['compute_end_us'], qkv_comm_end_us=max((o['comm_end_us'] for o in h.qk_gen + h.v_gen)), qk_ready_us=h.qk_gen[0]['op_end_us'], qk_start_us=h.score_ops[0]['start_us'], qk_compute_end_us=h.score_ops[-1]['compute_end_us'], qk_op_end_us=h.score_end_us, mesh_wait_us=mesh_wait, compute_overlap_us=overlap, join_end_us=max(h.generation_end_us, h.score_end_us), rope_budget_us=0.0)]
        self.validate()

    def validate(self):
        h = self.head
        for gen, score in zip(h.qk_gen, h.score_ops):
            assert score['start_us'] >= gen['op_end_us'] - m.EPS
        for a, b in zip(h.qk_gen + h.v_gen, (h.qk_gen + h.v_gen)[1:]):
            assert b['start_us'] >= a['op_end_us'] - m.EPS
        for parts in h.sub_groups.values():
            assert len(parts) == 4 and parts[3]['comm_us'] == 0
            for a, b in zip(parts, parts[1:]):
                assert math.isclose(b['start_us'], max(a['compute_end_us'], a['comm_end_us']), abs_tol=m.EPS)
        for row in self.rows:
            assert math.isclose(sum((e['ops'] for e in self.events if e['order'] == row.order)), row.total_ops, rel_tol=1e-12)
            expected = comm_time(row)
            actual = sum((e['duration_us'] for e in self.events if e['order'] == row.order and e['domain'].startswith('Mesh-')))
            assert math.isclose(actual, expected, abs_tol=m.EPS)

class EightBlockSchedule(m.MicroSchedule):

    def __init__(self, small, large, *, policy, workspace_bytes=0):
        self.policy = policy
        self.variant = '8block4sub'
        self.variant_settings = SETTINGS
        super().__init__(small, large, workspace_bytes=workspace_bytes)
        self.model = self.variant_settings['names'][self.original]

    def make_template(self, rows):
        if self.original == base.DEEPSEEK_MHA40_NAME:
            return DSTemplate(rows, self.policy)
        return FourSubTemplate(rows, CONFIGS[self.original], self.policy)

    def validate_readiness(self, timing):
        assert timing['qk_start_us'] >= timing['qk_ready_us'] - m.EPS

    def describe(self):
        d = super().describe()
        d.update(variant=self.variant, qk_ready_fraction=None, qk_readiness='each_QiKi_compute_and_comm_complete', head_blocks=8, heads_per_block=PIPELINE_CONFIGS[self.original].heads // 8, optical_compute_subparts=4, optical_communication_subparts=3, **self.policy, kv_policy='after_complete_SxV_including_all_four_subparts_drain_before_next_group', weight_io_granularity='unchanged_B128_parent_operator_groups', scope=f'explicit_layers_{self.groups}_groups_with_B16_8block_4sub_ordering')
        if self.is_moe:
            d['rope_policy'] = 'per_head_block_before_QK'
        return d

def generate_eightblock_bundle(output, *, workspace_bytes=0):
    settings = SETTINGS
    tag, label = (settings['tag'], settings['label'])
    prefix = f'Prefill_{tag}_B128'
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    small, large = (m.rows_for_batch(config()['torch']['microbatch']), m.rows_for_batch(m.BATCH))
    catalog, cases, summary, resources, timing, layers, memory = ([], {}, [], [], [], [], [])
    for original in settings['names']:
        slug = ov.VARIANTS[original][1]
        with (output / f'Prefill_{slug}_{tag}_B128.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, m.EVENT_FIELDS + EXTRA_FIELDS)
            writer.writeheader()
            for dataset in base.DATASETS:
                pick = lambda rows: [r for r in rows if r.model == original and r.dataset == dataset]
                policy = {'comm_mode': 'reuse-original-budget', 'priority': 'optical-first'}
                s = EightBlockSchedule(pick(small), pick(large), policy=policy, workspace_bytes=workspace_bytes).run()
                desc = s.describe()
                meta = dict(model=s.model, dataset=dataset, batch=128, microbatch=4)
                packed = []
                for e in sorted(s.events, key=lambda e: (e['start_us'], e['domain'])):
                    writer.writerow(dict(meta, **{k: round(v, 6) if isinstance(v, float) else v for k, v in e.items()}))
                    if e['operator'] not in catalog:
                        catalog.append(e['operator'])
                    packed.append([m.DOMAINS.index(e['domain']), catalog.index(e['operator']), e['layer_id'], round(e['start_us'] / 1000, 9), round(e['end_us'] / 1000, 9), e['microbatch_id'], e['target_layer_id'], e.get('head_block'), e.get('sub_index')])
                cases[f'{s.model}:{dataset}'] = dict(desc, events=packed)
                summary.append({k: v for k, v in desc.items() if not isinstance(v, (dict, list))})
                resources.append(dict(meta, **{field: desc['resource_totals_ms'][d] for field, _, d in base.RESOURCE_TOTAL_COLUMNS}, **{f'exposed_{d}_ms': v for d, v in desc['critical_parts_ms'].items()}))
                timing.extend((dict(meta, **x) for x in s.micros))
                layers.extend((dict(meta, **x) for x in s.layers))
                memory.extend((dict(meta, **x) for x in s.memory))
                print(f"microbatch={4!r} {slug} {dataset}: {desc['latency_ms']:.6f} ms", flush=True)
    payload = dict(schema_version=2, batch=128, microbatch=4, variant='8block4sub', capacity_policy=m.CAPACITY_POLICY, models=list(settings['names'].values()), event_columns=['domain_index', 'operator_index', 'layer_id', 'start_ms', 'end_ms', 'microbatch_id', 'target_layer_id', 'head_block', 'sub_index'], domains=m.DOMAINS, operators=catalog, cases=cases)
    (output / f'{prefix}.json').write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    for table, records in [('Comparison', summary), ('Resource_Totals', resources), ('Timing', timing), ('Layers', layers), ('SRAM', memory)]:
        ov.write_csv(output / f'Prefill_{tag}_{table}_B128.csv', records)
    return payload

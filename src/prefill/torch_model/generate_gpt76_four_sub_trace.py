from __future__ import annotations
import json
from pathlib import Path
import generate_prefill_trace as base
from generate_gpt175_head_pipeline import GPT76_CONFIG, RESOURCE_ORDER, with_io
from generate_gpt175_four_sub_trace import write_csv, validate_resources
MODEL = 'GPT3 76B 8-block 4-sub'
PREFIX = 'Prefill_GPT76B_8Block_4Sub'

def make_schedule(dataset, sequence):
    args = (dataset, sequence, 'reuse-original-budget', 'optical-first')
    return with_io(*args, model_config=GPT76_CONFIG, optical_subparts=4)

def pack(schedule, operators):
    events = []
    for e in sorted(schedule.events, key=lambda e: (e['start_us'], e['domain'])):
        if e['operator'] not in operators:
            operators.append(e['operator'])
        events.append([RESOURCE_ORDER.index(e['domain']), operators.index(e['operator']), e['layer'], round(e['start_us'] / 1000, 6), round(e['end_us'] / 1000, 6)])
    return events

def main(root):
    assert base.BATCH == 16, 'This export is exclusively B16; no B128 overrides apply.'
    cases, operators = ({}, [])
    rows, sub_rows, totals = ([], [], [])
    for dataset, sequence in base.DATASETS.items():
        key = f'{dataset}'
        schedule = make_schedule(dataset, sequence)
        desc = schedule.describe()
        validate_resources(schedule, desc)
        split_operators = []
        for name, parts in schedule.sub_groups.items():
            r = schedule.original_rows[name]
            compute = r.total_time_us
            comm = r.comm_total_time_us
            group = dict(operator=name, repeat=r.repeat, base_compute_us=compute, base_comm_us=comm, group_start_us=parts[0]['start_us'], group_end_us=parts[-1]['op_end_us'], group_duration_us=parts[-1]['op_end_us'] - parts[0]['start_us'])
            split_operators.append(group)
            for p in parts:
                sub_rows.append(dict(model=MODEL, dataset=dataset, base_ops=r.total_ops, sub_ops=r.total_ops / 4, **group, **{k: p[k] for k in ('sub_index', 'compute_us', 'comm_us', 'start_us', 'compute_end_us', 'comm_end_us', 'op_end_us')}))
        desc.update(model=MODEL, scope='8_block_qkv_qk_with_non_qkv_optical_4compute_3comm_subparts', optical_compute_subparts=4, optical_communication_subparts=3, split_operators=split_operators)
        cases[key] = dict(desc, events=pack(schedule, operators))
        for e in sorted(schedule.events, key=lambda e: (e['start_us'], e['domain'])):
            rows.append(dict(model=MODEL, source_model=GPT76_CONFIG.name, batch=base.BATCH, layer_count=GPT76_CONFIG.layers, heads_per_block=10, dataset=dataset, comm_mode=schedule.comm_mode, priority=schedule.priority, duration_us=e['end_us'] - e['start_us'], **e))
        totals.append(dict(model=MODEL, dataset=dataset, batch=base.BATCH, sequence=sequence, layer_count=60, heads_per_block=10, latency_ms=desc['latency_ms'], io_spill_ms=desc['io_spill_ms'], overlap_compute_ms=desc['overlap_compute_ms'], **{field: desc['resource_totals_ms'][d] for field, _, d in base.RESOURCE_TOTAL_COLUMNS}, **{f'exposed_{d}_ms': v for d, v in desc['critical_parts_ms'].items()}))
        print(f"{key}: {desc['latency_ms']:.6f} ms")
    payload = dict(model=MODEL, source_model=GPT76_CONFIG.name, batch=base.BATCH, layer_count=60, hidden_size=10240, heads=80, head_dim=128, heads_per_block=10, domains=RESOURCE_ORDER, operators=operators, cases=cases)
    (root / f'{PREFIX}_B16.json').write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    write_csv(root / f'{PREFIX}_B16.csv', rows)
    write_csv(root / f'{PREFIX}_Subparts_B16.csv', sub_rows)
    write_csv(root / f'{PREFIX}_Resource_Totals_B16.csv', totals)

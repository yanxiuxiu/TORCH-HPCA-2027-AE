from __future__ import annotations
from settings import config
import csv
import json
import math
from pathlib import Path
import generate_prefill_trace as base
from generate_gpt175_head_pipeline import with_io, RESOURCE_ORDER
MODEL = 'GPT3 175B 8-block 4-sub'
PREFIX = 'Prefill_GPT175B_8Block_4Sub'

def select_case(dataset, sequence):
    return with_io(dataset, sequence, config()['torch']['comm_mode'], config()['torch']['priority'], optical_subparts=config()['torch']['optical_subparts'])

def write_csv(path, records):
    fields = list(dict.fromkeys((k for record in records for k in record)))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

def validate_resources(schedule, desc):
    for domain in RESOURCE_ORDER:
        expected = sum((r.comm_total_time_us for r in schedule.rows if r.comm_lane == domain)) if domain.startswith('Mesh-') else sum((r.total_time_us for r in schedule.rows if r.domain == domain))
        assert math.isclose(desc['resource_totals_ms'][domain], expected / 1000, rel_tol=1e-12, abs_tol=1e-07), domain

def main(root):
    cases, operators, trace_rows, sub_rows, summary_rows = ({}, [], [], [], [])
    for dataset, sequence in base.DATASETS.items():
        key = f'{dataset}'
        schedule = select_case(dataset, sequence)
        desc = schedule.describe()
        validate_resources(schedule, desc)
        packed = []
        for event in sorted(schedule.events, key=lambda e: (e['start_us'], e['domain'])):
            if event['operator'] not in operators:
                operators.append(event['operator'])
            packed.append([RESOURCE_ORDER.index(event['domain']), operators.index(event['operator']), event['layer'], round(event['start_us'] / 1000, 6), round(event['end_us'] / 1000, 6)])
            trace_rows.append(dict(model=MODEL, dataset=dataset, comm_mode=schedule.comm_mode, priority=schedule.priority, duration_us=event['end_us'] - event['start_us'], **event))
        split_ops = []
        for name, parts in schedule.sub_groups.items():
            row = schedule.original_rows[name]
            compute = row.total_time_us
            comm = row.comm_total_time_us
            group = dict(operator=name, repeat=row.repeat, base_compute_us=compute, base_comm_us=comm, group_start_us=parts[0]['start_us'], group_end_us=parts[-1]['op_end_us'], group_duration_us=parts[-1]['op_end_us'] - parts[0]['start_us'])
            split_ops.append(group)
            for part in parts:
                sub_rows.append(dict(model=MODEL, dataset=dataset, base_ops=row.total_ops, sub_ops=row.total_ops / 4, **group, **{k: part[k] for k in ('sub_index', 'compute_us', 'comm_us', 'start_us', 'compute_end_us', 'comm_end_us', 'op_end_us')}))
        desc.update(model=MODEL, scope='8_block_qkv_qk_with_non_qkv_optical_4compute_3comm_subparts', optical_compute_subparts=4, optical_communication_subparts=3, split_operators=split_ops)
        cases[key] = dict(desc, events=packed)
        record = {k: desc[k] for k in ('model', 'dataset', 'sequence', 'latency_ms', 'pipeline_skeleton_ms', 'io_spill_ms', 'overlap_compute_ms', 'optical_compute_subparts', 'optical_communication_subparts')}
        record.update({field: desc['resource_totals_ms'][domain] for field, _, domain in base.RESOURCE_TOTAL_COLUMNS})
        summary_rows.append(record)
        print(dataset, f"{desc['latency_ms']:.6f} ms")
    payload = dict(model=MODEL, domains=RESOURCE_ORDER, operators=operators, cases=cases)
    (root / f'{PREFIX}_B16.json').write_text(json.dumps(payload, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    write_csv(root / f'{PREFIX}_B16.csv', trace_rows)
    write_csv(root / f'{PREFIX}_Subparts_B16.csv', sub_rows)
    write_csv(root / f'{PREFIX}_Resource_Totals_B16.csv', summary_rows)

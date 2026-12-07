import json
from pathlib import Path
import generate_prefill_trace as base
import generate_qkv_qk_overlap_trace as ov
from ds_eightblock_schedule import DSTemplate, MODEL

class DSIOOverlay(ov.OverlapIOOverlay):

    def __init__(self, template, relaxed_groups=frozenset()):
        super().__init__(template, relaxed_groups)
        for job in list(self.jobs):
            row = self.job_rows[job.job_id]
            if job.domain != 'HBM-Weight' or not row.operator.startswith('Fused QKV'):
                continue
            self.jobs.remove(job)
            del self.job_rows[job.job_id]
            blocks = [e for e in template.events if e['order'] == row.order and e['domain'] == 'Optical']
            for i, e in enumerate(blocks):
                n = job.total_bytes // (12 if i < 8 else 24)
                group = f"{row.stage} / {e['operator']}"
                release = e['start_us'] if group in relaxed_groups else e['end_us']
                sub = ov.IOJob('W:' + group, group, 'HBM-Weight', n, n, release, e['end_us'])
                self.jobs.append(sub)
                self.job_rows[sub.job_id] = row
            assert sum((j.total_bytes for j in self.jobs if self.job_rows[j.job_id].order == row.order)) == job.total_bytes

def main(root):
    cases = {}
    operators = []
    records = []
    totals = []
    subs = []
    for dataset, sequence in base.DATASETS.items():
        t = DSTemplate(ov.overlap_rows(base.trace_deepseek(dataset, sequence)), {'comm_mode': 'reuse-original-budget', 'priority': 'optical-first'})
        strict = DSIOOverlay(t).run()
        candidates = [strict]
        late = frozenset((j.group for j in strict.late_jobs() if j.domain == 'HBM-Weight'))
        if late:
            candidates.append(DSIOOverlay(t, late).run())
            candidates.append(DSIOOverlay(t, frozenset((j.group for j in strict.jobs if j.domain == 'HBM-Weight'))).run())
        s = min(candidates, key=lambda s: (round(s.latency_us, 6), len(s.late_jobs()), len(s.relaxed_groups)))
        d = s.describe()
        d.update(model=MODEL, scope='DS_dense1_MoE59_aggregate_8block_4sub_with_HBM', pipeline_skeleton_ms=t.latency_us / 1000, layer_count=60, heads_per_block=5)
        packed = []
        for e in sorted(s.events, key=lambda e: (e['start_us'], e['domain'])):
            if e['operator'] not in operators:
                operators.append(e['operator'])
            packed.append([ov.DOMAINS.index(e['domain']), operators.index(e['operator']), e['layer'], round(e['start_us'] / 1000, 6), round(e['end_us'] / 1000, 6)])
            records.append(dict(dataset=dataset, **{k: v for k, v in e.items() if k not in ('dataset',)}))
        cases[f'{dataset}'] = dict(d, events=packed)
        totals.append(dict(dataset=dataset, latency_ms=d['latency_ms'], **d['resource_totals_ms'], **{'exposed_' + k: v for k, v in d['critical_parts_ms'].items()}))
        for row, parts in t.sub_groups:
            for i, p in enumerate(parts):
                subs.append(dict(dataset=dataset, stage=row.stage, operator=row.operator, sub_index=i + 1, compute_us=row.total_time_us / 4, comm_us=t.comm(row) / 3 if i < 3 else 0, **p))
        print(dataset, d['latency_ms'], flush=True)
    prefix = 'Prefill_DS_MHA40_8Block_4Sub'
    (root / f'{prefix}_B16.json').write_text(json.dumps(dict(model=MODEL, batch=16, domains=ov.DOMAINS, operators=operators, cases=cases), ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    for suffix, data in [('', records), ('_Subparts', subs), ('_Resource_Totals', totals)]:
        ov.write_csv(root / f'{prefix}{suffix}_B16.csv', data)

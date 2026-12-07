import math
import generate_prefill_trace as base
import generate_qkv_qk_overlap_trace as ov
MODEL = 'DS MHA40 8-block 4-sub'

class DSTemplate(ov.OverlapSchedule):

    def __init__(self, rows, policy):
        super().__init__(rows, MODEL)
        self.policy = policy
        self.sub_groups = []
        self.blocks = []
        self.hbm_service_us = sum((r.total_time_us for r in rows if r.domain.startswith('HBM')))
        self.run()

    def comm(self, r):
        return r.comm_total_time_us

    def emit(self, r, start, cf=1.0, mf=1.0, suffix='', **extra):
        c = r.total_time_us * cf if r.domain in base.PEAK else 0.0
        a = self.comm(r) * mf
        meta = dict(model=MODEL, original_model=r.model, dataset=r.dataset, sequence=r.sequence, batch=base.BATCH, order=r.order, stage=r.stage, repeat=r.repeat, layer=-2 if r.repeat > 1 else -1, operator=r.operator + suffix, parent_operator=r.operator, accounting_only=False, **extra)
        if c:
            self.events.append(dict(meta, domain=r.domain, kind='Compute', start_us=start, end_us=start + c, duration_us=c, ops=r.total_ops * cf, compute_fraction=cf))
        if a:
            assert start >= self.mesh_free_us - ov.EPS
            self.events.append(dict(meta, domain=r.comm_lane, kind='GEMM communication', start_us=start, end_us=start + a, duration_us=a, ops=0, comm_fraction=mf))
            self.mesh_free_us = start + a
        return dict(start_us=start, compute_end_us=start + c, comm_end_us=start + a, op_end_us=start + max(c, a))

    def normal(self, r, now):
        parts = []
        count = 4 if r.domain == 'Optical' else 1
        for i in range(count):
            mf = (1 / 3 if i < 3 else 0) if count == 4 else 1
            start = max(now, self.mesh_free_us) if self.comm(r) * mf else now
            p = self.emit(r, start, 1 / count, mf, f' [sub {i + 1}/4]' if count == 4 else '', sub_index=i + 1 if count == 4 else None)
            parts.append(p)
            now = p['op_end_us']
        self.times[r.order] = dict(start_us=parts[0]['start_us'], compute_end_us=parts[-1]['compute_end_us'], comm_end_us=max((p['comm_end_us'] for p in parts)), op_end_us=now)
        if count == 4:
            self.sub_groups.append((r, parts))
        return now

    def attention(self, qkv, rope, qk, now):
        gen = []
        scores = []
        ropes = []
        gi = si = 0
        ga = sa = vector_free = now
        while gi < 16 or si < 8:
            gr = ga if gi < 16 else math.inf
            sr = max(ropes[si]['op_end_us'], sa) if si < len(ropes) and si < 8 else math.inf
            start = max(self.mesh_free_us, min(gr, sr))
            choose = gr <= start + ov.EPS and (sr > start + ov.EPS or self.policy['priority'] == 'optical-first')
            if choose:
                isq = gi < 8
                bi = gi % 8
                fraction = (2 / 3 if isq else 1 / 3) / 8
                p = self.emit(qkv, start, fraction, fraction, f" [{('Q' + str(bi + 1) + 'K' + str(bi + 1) if isq else 'V' + str(bi + 1))}; 5 heads]", head_block=bi + 1)
                gen.append(p)
                ga = p['op_end_us']
                gi += 1
                if isq:
                    rp = self.emit(rope, max(ga, vector_free), 1 / 8, 0, f' [block {bi + 1}/8]', head_block=bi + 1)
                    ropes.append(rp)
                    vector_free = rp['op_end_us']
            else:
                p = self.emit(qk, start, 1 / 8, 1 / 8, f' [block {si + 1}/8; 5 heads]', head_block=si + 1)
                scores.append(p)
                sa = p['op_end_us']
                si += 1
        for r, parts in ((qkv, gen), (rope, ropes), (qk, scores)):
            self.times[r.order] = dict(start_us=parts[0]['start_us'], compute_end_us=parts[-1]['compute_end_us'], comm_end_us=max((p['comm_end_us'] for p in parts)), op_end_us=parts[-1]['op_end_us'])
        end = max(ga, sa, vector_free)
        overlap = sum((max(0, min(a['compute_end_us'], b['compute_end_us']) - max(a['start_us'], b['start_us'])) for a in gen for b in scores))
        self.pairs.append(dict(stage=qkv.stage, repeat=qkv.repeat, qkv_order=qkv.order, qk_order=qk.order, qkv_start_us=gen[0]['start_us'], qkv_compute_us=qkv.total_time_us, qkv_compute_end_us=gen[-1]['compute_end_us'], qkv_comm_end_us=max((p['comm_end_us'] for p in gen)), qk_ready_us=ropes[0]['op_end_us'], qk_start_us=scores[0]['start_us'], qk_compute_end_us=scores[-1]['compute_end_us'], qk_op_end_us=sa, mesh_wait_us=sum((p['start_us'] - max(ropes[i]['op_end_us'], scores[i - 1]['op_end_us'] if i else now) for i, p in enumerate(scores))), compute_overlap_us=overlap, join_end_us=end, rope_budget_us=rope.total_time_us))
        self.blocks.append((gen, ropes, scores))
        return end

    def run(self):
        now = 0.0
        ops = [r for r in self.rows if r.domain in base.PEAK or r.kind == 'Communication']
        i = 0
        while i < len(ops):
            r = ops[i]
            if r.operator.startswith('Fused QKV'):
                rope, qk = ops[i + 1:i + 3]
                assert 'RoPE' in rope.operator and qk.operator.startswith('Q×K')
                now = self.attention(r, rope, qk, now)
                i += 3
            else:
                now = self.normal(r, now)
                i += 1
        self.latency_us = now
        self.validate()
        return self

    def validate(self):
        for ds in (('Optical',), ('Electrical',), ('Vector',), ('Mesh-Optical', 'Mesh-Electrical')):
            spans = sorted(((e['start_us'], e['end_us']) for e in self.events if e['domain'] in ds))
            assert all((a[1] <= b[0] + ov.EPS for a, b in zip(spans, spans[1:]))), ds
        for r in self.rows:
            events = [e for e in self.events if e['order'] == r.order]
            if r.domain in base.PEAK:
                assert math.isclose(sum((e.get('ops', 0) for e in events)), r.total_ops, rel_tol=1e-12)
            assert math.isclose(sum((e['duration_us'] for e in events if e['domain'].startswith('Mesh'))), self.comm(r), abs_tol=ov.EPS)
        for gen, ropes, scores in self.blocks:
            assert len(gen) == 16 and len(ropes) == len(scores) == 8
            for g, r, s in zip(gen, ropes, scores):
                assert r['start_us'] >= g['op_end_us'] - ov.EPS
                assert s['start_us'] >= r['op_end_us'] - ov.EPS
        for r, parts in self.sub_groups:
            assert math.isclose(parts[-1]['op_end_us'] - parts[0]['start_us'], 3 * max(r.total_time_us / 4, self.comm(r) / 3) + r.total_time_us / 4, abs_tol=ov.EPS)

    def describe(self):
        d = super().describe()
        d.update(scope='DS_dense1_MoE59_aggregate_8block_4sub', qk_ready_fraction=None, rope_budget_policy='per_head_block_before_QK', layer_count=60, heads_per_block=5, optical_compute_subparts=4, optical_communication_subparts=3, **self.policy)
        return d

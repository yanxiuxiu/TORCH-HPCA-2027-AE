from __future__ import annotations

from settings import config
import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from unittest.mock import patch

from hpca27 import blocks, dense_prefill, moe_prefill
from hpca27.breakdown import TTFTBreakdown
from hpca27.evaluate import run_prefill
from hpca27.trace_schedule import TraceEvent, _append_gemm_collective
from hpca27.hardware import dtype_bytes, load_systems
from hpca27.models import get_model
from hpca27.ops import ELECTRONIC, GPU, OPTICAL, GemmOp, eval_gemm
from hpca27.overlap import attention_overlap
from hpca27.strategy import ParallelPlan
from hpca27.workload import PrefillBatch


SYSTEMS = ('dgx_h100_2x8', 'dgx_b200_1x8', 'wafer_b200_8',
           'wafer_lightening_16', 'dgx_b200_4tb')
MODELS = ('GPT3_76B', 'GPT3_175B', 'Deepseek_V2_236B')
BAR_FIELDS = ('compute_gpu_linear_ms', 'compute_gpu_nonlinear_ms',
              'compute_optical_ms', 'compute_electronic_exposed_ms',
              'comm_exposed_ms', 'hbm_exposed_ms')
PRIORITY = ('optical', 'gemm', 'electrical', 'vector',
            'communication', 'transfer', 'memory', 'pp_bubble')


def close(a, b, label, atol=0.05):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=atol):
        raise AssertionError(f'{label}: {a:.12g} != {b:.12g}')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class RecordedCost(blocks.LayerCost):
    nodes: list = field(default_factory=list)

    def add_op(self, res):
        super().add_op(res)
        self.nodes.append(('op', res))

    def add_time(self, duration, bucket):
        super().add_time(duration, bucket)
        if duration > 0:
            self.nodes.append(('comm', duration, bucket))

    def __add__(self, other):
        return RecordedCost(self.t_ns + other.t_ns,
                            self.breakdown + other.breakdown,
                            self.overlap_details + other.overlap_details,
                            self.nodes + other.nodes)


def capture(fn, *args, **kwargs):
    original_pair = blocks.add_gemm_collective_pair

    def pair(cost, gemm, duration, bucket, system, tp, comm_kind='tp'):
        result = original_pair(cost, gemm, duration, bucket, system, tp, comm_kind)
        cost.nodes.append(('pair', gemm, duration, bucket))
        return result

    with patch.object(blocks, 'LayerCost', RecordedCost), \
         patch.object(moe_prefill, 'LayerCost', RecordedCost), \
         patch.object(blocks, 'add_gemm_collective_pair', pair), \
         patch.object(moe_prefill, 'add_gemm_collective_pair', pair):
        return fn(*args, **kwargs)


@dataclass(frozen=True)
class Event(TraceEvent):
    phase: str = 'work'
    layer_kind: str = ''
    layer_weight: float = 1.0


class Schedule:
    def __init__(self, model, system, plan, chunks=4):
        self.model, self.system, self.plan = model, system, plan
        self.chunks = chunks
        self.events, self.pairs = [], []
        self.cursor = 0.0
        self.collective_delta = 0.0
        self.attention_delta = 0.0
        self.hybrid_stats = []

    def emit(self, category, op, start, duration, **kwargs):
        if duration > 0:
            self.events.append(Event(self.system.name, self.plan.label, category,
                                     op, 0, 0, start, duration, **kwargs))

    def place_op(self, res, start, fraction=1.0, **kwargs):
        cat = ('vector' if res.operator_class == 'nonlinear' else
               {GPU: 'gemm', OPTICAL: 'optical', ELECTRONIC: 'electrical'}[res.domain])
        self.emit(cat, res.name, start, res.t_compute_ns * fraction,
                  detail=f'{res.precision}; m={res.m}, k={res.k}, n={res.n}; fraction={fraction:.12g}', **kwargs)
        self.emit('memory', res.name, start, res.t_hbm_ns * fraction,
                  detail=f'HBM {res.memory_precision}; bytes={res.bytes_moved * fraction:.12g}', **kwargs)
        return start + res.t_ns * fraction

    def op(self, res):
        self.cursor = self.place_op(res, self.cursor)

    def vector(self, name, flops):
        self.op(blocks.vector_result(name, flops, self.system))

    def comm(self, name, duration):
        self.emit('communication', name, self.cursor, duration)
        self.cursor += duration

    def pair(self, res, duration):
        events, records = [], []
        start = self.cursor
        name = {'o_proj': 'attention_allreduce', 'ffn_down': 'ffn_allreduce',
                'shared_ffn_down': 'shared_ffn_allreduce'}.get(res.name, res.name + '_allreduce')
        self.cursor = _append_gemm_collective(events, start, res, duration,
                                              name, self.system, self.plan, 0, 0,
                                              records, self.chunks)
        for event in events:
            d = asdict(event)
            if d['category'] == 'gemm':
                d['category'] = 'optical' if res.domain == OPTICAL else 'gemm'
            self.events.append(Event(**d))
        reference = blocks.LayerCost()
        original = blocks.add_gemm_collective_pair(reference, res, duration,
                                                    'comm_tp_ns', self.system, self.plan.tp)
        self.collective_delta += self.cursor - start - original.t_total_ns
        self.pairs.extend(records)

    def recorded(self, cost, prefix):
        comm_index = 0
        for node in cost.nodes:
            if node[0] == 'op':
                self.op(node[1])
            elif node[0] == 'pair':
                self.pair(node[1], node[2])
            else:
                name = ('expert_dispatch' if comm_index == 0 else 'expert_combine')
                self.comm(name if prefix == 'experts' else prefix + '_' + node[2], node[1])
                comm_index += 1

    def hybrid_attention(self, projection, qk, softmax, sv, rope):
        system, model = self.system, self.model
        sh = blocks.shard_attention(model, self.plan.tp)
        n = system.overlap_chunks if system.overlap_mode == 'pipeline' else 1
        start = self.cursor
        tokens = projection.m
        valid_pairs = qk.n
        b = dtype_bytes(system.gemm_precision)
        tx = tokens * (sh.q_dim_local + sh.kv_dim_local) * b / system.chip.hb_b_per_ns
        rx = sh.heads_local * valid_pairs * b / system.chip.hb_b_per_ns
        electrical = qk.t_compute_ns + softmax.t_compute_ns + (rope.t_compute_ns if rope else 0)
        bound = attention_overlap(projection.t_ns, 0, 0, sv.t_ns,
                                  electrical, tx, rx, system.overlap_mode, n)
        ready, electrical_cursor = [], start
        for i in range(n):
            opt_start = start + i * projection.t_ns / n
            opt_end = self.place_op(projection, opt_start, 1/n, chunk=i+1, chunks=n,
                                    pair_id='attention_pipeline', overlap_enabled=True)
            electrical_cursor = max(electrical_cursor, opt_end)
            self.emit('transfer', 'optical_to_electrical', electrical_cursor, tx/n, chunk=i+1, chunks=n)
            electrical_cursor += tx/n
            if rope:
                self.emit('vector', 'rope', electrical_cursor, rope.t_compute_ns/n, chunk=i+1, chunks=n)
                electrical_cursor += rope.t_compute_ns/n
            self.emit('electrical', 'qk', electrical_cursor, qk.t_compute_ns/n, chunk=i+1, chunks=n,
                      detail='QK uses the resident electronic-side operands, as in the baseline model')
            electrical_cursor += qk.t_compute_ns/n
            self.emit('vector', 'softmax', electrical_cursor, softmax.t_compute_ns/n, chunk=i+1, chunks=n)
            electrical_cursor += softmax.t_compute_ns/n
            self.emit('transfer', 'electrical_to_optical', electrical_cursor, rx/n, chunk=i+1, chunks=n)
            electrical_cursor += rx/n
            ready.append(electrical_cursor)
        optical_cursor = start + projection.t_ns
        for i, dependency in enumerate(ready):
            optical_cursor = self.place_op(sv, max(optical_cursor, dependency), 1/n,
                                           chunk=i+1, chunks=n, pair_id='attention_pipeline',
                                           overlap_enabled=True)
        self.cursor = max(optical_cursor, electrical_cursor)
        gap = self.cursor - start - bound.t_total_ns
        if gap < -0.05:
            raise AssertionError('Hybrid event schedule is below its analytical lower bound')
        self.attention_delta += gap
        self.hybrid_stats.append({'chunks': n, 'bound_ns': bound.t_total_ns,
                                  'scheduled_ns': self.cursor-start, 'gap_ns': gap})

    def attention(self, tokens, pairs):
        model, system, plan = self.model, self.system, self.plan
        sh = blocks.shard_attention(model, plan.tp)
        assert model.qkv_fused
        domain = OPTICAL if system.is_hybrid else GPU
        precision = system.gemm_precision
        h = model.hidden
        self.vector('attention_norm', model.norm_ops_per_element * tokens * h / plan.tp)
        projection = eval_gemm(GemmOp('qkv_proj', tokens, h, sh.q_dim_local + 2*sh.kv_dim_local,
                                      domain, precision), system.chip)
        qk = eval_gemm(GemmOp('qk', sh.heads_local, model.head_dim, int(pairs),
                             ELECTRONIC if system.is_hybrid else GPU,
                             precision if system.is_hybrid else system.qk_precision,
                             read_elems=tokens*(sh.q_dim_local+sh.kv_dim_local),
                             write_elems=0, kind='attn'), system.chip)
        sv = eval_gemm(GemmOp('sv', sh.heads_local, model.head_dim, int(pairs), domain, precision,
                             read_elems=tokens*sh.kv_dim_local, write_elems=tokens*sh.q_dim_local,
                             kind='attn'), system.chip)
        softmax = blocks.vector_result('softmax', 10*sh.heads_local*pairs, system)
        rope = (blocks.vector_result('rope', 3*tokens*(sh.q_dim_local+sh.kv_dim_local), system)
                if model.position_type == 'rope' else None)
        if system.is_hybrid:
            self.hybrid_attention(projection, qk, softmax, sv, rope)
        else:
            self.op(projection)
            if rope:
                self.op(rope)
            self.op(qk)
            self.op(softmax)
            self.op(sv)
        output = eval_gemm(GemmOp('o_proj', tokens, sh.q_dim_local, h, domain, precision), system.chip)
        self.pair(output, blocks.tp_allreduce(system, plan.tp, tokens, model))
        self.vector('attention_residual', tokens*h/plan.tp)

    def layer(self, tokens, pairs, sparse=False):
        model, system, plan = self.model, self.system, self.plan
        self.attention(tokens, pairs)
        if not sparse:
            self.recorded(capture(blocks.dense_ffn_block, model, system, plan.tp, tokens,
                                  include_dense_vector_ops=True), 'ffn')
        else:
            self.vector('ffn_norm', model.norm_ops_per_element*tokens*model.hidden/plan.tp)
            self.recorded(capture(moe_prefill._router, model, system, tokens, 'max', True), 'router')
            assert plan.expert_parallel
            self.recorded(capture(moe_prefill._ep_experts, model, system, plan, tokens*plan.dp,
                                  moe_prefill.DEFAULT_LOAD_IMBALANCE, 'max', True), 'experts')
            if model.shared_experts:
                self.recorded(capture(moe_prefill._shared_experts, model, system, plan, tokens, 'max'), 'shared')
            self.vector('moe_reduce', 2*model.topk*tokens*model.hidden/plan.tp)
            self.vector('ffn_residual', tokens*model.hidden/plan.tp)
        original = (moe_prefill.sparse_layer_cost(model, system, plan, tokens, pairs,
                                                  moe_prefill.DEFAULT_LOAD_IMBALANCE)
                    if sparse else dense_prefill.layer_cost(model, system, plan, tokens, pairs))
        close(self.cursor, original.t_ns + self.collective_delta + self.attention_delta,
              'layer duration vs cost model')
        return original


def partition(events, end_ns):
    changes = defaultdict(Counter)
    service = Counter()
    for e in events:
        if e.duration_ns < 0 or e.start_ns < -0.01:
            raise AssertionError('Negative event duration/start')
        changes[e.start_ns][e.category] += 1
        changes[e.end_ns][e.category] -= 1
        service[e.category] += e.duration_ns
    changes[0.0]
    changes[end_ns]
    active, exposed = Counter(), Counter()
    last = 0.0
    max_concurrency = Counter()
    for t in sorted(changes):
        owner = next((k for k in PRIORITY if active[k] > 0), 'idle')
        exposed[owner] += t-last
        active.update(changes[t])
        for k in PRIORITY:
            max_concurrency[k] = max(max_concurrency[k], active[k])
        if any(v < 0 for v in active.values()):
            raise AssertionError('Invalid sweep counter')
        last = t
    close(sum(exposed.values()), end_ns, 'partition conservation')
    if exposed['idle'] > max(.1, end_ns*1e-11):
        raise AssertionError(f'Unattributed idle time: {exposed["idle"]} ns')
    for lane in PRIORITY:
        intervals = sorted((e.start_ns, e.end_ns) for e in events if e.category == lane)
        previous = -1.0
        for a, b in intervals:
            if a < previous - .05:
                raise AssertionError(f'Overlapping resource: {lane}, {a}, {previous}')
            previous = max(previous, b)
    return exposed, service


def build_case(row, systems, chunks):
    model = get_model(row['model'])
    system = replace(systems[row['system']], comm_overlap_mode='on', comm_overlap_scenario='ideal')
    batch_size = int(row['batch_size'])
    seq = config()['workloads'][{'code':'Code','conv':'Conversation'}[row['dataset']]]
    batch = PrefillBatch(row['dataset'], 'mean', (seq,)*batch_size)
    plan = ParallelPlan(int(row['tp']), int(row['dp']), int(row['pp']), int(row['ep']) > 1,
                        batch_size//int(row['dp']) if int(row['pp']) > 1 else 1)
    assert plan.label == row['plan']
    reference = run_prefill(model, system, batch, plan)
    n_mb = plan.n_microbatches if plan.pp > 1 else 1
    tokens = int(batch.total_tokens/(plan.dp*n_mb))
    pairs = batch.causal_pair_sum/(plan.dp*n_mb)
    templates, costs = {}, {}
    kinds = ['dense', 'moe'] if model.is_moe else ['dense']
    for kind in kinds:
        template = Schedule(model, system, plan, chunks)
        costs[kind] = template.layer(tokens, pairs, kind == 'moe')
        partition(template.events, template.cursor)
        templates[kind] = template
    weights = [('dense', (model.dense_layers if model.is_moe else model.layers)/plan.pp)]
    if model.is_moe:
        weights.append(('moe', model.sparse_layers/plan.pp))
    stage = blocks.LayerCost()
    for kind, weight in weights:
        stage = stage + costs[kind].scaled(weight)
    p2p = (system.topology.p2p_ns(tokens*model.hidden*dtype_bytes(system.comm_precision))
           if plan.pp > 1 else 0.0)
    stage.add_time(p2p, 'comm_pp_ns')
    schedule = Schedule(model, system, plan, chunks)
    once = capture(blocks.dense_once_cost, model, system, plan.tp,
                   int(batch.total_tokens/plan.dp), batch_size//plan.dp)
    once_ops = [node[1] for node in once.nodes]
    if once_ops[0].name == 'embedding_add':
        schedule.op(once_ops.pop(0))
        schedule.events = [replace(e, layer=None, slot=-1, phase='once', layer_kind='once') for e in schedule.events]
    for slot in range(n_mb):
        index = 0
        for kind, weight in weights:
            remaining = weight
            template = templates[kind]
            while remaining > 1e-12:
                scale = min(1.0, remaining)
                for e in template.events:
                    schedule.events.append(replace(e, start_ns=schedule.cursor + e.start_ns*scale,
                                                    duration_ns=e.duration_ns*scale,
                                                    slot=slot, layer=index, layer_kind=kind,
                                                    layer_weight=scale,
                                                    pair_id=(f's{slot}.l{index}.{e.pair_id}' if e.pair_id else '')))
                schedule.cursor += template.cursor*scale
                schedule.collective_delta += template.collective_delta*scale
                schedule.attention_delta += template.attention_delta*scale
                remaining -= scale
                index += 1
        if p2p:
            schedule.emit('communication', 'pipeline_p2p', schedule.cursor, p2p, layer_kind='stage_boundary')
            schedule.events[-1] = replace(schedule.events[-1], slot=slot, layer=None)
            schedule.cursor += p2p
    if reference.breakdown.pp_bubble_ns:
        schedule.emit('pp_bubble', 'analytical_pp_fill_drain', schedule.cursor,
                      reference.breakdown.pp_bubble_ns, phase='pp_fill_drain', layer_kind='aggregate')
        schedule.events[-1] = replace(schedule.events[-1], layer=None, slot=-1)
        schedule.cursor += reference.breakdown.pp_bubble_ns
    for res in once_ops:
        begin = len(schedule.events)
        schedule.op(res)
        schedule.events[begin:] = [replace(e, layer=None, slot=n_mb, phase='once', layer_kind='once')
                                  for e in schedule.events[begin:]]
    close(schedule.cursor, reference.ttft_ns+schedule.collective_delta+schedule.attention_delta,
          'full trace delta decomposition')
    exposed, service = partition(schedule.events, schedule.cursor)
    bd = reference.breakdown
    close(service['optical'], bd.compute_optical_ns, 'optical service conservation')
    close(service['memory'], bd.hbm_total_ns, 'HBM service conservation')
    if system.is_hybrid:
        close(service['electrical']+service['vector'], bd.compute_electronic_ns, 'electrical service conservation')
        close(service['transfer'], bd.opt_elec_transfer_ns, 'die transfer service conservation')
    else:
        close(service['gemm'], bd.compute_gpu_linear_ns, 'GEMM service conservation')
        close(service['vector'], bd.compute_gpu_nonlinear_ns, 'nonlinear service conservation')
    close(service['communication'], bd.comm_ns, 'mesh service conservation')
    bar = dict.fromkeys(BAR_FIELDS, 0.0)
    if system.is_hybrid:
        bar['compute_optical_ms'] = exposed['optical']/1e6
        bar['compute_electronic_exposed_ms'] = (exposed['electrical']+exposed['vector']+exposed['transfer'])/1e6
    else:
        bar['compute_gpu_linear_ms'] = exposed['gemm']/1e6
        bar['compute_gpu_nonlinear_ms'] = exposed['vector']/1e6
    bar['comm_exposed_ms'] = exposed['communication']/1e6
    bar['hbm_exposed_ms'] = exposed['memory']/1e6
    allocation = TTFTBreakdown.from_resource_breakdown(stage.breakdown).scaled(plan.pp-1).as_ms_dict()
    close(sum(allocation.values())*1e6, exposed['pp_bubble'], 'PP allocation')
    for k in BAR_FIELDS:
        bar[k] += allocation[k]
    close(sum(bar.values())*1e6, schedule.cursor, 'display bar conservation')
    metadata = {k: row[k] for k in ('system', 'model', 'batch_size', 'dataset', 'plan')}
    metadata.update({'seq_len': seq, 'analytical_total_ms': reference.ttft_ns/1e6,
                     'trace_total_ms': schedule.cursor/1e6,
                     'delta_ms': schedule.cursor/1e6-reference.ttft_ns/1e6,
                     'collective_chunks_delta_ms': schedule.collective_delta/1e6,
                     'attention_schedule_gap_ms': schedule.attention_delta/1e6,
                     'pp_fill_drain_ms': exposed['pp_bubble']/1e6,
                     'event_count': len(schedule.events), 'validation': 'PASS'})
    return schedule, templates, bar, exposed, service, allocation, metadata


def export_case(path, schedule, templates, metadata):
    path.mkdir(parents=True, exist_ok=True)
    ordered = sorted(schedule.events, key=lambda e: (e.start_ns, PRIORITY.index(e.category)))
    first = ordered[0].csv_row()
    with gzip.open(path / 'trace_events.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerows((e.csv_row() for e in ordered))
    with gzip.open(path / 'trace_perfetto.json.gz', 'wt', encoding='utf-8') as f:
        f.write('{"displayTimeUnit":"ms","traceEvents":[')
        for (i, lane) in enumerate(PRIORITY):
            if i:
                f.write(',')
            json.dump({'ph': 'M', 'name': 'thread_name', 'pid': 1, 'tid': i, 'args': {'name': lane}}, f)
        for e in ordered:
            f.write(',')
            json.dump({'ph': 'X', 'name': e.op, 'cat': e.category, 'pid': 1, 'tid': PRIORITY.index(e.category), 'ts': e.start_ns / 1000, 'dur': e.duration_ns / 1000, 'args': {'slot': e.slot, 'stage_local_layer': e.layer, 'layer_kind': e.layer_kind, 'layer_weight': e.layer_weight, 'chunk': e.chunk, 'chunks': e.chunks, 'phase': e.phase, 'detail': e.detail}}, f, separators=(',', ':'))
        f.write(']}')
    for (kind, template) in templates.items():
        write_csv(path / f'layer_{kind}_events.csv', [replace(e, layer_kind=kind).csv_row() for e in sorted(template.events, key=lambda e: e.start_ns)])
    (path / 'summary.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')

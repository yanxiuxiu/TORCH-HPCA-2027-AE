from __future__ import annotations
from dataclasses import dataclass, asdict, replace
from .hardware import SystemSpec
from .ops import OpResult
from .strategy import ParallelPlan
from .overlap import CommOverlapStats, gemm_collective_overlap
from .overlap_calibration import overlap_profile


@dataclass(frozen=True)
class TraceEvent:
    system: str
    plan: str
    category: str
    op: str
    slot: int
    layer: int | None
    start_ns: float
    duration_ns: float
    detail: str = ''
    chunk: int | None = None
    chunks: int | None = None
    pair_id: str = ''
    overlap_enabled: bool = False

    @property
    def end_ns(self) -> float:
        return self.start_ns + self.duration_ns

    def csv_row(self) -> dict[str, object]:
        row = asdict(self)
        row['start_ms'] = self.start_ns / 1000000.0
        row['duration_ms'] = self.duration_ns / 1000000.0
        row['end_ms'] = self.end_ns / 1000000.0
        del row['start_ns']
        del row['duration_ns']
        return row

@dataclass(frozen=True)
class TracePairRecord:
    op: str
    m: int
    k: int
    n: int
    tp: int
    comm_kind: str
    stats: CommOverlapStats

def _append_gemm(events: list[TraceEvent], cursor_ns: float, result: OpResult, system: str, plan: str, slot: int, layer: int | None) -> float:

    common = dict(system=system, plan=plan, op=result.name, slot=slot, layer=layer, start_ns=cursor_ns)
    if result.t_compute_ns > 0:
        events.append(TraceEvent(category='gemm', duration_ns=result.t_compute_ns, detail=f'{result.precision} m={result.m} k={result.k} n={result.n}; {result.flops:.6g} FLOP; HBM={result.memory_precision}', **common))
    if result.t_hbm_ns > 0:
        events.append(TraceEvent(category='memory', duration_ns=result.t_hbm_ns, detail=f'{result.bytes_moved:.6g} bytes; precision={result.memory_precision}', **common))
    return cursor_ns + result.t_ns

def _append_comm(events: list[TraceEvent], cursor_ns: float, duration_ns: float, op: str, system: str, plan: str, slot: int, layer: int | None, detail: str) -> float:
    if duration_ns > 0:
        events.append(TraceEvent(system=system, plan=plan, category='communication', op=op, slot=slot, layer=layer, start_ns=cursor_ns, duration_ns=duration_ns, detail=detail))
    return cursor_ns + duration_ns

def _append_gemm_collective(events: list[TraceEvent], cursor_ns: float, result: OpResult, collective_ns: float, comm_op: str, system: SystemSpec, plan: ParallelPlan, slot: int, layer: int, overlap_pairs: list[TracePairRecord], trace_chunks: int) -> float:


    profile = overlap_profile(system.name, result.m, result.k, result.n, plan.tp, mode=system.comm_overlap_mode, scenario=system.comm_overlap_scenario)
    if profile.enabled:
        profile = replace(profile, effective_chunks=trace_chunks)
    stats = gemm_collective_overlap(result.t_ns, collective_ns, profile)
    overlap_pairs.append(TracePairRecord(op=result.name, m=result.m, k=result.k, n=result.n, tp=plan.tp, comm_kind=comm_op, stats=stats))
    if not profile.enabled or collective_ns <= 0:
        cursor_ns = _append_gemm(events, cursor_ns, result, system.name, plan.label, slot, layer)
        return _append_comm(events, cursor_ns, collective_ns, comm_op, system.name, plan.label, slot, layer, f'TP={plan.tp}; {system.comm_precision.upper()} activation')
    chunks = profile.effective_chunks
    g_chunk = stats.t_gemm_effective_ns / chunks
    c_chunk = stats.t_collective_effective_ns / chunks
    compute_chunk = result.t_compute_ns * profile.gemm_slowdown / chunks
    hbm_chunk = result.t_hbm_ns / chunks
    pair_id = f'slot{slot}.layer{layer}.{result.name}'
    ideal_comm_end = cursor_ns
    for chunk in range(chunks):
        producer_start = cursor_ns + chunk * g_chunk
        producer_end = producer_start + g_chunk
        common = dict(system=system.name, plan=plan.label, slot=slot, layer=layer, start_ns=producer_start, chunk=chunk + 1, chunks=chunks, pair_id=pair_id, overlap_enabled=True)
        detail = f'chunk={chunk + 1}/{chunks}; eta={profile.eta:.4f}; scenario={profile.scenario}; method={profile.method}; evidence={profile.evidence_level}; HBM={result.memory_precision}; comm={system.comm_precision}'
        if compute_chunk > 0:
            events.append(TraceEvent(category='gemm', op=result.name, duration_ns=compute_chunk, detail=detail, **common))
        if hbm_chunk > 0:
            events.append(TraceEvent(category='memory', op=result.name, duration_ns=hbm_chunk, detail=f'{detail}; raw HBM service', **common))
        ideal_start = max(producer_end, ideal_comm_end)
        ideal_comm_end = ideal_start + c_chunk
        serial_start = cursor_ns + stats.t_gemm_effective_ns + chunk * c_chunk
        comm_start = profile.eta * ideal_start + (1.0 - profile.eta) * serial_start
        events.append(TraceEvent(system=system.name, plan=plan.label, category='communication', op=comm_op, slot=slot, layer=layer, start_ns=comm_start, duration_ns=c_chunk, detail=detail, chunk=chunk + 1, chunks=chunks, pair_id=pair_id, overlap_enabled=True))
    pair_end = cursor_ns + stats.t_total_ns
    last_event_end = max((event.end_ns for event in events if event.pair_id == pair_id))
    if last_event_end > pair_end + max(1.0, pair_end * 1e-12):
        raise AssertionError(f'{system.name}/{pair_id}: event schedule exceeds calibrated pair makespan by {(last_event_end - pair_end) / 1000000.0:.9f} ms')
    return pair_end

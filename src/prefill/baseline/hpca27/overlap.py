from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass
class OverlapStats:
    t_total_ns: float
    t_serial_ns: float
    t_optical_ns: float
    t_electronic_ns: float
    t_transfer_ns: float
    mode: str
    n_chunks: int

    @property
    def t_exposed_electronic_ns(self) -> float:


        return max(0.0, self.t_total_ns - self.t_optical_ns)

    @property
    def t_exposed_ns(self) -> float:

        return self.t_exposed_electronic_ns

    @property
    def t_saved_ns(self) -> float:
        return max(0.0, self.t_serial_ns - self.t_total_ns)

    @property
    def electronic_hidden(self) -> bool:
        return self.t_exposed_electronic_ns <= 0.0


def attention_overlap(t_q: float, t_k: float, t_v: float, t_sv: float,
                      t_elec_qk: float, t_to_elec: float, t_from_elec: float,
                      mode: str = 'pipeline', n_chunks: int = 8) -> OverlapStats:


    t_optical = t_q + t_k + t_v + t_sv
    t_transfer = t_to_elec + t_from_elec
    t_serial = t_optical + t_elec_qk + t_transfer

    if mode == 'serial':
        t_total = t_serial
        n = 1
    elif mode in ('basic', 'pipeline'):
        n = 1 if mode == 'basic' else max(1, int(n_chunks))
        t_elec_path = (t_q + t_k) / n + t_elec_qk + t_transfer + t_sv / n
        t_total = max(t_optical, t_elec_path)
    else:
        raise ValueError(f'mode must be serial|basic|pipeline, got {mode!r}')

    return OverlapStats(t_total_ns=t_total, t_serial_ns=t_serial,
                        t_optical_ns=t_optical, t_electronic_ns=t_elec_qk,
                        t_transfer_ns=t_transfer, mode=mode, n_chunks=n)


@dataclass(frozen=True)
class OverlapProfile:


    enabled: bool = False
    scenario: str = 'off'
    method: str = 'disabled'
    evidence_level: str = 'serial_baseline'
    effective_chunks: int = 1
    eta: float = 0.0
    eta_raw: float = 0.0
    gemm_slowdown: float = 1.0
    collective_factor: float = 1.0
    tile_overhead_ns: float = 0.0
    shape_extrapolated: bool = False
    non_overlap_residual_ns: float = 0.0


@dataclass(frozen=True)
class CommOverlapStats:


    t_total_ns: float
    t_serial_ns: float
    t_ideal_ns: float
    t_gemm_ns: float
    t_collective_ns: float
    t_gemm_effective_ns: float
    t_collective_effective_ns: float
    t_hidden_ns: float
    t_overhead_ns: float
    profile: OverlapProfile

    def scaled(self, factor: float) -> 'CommOverlapStats':
        time_fields = {
            't_total_ns', 't_serial_ns', 't_ideal_ns', 't_gemm_ns',
            't_collective_ns', 't_gemm_effective_ns',
            't_collective_effective_ns', 't_hidden_ns', 't_overhead_ns',
        }
        values = {
            name: (getattr(self, name) * factor
                   if name in time_fields else getattr(self, name))
            for name in self.__dataclass_fields__
        }
        return CommOverlapStats(**values)


@dataclass(frozen=True)
class OverlapRecord:


    op: str
    m: int
    k: int
    n: int
    tp: int
    comm_kind: str
    stats: CommOverlapStats
    occurrences: float = 1.0

    def scaled(self, factor: float) -> 'OverlapRecord':
        return replace(self, stats=self.stats.scaled(factor),
                       occurrences=self.occurrences * factor)


def gemm_collective_overlap(t_gemm_ns: float, t_collective_ns: float,
                            profile: OverlapProfile) -> CommOverlapStats:


    if t_gemm_ns < 0 or t_collective_ns < 0:
        raise ValueError('GEMM and collective times must be non-negative')
    if not 0.0 <= profile.eta <= 1.0:
        raise ValueError(f'overlap eta must be in [0,1], got {profile.eta}')
    if profile.effective_chunks < 1:
        raise ValueError('effective_chunks must be >= 1')
    if profile.gemm_slowdown < 1.0:
        raise ValueError('gemm_slowdown must be >= 1')


    if profile.collective_factor < 1.0:
        raise ValueError('collective_factor < 1 needs a separate signed '
                         'algorithm adjustment')
    if profile.tile_overhead_ns < 0:
        raise ValueError('tile_overhead_ns must be non-negative')

    enabled = profile.enabled and t_collective_ns > 0
    chunks = profile.effective_chunks if enabled else 1
    eta = profile.eta if enabled else 0.0

    g_eff = t_gemm_ns * (profile.gemm_slowdown if enabled else 1.0)
    c_eff = t_collective_ns * (profile.collective_factor if enabled else 1.0)
    tile_overhead = profile.tile_overhead_ns if enabled else 0.0
    t_serial_eff = g_eff + c_eff
    hideable = (1.0 - 1.0 / chunks) * min(g_eff, c_eff)
    hidden = eta * hideable
    resource_overhead = ((g_eff - t_gemm_ns)
                         + (c_eff - t_collective_ns))
    total_overhead = resource_overhead + tile_overhead
    total = t_gemm_ns + t_collective_ns + total_overhead - hidden
    ideal = max(g_eff, c_eff) + min(g_eff, c_eff) / chunks

    return CommOverlapStats(
        t_total_ns=total,
        t_serial_ns=t_gemm_ns + t_collective_ns,
        t_ideal_ns=ideal,
        t_gemm_ns=t_gemm_ns,
        t_collective_ns=t_collective_ns,
        t_gemm_effective_ns=g_eff,
        t_collective_effective_ns=c_eff,
        t_hidden_ns=hidden,
        t_overhead_ns=total_overhead,
        profile=profile)

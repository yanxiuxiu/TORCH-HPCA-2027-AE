from __future__ import annotations

from dataclasses import dataclass

from .hardware import ChipSpec, dtype_bytes

GPU = 'gpu'
OPTICAL = 'optical'
ELECTRONIC = 'electronic'


@dataclass(frozen=True)
class GemmOp:
    name: str
    m: int
    k: int
    n: int
    domain: str
    precision: str
    flop_scale: float = 1.0
    read_elems: int = -1
    write_elems: int = -1
    kind: str = 'gemm'

    @property
    def flops(self) -> float:
        return 2.0 * self.m * self.k * self.n * self.flop_scale

    @property
    def resolved_read_elems(self) -> float:
        return (self.m * self.k + self.k * self.n
                if self.read_elems < 0 else self.read_elems)

    @property
    def resolved_write_elems(self) -> float:
        return self.m * self.n if self.write_elems < 0 else self.write_elems


@dataclass(frozen=True)
class VectorOp:


    name: str
    flops: float
    domain: str
    precision: str = 'fp32'


@dataclass
class OpResult:
    name: str
    domain: str
    m: int
    k: int
    n: int
    precision: str
    t_compute_ns: float
    t_hbm_ns: float
    t_ns: float
    flops: float
    bytes_moved: float
    memory_precision: str = 'fp16'
    operator_class: str = 'linear'

    @property
    def compute_bound(self) -> bool:
        return self.t_compute_ns >= self.t_hbm_ns


def _rate_flop_per_ns(op: GemmOp, chip: ChipSpec) -> float:
    if op.domain == GPU:
        return chip.rate_flop_per_ns(op.precision, op.kind)
    if op.domain == OPTICAL:
        return chip.optical_flop_per_ns(op.kind)
    if op.domain == ELECTRONIC:
        return chip.electronic_flop_per_ns(op.kind)
    raise ValueError(f'unknown domain {op.domain!r}')


def eval_gemm(op: GemmOp, chip: ChipSpec, roofline_mode: str = 'max') -> OpResult:

    rate = _rate_flop_per_ns(op, chip)
    t_compute = op.flops / rate if rate > 0 else 0.0


    memory_precision = chip.hbm_precision
    nbytes = ((op.resolved_read_elems + op.resolved_write_elems)
              * dtype_bytes(memory_precision))
    t_hbm = nbytes / chip.hbm_b_per_ns

    if roofline_mode == 'max':
        t = max(t_compute, t_hbm)
    elif roofline_mode == 'sum':
        t = t_compute + t_hbm
    else:
        raise ValueError(f'roofline_mode must be max|sum, got {roofline_mode!r}')

    return OpResult(name=op.name, domain=op.domain,
                    m=op.m, k=op.k, n=op.n, precision=op.precision,
                    t_compute_ns=t_compute, t_hbm_ns=t_hbm, t_ns=t,
                    flops=op.flops, bytes_moved=nbytes,
                    memory_precision=memory_precision,
                    operator_class='linear')


def eval_vector(op: VectorOp, chip: ChipSpec) -> OpResult:


    rate = chip.rate_flop_per_ns(op.precision, 'vector')
    t_compute = op.flops / rate if rate > 0 else 0.0
    return OpResult(name=op.name, domain=op.domain,
                    m=int(op.flops), k=0, n=0, precision=op.precision,
                    t_compute_ns=t_compute, t_hbm_ns=0.0, t_ns=t_compute,
                    flops=op.flops, bytes_moved=0.0,
                    memory_precision='none', operator_class='nonlinear')


def eval_all(ops: list[GemmOp], chip: ChipSpec,
             roofline_mode: str = 'max') -> dict[str, OpResult]:

    out: dict[str, OpResult] = {}
    for op in ops:
        if op.name in out:
            raise ValueError(f'duplicate op name {op.name!r}')
        out[op.name] = eval_gemm(op, chip, roofline_mode)
    return out

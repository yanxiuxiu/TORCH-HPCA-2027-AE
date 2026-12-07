from __future__ import annotations

import math
from dataclasses import dataclass

from .units import tbps_to_b_per_ns, us_to_ns


class Topology:


    n_chips: int


    def allreduce_ns(self, nbytes: float, ranks: int) -> float:

        raise NotImplementedError

    def reduce_scatter_ns(self, nbytes: float, ranks: int) -> float:
        raise NotImplementedError

    def allgather_ns(self, nbytes_per_rank: float, ranks: int) -> float:
        raise NotImplementedError

    def all2all_ns(self, bytes_out_per_rank: float, ranks: int) -> float:

        raise NotImplementedError

    def p2p_ns(self, nbytes: float) -> float:

        raise NotImplementedError


    def subgroup(self, ranks: int) -> "Topology":

        raise NotImplementedError

    def describe(self) -> str:
        raise NotImplementedError

    @property
    def n_slow_groups(self) -> int:


        return 1


@dataclass(frozen=True)
class SwitchDomain(Topology):
    n_chips: int
    link_bw_tbps_bidir: float
    latency_us: float = 2.0
    bandwidth_utilization: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.bandwidth_utilization <= 1.0:
            raise ValueError('bandwidth_utilization must be in (0, 1]')

    @property
    def egress_b_per_ns(self) -> float:
        return (tbps_to_b_per_ns(self.link_bw_tbps_bidir)
                * self.bandwidth_utilization / 2.0)

    def reduce_scatter_ns(self, nbytes: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        vol = (ranks - 1) / ranks * nbytes
        return vol / self.egress_b_per_ns + (ranks - 1) * us_to_ns(self.latency_us)

    def allgather_ns(self, nbytes_per_rank: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        vol = (ranks - 1) * nbytes_per_rank
        return vol / self.egress_b_per_ns + (ranks - 1) * us_to_ns(self.latency_us)

    def allreduce_ns(self, nbytes: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0

        vol = 2.0 * (ranks - 1) / ranks * nbytes
        return vol / self.egress_b_per_ns + 2 * (ranks - 1) * us_to_ns(self.latency_us)

    def all2all_ns(self, bytes_out_per_rank: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0

        vol = (ranks - 1) / ranks * bytes_out_per_rank
        return vol / self.egress_b_per_ns + us_to_ns(self.latency_us)

    def p2p_ns(self, nbytes: float) -> float:
        return nbytes / self.egress_b_per_ns + us_to_ns(self.latency_us)

    def subgroup(self, ranks: int) -> Topology:
        if ranks > self.n_chips:
            raise ValueError(f'subgroup {ranks} > domain {self.n_chips}')
        return SwitchDomain(ranks, self.link_bw_tbps_bidir, self.latency_us,
                            self.bandwidth_utilization)

    def describe(self) -> str:
        return (f'switch({self.n_chips} chips, '
                f'{self.link_bw_tbps_bidir:g} TB/s bidir per chip, '
                f'{self.bandwidth_utilization:.0%} utilized)')


@dataclass(frozen=True)
class Hierarchical(Topology):
    n_groups: int
    chips_per_group: int
    intra_bw_tbps_bidir: float
    inter_bw_tbps_bidir: float
    intra_latency_us: float = 2.0
    inter_latency_us: float = 5.0
    intra_bandwidth_utilization: float = 1.0
    inter_bandwidth_utilization: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (
                ('intra_bandwidth_utilization', self.intra_bandwidth_utilization),
                ('inter_bandwidth_utilization', self.inter_bandwidth_utilization)):
            if not 0.0 < value <= 1.0:
                raise ValueError(f'{name} must be in (0, 1]')

    @property
    def n_chips(self) -> int:
        return self.n_groups * self.chips_per_group

    @property
    def _intra(self) -> SwitchDomain:
        return SwitchDomain(self.chips_per_group, self.intra_bw_tbps_bidir,
                            self.intra_latency_us,
                            self.intra_bandwidth_utilization)

    @property
    def _inter(self) -> SwitchDomain:

        return SwitchDomain(self.n_groups, self.inter_bw_tbps_bidir,
                            self.inter_latency_us,
                            self.inter_bandwidth_utilization)

    def _split(self, ranks: int) -> tuple[int, int]:

        if ranks <= self.chips_per_group:
            return ranks, 1
        if ranks % self.chips_per_group:
            raise ValueError(f'communicator {ranks} does not tile '
                             f'{self.chips_per_group}-chip groups')
        return self.chips_per_group, ranks // self.chips_per_group

    def allreduce_ns(self, nbytes: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        n_i, g = self._split(ranks)

        t = self._intra.reduce_scatter_ns(nbytes, n_i)
        t += self._inter.allreduce_ns(nbytes / n_i, g)
        t += self._intra.allgather_ns(nbytes / n_i, n_i)
        return t

    def reduce_scatter_ns(self, nbytes: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        n_i, g = self._split(ranks)
        return (self._intra.reduce_scatter_ns(nbytes, n_i)
                + self._inter.reduce_scatter_ns(nbytes / n_i, g))

    def allgather_ns(self, nbytes_per_rank: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        n_i, g = self._split(ranks)
        return (self._inter.allgather_ns(nbytes_per_rank, g)
                + self._intra.allgather_ns(nbytes_per_rank * g, n_i))

    def all2all_ns(self, bytes_out_per_rank: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        n_i, g = self._split(ranks)

        remote_frac = (g - 1) * n_i / ranks
        local_frac = (n_i - 1) / ranks
        t_inter = (bytes_out_per_rank * remote_frac / self._inter.egress_b_per_ns
                   + us_to_ns(self.inter_latency_us)) if remote_frac else 0.0
        t_intra = (bytes_out_per_rank * local_frac / self._intra.egress_b_per_ns
                   + us_to_ns(self.intra_latency_us)) if local_frac else 0.0

        return max(t_inter, t_intra)

    def p2p_ns(self, nbytes: float) -> float:

        return self._inter.p2p_ns(nbytes)

    def subgroup(self, ranks: int) -> Topology:
        if ranks > self.n_chips:
            raise ValueError(f'subgroup {ranks} > system {self.n_chips}')
        n_i, g = self._split(ranks)
        if g == 1:
            return self._intra.subgroup(n_i)
        return Hierarchical(g, n_i, self.intra_bw_tbps_bidir,
                            self.inter_bw_tbps_bidir,
                            self.intra_latency_us, self.inter_latency_us,
                            self.intra_bandwidth_utilization,
                            self.inter_bandwidth_utilization)

    @property
    def n_slow_groups(self) -> int:
        return self.n_groups

    def describe(self) -> str:
        return (f'hierarchical({self.n_groups}x{self.chips_per_group}, '
                f'intra {self.intra_bw_tbps_bidir:g} TB/s, '
                f'inter {self.inter_bw_tbps_bidir:g} TB/s bidir per chip, '
                f'utilization {self.intra_bandwidth_utilization:.0%}/'
                f'{self.inter_bandwidth_utilization:.0%})')


@dataclass(frozen=True)
class Mesh2D(Topology):
    rows: int
    cols: int
    link_bw_tbps_bidir: float
    latency_us: float = 0.5
    bandwidth_utilization: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.bandwidth_utilization <= 1.0:
            raise ValueError('bandwidth_utilization must be in (0, 1]')

    @property
    def n_chips(self) -> int:
        return self.rows * self.cols

    @property
    def link_b_per_ns(self) -> float:

        return (tbps_to_b_per_ns(self.link_bw_tbps_bidir)
                * self.bandwidth_utilization / 2.0)

    def _dims(self, ranks: int) -> tuple[int, int]:

        if ranks > self.n_chips:
            raise ValueError(f'communicator {ranks} > mesh {self.n_chips}')
        if ranks == self.n_chips:
            return self.rows, self.cols
        if ranks <= self.cols:
            return 1, ranks
        if ranks % self.cols == 0:
            return ranks // self.cols, self.cols

        best = (1, ranks)
        for r in range(1, int(math.isqrt(ranks)) + 1):
            if ranks % r == 0 and r <= self.rows and ranks // r <= self.cols:
                best = (r, ranks // r)
        return best

    def _ring_rs_ns(self, nbytes: float, n: int) -> float:

        if n <= 1:
            return 0.0
        return ((n - 1) / n * nbytes / self.link_b_per_ns
                + (n - 1) * us_to_ns(self.latency_us))

    def _ring_ag_ns(self, nbytes_per_rank: float, n: int) -> float:
        if n <= 1:
            return 0.0
        return ((n - 1) * nbytes_per_rank / self.link_b_per_ns
                + (n - 1) * us_to_ns(self.latency_us))

    def reduce_scatter_ns(self, nbytes: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        r, c = self._dims(ranks)

        return self._ring_rs_ns(nbytes, r) + self._ring_rs_ns(nbytes / r, c)

    def allgather_ns(self, nbytes_per_rank: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        r, c = self._dims(ranks)
        return (self._ring_ag_ns(nbytes_per_rank, c)
                + self._ring_ag_ns(nbytes_per_rank * c, r))

    def allreduce_ns(self, nbytes: float, ranks: int) -> float:
        if ranks <= 1:
            return 0.0
        return (self.reduce_scatter_ns(nbytes, ranks)
                + self.allgather_ns(nbytes / ranks, ranks))

    def all2all_ns(self, bytes_out_per_rank: float, ranks: int) -> float:


        if ranks <= 1:
            return 0.0
        r, c = self._dims(ranks)
        crossing = 0.5 * bytes_out_per_rank * ranks
        bisect_bw = min(r, c) * self.link_b_per_ns
        hops = (r + c) / 2.0
        return crossing / bisect_bw + hops * us_to_ns(self.latency_us)

    def p2p_ns(self, nbytes: float) -> float:
        return nbytes / self.link_b_per_ns + us_to_ns(self.latency_us)

    def subgroup(self, ranks: int) -> Topology:
        r, c = self._dims(ranks)
        return Mesh2D(r, c, self.link_bw_tbps_bidir, self.latency_us,
                      self.bandwidth_utilization)

    def describe(self) -> str:
        return (f'mesh2d({self.rows}x{self.cols}, '
                f'{self.link_bw_tbps_bidir:g} TB/s bidir per D2D link, '
                f'{self.bandwidth_utilization:.0%} utilized)')


def build_topology(spec: dict) -> Topology:
    kind = spec['type']
    if kind == 'switch':
        return SwitchDomain(
            n_chips=spec['n_chips'],
            link_bw_tbps_bidir=spec['link_bw_tbps_bidir'],
            latency_us=spec.get('latency_us', 2.0),
            bandwidth_utilization=spec.get('bandwidth_utilization', 1.0))
    if kind == 'hierarchical':
        return Hierarchical(
            n_groups=spec['n_groups'],
            chips_per_group=spec['chips_per_group'],
            intra_bw_tbps_bidir=spec['intra_bw_tbps_bidir'],
            inter_bw_tbps_bidir=spec['inter_bw_tbps_bidir'],
            intra_latency_us=spec.get('intra_latency_us', 2.0),
            inter_latency_us=spec.get('inter_latency_us', 5.0),
            intra_bandwidth_utilization=spec.get(
                'intra_bandwidth_utilization', 1.0),
            inter_bandwidth_utilization=spec.get(
                'inter_bandwidth_utilization', 1.0))
    if kind == 'mesh2d':
        return Mesh2D(
            rows=spec['rows'],
            cols=spec['cols'],
            link_bw_tbps_bidir=spec['link_bw_tbps_bidir'],
            latency_us=spec.get('latency_us', 0.5),
            bandwidth_utilization=spec.get('bandwidth_utilization', 1.0))
    raise ValueError(f'unknown topology type: {kind!r}')

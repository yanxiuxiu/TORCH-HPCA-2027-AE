TBPS_TO_B_PER_NS = 1e3


TFLOPS_TO_FLOP_PER_NS = 1e3

US_TO_NS = 1e3
MS_TO_NS = 1e6
S_TO_NS = 1e9

GB_TO_BYTES = 1024 ** 3


def tbps_to_b_per_ns(tbps: float) -> float:

    return tbps * TBPS_TO_B_PER_NS


def tflops_to_flop_per_ns(tflops: float) -> float:

    return tflops * TFLOPS_TO_FLOP_PER_NS


def ns_to_ms(ns: float) -> float:
    return ns / MS_TO_NS


def ns_to_us(ns: float) -> float:
    return ns / US_TO_NS


def ns_to_s(ns: float) -> float:
    return ns / S_TO_NS


def us_to_ns(us: float) -> float:
    return us * US_TO_NS


def gb_to_bytes(gb: float) -> float:
    return gb * GB_TO_BYTES


def bytes_to_gb(nbytes: float) -> float:
    return nbytes / GB_TO_BYTES

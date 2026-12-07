import math


def peak_gbps(hbm):
    return hbm["channels"] * hbm["channel_width_bits"] / 8 * hbm["timing_CK"]["rate"] / 1000


def predict_us(direction, size, cfg):
    hbm = cfg["hbm"]
    timing = hbm["timing_CK"]
    ck_ns = timing["tCK_ps"] / 1000
    read = direction == "read"
    rcd = timing["nRCDRD" if read else "nRCDWR"]
    cas_to_pre = timing["nRTP"] if read else timing["nCWL"] + timing["nBL"] + timing["nWR"]
    guard = max(timing["nRAS"], cas_to_pre)
    pause_ns = (guard + timing["nRP"] + timing["nRFC"] + rcd) * ck_ns
    interval_ns = timing["nREFI"] * ck_ns
    startup_ns = hbm["tick_ns"] + (rcd + timing["nCL" if read else "nCWL"] + timing["nBL"]) * ck_ns
    row_bytes = cfg["row_cores"] * size
    base_ns = row_bytes / peak_gbps(hbm) + startup_ns
    finish_ns = base_ns
    while True:
        count = math.floor(finish_ns / interval_ns)
        updated = base_ns + count * pause_ns
        if updated == finish_ns:
            return finish_ns / 1000
        if updated < finish_ns or pause_ns >= interval_ns:
            raise ValueError("Invalid refresh fixed point")
        finish_ns = updated

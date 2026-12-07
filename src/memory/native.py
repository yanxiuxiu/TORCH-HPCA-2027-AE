import ctypes
import sys

from analytical import peak_gbps


def require(condition, label):
    if not condition:
        raise RuntimeError(label)


def simulate(direction, size, cfg, root, plugin):
    sys.path[:0] = [str(root / "python"), str(root)]
    import ramulator
    from tests.device_timings.harness import DeviceUnderTest
    from tests.utils import extract_dram_layout

    ctypes.CDLL(str(plugin), mode=ctypes.RTLD_GLOBAL)
    hbm = cfg["hbm"]
    num_channels = hbm["channels"]
    row_bytes = cfg["row_cores"] * size
    per_channel, remainder = divmod(row_bytes, hbm["request_bytes"] * num_channels)
    require(not remainder, "Payload does not divide evenly into HBM requests and channels")
    requests = per_channel * num_channels
    controllers = []
    for _ in range(num_channels):
        dram = ramulator.dram.HBM3(org_preset=hbm["organization"], timing_preset=hbm["timing"])
        controllers.append(getattr(ramulator.controller, hbm["controller"])(
            dram=dram, scheduler=getattr(ramulator.scheduler, hbm["scheduler"])(),
            row_policy=getattr(ramulator.row_policy, hbm["row_policy"])(),
            addr_mapper=ramulator.addr_mapper.PassThroughAddrMapper(),
            refresh_manager=getattr(ramulator.refresh_manager, hbm["refresh"])(),
            read_buffer_size=hbm["read_queue_entries"], write_buffer_size=hbm["write_queue_entries"],
        ))
    device = DeviceUnderTest(dram)
    require(device.time_unit_ns == hbm["tick_ns"], "Unexpected Ramulator tick")
    for key, expected in hbm["timing_CK"].items():
        require(device.raw_timings[key] == expected, f"Unexpected HBM3 timing: {key}")
    tail = device.timings["nCWL"] + device.timings["nBL"] if direction == "write" else 0
    frontend = {
        "impl": "CalibratedDrainTrace",
        "clock_ratio": hbm["frontend_clock_ratio"],
        "num_streaming_requests": requests,
        "stream_cls": hbm["streaming_columns"],
        "stagger_stream_rows": hbm["stagger_rows"],
        "sweep_channels": num_channels,
        "sweep_tail_cycles": tail,
        "read_only": direction == "read",
        "request_bytes": hbm["request_bytes"],
        **extract_dram_layout(dram),
    }
    memory = ramulator.memory_system.GenericDRAM(
        clock_ratio=1, controllers=controllers,
        channel_mapper=ramulator.channel_mapper.PassThroughChannelMapper(),
    )
    sim = ramulator.Simulation(frontend, memory)
    sim.run()
    stats = sim.stats
    front = stats["frontend"]
    ms = stats["memory_system"]
    cc = ms["controller"]
    other = "read" if direction == "write" else "write"
    require(front["streaming_requests_sent"] == front["stream_latency_samples_completed"] == requests,
            "Ramulator did not drain all requests")
    require(len(cc) == len({c["id"] for c in cc}) == num_channels, "Unexpected channel count")
    for c in cc:
        require(c[f"num_{direction}_reqs"] == c[f"num_{direction}_reqs_served"] == per_channel,
                f"Incorrect request count on channel {c['id']}")
        require(c["num_read_reqs_forwarded"] == c["num_write_reqs_coalesced"] == 0,
                "Unexpected request forwarding or coalescing")
        require(c["num_maintenance_reqs_served"] > 0 and c["refresh_manager"]["impl"] == hbm["refresh"],
                "Missing native refresh activity")
    require(ms[f"total_num_{direction}_requests"] == requests and ms[f"total_num_{other}_requests"] == 0,
            "Ramulator direction or total request count mismatch")
    clocks = {c["cycles"] for c in cc}
    require(len(clocks) == 1, "Ramulator channel clocks diverged")
    elapsed_ns = clocks.pop() * device.time_unit_ns
    rate = row_bytes / elapsed_ns
    require(0 < rate <= peak_gbps(hbm), "Native rate outside physical bounds")
    return {"native_us": elapsed_ns / 1000, "effective_GBps": rate,
            "write_tail_ticks": tail, "frontend_config": frontend, "native_stats": stats}

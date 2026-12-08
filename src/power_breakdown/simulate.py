import math


DETAIL = "detail"
PIES = "pies"
DIGITAL = ("C-core", "M-core", "NoC", "NoI", "DRAM")
OVERALL = ("Optical", "Analog", "Digital")
OA = ("MZI", "MZM", "PD&TIA", "MUX&DEMUX", "Crossbar Unit", "Laser", "DAC", "ADC")


def simulate(cfg):
    g, u, d, h = (cfg[k] for k in ("geometry", "devices", "digital", "hbm"))
    o, w, l, e = (cfg[k] for k in ("optical_throughput", "workload", "lightening", "scratch_estimate"))
    n, nw, reduction, core_n = (g[k] for k in ("chip_size", "wavelengths", "adc_count_reduction", "cores_per_chip"))
    edge, edge_l = g["tile_chips_per_edge"], g["extra_tile_chips_per_edge"]
    scale, scale_l = edge**2, edge_l**2
    c_n, m_n = d["c_cores"], d["m_cores"]
    if n*edge != 512:
        raise ValueError("The Fig. 11 workbook layout requires chip_size * tile_chips_per_edge = 512.")
    if core_n != c_n + m_n or not (0 < c_n < core_n):
        raise ValueError("C-core and M-core counts must sum to the number of cores per chip.")
    if min(n, nw, reduction, edge, edge_l, o["dac_sample_hz"], o["adc_sample_hz"], o["accumulation_k"]) <= 0:
        raise ValueError("Chip size, wavelength count, ADC reduction and sampling parameters must be positive.")

    x = {}
    def write(row, **cells):
        x.update({col + str(row): value for col, value in cells.items()})
    x.update(B1=nw, B2=reduction, B3=n, B4=g["data_bits"], B5=g["io_clock_ghz"],
             B6=g["chip_edge_mm"]**2, B21=d["ctrl_annotation_gb_s_mm2"], B23=core_n,
             B38=w["batch"], B39=w["sequence"], B40=w["hidden"],
             B47=h["tile_tbps"], B48=h["pJ_bit"], B49=h["stacks"], B50=h["watts_per_stack"])

    counts = {"dac": 2*n*(1+nw), "adc": n*n*nw/reduction, "mzi": 2*n, "mzm": 2*n*nw,
              "mux_demux": u["mux_demux"]["count_per_chip"], "pd_tia": 2*n*n, "crossbar": n*n}
    for row, (device, count) in enumerate(counts.items(), 9):
        spec = u[device]
        if device == "mux_demux":
            area = spec["width_um"]*spec["length_um"]*1e-6*spec["filters_per_pair"]
        elif device == "crossbar":
            area = spec["edge_mm"]**2
        else:
            area = spec["area_um2"]*1e-6
        watts = spec["power_mw"]*1e-3
        write(row, B=area, C=watts, D=count, E=area*count, F=watts*count)
    for row, device_row, tile_factor, large_factor in (
        (6, 11, scale, scale_l), (7, 12, edge, edge_l),
        (8, 14, scale, scale_l), (9, 13, scale, scale_l), (10, 15, scale, scale_l),
        (13, 9, edge, edge_l), (14, 10, scale, scale_l),
    ):
        power = x[f"F{device_row}"]
        write(row, M=x[f"D{device_row}"], N=x[f"E{device_row}"], O=power,
              Q=power*tile_factor, R=power*large_factor)
    laser = u["laser"]
    write(11, M=laser["count_per_chip"], O=laser["chip_w"], Q=laser["tile_w"],
          R=laser["tile_w"]*scale_l/scale)
    for row, device_rows in ((12, range(6, 12)), (15, (13, 14))):
        write(row, **{col: sum(x.get(f"{col}{j}", 0) for j in device_rows) for col in "MNOQR"})

    sample_s = 1/(o["dac_sample_hz"]*nw) + o["adc_time_factor"]/(o["accumulation_k"]*o["adc_sample_hz"])
    throughput = o["operations_per_mac"]/(sample_s/(n*n))
    x.update(B17=throughput, B18=throughput/x["B6"], B19=o["dac_sample_hz"]*counts["dac"],
             B20=o["adc_sample_hz"]*counts["adc"], B51=h["stacks"]*h["watts_per_stack"])

    ctrl_gbs = d["chip_ctrl_tbps"]*1000
    readout_area = ctrl_gbs/d["ctrl_calc_gb_s_mm2"]
    chip_compute = d["chip_gemm_tflops"]
    compute_area = chip_compute/d["gemm_tflops_mm2"]
    other_area = x["B6"]*g["chip_other_area_fraction"]
    sram_area = x["B6"]-readout_area-compute_area-other_area
    noc = d["noc_pj_byte_hop"]*d["noc_tbps"]*d["noc_hops"]
    noi = d["noi_pj_bit"]*d["noi_tbps"]*8
    comm, other = noc+noi, noc+noi+d["vector_w"]
    write(22, B=ctrl_gbs*g["data_bits"]/g["io_clock_ghz"])
    write(26, B=ctrl_gbs, C=d["ctrl_calc_gb_s_mm2"], D=readout_area,
          E=d["ctrl_chip_efficiency_entry"], F=d["ctrl_chip_w"])
    write(27, B=chip_compute, C=d["gemm_tflops_mm2"], D=compute_area,
          E=d["gemm_tflops_w"], F=chip_compute/d["gemm_tflops_w"])
    write(28, B=d["sram_mb_mm2"]*sram_area, C=d["sram_mb_mm2"], D=sram_area,
          F=d["chip_sram_annotation_w"])
    write(29, D=other_area, F=other)
    x.update(F30=comm, B33=noc, B34=d["vector_w"], B35=noi)
    for row, ctrl, comp, mem_w in (
        (54, ctrl_gbs/core_n, chip_compute/core_n, d["homogeneous_core_sram_w"]),
        (60, ctrl_gbs/core_n*d["c_ctrl_ratio"], chip_compute/c_n, d["c_sram_w"]),
        (67, ctrl_gbs/core_n*d["m_ctrl_ratio"], d["m_gemm_tflops"], d["m_sram_w"]),
    ):
        ca, ga, oa = ctrl/d["ctrl_calc_gb_s_mm2"], comp/d["gemm_tflops_mm2"], other_area/core_n
        sa = x["B6"]/core_n-ca-ga-oa
        write(row, B=ctrl, C=d["ctrl_calc_gb_s_mm2"], D=ca, F=d["ctrl_core_w"])
        write(row+1, B=comp, C=d["gemm_tflops_mm2"], D=ga, E=d["gemm_tflops_w"], F=comp/d["gemm_tflops_w"])
        write(row+2, B=d["sram_mb_mm2"]*sa, C=d["sram_mb_mm2"], D=sa, F=mem_w)
        write(row+3, D=oa, F=other/core_n)
        if row != 54:
            write(row+4, F=comm/core_n)
    write(23, N=x["B61"], O=x["B68"])
    write(24, N=x["B62"], O=x["B69"])
    write(25, N=x["B60"]/1000, O=x["B67"]/1000)
    write(26, N=sum(x[f"F{i}"] for i in range(60,64)), O=sum(x[f"F{i}"] for i in range(67,71)))
    write(27, N=x["N26"]-x["F64"], O=x["O26"]-x["F71"])
    write(28, N=x["B6"]/core_n, O=x["B6"]/core_n)
    for row, source in ((32,23),(33,24),(34,25),(35,26),(36,27)):
        write(row, N=x[f"N{source}"]*c_n+x[f"O{source}"]*m_n)
    for row, value in ((17,x["F61"]*c_n),(18,d["c_sram_w"]*c_n+d["m_sram_w"]*m_n),(19,other)):
        write(row, O=value, Q=value*scale)
    write(20, O=sum(x[f"O{i}"] for i in (17,18,19)), Q=sum(x[f"Q{i}"] for i in (17,18,19)))
    write(21, O=x["B51"], Q=x["B51"])
    for row, value in ((37,x["N27"]*c_n),(38,x["O27"]*m_n),(39,noc),(40,noi)):
        write(row, N=value, Q=value*scale)

    x.update(L46=x["N35"]+x["O15"]+x["O12"]+h["stacks_per_single_chip"]*h["watts_per_stack"],
             M46=x["Q20"]+x["Q15"]+x["Q12"]+x["Q21"],
             N46=l["chip_optical_w"]+x["O20"], O46=(l["chip_optical_w"]+x["O20"])*scale+x["Q21"],
             L47=x["O12"]+x["O15"]+x["O18"]+x["O19"],
             L48=x["O12"]+x["O15"], M48=x["Q12"]+x["Q15"], N48=l["chip_optical_w"], O48=l["chip_optical_w"]*scale,
             L49=x["B6"], M49=x["B6"]*scale, N49=l["chip_mm2"], O49=l["chip_mm2"]*scale,
             L50=x["N33"], L51=throughput/1e12, M51=throughput/1e12*scale,
             N51=l["chip_optical_tops"], O51=l["chip_optical_tops"]*scale, L52=x["N32"], L53=x["N34"])
    for col in "LMNO":
        for row, divisor in ((54,46),(55,49),(56,48),(57,49)):
            write(row, **{col: x[col+"51"]/x[col+str(divisor)]})
    qkv = w["qkv_projections"]*w["batch"]*w["sequence"]*w["hidden"]**2
    qk = w["batch"]*w["sequence"]**2*w["hidden"]
    ops = o["operations_per_mac"]
    x.update(B42=ops*qkv/x["L51"], B43=ops*(qkv+qk)/x["L51"], B44=ops*qk/x["L52"],
             K63=d["rounded_c_bw_tbps"]*c_n+d["rounded_m_bw_tbps"]*m_n)
    x.update(Q29=e["chip_digital_w_rounded"]*scale*e["tiles"]+x["Q21"]*e["hbm_groups"], R29=e["other_w"])
    x.update(S29=x["Q29"]+x["R29"])
    x.update(S25=e["tile_optical_tops_rounded"]*e["tiles"]/x["S29"])
    for row, spec in ((76,d["layout_2x3"]),(92,d["layout_3x3"])):
        nc, factor = spec["c_cores"], spec["c_sram_factor"]
        if not 0 < nc < core_n:
            raise ValueError("Heterogeneous layouts require a positive C-core count below the chip core count.")
        write(row, F=x["F60"])
        write(row+1, F=x["F61"]*c_n/nc)
        write(row+2, F=d["c_sram_w"]*factor, H=spec["adjusted_c_w"], I=spec["adjusted_c_w"])
        write(row+3, F=x["F63"])
        write(row+4, F=x["F64"])
        write(row+7, F=x["F67"])
        write(row+8, F=x["F68"])
        watt_per_slot = d["m_sram_w"]/d["m_sram_reference_slots"]
        base_m_w = watt_per_slot*(d["sram_slots"]-nc*factor)/(core_n-nc)
        adjusted_m_w = watt_per_slot*(d["sram_slots"]-nc*spec["adjusted_c_sram_factor"])/(core_n-nc)
        write(row+9, F=base_m_w, H=base_m_w, I=adjusted_m_w)
        write(row+10, F=x["F70"])
        write(row+11, F=x["F71"])

    pie = {f"B{i}": x[k] for i,k in enumerate(("Q12","Q15","Q20"),3)}
    pie["B5"] += x["Q21"]
    pie.update({f"E{i}": x[k] for i,k in enumerate(("Q6","Q7","Q8","Q9","Q10","Q11","Q13","Q14"),3)})
    pie.update({f"H{i}": x[k] for i,k in enumerate(("Q37","Q38","Q39","Q40","Q21"),3)})
    return {DETAIL: x, PIES: pie}


def figure_data(values):
    p = values[PIES]
    data = {name: dict(zip(labels, (p[f"{col}{i}"] for i in range(3,3+len(labels)))))
            for name, labels, col in (("Digital", DIGITAL, "H"), ("Overall", OVERALL, "B"), ("Optical & Analog", OA, "E"))}
    following = ((data["Overall"]["Digital"], sum(data["Digital"].values())),
                 (data["Overall"]["Optical"]+data["Overall"]["Analog"], sum(data["Optical & Analog"].values())),
                 (sum(data["Overall"].values()), values[DETAIL]["M46"]))
    if not all(math.isclose(a,b,rel_tol=1e-12) for a,b in following):
        raise ValueError(f"Tile and component power totals do not reconcile: {following}")
    return data


def table4_data(values):
    x = values[DETAIL]
    return {
        "optical": {
            "MZI MUX": {"quantity": x["M6"], "area_mm2": x["N6"], "power_w": x["O6"]},
            "MZM": {"quantity": x["M7"], "area_mm2": x["N7"], "power_w": x["O7"]},
            "PD&TIA": {"quantity": x["M8"], "area_mm2": x["N8"], "power_w": x["O8"]},
            "MUX&DEMUX": {"quantity": x["M9"], "area_mm2": x["N9"], "power_w": x["O9"]},
            "Crossbar Unit": {"quantity": x["M10"], "area_mm2": x["N10"], "power_w": x["O10"]},
            "Off-chip Laser": {"quantity": x["M11"], "area_mm2": None, "power_w": x["O11"]},
            "Total": {"quantity": x["M12"], "area_mm2": x["N12"], "power_w": x["O12"]},
        },
        "analog": {
            "DAC": {"quantity": x["M13"], "area_mm2": x["N13"], "power_w": x["O13"]},
            "ADC": {"quantity": x["M14"], "area_mm2": x["N14"], "power_w": x["O14"]},
            "Total": {"quantity": x["M15"], "area_mm2": x["N15"], "power_w": x["O15"]},
        },
        "digital_cores": {
            "C-Core": {
                "compute_tflops": x["N23"],
                "sram_mb": x["N24"],
                "bw_3d_tbps": x["N25"],
                "power_w": x["N26"],
                "power_wo_comm_w": x["N27"],
                "area_mm2": x["N28"],
            },
            "M-Core": {
                "compute_tflops": x["O23"],
                "sram_mb": x["O24"],
                "bw_3d_tbps": x["O25"],
                "power_w": x["O26"],
                "power_wo_comm_w": x["O27"],
                "area_mm2": x["O28"],
            },
        },
        "architecture_comparison": [
            {
                "architecture": name,
                "area_mm2": x[f"{col}49"],
                "optical_comp_tops": x[f"{col}51"],
                "optical_comp_power_w": x[f"{col}48"],
                "optical_pe_tops_per_w": x[f"{col}56"],
                "optical_ce_tops_per_mm2": x[f"{col}57"],
                "system_power_w": x[f"{col}46"],
                "system_pe_tops_per_w": x[f"{col}54"],
            }
            for name, col in (
                ("TORCH Chip", "L"),
                ("TORCH Tile", "M"),
                ("Lightening Chip", "N"),
                ("16-Chip Lightening", "O"),
            )
        ],
    }

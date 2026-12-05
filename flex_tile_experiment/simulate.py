"""按架构 breakdown 工作簿计算并导出 flexible tile 对比。"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import xlsxwriter

from plot_power_breakdown import write_pdf

ROOT = Path(__file__).resolve().parent
SHEET = "flexible tile的算力和功耗对比"


@dataclass(frozen=True)
class Workload:
    m: int
    k: int
    n: int
    mode: str

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.m, self.k, self.n

    @property
    def label(self) -> str:
        return "[" + ",".join(map(str, self.shape)) + "]"


@dataclass(frozen=True)
class Result:
    workload: Workload
    architecture: str
    component_w: tuple[float, float, float, float]
    optical_w: float
    package_w: float
    efficiency: float
    performance: int = 1  # 原表第 20 行为字面常数，不做吞吐或时延估计。


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def simulate(cfg: dict) -> tuple[tuple[float, ...], float, list[Result]]:
    tile, chip, count = (cfg[k] for k in ("tile_size", "chip_size", "chip_count"))
    wavelengths, adc_reduction = cfg["wavelengths"], cfg["adc_reduction"]
    workloads = [Workload(**w) for w in cfg["workloads"]]
    if len(workloads) != 8:
        raise ValueError("原工作表有 8 组对比；请在配置中保留 8 组 workload。")
    for label, x in {
        "tile_size": tile, "chip_size": chip, "chip_count": count,
        "wavelengths": wavelengths, "adc_reduction": adc_reduction,
        "reference_chip_count": cfg["reference_chip_count"],
        "h100_count": cfg["h100_count"],
    }.items():
        if type(x) is not int or x <= 0:
            raise ValueError(f"{label} 必须是正整数。")
    for w in workloads:
        if w.mode not in ("full", "partial") or any(type(x) is not int or x <= 0 for x in w.shape):
            raise ValueError(f"无效 workload：{w}（尺寸须为正整数，mode 为 full 或 partial）。")

    # 架构breakdown!D9/D10/D12/D14 × 各自 C 列功耗；配置以 mW/器件给出。
    mzm_count = 2 * chip * wavelengths
    component_count = (2 * chip + mzm_count, chip**2 * wavelengths / adc_reduction,
                       mzm_count, 2 * chip**2)
    per_device = cfg["device_power_mw"]
    chip_w = tuple(n * (per_device[key] * 0.001) for key, n in zip(
        ("dac", "adc", "mzm", "pd_tia"), component_count
    ))
    # 架构breakdown!O18（SRAM）+ O19（Other）。
    sram = cfg["sram"]
    sram_w = sum(entry["count"] * entry["power_w"] for entry in sram)
    other = cfg["reference_other"]
    other_w = (other["noc_pj_per_byte_hop"] * other["noc_tb_per_s"] * other["noc_hops"]
               + other["ucie_pj_per_bit"] * other["ucie_tb_per_s"] * 8
               + other["vector_w"])
    chip_overhead_w = sram_w + other_w / cfg["reference_chip_count"] * sum(
        entry["count"] for entry in sram
    )

    # full 组沿用首组满规模功耗；partial 组按原表 M、N 分线性及面积比例缩放。
    runs = []
    for w in workloads:
        if w.mode == "full":
            linear = tile / chip
            area = linear**2
            tile_scale = (linear, area, linear, area)
            array_scale = (count,) * 4
        else:
            linear = (w.m + w.n) / (2 * chip)
            area = w.m * w.n / chip**2
            tile_scale = (linear, area, linear, area)
            array_scale = (area,) * 4
        for architecture, scale in (("TORCH Tile", tile_scale), ("Chips Array", array_scale)):
            component_w = tuple(p * s for p, s in zip(chip_w, scale))
            total = sum(component_w)
            if not math.isfinite(total) or total <= 0:
                raise ValueError(f"{w.label} {architecture} 的总光学功耗须是有限正数。")
            runs.append((w, architecture, component_w, total))

    # $B$22:$O$22 覆盖前 7 组，共 14 列；第 8 组不参与归一化基准。
    reference = max(run[3] for run in runs[:14])
    return chip_w, chip_overhead_w, [
        Result(w, architecture, components, total, total + chip_overhead_w * count,
               reference / total)
        for w, architecture, components, total in runs
    ]


def _set_iteration(path: Path) -> None:
    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ET.register_namespace("", namespace)
    ET.register_namespace("r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships")
    temp = path.with_suffix(".tmp")
    try:
        with ZipFile(path) as source, ZipFile(temp, "w") as out:
            for item in source.infolist():
                contents = source.read(item)
                if item.filename == "xl/workbook.xml":
                    book = ET.fromstring(contents)
                    calc = book.find(f"{{{namespace}}}calcPr")
                    calc.attrib.update(iterate="1", iterateCount="100", iterateDelta="0.001")
                    contents = ET.tostring(book, encoding="utf-8", xml_declaration=True)
                out.writestr(item, contents)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def write_xlsx(path: Path, cfg: dict, chip_w: tuple[float, ...], chip_overhead_w: float,
               results: list[Result]) -> None:
    """按原坐标输出 A1:Q25；所有单元格都是值。"""
    with xlsxwriter.Workbook(path, {"strings_to_formulas": False}) as workbook:
        workbook.set_calc_mode("auto_except_tables")
        sheet = workbook.add_worksheet(SHEET)
        sheet.set_zoom(85)
        base = {"font_name": "Calibri", "font_size": 11, "valign": "vcenter"}
        normal = workbook.add_format(base)
        centered = workbook.add_format({**base, "align": "center"})
        tile_header = workbook.add_format({**base, "bg_color": "#F8DADE"})
        first_total = workbook.add_format({**base, "bg_color": "#FCE7D5"})
        baseline = workbook.add_format({**base, "bg_color": "#FCE7D5", "num_format": "0"})
        sheet.set_default_row(15)
        sheet.set_column("A:A", 28)
        sheet.set_column("B:Q", 14)

        labels = {
            1: "chip DAC power", 2: "chip ADC power", 3: "chip MZM power",
            4: "chip PD&TIA power", 5: "Tile size", 6: "Chip size", 7: "Chip count",
            8: "Chip power", 10: "M", 11: "K", 12: "N", 15: "DAC power", 16: "ADC power",
            17: "MZM power", 18: "PD&TIA power", 19: "Energy efficiency", 20: "Performance",
            22: "Total optical power", 23: "Total package GEMM power",
            24: "16 H100 INT8 power" if cfg["h100_count"] == 16 else f'{cfg["h100_count"]} H100 INT8 power',
            25: "16 H100 FP8 power" if cfg["h100_count"] == 16 else f'{cfg["h100_count"]} H100 FP8 power',
        }
        for row, label in labels.items():
            sheet.write_string(row - 1, 0, label, normal)
        inputs = (*chip_w, cfg["tile_size"], cfg["chip_size"], cfg["chip_count"], chip_overhead_w)
        for row, value in enumerate(inputs):
            sheet.write_number(row, 1, value, normal)
        for i, r in enumerate(results):
            col = i + 1
            if i % 2 == 0:
                for row, dimension in zip(range(9, 12), r.workload.shape):
                    sheet.write_number(row, col, dimension, normal)
                sheet.merge_range(12, col, 12, col + 1, r.workload.label, centered)
            sheet.write_string(13, col, r.architecture, tile_header if i % 2 == 0 else normal)
            for row, w in zip(range(14, 18), r.component_w):
                sheet.write_number(row, col, w, normal)
            sheet.write_number(18, col, r.efficiency, normal)
            sheet.write_number(19, col, r.performance, normal)
            sheet.write_number(21, col, r.optical_w, first_total if i == 0 else normal)
            sheet.write_number(22, col, r.package_w, first_total if i == 0 else normal)
        sheet.write_number(23, 1, cfg["h100_count"] * cfg["h100_power_w"]["int8"], baseline)
        sheet.write_number(24, 1, cfg["h100_count"] * cfg["h100_power_w"]["fp8"], baseline)

    _set_iteration(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    cfg = load_config(args.config)
    chip_w, chip_overhead_w, results = simulate(cfg)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_xlsx(args.out_dir / "flexible_tile.xlsx", cfg, chip_w, chip_overhead_w, results)
    write_pdf(args.out_dir / "power_breakdown.pdf", results, cfg["chip_size"])
    print(f"{len(results)//2} 组 workload -> {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()



"""将同一批仿真结果画成双轴功耗分解图（矢量 PDF）。"""
import math

from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

POWER_SERIES = (("DAC", "#0071B8"), ("ADC", "#C60000"), ("MZM", "#79B83E"),
                ("PD&TIA", "#2EB8B0"))
EFFICIENCY_COLOR = "#F1B900"
FONT = "Helvetica-Bold"
INK = "#111111"


def axis_scale(maximum, default_top, default_step):
    """默认复现参考图；参数改变并超出显示范围时扩展坐标轴。"""
    if maximum <= default_top * 0.96:
        return default_top, default_step
    rough = maximum * 1.1 / 4
    decade = 10 ** math.floor(math.log10(rough))
    step = next(s * decade for s in (1, 2, 2.5, 5, 10) if s * decade >= rough)
    return math.ceil(maximum * 1.05 / step) * step, step


def write_pdf(path, results, chip_size):
    width, height = 806, 160
    c = canvas.Canvas(str(path), pagesize=(width, height), pageCompression=1, invariant=True)
    c.setTitle("Optical power breakdown and energy efficiency")
    left, right, bottom, top = 68, 735, 47, 134
    slots = len(results)
    cell = (right - left) / slots
    xs = [left + cell * (i + 0.5) for i in range(slots)]
    pmax, pstep = axis_scale(max(r.optical_w for r in results), 4000, 1000)
    emax, estep = axis_scale(max(r.efficiency for r in results), 8, 2)

    def power_y(value):
        return bottom + (top - bottom) * value / pmax

    def efficiency_y(value):
        return bottom + (top - bottom) * value / emax

    def text(value, x, y, size, align="center"):
        c.setFont(FONT, size)
        c.setFillColor(HexColor(INK))
        {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}[align](
            x, y, str(value)
        )

    def rotated(value, x, y, angle, size):
        c.saveState()
        c.translate(x, y)
        c.rotate(angle)
        text(value, 0, -size * 0.34, size)
        c.restoreState()

    for i in range(round(pmax / pstep) + 1):
        value = i * pstep
        y = power_y(value)
        c.setStrokeColor(HexColor("#D5D5D5"))
        c.setLineWidth(0.65)
        c.line(left, y, right, y)
        text(f"{value:g}", left - 6, y - 5, 15, "right")
    for i in range(round(emax / estep) + 1):
        value = i * estep
        text(f"{value:g}", right + 6, efficiency_y(value) - 5, 15, "left")

    bars = cell * 0.40
    for x, r in zip(xs, results):
        level = 0
        for value, (_, color) in zip(r.component_w, POWER_SERIES):
            y = power_y(level)
            level += value
            c.setStrokeColor(HexColor(INK))
            c.setLineWidth(0.9)
            c.setFillColor(HexColor(color))
            c.rect(x-bars/2, y, bars, power_y(level)-y, stroke=1, fill=1)
    c.setStrokeColor(HexColor(INK))
    c.setLineWidth(1.45)
    c.rect(left, bottom, right-left, top-bottom, stroke=1, fill=0)

    c.setStrokeColor(HexColor(EFFICIENCY_COLOR))
    c.setFillColor(HexColor(EFFICIENCY_COLOR))
    c.setLineWidth(3.2)
    c.setLineJoin(1)
    line = c.beginPath()
    ys = [efficiency_y(r.efficiency) for r in results]
    line.moveTo(xs[0], ys[0])
    for x, y in zip(xs[1:], ys[1:]):
        line.lineTo(x, y)
    c.drawPath(line)
    for x, y in zip(xs, ys):
        c.circle(x, y, 4.3, stroke=0, fill=1)

    for i, (x, r) in enumerate(zip(xs, results)):
        text("Tile" if i % 2 == 0 else "CA", x, 30, 16)
        if i % 2 == 0:
            # PDF 的横轴是以 chip_size 为单位的 M、K、N，不从文字标签反推。
            shape = "[" + ",".join(f"{d/chip_size:g}" for d in r.workload.shape) + "]"
            label_size = min(15, (cell * 2 - 7) * 15 / stringWidth(shape, FONT, 15))
            text(shape, x + cell/2, 9, label_size)
    c.setStrokeColor(HexColor(INK))
    c.setLineWidth(1.15)
    for i in range(0, slots + 1, 2):
        x = left + i * cell
        c.line(x, bottom, x, 3)
    text(f"×{chip_size}", right + 9, 10, 13, "left")
    rotated("Optical Power (W)", 14, 77, 90, 16)
    rotated("Energy Efficiency", 791, 77, -90, 16)

    # 顶部一行图例，保持参考图的色序与标记。
    legend = [*POWER_SERIES, ("Energy efficiency", EFFICIENCY_COLOR)]
    size, mark, gap, between = 15.5, 20, 7, 20
    lengths = [mark + gap + stringWidth(label, FONT, size) for label, _ in legend]
    x = (width - sum(lengths) - between * (len(legend) - 1)) / 2
    for i, ((label, color), length) in enumerate(zip(legend, lengths)):
        c.setFillColor(HexColor(color))
        c.setStrokeColor(HexColor(INK if i < 4 else color))
        c.setLineWidth(0.9 if i < 4 else 3.2)
        if i < 4:
            c.rect(x, 144, mark, 12, stroke=1, fill=1)
        else:
            c.line(x, 150, x + mark, 150)
            c.circle(x + mark/2, 150, 4.3, fill=1, stroke=0)
        text(label, x + mark + gap, 144, size, "left")
        x += length + between
    c.showPage()
    c.save()


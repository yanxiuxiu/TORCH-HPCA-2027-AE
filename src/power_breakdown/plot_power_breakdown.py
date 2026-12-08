from __future__ import annotations

import math
import os
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


WIDTH, HEIGHT = 1840, 580
PNG_WIDTH = round(WIDTH * 8 / 3)
TITLE_SIZE = 52
LABEL_SIZE = 38
TEXT_COLOR = "#26313F"
LINE_COLOR = "#ADB6BF"
EDGE_COLOR = "#FFFFFF"
EDGE_WIDTH = 2.7

COLORS = {
    "Optical": "#668FBB", "Analog": "#DF8B62", "Digital": "#E7B95C",
    "C-core": "#668FBB", "M-core": "#DF8B62", "NoC": "#E7B95C",
    "NoI": "#97B68A", "DRAM": "#66A9A3",
    "MZI": "#9FBAD5", "MZM": "#DF8B62", "PD&TIA": "#E7B95C",
    "MUX&DEMUX": "#97B68A", "Crossbar Unit": "#66A9A3",
    "Laser": "#B88CA5", "DAC": "#668FBB", "ADC": "#B96B67",
}


def calibri_fonts():
    override = os.environ.get("POWER_BREAKDOWN_FONT_DIR")
    windows = os.environ.get("WINDIR")
    calibri_dirs = []
    if override:
        calibri_dirs.append(Path(override))
    if windows:
        calibri_dirs.append(Path(windows) / "Fonts")
    for directory in calibri_dirs:
        regular = directory / "calibri.ttf"
        bold = directory / "calibrib.ttf"
        if regular.is_file() and bold.is_file():
            return regular, bold
    carlito_dirs = [
        Path("/usr/share/fonts/truetype/crosextra"),
        Path("/usr/local/share/fonts"),
    ]
    for directory in carlito_dirs:
        regular = directory / "Carlito-Regular.ttf"
        bold = directory / "Carlito-Bold.ttf"
        if regular.is_file() and bold.is_file():
            return regular, bold
    import matplotlib
    mpl_fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    regular = mpl_fonts / "DejaVuSans.ttf"
    bold = mpl_fonts / "DejaVuSans-Bold.ttf"
    if regular.is_file() and bold.is_file():
        return regular, bold
    raise FileNotFoundError("Install fonts-crosextra-carlito or set POWER_BREAKDOWN_FONT_DIR to a directory containing calibri.ttf and calibrib.ttf.")


def point(cx, cy, radius, angle):
    a = math.radians(angle)
    return cx + radius * math.cos(a), cy - radius * math.sin(a)


def sectors(data, start=90):
    total = sum(row[1] for row in data)
    angle = start
    result = []
    for name, value, color in data:
        span = 360 * value / total
        if value:
            result.append((name, value, f"{value:.1f}", color, angle, angle - span))
        angle -= span
    return result


class Figure:


    def __init__(self):
        self.font_regular, self.font_bold = calibri_fonts()
        self.scale = 5
        self.image = Image.new("RGB", (WIDTH * self.scale, HEIGHT * self.scale), "white")
        self.draw = ImageDraw.Draw(self.image)
        self.font_cache = {}
        pdfmetrics.registerFont(TTFont("Calibri", str(self.font_regular)))
        pdfmetrics.registerFont(TTFont("Calibri-Bold", str(self.font_bold)))
        self.pdf_scale = 0.64
        self.pdf_buffer = BytesIO()
        self.pdf = canvas.Canvas(self.pdf_buffer, pagesize=(WIDTH * self.pdf_scale, HEIGHT * self.pdf_scale))
        self.pdf.setTitle("Combined pie charts")
        self.pdf.setAuthor("Data supplied by the user")
        self.pdf.translate(0, HEIGHT * self.pdf_scale)
        self.pdf.scale(self.pdf_scale, -self.pdf_scale)

    def line(self, pts, color=LINE_COLOR, width=1.8):
        self.draw.line([(round(x * self.scale), round(y * self.scale)) for x, y in pts], fill=color, width=round(width * self.scale), joint="curve")
        p = self.pdf.beginPath()
        p.moveTo(*pts[0])
        for pt in pts[1:]:
            p.lineTo(*pt)
        self.pdf.setStrokeColor(color)
        self.pdf.setLineWidth(width)
        self.pdf.setLineCap(1)
        self.pdf.drawPath(p, stroke=1, fill=0)

    def text(self, x, y, value, size=LABEL_SIZE, bold=False, anchor="middle", color=TEXT_COLOR):

        name = "Calibri-Bold" if bold else "Calibri"
        ascent, descent = pdfmetrics.getAscentDescent(name, size)
        baseline = y + (ascent + descent) / 2
        key = (size, bold)
        if key not in self.font_cache:
            self.font_cache[key] = ImageFont.truetype(str(self.font_bold if bold else self.font_regular), round(size * self.scale))
        pil_anchor = {"middle": "ms", "start": "ls", "end": "rs"}[anchor]
        self.draw.text((round(x * self.scale), round(baseline * self.scale)), value, fill=color, font=self.font_cache[key], anchor=pil_anchor)
        self.pdf.saveState()
        self.pdf.translate(x, baseline)
        self.pdf.scale(1, -1)
        self.pdf.setFont(name, size)
        self.pdf.setFillColor(color)
        if anchor == "middle":
            self.pdf.drawCentredString(0, 0, value)
        elif anchor == "end":
            self.pdf.drawRightString(0, 0, value)
        else:
            self.pdf.drawString(0, 0, value)
        self.pdf.restoreState()

    def pie(self, cx, cy, radius, rows):
        for name, value, displayed, color, start, end in rows:
            x0, y0 = point(cx, cy, radius, start)
            steps = max(3, math.ceil((start - end) / 0.18))
            coords = [(cx, cy)] + [point(cx, cy, radius, start + (end - start) * i / steps) for i in range(steps + 1)]
            pixels = [(round(x * self.scale), round(y * self.scale)) for x, y in coords]
            self.draw.polygon(pixels, fill=color)
            self.draw.line(pixels + [pixels[0]], fill=EDGE_COLOR, width=round(EDGE_WIDTH * self.scale), joint="curve")

            p = self.pdf.beginPath()
            p.moveTo(cx, cy)
            p.lineTo(x0, y0)
            chunks = math.ceil((start - end) / 80)
            for i in range(chunks):
                a0 = math.radians(start + (end - start) * i / chunks)
                a1 = math.radians(start + (end - start) * (i + 1) / chunks)
                k = 4 / 3 * math.tan((a1 - a0) / 4)
                q0 = (cx + radius * math.cos(a0), cy - radius * math.sin(a0))
                q1 = (cx + radius * math.cos(a1), cy - radius * math.sin(a1))
                c0 = (q0[0] - k * radius * math.sin(a0), q0[1] - k * radius * math.cos(a0))
                c1 = (q1[0] + k * radius * math.sin(a1), q1[1] + k * radius * math.cos(a1))
                p.curveTo(*c0, *c1, *q1)
            p.close()
            self.pdf.setFillColor(color)
            self.pdf.setStrokeColor(EDGE_COLOR)
            self.pdf.setLineWidth(EDGE_WIDTH)
            self.pdf.drawPath(p, stroke=1, fill=1)

    def inline_label(self, x, y, name, displayed, size=LABEL_SIZE, anchor="start"):
        name_width = pdfmetrics.stringWidth(name, "Calibri-Bold", size)
        value_width = pdfmetrics.stringWidth(displayed, "Calibri", size)
        gap = 9
        if anchor == "end":
            x -= name_width + gap + value_width
        self.text(x, y, name, size, bold=True, anchor="start")
        self.text(x + name_width + gap, y, displayed, size, anchor="start")

    def save(self, stem):

        difference = ImageChops.difference(self.image, Image.new("RGB", self.image.size, "white"))
        ink_box = difference.convert("L").point(lambda v: 255 if v > 6 else 0).getbbox()
        padding = 8
        left = max(0, math.floor(ink_box[0] / self.scale) - padding)
        top = max(0, math.floor(ink_box[1] / self.scale) - padding)
        right = min(WIDTH, math.ceil(ink_box[2] / self.scale) + padding)
        bottom = min(HEIGHT, math.ceil(ink_box[3] / self.scale) + padding)
        cropped_width, cropped_height = right - left, bottom - top
        crop_box = [left, top, right, bottom]
        raster_scale = PNG_WIDTH / WIDTH
        output_png_size = [round(cropped_width * raster_scale), round(cropped_height * raster_scale)]
        cropped = self.image.crop(tuple(v * self.scale for v in crop_box))
        final = cropped.resize(tuple(output_png_size), Image.Resampling.LANCZOS)
        final.save(stem.with_suffix(".png"), dpi=(300, 300))
        self.pdf.showPage()
        self.pdf.save()
        self.pdf_buffer.seek(0)
        reader = PdfReader(self.pdf_buffer)
        page = reader.pages[0]
        page.add_transformation(Transformation().translate(-left * self.pdf_scale, -(HEIGHT - bottom) * self.pdf_scale))
        page.mediabox = RectangleObject([0, 0, cropped_width * self.pdf_scale, cropped_height * self.pdf_scale])
        page.cropbox = RectangleObject(page.mediabox)
        writer = PdfWriter()
        writer.add_page(page)
        writer.add_metadata({"/Title": "Combined pie charts", "/Author": "Data supplied by the user"})
        with stem.with_suffix(".pdf").open("wb") as handle:
            writer.write(handle)


def upper_lower_tangent(source, center, radius, upper):
    dx, dy = source[0] - center[0], source[1] - center[1]
    distance = math.hypot(dx, dy)
    theta = math.atan2(dy, dx)
    delta = math.acos(radius / distance)
    candidates = [(center[0] + radius * math.cos(theta + s * delta), center[1] + radius * math.sin(theta + s * delta)) for s in (-1, 1)]
    return sorted(candidates, key=lambda p: p[1])[0 if upper else 1]


def plot(data, stem):
    def rows(title):
        values = data[title]
        if any(not math.isfinite(w) or w < 0 for w in values.values()) or sum(values.values()) <= 0:
            raise ValueError(f"{title} power values must be finite and nonnegative, with a positive total.")
        return [(name, watt, COLORS[name]) for name, watt in values.items()]

    overall = rows("Overall")
    digital = rows("Digital")
    optical_analog = rows("Optical & Analog")
    figure = Figure()
    cy = 310
    left, middle, right = (310, cy), (900, cy), (1490, cy)
    radius_side, radius_middle = 180, 210
    complementary_angle = 360 * (overall[0][1] + overall[1][1]) / sum(row[1] for row in overall)
    overall_rows = sectors(overall, complementary_angle / 2)
    left_rows = sectors(digital)
    right_rows = sectors(optical_analog)


    for upper, angle in [(True, 135), (False, 225)]:
        source = point(*middle, radius_middle, angle)
        target = upper_lower_tangent(source, left, radius_side, upper)
        figure.line([source, target], width=1.6)
    for upper, angle in [(True, complementary_angle / 2), (False, -complementary_angle / 2)]:
        source = point(*middle, radius_middle, angle)
        target = upper_lower_tangent(source, right, radius_side, upper)
        figure.line([source, target], width=1.6)

    figure.pie(*left, radius_side, left_rows)
    figure.pie(*middle, radius_middle, overall_rows)
    figure.pie(*right, radius_side, right_rows)

    figure.text(left[0], 65, "Digital", TITLE_SIZE, bold=True)
    figure.text(middle[0], 65, "Overall", TITLE_SIZE, bold=True)
    figure.text(right[0], 65, "Optical & Analog", TITLE_SIZE, bold=True)

    left_callouts = {
        "NoC": (110, 281, 323, [(122, 302), (120, 302)]),
        "NoI": (134, 193, 235, [(151, 215), (144, 215)]),
        "DRAM": (216, 105, 147, [(226, 124)]),
    }
    for name, value, displayed, color, start, end in left_rows:
        angle = (start + end) / 2
        if name in left_callouts:
            x, name_y, value_y, via = left_callouts[name]
            shift = left[0] - 310
            x += shift
            via = [(vx + shift, vy) for vx, vy in via]
            figure.line([point(*left, radius_side, angle)] + via, width=1.3)
            figure.text(x, name_y, name, LABEL_SIZE, bold=True, anchor="end")
            figure.text(x, value_y, displayed, LABEL_SIZE, anchor="end")
        else:
            x, y = point(*left, radius_side * (0.56 if name == "C-core" else 0.61), angle)
            figure.text(x, y - 24, name, LABEL_SIZE, bold=True)
            figure.text(x, y + 24, displayed, LABEL_SIZE)

    for name, value, displayed, color, start, end in overall_rows:
        angle = (start + end) / 2
        if name == "Optical":
            source = point(*middle, radius_middle, angle)
            figure.line([source, (1126, 210), (1140, 210)], width=1.3)
            figure.text(1150, 192, name, LABEL_SIZE, bold=True, anchor="start")
            figure.text(1150, 237, displayed, LABEL_SIZE, anchor="start")
        else:
            x, y = point(*middle, radius_middle * (0.54 if name == "Digital" else 0.64), angle)
            figure.text(x, y - 24, name, LABEL_SIZE, bold=True)
            figure.text(x, y + 20, displayed, LABEL_SIZE)

    callouts = {
        "MZI": ((1430, 111), "end", [(1480, 111), (1440, 111)]),
        "MZM": ((1554, 108), "start", [(1540, 108), (1546, 108)]),
        "PD&TIA": ((1660, 190), "start", [(1640, 190), (1650, 190)]),
        "Laser": ((1700, 285), "start", [(1648, 206), (1682, 285), (1690, 285)]),
    }
    for name, value, displayed, color, start, end in right_rows:
        angle = (start + end) / 2
        if name in callouts:
            location, anchor, via = callouts[name]
            shift = right[0] - 1490
            location = (location[0] + shift, location[1])
            via = [(vx + shift, vy) for vx, vy in via]
            source = point(*right, radius_side, angle)
            figure.line([source] + via, width=1.3)
            if name in ("MZI", "MZM"):
                figure.inline_label(*location, name, displayed, LABEL_SIZE, anchor=anchor)
            else:
                figure.text(location[0], location[1] - 21, name, LABEL_SIZE, bold=True, anchor=anchor)
                figure.text(location[0], location[1] + 21, displayed, LABEL_SIZE, anchor=anchor)
        else:
            x, y = point(*right, radius_side * (0.55 if name == "ADC" else 0.61), angle)
            figure.text(x, y - 24, name, LABEL_SIZE, bold=True)
            figure.text(x, y + 24, displayed, LABEL_SIZE)

    figure.save(stem)

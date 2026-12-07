import math
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED

SHEETS = {"detail": "xl/worksheets/sheet1.xml", "pies": "xl/worksheets/sheet2.xml"}
CHARTS = {
    "xl/drawings/charts/chart1.xml": ("E", 8),
    "xl/drawings/charts/chart2.xml": ("B", 3),
    "xl/drawings/charts/chart3.xml": ("H", 5),
}
CELL = re.compile(r'(<x:c\b(?=[^>]*\br="([A-Z]+[0-9]+)")([^>]*?))(?:/>|>(.*?)</x:c>)',re.S)
V = re.compile(r"<x:v>[^<]*</x:v>")
NUM_CACHE = re.compile(r"(<c:numCache>)(.*?)(</c:numCache>)",re.S)
POINT = re.compile(r'(<c:pt idx="(\d+)"><c:v>)[^<]*(</c:v></c:pt>)')
NUM_TYPE = re.compile(r'\bt="([^"]+)"')


def fill_sheet(xml, values):
    missing = set(values)
    def replace(match):
        address, body = match[2], match[4] or ""
        if address not in values:
            return match[0]
        kind = NUM_TYPE.search(match[3])
        if (kind and kind[1] != "n") or V.fullmatch(body) is None:
            raise ValueError(f"{address} is not a numeric slot in the workbook layout")
        missing.remove(address)
        value = values[address]
        if not math.isfinite(value):
            raise ValueError(f"{address} is not finite: {value}")
        return f"{match[1]}><x:v>{value!r}</x:v></x:c>"
    result = CELL.sub(replace, xml)
    if missing:
        raise ValueError(f"Missing workbook slots: {sorted(missing)}")
    return result


def fill_chart(xml, values):
    def replace_cache(m):
        indices = [int(p[2]) for p in POINT.finditer(m[2])]
        if indices != list(range(len(values))):
            raise ValueError(f"Chart points do not match worksheet data: {indices} vs. {len(values)}")
        points = POINT.sub(lambda p: f"{p[1]}{values[int(p[2])]!r}{p[3]}",m[2])
        return m[1]+points+m[3]
    result, count = NUM_CACHE.subn(replace_cache,xml)
    if count != 1:
        raise ValueError(f"Expected one chart value cache; found {count}")
    return result


def export_workbook(template, target, values):
    sheets = {path: values[sheet] for sheet,path in SHEETS.items()}
    pie = values["pies"]
    with ZipFile(template) as source, ZipFile(target, "w", ZIP_DEFLATED) as dest:
        for name in source.namelist():
            content = source.read(name)
            if name in sheets:
                content = fill_sheet(content.decode("utf-8"), sheets[name]).encode("utf-8")
            elif name in CHARTS:
                col, count = CHARTS[name]
                content = fill_chart(content.decode("utf-8"), [pie[f"{col}{i}"] for i in range(3,3+count)]).encode("utf-8")
            dest.writestr(name,content)


def cached_cells(book, sheet_path):
    shared = []
    if "xl/sharedStrings.xml" in book.namelist():
        strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in si.findall(".//{*}t")) for si in strings]
    cells = {}
    for c in ET.fromstring(book.read(sheet_path)).findall(".//{*}sheetData/{*}row/{*}c"):
        address, kind = c.get("r"), c.get("t","n")
        value = c.findtext("{*}v")
        if kind == "inlineStr":
            cells[address] = "".join(t.text or "" for t in c.findall(".//{*}t"))
        elif value is None:
            if c.find("{*}f") is not None:
                raise ValueError(f"{sheet_path}:{address} is missing a cached Excel value")
        elif kind == "s":
            cells[address] = shared[int(value)]
        elif kind == "n":
            cells[address] = float(value)
        elif kind in {"str","b","d"}:
            cells[address] = value
        else:
            raise ValueError(f"{sheet_path}:{address} has unsupported cell type {kind}: {value}")
    return cells


def verify_against(original, output):
    total, numeric, peak_rel = 0, 0, 0.0
    mismatch = []
    with ZipFile(original) as reference, ZipFile(output) as candidate:
        if candidate.testzip():
            raise ValueError("The generated workbook failed ZIP validation")
        if any(k.startswith("xl/externalLinks/") for k in candidate.namelist()):
            raise ValueError("The generated workbook contains external links")
        for sheet,path in {**SHEETS, "Sheet3": "xl/worksheets/sheet3.xml"}.items():
            a,b = cached_cells(reference,path),cached_cells(candidate,path)
            if a.keys() != b.keys():
                mismatch.append(f"{sheet}: Different populated cells: {a.keys() ^ b.keys()}")
            for addr in a.keys() & b.keys():
                v,r = b[addr],a[addr]
                total += 1
                if isinstance(r,float) and isinstance(v,float):
                    numeric += 1
                    abs_err = abs(v-r)
                    rel_err = abs_err/max(abs(r),1e-30)
                    peak_rel = max(peak_rel,rel_err)
                    equal = math.isclose(v,r,rel_tol=1e-12,abs_tol=1e-12)
                else:
                    equal = type(v) is type(r) and v == r
                if not equal:
                    mismatch.append(f"{sheet}!{addr}: {v!r} != {r!r}")
            if ET.fromstring(candidate.read(path)).find(".//{*}sheetData/{*}row/{*}c/{*}f") is not None:
                raise ValueError(f"The generated workbook sheet {sheet} still contains Excel formulas")
        for path,(col,n) in CHARTS.items():
            cached = ET.fromstring(candidate.read(path)).findall(".//{*}numCache/{*}pt/{*}v")
            pie_table = cached_cells(candidate,SHEETS["pies"])
            expected = [pie_table[f"{col}{i}"] for i in range(3,3+n)]
            if [float(v.text) for v in cached] != expected:
                mismatch.append(f"{path}: Chart cache does not match worksheet values")
    if mismatch:
        raise ValueError("Workbook verification failed:\n" + "\n".join(mismatch))
    print(f"Verified {total} populated cells ({numeric} numeric); maximum relative error {peak_rel:.3g}. All chart caches match the worksheet.")

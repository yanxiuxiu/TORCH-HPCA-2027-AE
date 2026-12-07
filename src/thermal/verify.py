from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
NAMES = {15: "exp_temp_fluctuations_Compressed_ae.pdf", 16: "exp_cooling_sensitivity_ae.pdf"}
LAYOUTS = ("hom", "3x3", "2x3", "2x2")
MODELS = ("GPT76B", "OPT175B")
FACTORS = (.125, .25, .5, .75, 1., 1.25, 1.5, 2., 4., 8.)


def key(r):
    return r["tile"], r["model"], r["batch"], r["layout"]


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--rendered", type=Path, help="Also check the PDFs redrawn to this directory.")
    args = p.parse_args()
    p15 = ROOT / "data/reference/thermal/fig15"
    p16 = ROOT / "data/reference/thermal/fig16"
    arr = json.loads((p15 / "bars.json").read_text())
    sweep = json.loads((p16 / "points.json").read_text())
    bars = {(r["panel"], *key(r)):r for r in arr}
    points = {(*key(r),r["factor"]):r for r in sweep}
    groups = [(t,m,b,l) for t in (256,512) for m in MODELS for b in (256,512) for l in LAYOUTS]
    assert len(arr) == len(bars) == 64
    assert len(sweep) == len(points) == 320
    for g in groups:
        assert bars["b",*g]["ptp_K"] == points[*g,1.]["ptp_K"]
        assert bars["b",*g]["R"] == points[*g,1.]["R"]
        assert 119.9<=points[*g,1.]["peak_C"]<=points[*g,1.]["upper_C"]<=120.
        for f in FACTORS:
            r=points[*g,f]
            assert abs(r["R"]-f*r["R0"])<1e-14 and abs(r["R0"]-points[*g,1.]["R"])<1e-14
            assert abs(r["max_K"]-r["min_K"]-r["ptp_K"])<1e-9
    for layout,target in [("hom",3.0870149360),("2x2",.3703127290)]:
        ref=bars["b",512,"OPT175B",256,layout]
        np.testing.assert_allclose(ref["ptp_K"],target,rtol=0,atol=1e-8)
        with np.load(p15 / f"map_{layout}.npz") as data:
            grid,roi,idx=data["grid"],data["roi"],int(data["idx"])
        assert grid.shape==(256,256) and np.isfinite(grid).all() and len(roi)==4936
        assert divmod(idx,256)==(ref["row"],ref["col"])
        np.testing.assert_allclose([grid.ravel()[roi].max(),grid.ravel()[idx]],ref["ptp_K"],rtol=0,atol=1e-6)
    for layout,target in [("hom",.267782),("2x2",.301767)]:
        value=np.mean([points[*g,2.]["ptp_K"]-points[*g,.25]["ptp_K"] for g in groups if g[-1]==layout])
        np.testing.assert_allclose(value,target,rtol=0,atol=1e-6)
        print(f"Fig.16 {layout} mean endpoint increase: {value:.6f} K")
    for fig,name in NAMES.items():
        pdfs=[ROOT/f"figures/fig{fig}"/name]
        if args.rendered:
            pdfs.append(args.rendered/name)
        for pdf in pdfs:
            doc=PdfReader(pdf)
            assert len(doc.pages)==1
            content=" ".join(doc.pages[0].extract_text().split())
            assert "B=16" in content and "B=128" in content and "B=256" not in content and "B=512" not in content
            if fig==15:
                assert all(tag in content for tag in ("(a)","(b)","(c)","(d)","3.09 K","0.37 K"))
    print("Fig.15: 64 bars and 2 heatmaps. Fig.16: 320 points; all 32 R baselines match Fig.15(b).")


if __name__=="__main__":
    main()

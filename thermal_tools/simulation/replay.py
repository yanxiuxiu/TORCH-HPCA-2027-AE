"""Replay one final Fig.15 or Fig.16 case at its archived thermal resistance."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
from scipy import linalg, sparse

from pardiso import solves
import transient
from transient import check, inputs, response, select

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MESH = 256
CHIP_LAYERS = 6
LAYOUTS = ("hom", "3x3", "2x3", "2x2")
MODELS = ("GPT76B", "OPT175B")
PAPER_TO_TRACE = {16: 256, 128: 512}
FACTORS = (.125, .25, .5, .75, 1., 1.25, 1.5, 2., 4., 8.)


def archived(figure):
    name = "bars" if figure == 15 else "points"
    path = ROOT / f"fig{figure}_experiment/reference/{name}.json"
    return json.loads(path.read_text())


def network(exporter, cases, tile, layout, panel, resistance):
    """Export G, C and the power basis from the bundled HotSpot layer stack."""
    fixture = cases / f"{tile}_{layout}"
    with tempfile.TemporaryDirectory(prefix="torch-grid-") as name:
        wd = Path(name)
        shutil.copytree(fixture / "inputs", wd / "inputs", ignore=shutil.ignore_patterns("*.gz"))
        is_aggregate_hetero = panel == "b" and layout in ("3x3", "2x3")
        basis = fixture / f"inputs/basis_{panel}.ptrace.gz"
        target = wd / "inputs/basis.ptrace"
        if is_aggregate_hetero:
            # The archived aggregate fixture exports rows base/E/comm/reference.
            # Reuse the unchanged optical basis from the matching layout's (a)
            # fixture, then export the final effective basis in base/E/O/comm order.
            with gzip.open(basis, "rt") as file:
                names_b = file.readline().split()
                data_b = np.loadtxt(file)
            with gzip.open(fixture / "inputs/basis_a.ptrace.gz", "rt") as file:
                names_a = file.readline().split()
                data_a = np.loadtxt(file)
            if names_a != names_b or data_b.shape != (4, len(names_b)) or data_a.shape != data_b.shape:
                raise ValueError("Mismatched reference and aggregate bases")
            with target.open("w") as file:
                print(*names_b, file=file)
                np.savetxt(file, np.vstack((data_b[:2], data_a[2], data_b[2])), fmt="%.17g")
        else:
            with gzip.open(basis, "rb") as i, target.open("wb") as o:
                shutil.copyfileobj(i, o)
        cfg, n = re.subn(r"(?m)^([ \t]*-r_convec[ \t]+)\S+",
                         lambda m: m[1]+str(resistance), (fixture / "wafer_hotspot.config").read_text())
        if n != 1:
            raise ValueError("Expected exactly one r_convec entry")
        (wd / "wafer_hotspot.config").write_text(cfg)
        env = {k:v for k,v in os.environ.items() if not k.startswith("TORCH_")}
        env.update(TORCH_BASIS_PTRACE="inputs/basis.ptrace")
        proc = subprocess.run([str(exporter), "-c", "wafer_hotspot.config",
            "-grid_layer_file", "inputs/wafer_stack.lcf", "-model_type", "grid",
            "-detailed_3D", "on", "-p", "inputs/steps.ptrace", "-o", os.devnull],
            cwd=wd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"HotSpot network export failed: {proc.stderr}")
        with (wd / "rc.bin").open("rb") as f:
            n,nz=np.fromfile(f,np.int32,2)
            ip=np.fromfile(f,np.int32,n+1)
            ix=np.fromfile(f,np.int32,nz)
            v=np.fromfile(f,np.float64,nz)
            C,_,p0,p1,p2,p3=np.fromfile(f).reshape(6,n)
    G=sparse.csc_matrix((v,ix,ip),shape=(n,n))
    B=np.column_stack((p1-p0,p2-p0,p3-p0)) if is_aggregate_hetero else np.column_stack((p1-p0,p2-p0))
    return G,C,p0,B


def projection(exporter,tile,layout,panel,args,points):
    if panel == "a":
        center, edges = (.005, (.002,.0075)) if tile == 256 else (.0008, (.00028,.00112))
    elif tile == 256:
        center, edges = .0095, (.00075,.092,.0095*.45,.0095*2.8,.0005)
    elif args.figure == 15 or args.factor == 1:
        center, edges = .00102, (.00089,.00126)
    else:
        center = .00102
        rs = [r["R"] for r in points if r["tile"]==tile and r["factor"]==1]
        edges = (min(rs)*min(FACTORS),max(rs)*max(FACTORS),center*.45,center*2.8)
    G,C,_,B=network(exporter,args.case_dir,tile,layout,panel,center)
    dyn=B[:,[0,2]] if B.shape[1]==3 else B[:,[0]]
    samples=solves(G,C,dyn,np.r_[0.,np.geomspace(.3,4e8,38)],f"{tile}-{layout}")
    del G
    def orthogonal(cols):
        V=np.column_stack(cols)
        V*=np.sqrt(C)[:,None]
        V/=np.linalg.norm(V,axis=0)
        return linalg.orth(V,rcond=1e-12)/np.sqrt(C)[:,None]
    for val in edges:
        G,c,_,_=network(exporter,args.case_dir,tile,layout,panel,val)
        np.testing.assert_array_equal(C,c)
        if tile==256 and panel=="b" and val==.0005:
            samples=[orthogonal(samples)]
        samples.extend(solves(G,C,dyn,[0.,.5,5.,50.,500.],f"{tile}-{layout}"))
        del G
    return orthogonal(samples)


def run(args):
    tile, layout, model, batch = args.tile, args.layout, args.model, PAPER_TO_TRACE[args.batch]
    if args.map and not (args.figure==15 and tile==512 and model=="OPT175B" and args.batch==16
                         and layout in ("hom","2x2") and args.panel=="b"):
        raise ValueError("--map is available for the two Fig.15(c)(d) cases")
    if args.figure==15 and args.factor!=1:
        raise ValueError("Only Fig.16 has a cooling-resistance sweep")
    if args.figure==16 and args.panel!="b":
        raise ValueError("Fig.16 derives from the fixed-aggregate (b) cases")
    transient.TIMING_DIR=args.trace_dir
    bars,points=archived(15),archived(16)
    rows=bars if args.figure==15 else points
    ref=next(r for r in rows if (r["tile"],r["layout"],r["model"],r["batch"])==(tile,layout,model,batch)
             and (r["panel"]==args.panel if args.figure==15 else r["factor"]==args.factor))
    panel = "a" if args.panel == "a" and layout in ("3x3","2x3") else "b"
    changed = panel == "b" and layout in ("3x3","2x3")
    exporter=args.exporter.resolve(strict=True)
    Q=projection(exporter,tile,layout,panel,args,points)
    G,C,p,B=network(exporter,args.case_dir,tile,layout,panel,ref["R"])
    es,on,duty,times,dt,mix,steps,h,x=inputs(model,batch,changed)
    np.testing.assert_allclose(times[-1]/1000,ref["period_ms"],rtol=0,atol=1e-7)
    ss=solves(G,C,(p+B@duty)[:,None],[0.],f"{tile}-{layout}")[0][:CHIP_LAYERS*MESH**2,0]
    H=Q.T@(G@Q)
    rates,U=linalg.eigh((H+H.T)*.5)
    if not min(rates)>0:
        raise ValueError("Invalid non-positive reduced rate")
    I=U.T@(Q.T@B)
    I[:,1]=0
    Z=Q[:CHIP_LAYERS*MESH**2]@U
    del Q,G,H
    peak,_,_=check(ss,Z,rates,I,es,on,duty)
    W=response(rates,I,dt,steps,h,x,mix)
    with np.load(args.case_dir/f"{tile}_{layout}/roi.npz") as data:
        cells=data["cells"]
    idx,_=select(Z[cells],W)
    cell=int(cells[idx])
    p2p=float(np.ptp(Z[cell]@W))
    result=dict(figure=args.figure,panel=args.panel,tile=tile,model=model,batch=args.batch,trace_id=batch,layout=layout,
                R=ref["R"],factor=args.factor,peak_C=peak,initial_C=float(ss.max()-273.15),ptp_K=p2p,
                row=cell//MESH%MESH,col=cell%MESH,ref_peak_C=ref["peak_C"],ref_ptp_K=ref["ptp_K"])
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.map:
        start=4*MESH**2
        grid=np.concatenate([np.ptp(Z[i:i+256]@W,axis=1) for i in range(start,start+MESH**2,256)])
        with np.load(ROOT/f"fig15_experiment/reference/map_{layout}.npz") as reference_map:
            np.testing.assert_allclose(grid.reshape(MESH,MESH),reference_map["grid"],rtol=0,atol=.003)
        np.savez_compressed(out/f"map_{layout}.npz",grid=grid.reshape(MESH,MESH),roi=cells-start,idx=cell-start)
    name=f"{args.panel}_{tile}_{layout}_{model}_B{args.batch}_{args.factor:g}R"
    (out/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    np.testing.assert_allclose(p2p,ref["ptp_K"],rtol=0,atol=.003)
    np.testing.assert_allclose(peak,ref["peak_C"],rtol=0,atol=.006)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure",type=int,choices=(15,16))
    p.add_argument("--tile",type=int,choices=(256,512),default=512)
    p.add_argument("--layout",choices=LAYOUTS,default="hom")
    p.add_argument("--model",choices=MODELS,default="OPT175B")
    p.add_argument("--batch",type=int,choices=PAPER_TO_TRACE,default=16,help="Paper label, not the relative trace ID")
    p.add_argument("--panel",choices=("a","b"),default="b")
    p.add_argument("--factor",type=float,choices=FACTORS,default=1.)
    p.add_argument("--map",action="store_true")
    p.add_argument("--case-dir", type=Path, default=HERE/"cases", help="Author-archived thermal fixtures")
    p.add_argument("--trace-dir", type=Path, default=HERE/"timing", help="Author-archived Code/m2 schedules")
    p.add_argument("--exporter",type=Path,default=HERE/"solver/export")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    if args.output is None:
        args.output=ROOT/f"fig{args.figure}_experiment/outputs/simulation"
    args.case_dir=args.case_dir.resolve()
    args.trace_dir=args.trace_dir.resolve()
    if not (args.case_dir/f"{args.tile}_{args.layout}/inputs/wafer_stack.lcf").is_file() or not list(args.trace_dir.glob("*.csv.gz")):
        p.error("Archived solver inputs not found. Supply --case-dir and --trace-dir (see the simulation README).")
    run(args)


if __name__=="__main__":
    main()

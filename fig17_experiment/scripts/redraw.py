"""Redraw Fig. 17 from the archived V2 power and selected unscaled HotSpot MZM trace."""
import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
from pypdf import PdfReader, PdfWriter

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'thermal_tools'))
from plot_support import configure_font, ghostscript

METRICS=HERE.parent/'reference/metrics.json'
BLUE,ORANGE,GREEN,RED,BLACK='#0077b6','#d99100','#009e73','#B22222','#292929'
PURPLE='#8E44AD'

def read(data_dir):
    power=data_dir/"operator_power_v2.csv"
    trace=data_dir/"mzm_temperature.csv"
    with power.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    def col(name): return np.array([float(r[name]) for r in rows])
    starts,ends=col('layer_start_us')/1000,col('layer_end_us')/1000
    assert starts[0]==0 and np.allclose(starts[1:],ends[:-1],rtol=0,atol=1e-13)
    dt=ends-starts
    assert (dt>0).all()
    analog=col('analog_W')
    assert set(analog)=={0.,197.}
    avg=float(np.average(analog,weights=dt))
    assert np.isclose(avg*np.sum(dt),np.sum(analog*dt))
    with trace.open(encoding='utf-8') as f: temp=list(csv.DictReader(f))
    t=np.array([float(r['time_ms']) for r in temp])
    y=np.array([float(r['sim_MZM_K']) for r in temp])
    p=float(ends[-1])
    assert len(t)==13708 and np.all(np.diff(t)>0)
    assert t[0]>=6*p-1e-9 and t[0]-6*p<.001 and abs(t[-1]-10*p)<1e-8
    stats=json.loads(METRICS.read_text())
    assert stats['no_temperature_postprocess']
    assert abs(np.ptp(y)-.86879047)<1e-7
    assert abs((min(y)+max(y))/2-349.071113563)<1e-7
    return p, starts, ends, avg, t, y, col

def note(ax,label,x_y,color,fit):
    return ax.text(*x_y,label,color=color,size=36*fit,ha='left',va='bottom',
                   bbox={'facecolor':'white','edgecolor':'none','pad':.05})

def arrow(ax,start,end,color, gap=4):
    ax.annotate('',xy=end,xytext=start,annotation_clip=False,
        arrowprops={'arrowstyle':'-|>','lw':2.6,'color':color,'mutation_scale':18,
                    'shrinkA':0,'shrinkB':gap})

def save(fig,out):
    path=out/'exp_powertrace_ae.pdf'
    raw=out/'raw_temp.pdf'
    fig.savefig(raw,transparent=True,dpi=160)
    plt.close(fig)
    res=subprocess.run([ghostscript(),'-q','-dBATCH','-dNOPAUSE','-sDEVICE=bbox',str(raw)],
                       check=True,capture_output=True,text=True)
    source=PdfReader(raw)
    page=source.pages[0]
    left,bottom,right,top=map(float,re.search(r'HiResBoundingBox: ([^\n]+)',res.stderr)[1].split())
    w,h=float(page.mediabox.width),float(page.mediabox.height)
    for box in (page.mediabox,page.cropbox,page.trimbox):
        box.lower_left=(max(0,left-2),max(0,bottom-2))
        box.upper_right=(min(w,right+2),min(h,top+2))
    writer=PdfWriter()
    writer.add_page(page)
    writer.write(path)
    raw.unlink()
    subprocess.run([ghostscript(),'-q','-dBATCH','-dNOPAUSE','-dUseCropBox','-sDEVICE=png16m',
                    '-dTextAlphaBits=4','-dGraphicsAlphaBits=4','-r112',
                    f'-sOutputFile={path.with_suffix(".png")}',str(path)],check=True)
    text=' '.join(PdfReader(path).pages[0].extract_text().split())
    assert '(a)' in text and '(b)' in text and '(c)' in text and '(d)' not in text
    assert 'Elec. T' not in text and '215.30' not in text and 'Calibrated' in text
    assert 'Analog' in text and 'Analog Mean' not in text and '349.1' in text
    return path

def main(out,font_dir,data_dir):
    p,st,en,avg,t,y,col=read(data_dir)
    out.mkdir(parents=True,exist_ok=True)
    font=configure_font(font_manager,font_dir)
    fit=1 if font in ('Calibri','Carlito') else .83
    mpl.rcParams.update({'font.family':font,'font.weight':'bold','font.size':32*fit,
        'axes.labelsize':40*fit,'axes.labelweight':'bold','xtick.labelsize':32*fit,'ytick.labelsize':32*fit,
        'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
        'pdf.fonttype':42,'path.simplify':False,'axes.formatter.useoffset':False})

    width,height=20.,9.45
    left,span=.16,.80
    fig=plt.figure(figsize=(width,height))
    def panel(y,h):return fig.add_axes([left,y/height,span,h/height])
    a,b,c=panel(6.34,2.25),panel(4.19,1.85),panel(1.23,1.65)
    for ax,tag in zip((a,b,c),'abc'):
        ax.text((.006-left)/span,1.20 if tag=='c' else 1.06,f'({tag})',
                transform=ax.transAxes,size=40*fit,va='bottom',clip_on=False)
        ax.grid(axis='y',color='#d3d3d3',lw=.8,ls='--',zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=5,width=1.2,pad=6)
        for s in ax.spines.values():s.set_linewidth(1.2)

    phase=np.r_[st,en[-1]]
    def step(ax,key,label,c_,lw=2.3,z=2):
        v=col(key)
        ax.step(phase,np.r_[v,v[-1]],where='post',label=label,color=c_,lw=lw,zorder=z)
    step(a,'optical_W','Optical',BLUE,2.7,4)
    a.plot([0,p],[avg,avg],label='Analog',color=ORANGE,lw=2.3,zorder=3)
    step(a,'digital_W','Digital',BLACK)
    step(b,'C_core_W','C-Core',RED)
    step(b,'M_core_W','M-Core',GREEN)

    for ax in (a,b):
        ax.set_xlim(0,p)
        ax.set_xticks([0,.4,.8,1.2,p],['0','0.4','0.8','1.2',f'{p:.3f}'])
        handles,labels=ax.get_legend_handles_labels()
        legend=fig.legend(handles,labels,loc='upper left' if ax is a else 'upper right',
                   bbox_to_anchor=(left if ax is a else left+span,1-.1/height),
                   bbox_transform=fig.transFigure,ncol=len(handles),frameon=True,
                   facecolor='none',edgecolor=BLACK,framealpha=1,fancybox=False,fontsize=36*fit,
                   handlelength=1.65,columnspacing=1.7,handletextpad=.5,borderaxespad=0,borderpad=.22)
        legend.get_frame().set_linewidth(1.3)

    a.set(ylim=(-15,340),yticks=[0,150,300],ylabel='Power\n(W/chip)')
    b.set(ylim=(0,27),yticks=[0,10,20],ylabel='Power\n(W/core)')
    a.tick_params(labelbottom=False)
    note(a,'Digital Active (max): 226.48 W',(.05,270),BLACK,fit)
    note(a,'Digital Idle: 110.88 W',(.628,31),BLACK,fit)
    dig=col('digital_W')
    indices=np.flatnonzero(np.isclose(dig,226.48))
    j=indices[np.argmax((en-st)[indices])]
    arrow(a,(.26,255),((st[j]+en[j])/2,226.48),BLACK,32)
    arrow(a,(.61,61),(.555,110.88),BLACK)

    note(b,'C-Core Active (max): 23.53 W',(.45,23.4),RED,fit)
    note(b,'C-Core Idle: 2.43 W',(.41,15.2),RED,fit)
    note(b,'M-Core Idle: 8.43 W',(1.26,23.4),GREEN,fit)
    note(b,'M-Core Active: 11.03 W',(1.025,16.0),GREEN,fit)
    j=np.flatnonzero(np.isclose(col('C_core_W'),23.53))[-1]
    arrow(b,(.435,26.6),((st[j]+en[j])/2,23.53),RED)
    arrow(b,(.76,13.8),(.76,2.43),RED)
    arrow(b,(1.64,21.2),(1.64,8.43),GREEN)
    arrow(b,(1.155,14.4),(1.25,11.03),GREEN,20)

    c.set(xlim=(6*p,10*p),ylim=(348.56,349.60),ylabel='MZM T\n(K)',xlabel='Time (ms)')
    c.set_xticks(np.arange(6,11)*p,[f'{l*p:.3f}' for l in range(6,11)])
    c.get_xticklabels()[0].set_ha('left')
    c.get_xticklabels()[-1].set_ha('right')
    midpoint=float((y.min()+y.max())*.5)
    c.set_yticks([348.6,349.1,349.6])
    # Keep the requested regular tick and avoid a second line beside the true calibration reference.
    c.yaxis.get_major_ticks()[1].gridline.set_visible(False)
    for v in np.arange(6,11)*p:
        c.axvline(v,color='#c6ccd4',ls=':',lw=.8,zorder=0)
    c.axvspan(8*p,9*p,color=PURPLE,alpha=.07,zorder=0)
    c.add_patch(Rectangle((8*p,0),p,1,transform=c.get_xaxis_transform(),fill=False,
                          ec=PURPLE,lw=2.8,zorder=4,clip_on=False))
    for x,u in [(8*p,0),(9*p,p)]:
        fig.add_artist(ConnectionPatch(xyA=(x,1),coordsA=c.get_xaxis_transform(),
            xyB=(u,-.34),coordsB=b.get_xaxis_transform(),color=PURPLE,lw=2.4,clip_on=False,zorder=-1))
    curve,=c.plot(t,y,color=BLACK,lw=2.6)
    assert np.array_equal(curve.get_ydata(),y)
    c.axhline(midpoint,color=RED,lw=2.1,ls=(0,(6,3)))
    c.plot([1,1.012,1.012],[midpoint,midpoint,midpoint-.055],
           transform=c.get_yaxis_transform(),color=RED,lw=2.3,clip_on=False)
    c.text(1.020,midpoint-.085,'Calibrated',transform=c.get_yaxis_transform(),ha='right',
           va='top',color=RED,size=36*fit,bbox={'facecolor':'white','edgecolor':'none','pad':.08})
    for ax in (a,b,c):ax.yaxis.set_label_coords(-.103,.5)
    save(fig,out)
    print(f'Analog mean = {avg:.9f} W/chip; MZM {y.min():.9f} to {y.max():.9f} K; '
          f'midpoint = {midpoint:.9f} K; P2P = {np.ptp(y):.9f} K')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=HERE.parent/"reference",help="Directory with author-archived plot traces")
    p.add_argument('--output',type=Path,default=HERE.parent/'outputs')
    p.add_argument('--font-dir',type=Path,help='Optional directory containing calibri.ttf and calibrib.ttf')
    args=p.parse_args()
    if not all((args.data_dir/f).is_file() for f in ("operator_power_v2.csv","mzm_temperature.csv")):
        p.error("Fig.17 plot traces are held by the authors: pass their directory with --data-dir (see README).")
    main(args.output.resolve(),args.font_dir,args.data_dir.resolve())

"""按 Fig.15/16 原始 PDF 的点尺寸、比例和字号复绘；不修改稳定版数据。"""
from pathlib import Path
import argparse
import csv,json,re,subprocess
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
from matplotlib.patches import Patch,Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator,NullFormatter
from pypdf import PdfReader,PdfWriter

from plot_support import configure_font, ghostscript

ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser(description='Replot the stable archived Fig.15 or Fig.16')
parser.add_argument('figure', choices=('15','16'))
parser.add_argument('--output',type=Path)
parser.add_argument('--font-dir',type=Path,help='Optional directory containing calibri.ttf and calibrib.ttf')
args=parser.parse_args()
D=ROOT/f'fig{args.figure}_experiment'/'reference'
O=(args.output or D.parent/'outputs').resolve()
O.mkdir(parents=True,exist_ok=True)
GS=ghostscript()
font=configure_font(fm,args.font_dir)
fit=1 if font in ('Calibri','Carlito') else .82
mpl.rcParams.update({'font.family':font,'font.weight':'bold','axes.linewidth':1.35,'pdf.fonttype':42,'axes.unicode_minus':False,'xtick.major.size':0,'ytick.major.size':0})
T=(256,512);L=('hom','3x3','2x3','2x2');W=[(m,b) for m in ('GPT76B','OPT175B') for b in T]
groups=[(t,m,b) for t in T for m,b in W]
# Trace identifiers stay unchanged; AE uses the original workload labels.
PAPER_BATCH={256:16,512:128}
def batch_label(b):return PAPER_BATCH[b]
red='#d62828';blue='#cfe3f3'
if args.figure=='15':
 A={(r['panel'],r['tile'],r['model'],r['batch'],r['layout']):r for r in json.loads((D/'bars.json').read_text())}
 assert len(A)==64
else:
 S={(r['tile'],r['model'],r['batch'],r['layout'],r['factor']):r for r in json.loads((D/'points.json').read_text())}
 assert len(S)==320

def make(w,h):
 fig=plt.figure(figsize=(w/72,h/72))
 def ax(x,y,ww,hh,**kw):return fig.add_axes((x/w,y/h,ww/w,hh/h),**kw)
 def txt(x,y,s,size,**kw):
  prop={'ha':'center','va':'center','size':size*fit};prop.update(kw)
  return fig.text(x/w,y/h,s,**prop)
 def line(x,y,**kw):fig.add_artist(Line2D(np.array(x)/w,np.array(y)/h,transform=fig.transFigure,**kw))
 def box(x,y,ww,hh,**kw):fig.add_artist(Rectangle((x/w,y/h),ww/w,hh/h,transform=fig.transFigure,**kw))
 return fig,ax,txt,line,box

def save(fig,name):
 raw=O/(name+'_raw.pdf');pdf=O/(name+'.pdf');png=O/(name+'.png')
 # 不画覆盖整页的白矩形；让 Ghostscript 给出实测非留白边界。
 fig.savefig(raw,dpi=288,transparent=True);plt.close(fig)
 got=subprocess.run([GS,'-q','-dBATCH','-dNOPAUSE','-sDEVICE=bbox',str(raw)],check=True,capture_output=True,text=True)
 x1,y1,x2,y2=map(float,re.search(r'HiResBoundingBox: ([^\n]+)',got.stderr).group(1).split())
 doc=PdfReader(raw);pg=doc.pages[0];pad=.9
 for b in (pg.mediabox,pg.cropbox,pg.trimbox):
  b.lower_left=(max(0,x1-pad),max(0,y1-pad))
  b.upper_right=(min(float(doc.pages[0].mediabox.right),x2+pad),min(float(doc.pages[0].mediabox.top),y2+pad))
 writer=PdfWriter();writer.add_page(pg);writer.write(pdf)
 print(name,round(x2-x1+2*pad,1),round(y2-y1+2*pad,1))
 subprocess.run([GS,'-q','-dBATCH','-dNOPAUSE','-dUseCropBox','-sDEVICE=png16m','-dTextAlphaBits=4','-dGraphicsAlphaBits=4','-r126',f'-sOutputFile={png}',str(pdf)],check=True)
 raw.unlink()

if args.figure=='15':
 # Fig.15：原图上下两条柱图区、浅蓝热图区及共享图例。
 fig,axes,txt,line,box=make(855.93,703.236)
 names=['Homogeneous','Hetero 3×3','Hetero 2×3','Hetero 2×2'];colors=['#bc4c49','#f99741','#ffd640','#4f81bd']
 for x,c,n in zip([119,338,516,695],colors,names):
  box(x,685,22,10,fc=c,ec='black',lw=1.55)
  txt(x+31,690,n,21.984,ha='left')
 txt(14,515 if fit==1 else 494,'Temperature Fluctuations of MZM (K)',24 if fit==1 else 22,rotation=90)
 x0=101.4;ww=749.7;dx=ww/8;xx=lambda i:x0+(i+.5)*dx
 box(xx(6)-38,394,76,143,fc=blue,ec='none',zorder=-3)
 box(20,0,815.93,332.236,fc=blue,ec='none',zorder=-4)
 line([xx(6)+8,xx(6)+8,427],[394,332.24,332.24],color='#5988a8',lw=2.,zorder=-2)
 for panel,y0,title in [('a',554.5,'Fixed Compute Capacity per C-Core'),('b',415.55,'Fixed Aggregate Compute Capacity')]:
  a=axes(x0,y0,ww,120.7,facecolor='none')
  a.set(xlim=(-.5,7.5),ylim=(0,8),xticks=[],yticks=range(0,9,2))
  a.tick_params(axis='y',labelsize=21.96*fit,pad=10)
  a.set_axisbelow(True);a.grid(axis='y',ls=(0,(3,2)),color='#d8d8d8',lw=.8)
  for j,(c,l) in enumerate(zip(colors,L)):
   a.bar(np.arange(8)+(j-1.5)*.185,[A[panel,*g,l]['ptp_K'] for g in groups],width=.185,edgecolor='black',color=c,linewidth=1.65)
  for value,px,bits in [(1,541,8),(2,723,7)]:
   a.axhline(value,color=red,ls=(0,(4,2.4)),lw=3.2,zorder=4)
   xp=(px-x0)/dx-.5
   a.plot([xp,xp],[value+.1,3.8],color=red,lw=1.05,zorder=4)
   a.text(xp,3.97,f'{value}K\n({bits}-bit mag)',color=red,size=17.4*fit,ha='center',va='bottom',linespacing=.93,zorder=5)
  a.text(.66,.98,title,transform=a.transAxes,ha='center',va='top',size=24*fit)
  txt(34,y0+112,f'({panel})',24,ha='left')
 for i,g in enumerate(groups):txt(xx(i),405,f'B={batch_label(g[-1])}',18.96)
 for j in range(5):
  x=x0+2*j*dx
  line([x,x],[415.55,353.2 if j%2==0 else 374.2],lw=1.4,color='k')
 for j in range(4):txt(x0+(2*j+1)*dx,383.6,['GPT-3 76B','OPT 175B'][j%2],18.984)
 for j,t in enumerate(T):txt(x0+(4*j+2)*dx,362.5,f'{t}×{t} Tile',20.5)

 geo=json.loads((D/'geometry.json').read_text())
 cmap=mpl.colors.LinearSegmentedColormap.from_list('paper',['#fff1a2','#ffce69','#ffad65','#fc744a','#ed2321'])
 for j,(l,x) in enumerate(zip(('hom','2x2'),(101.3,466.9))):
  a=axes(x,52.8,239.7,239.7)
  expected=A['b',512,'OPT175B',256,l]
  with np.load(D/f'map_{l}.npz') as v:grid=v['grid'];roi=v['roi'];idx=int(v['idx'])
  row,col=divmod(idx,256)
  assert abs(grid.ravel()[roi].max()-expected['ptp_K'])<1e-6 and (row,col)==(expected['row'],expected['col'])
  im=a.imshow(grid,origin='upper',extent=(0,100,0,100),interpolation='none',cmap=cmap,vmin=0,vmax=20)
  for w,h,u,v in geo[l]:a.add_patch(Rectangle((u,v),w,h,ec='#e61924',fc='none',lw=.75))
  for s in a.spines.values():s.set_color('#e61924');s.set_linewidth(.78)
  a.set_xticks([0,25,50,75,100]);a.set_yticks([0,25,50,75,100]);a.tick_params(labelsize=17.7*fit,pad=3.5)
  txt(x-44,172.65,'Y (mm)',21.2,rotation=90)
  txt([34,467.2][j],317,f'({chr(99+j)})',24.8,ha='left')
  txt(x+119.85,317,('Homogeneous','Hetero 2×2')[j],24.8)
  txt(x+(120 if j==0 else 119),17,'X (mm)',21.2)
  mx,my=(col+.5)*100/256,100-(row+.5)*100/256
  a.scatter([mx],[my],s=39,fc='red',ec='white',lw=1,zorder=9)
  hx,hy=[(57,32),(638,32)][j]
  line([x+mx*2.397,hx],[52.8+my*2.397,hy],lw=1.55,color='red',zorder=8)
  txt([28,631][j],17,f'max ΔT: {expected["ptp_K"]:.2f} K',24.8 if fit==1 else 20.5,ha='left',color='red')
 txt(403,317,'Modulator',24.8,color=red)
 line([341,366],[289,300],lw=.9,color=red);line([467,479],[301,293],lw=.9,color=red)
 c=axes(754,52.8,10,239.7)
 bar=fig.colorbar(im,cax=c,ticks=np.arange(0,21,2))
 bar.ax.tick_params(labelsize=17.7*fit,pad=3);bar.outline.set_linewidth(.55)
 txt(807,172.65,'Temperature fluctuation (K)',21.2,rotation=90)
 save(fig,'exp_temp_fluctuations_Compressed_ae')
 raise SystemExit(0)

# Fig.16：沿用原图 2×4 版面，按子图数据各自给定对数纵轴。
fig,axes,txt,line,box=make(1182.594,417.6)
F=(.25,.5,.75,1.,1.25,1.5,2.)
cols=['#0073b2','#50ade0','#009e73','#282828','#e8a000','#d65b00','#cd78a9']
markers=['o','s','^','D','v','P','X']
def sty(i):
 return dict(color=cols[i],marker=markers[i],lw=2.55,ms=7.,mew=1.45,mfc=cols[i] if F[i]<=1 else 'white',ls='--' if F[i]==1 else '-')
for i,x in enumerate([128,286,428,587,690,848,990]):
 line([x,x+47],[395,395],color=cols[i],lw=2.55,ls='--' if i==3 else '-')
 fig.add_artist(Line2D([(x+23.5)/1182.594],[395/417.6],transform=fig.transFigure,**sty(i)))
 txt(x+58,395,'R' if i==3 else f'{F[i]:g}R',30,ha='left')
txt(16,211,'ΔT of MZM (K)',32,rotation=90)
ticks_schema=[
 [(.3,.5,1,2,3),(.65,1,2,4),( .3,.5,1,2,3),(.7,1,2,5)],
 [(.2,.5,1,2,3),(.5,1,2,4),(.25,.5,1,2,3),(.5,1,2,5)]
]
limits=[]
margin_x=.105 # 给两端标记留出空间，不压在纵轴或图框上
for r,t in enumerate(T):
 y=238.2 if r==0 else 74.4
 txt(47.5,y+56.5,f'{t}×{t} Tile',30 if fit==1 else 24,rotation=90)
 for j,(m,b) in enumerate(W):
  x=111.8+277.06*j
  a=axes(x,y,207,112)
  if not r:txt(x+103.5,368,('GPT-3 76B' if j<2 else 'OPT 175B')+f' | B={batch_label(b)}',30)
  vec=np.array([[S[t,m,b,l,f]['ptp_K'] for l in L] for f in F])
  assert vec.shape==(7,4)
  vmin,vmax=vec.min(),vec.max()
  ticks=np.array(ticks_schema[r][j])
  lo=min(ticks[0],vmin)*([.91,.94,.94,.93][j] if r else [.93,.95,.94,.93][j]);hi=max(ticks[-1],vmax)*([1.11,1.08,1.09,1.07][j] if r else [1.09,1.1,1.08,1.10][j])
  # 上下至少留一个标记半径，避免首末点与边线相切。
  bottom,top=np.log([lo,hi]);bottom=min(bottom,(np.log(vmin)-.052*top)/.948);top=max(top,(np.log(vmax)-.052*bottom)/.948)
  lo,hi=np.exp([bottom,top])
  # 1 K 和 2 K 要保留；普通刻度过密时去掉次要刻度。
  kept=[1.,2.]
  for v in ticks:
   if all(112*abs(np.log(v/k))/(top-bottom)>=20.5 for k in kept):kept.append(v)
  ticks=sorted(kept)
  assert 0<lo<vmin<=vmax<hi
  limits.append((t,m,b,lo,hi,' '.join(map(str,ticks))))
  a.set_yscale('log');a.set(xlim=(-margin_x,3+margin_x),ylim=(lo,hi))
  a.set_yticks(ticks,[f'{v:g}' for v in ticks],fontsize=25.5*fit)
  a.yaxis.set_minor_locator(NullLocator());a.yaxis.set_minor_formatter(NullFormatter())
  a.tick_params(axis='y',pad=6)
  for tick,v in zip(a.get_yticklabels(),ticks):
   if v in [1,2]:tick.set_color('#b42323')
  a.set_xticks(range(4),['']*4)
  for s in ['top','right']:a.spines[s].set_visible(False)
  for val in ticks:a.axhline(val,color='#b42323' if val in [1,2] else '#d0d0d0',ls=(0,(6,3)) if val in [1,2] else (0,(2,2)),lw=1.8 if val in [1,2] else .85,zorder=0)
  for i in (0,1,2,4,5,6,3):
   a.plot(range(4),vec[i],**sty(i))
  if not r and not j:
   for val,num in [(1,8),(2,7)]:
    a.text(2.966,val*1.055,f'{num}-bit mag',color='#b42323',size=24*fit,ha='right',va='bottom',bbox=dict(fc='white',ec='none',pad=.25))
  if r:
   for k in range(4):
    xt=x+207*(k+margin_x)/(3+2*margin_x);txt(xt,49,'Homo.' if k==0 else 'Hete.',24 if fit==1 else 20.5)
    if k:txt(xt,26.5,('3×3','2×3','2×2')[k-1],30)
save(fig,'exp_cooling_sensitivity_ae')
with (O/'Fig16_axes.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(('tile','model','batch','min_K','max_K','ticks_K'));w.writerows(limits)

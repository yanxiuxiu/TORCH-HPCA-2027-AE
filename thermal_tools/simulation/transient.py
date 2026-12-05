"""Original Code/m2 activity and thermal signal reduction."""
from collections import defaultdict
from functools import lru_cache
import csv,gzip,math
from pathlib import Path
import numpy as np
from scipy import signal
import peak as guard

guard.EPS=.003
TIMING_DIR=Path(__file__).resolve().parent/'timing'
LANES={'光GEMM':0,'电GEMM':1,'光算子电通信':2,'电GEMM电通信':2,'HBM I/O':2,'电非线性':None}

def trace_csv(path):
    groups=defaultdict(list)
    with gzip.open(path,'rt',encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            if (r['dataset'],r['qk_method'])!=('Code','m2'):continue
            assert r['variant']=='8block_reuse'
            lane=LANES[r['lane']]
            groups[r['dataset'],r['qk_method']].append((int(r['layer_id']),
                float(r['global_start_us']),float(r['global_end_us']),
                int(r['active']),lane,float(r['layer_period_us']),float(r['layer_start_us'])))
    assert set(groups)=={('Code','m2')}
    return groups

def activity(rows,maxdt):
    a=np.array([(l,s,e,on,-1 if k is None else k,p,local) for l,s,e,on,k,p,local in rows])
    assert set(a[:,0])==set(range(10)) and np.isfinite(a).all()
    layers=[]
    for i in range(10):
        q=a[a[:,0]==i]; start=np.median(q[:,1]-q[:,6]); layers.append((start,max(q[:,2].max(),start+q[:,5].max())))
    origin=layers[0][0]; end=max(t for _,t in layers)
    assert min(a[:,1])>=origin-1e-4 and np.min(a[:,2]-a[:,1])>=-1e-5
    n=math.ceil((end-origin)/maxdt); dt=(end-origin)/n
    t=origin+np.arange(n+1)*dt
    u=[]
    for k in range(3):
        spans=sorted((s,e) for _,s,e,on,c,_,_ in a if on and c==k and e>s)
        merged=[]
        for s,e in spans:
            if merged and s<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],e)
            else: merged.append([s,e])
        spans=np.array(merged); s,e=spans.T
        ix=np.searchsorted(s,t,side='right')-1
        integrals=np.where(ix<0,0.,np.r_[0,np.cumsum(e-s)][ix]+np.clip(t-s[ix],0,(e-s)[ix]))
        q=np.diff(integrals)/dt
        assert abs(q.sum()*dt-(e-s).sum())<1e-4 and min(q)>-1e-8 and max(q)<1+1e-8
        u.append(np.clip(q,0,1))
    return t[1:],np.column_stack(u),dt,layers

def trace(m,b):
    path=next(TIMING_DIR.glob(f'{m}_*_1xb{b}.csv.gz'))
    return trace_csv(path)['Code','m2']

def events(m,b,comm):
 rows=trace(m,b);ts,u,step,ls=activity(rows,.5)
 spans=[];kinds=[1,0,2] if comm else [1,0]
 for g in kinds:
  merged=[]
  for s,e in sorted((q[1],q[2]) for q in rows if q[3] and q[4]==g and q[2]>q[1]):
   if merged and s<=merged[-1][1]:merged[-1][1]=max(e,merged[-1][1])
   else:merged.append([s,e])
  spans.append(np.ravel(merged))
 edges=np.unique(np.concatenate([[ls[0][0],ls[-1][1]],*spans]));on=np.column_stack([np.searchsorted(a,(edges[1:]+edges[:-1])/2,side='right')%2 for a in spans]).astype(float)
 es=(edges-edges[0])*1e-6;duty=np.diff(es)@on/es[-1]
 assert np.max(abs(duty-u[:,kinds].mean(0)))<2e-9
 on[:,1]=duty[1];idx=np.r_[True,np.any(np.diff(on,axis=0)!=0,axis=1)]
 return es[np.r_[idx,True]],on[idx],duty

@lru_cache(None)
def inputs(m,b,changed):
    es,on,duty=events(m,b,changed)
    ts,u,step,layers=activity(trace(m,b),.5);dt=step*1e-6
    start=np.searchsorted(ts,layers[-1][0],side='right')-1;t=ts[start:]-layers[-1][0]
    assert -step-1e-6<=t[0]<=0 and t[1]>0
    mix=-t[0]/(t[1]-t[0]);t[0]=0.
    x=u[:,[1,2] if changed else [1]]-duty[[0,2] if changed else [0]]
    # 前九层把连续同档合并为等比递推；第十层按全部采样点计算。
    head=x[:start]
    idx=np.r_[0,np.flatnonzero(np.any(abs(np.diff(head,axis=0))>2e-8,axis=1))+1,len(head)]
    h=np.add.reduceat(head,idx[:-1],axis=0)/np.diff(idx)[:,None]
    assert abs(head-np.repeat(h,np.diff(idx),axis=0)).max()<2e-8
    return es,on,duty,t,dt,mix,np.diff(idx),h,x[start:].copy()
def response(r,I,dt,steps,h,x,mix):
    inp=I[:,[0,2]] if I.shape[1]==3 else I[:,[0]]
    q=1/(1+dt*r);z=np.zeros(len(r));forces=(inp@h.T)/r[:,None]
    for n,force in zip(steps,forces.T):
        z=force+(z-force)*q**n
    w=np.empty((len(r),len(x)))
    for i,v in enumerate(q):
        w[i]=signal.lfilter([dt*v],[1,-v],x@inp[i],zi=[v*z[i]])[0]
    w[:,0]+=mix*(w[:,1]-w[:,0]);return w
def select(Z,W):
    # 每 128 点对各模态取上下界，剔除不可能超过当前最大峰峰值的点。
    j=np.arange(0,W.shape[1],128)
    lo=np.minimum.reduceat(W,j,axis=1);hi=np.maximum.reduceat(W,j,axis=1)
    mid=(hi+lo)/2;rad=(hi-lo)/2
    best=0.;upper=np.zeros(len(Z))
    for a in range(0,len(Z),768):
        z=Z[a:a+768];m=z@mid;e=abs(z)@rad
        upper[a:a+len(z)]=(m+e).max(1)-(m-e).min(1)
        best=max(best,np.ptp(z@W[:,j],axis=1).max())
    cand=np.flatnonzero(upper>=best-1e-9);vals=np.zeros(len(cand))
    for a in range(0,len(cand),64):
        vals[a:a+64]=np.ptp(Z[cand[a:a+64]]@W,axis=1)
    k=cand[np.argmax(vals)]
    assert vals.max()>=best-1e-8
    return k,len(cand)
def check(ss,Z,r,I,es,on,duty):
 w=np.zeros((len(r),len(es)))
 for i,dt in enumerate(np.diff(es)):
  w[:,i+1]=w[:,i]+(I@(on[i]-duty)-r*w[:,i])*guard.phi(r,dt)
 lo=w.min(1);hi=w.max(1);mid=(lo+hi)/2;rad=(hi-lo)/2
 # 逐段恒定驱动下各模态单调，端点各自的取值范围给出全程包络。
 upper=ss+Z@mid+abs(Z)@rad
 trial=np.argpartition(ss,-192)[-192:];best=(ss[trial,None]+Z[trial]@w).max()
 which=np.flatnonzero(upper>=best-1e-7)
 peak,k=guard.peak(ss[which],Z[which],r,I,es,on,duty)
 return peak,int(which[k]),len(which)

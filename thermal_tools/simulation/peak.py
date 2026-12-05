"""全芯片时间搜索：沿用 iso120 的逐段指数弦误差界；强迫项取三个独立活动通道。"""
import numpy as np
EPS=.012
def phi(r,t):return -np.expm1(-r*t)/r
def coeff(r,dt):
 x=r[:,None]*dt
 small=x<.002
 x1=np.maximum(x,.002);den=-np.expm1(-x1)
 return np.where(small,x/8+1e-9,1/den-(1+np.log(x1/den))/x1)+1e-12
def peak(T,Z,r,inp,es,states,duty):
 blocks=[];dts=[];slopes=[];state=np.zeros(len(r))
 for dt,on in zip(np.diff(es),states):
  u=inp@(on-duty)
  ts=np.array([0,.001,.015,.085,.32,.68,1])*dt
  tr=state[:,None]+(u-r*state)[:,None]*phi(r[:,None],ts)
  blocks.append(tr[:,:-1]);dts.extend(np.diff(ts));slopes.append(u[:,None]-r[:,None]*tr[:,:-1]);state=tr[:,-1].copy()
 w=np.column_stack([*blocks,state]);dk=np.column_stack(slopes);dt=np.array(dts);dw=np.diff(w,axis=1)
 err=abs(dw)*coeff(r,dt)
 # First find a lower bound over every node, including t=0.
 best=-np.inf;win=0;bs=512
 for o in range(0,len(T),bs):
  v=T[o:o+bs,None]+Z[o:o+bs]@w;k=np.argmax(v);val=v.ravel()[k]
  if val>best:best=val;win=o+k//v.shape[1]
 # Upper bound on each interval = larger endpoint + bound on deviation from its chord.
 # Each scalar exponential has its own analytically bounded chord error.
 active={}
 for o in range(0,len(T),bs):
  M=Z[o:o+bs];pts=T[o:o+bs,None]+M@w;ub=np.maximum(pts[:,:-1],pts[:,1:])+abs(M)@err
  ix,js=np.where(ub>best+EPS)
  for j in np.unique(js):active.setdefault(j,[]).append(ix[js==j]+o)
 def refine(c,x,t,vel,level=0):
  nonlocal best,win
  assert level<42
  mat=Z[c];a=T[c]+mat@x;delta=vel*phi(r,t);b=a+mat@delta
  k=int(np.argmax(np.maximum(a,b)));v=max(a[k],b[k])
  if v>best:best=v;win=c[k]
  upper=np.maximum(a,b)+abs(mat)@(abs(delta)*coeff(r,np.array([t]))[:,0])
  c=c[upper>best+EPS]
  if len(c):
   t*=.5;mid=x+vel*phi(r,t)
   refine(c,x,t,vel,level+1);refine(c,mid,t,vel*np.exp(-r*t),level+1)
 for j,cl in active.items():refine(np.concatenate(cl),w[:,j],dt[j],dk[:,j])
 return best-273.15,int(win)

"""Step B choice, own code. V-b is computed two ways: strictly 'earlier flags only' (spec) and as the package does it (stock mean at the refit date pasted on all training rows)."""
import numpy as np
src=open('04_replicate.py').read().split("if __name__=='__main__'")[0]; g={}; exec(src,g); D=np.datetime64
U=g['med']>=5e7; ok,kn,o,t,i,y=[g[k] for k in('ok','kn','o','t','i','y')]; nx,td,pv,ev=g['nx'],g['td'],g['pv'],g['ev']; S=g['S']; A,B='2018-02-09','2021-12-31'
e0=g['walk']('R1',str(S[130]),B,U,pools=False)['y']; er=y-e0; fl=np.column_stack([nx,td,pv]).astype(float)
val=np.zeros(len(t)); h=np.flatnonzero(ev&U&kn&np.isfinite(er)); nI=int(i.max())+1
ds=[[] for _ in range(nI)]
for k in h: ds[i[k]].append(k)
tgt=np.flatnonzero(ev&U)
for k in tgt:
    p=[q for q in ds[i[k]] if t[q]+1<=t[k]]
    if p: val[k]=er[p].sum()/(len(p)+8)
vc=np.zeros(len(t))
for s in np.unique(t[U]):
    r=np.flatnonzero(U&(t==s)); x=np.log(g['med'][r]); vc[r]=(x-x.mean())/x.std()
m=ok&U&kn&(o>=D(A))&(o<=D(B)); r1=g['walk']('R1',A,B,U,pools=False)['y']; w={'V-a':g['walk']('R2',A,B,U,pools=False)['y'],'V-b strict':g['walk']('R2',A,B,U,pools=False,extra=fl*val[:,None])['y'],'V-c':g['walk']('R2',A,B,U,pools=False,extra=fl*vc[:,None])['y']}
# package way
use=ok&U&kn; X0=np.column_stack([np.ones(len(t)),g['COL']['R2']]); ts=np.unique(t[ok&U&(o>=D(A))&(o<=D(B))]); pk=np.full(len(t),np.nan)
for b in range(0,len(ts),63):
    bl=ts[b:b+63]; hh=h[t[h]+1<=bl[0]]; s=np.bincount(i[hh],er[hh],minlength=nI); n=np.bincount(i[hh],minlength=nI); Z=np.column_stack([X0,fl*(s/(n+8))[i][:,None]]); tr=use&(t+1<=bl[0]); be=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; p=use&(t>=bl[0])&(t<=bl[-1]); pk[p]=Z[p]@be
w['V-b as coded']=pk
for k,v in w.items():
    g['show'](k+' vs R1, event',g['event'](v,r1,m&ev))
    if k!='V-a': g['show'](k+' vs V-a, event',g['event'](v,w['V-a'],m&ev))

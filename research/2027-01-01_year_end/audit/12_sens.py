"""Sensitivities: (a) live bug = next-session flags zero at prediction; (b) moved-meeting fix; (c) refit anchor; (d) QLIKE and spec extras."""
import sys,numpy as np, importlib
import builtins
src=open('04_replicate.py').read().split("if __name__=='__main__'")[0]
def load(f):
    g={}; exec(src.replace("np.load('feat.npz')",f"np.load('{f}')"),g); return g
g=load('feat.npz'); D=np.datetime64; U=g['med']>=5e7; ok,kn,o,t=g['ok'],g['kn'],g['o'],g['t']
m=ok&U&kn&(o>=D('2022-01-01'))&(o<=D('2026-11-10'))
r1=g['walk']('R1','2018-02-09','2026-11-10',U,pools=False)['y']; r2=g['walk']('R2','2018-02-09','2026-11-10',U,pools=False)['y']
# (a) recompute R2 with flags zeroed only on the rows being predicted
use=ok&U&kn; A=np.column_stack([np.ones(len(t)),g['COL']['R2']]); Z=A.copy(); Z[:,14]=0; Z[:,17]=0; ts=np.unique(t[ok&U&(o>=D('2018-02-09'))&(o<=D('2026-11-10'))]); live=np.full(len(t),np.nan)
for b in range(0,len(ts),63):
    k=ts[b:b+63]; tr=use&(t+1<=k[0]); be=np.linalg.lstsq(A[tr],g['y'][tr],rcond=None)[0]; p=use&(t>=k[0])&(t<=k[-1]); live[p]=Z[p]@be
S=g['show']; ev,nx,td=g['ev'],g['nx'],g['td']
S('R2 as tested, event',g['event'](r2,r1,m&ev)); S('R2 as it runs live, event',g['event'](live,r1,m&ev)); S('R2 as tested, next rows',g['event'](r2,r1,m&nx)); S('R2 as it runs live, next rows',g['event'](live,r1,m&nx))
print('live understatement of the range on next-rows: %.1f%%'%(100*(1-np.exp(np.nanmean((live-r2)[m&nx])))))
# (c) anchor refits at the start of the holdout
q1=g['walk']('R1','2022-01-01','2026-11-10',U,pools=False)['y']; q2=g['walk']('R2','2022-01-01','2026-11-10',U,pools=False)['y']; S('refits anchored at 2022-01-01, event',g['event'](q2,q1,m&ev))
# R1 fitted on exactly the rows R2 uses
g['COL']['R2x']=g['COL']['R1']
s1=np.full(len(t),np.nan); A1=A[:,:14]
for b in range(0,len(ts),63):
    k=ts[b:b+63]; tr=use&(t+1<=k[0]); be=np.linalg.lstsq(A1[tr],g['y'][tr],rcond=None)[0]; p=use&(t>=k[0])&(t<=k[-1]); s1[p]=A1[p]@be
S('R1 fitted on known-calendar rows, event',g['event'](r2,s1,m&ev)); S('same, other rows',g['daily'](r2,s1,m&~ev))
# placebos, own code
e=g['y']-r1; fn=g['fn']; F=g['F']; anyR2=F[:,:5].any(1); rt=F[:,fn.index('routine')]; r3=(g['R3F']>0).any(1); N=int(g['i'].max())+1; key=t.astype(np.int64)*N+g['i']
def plc(flag,base):
    base=base&np.isfinite(e); flag=flag&np.isfinite(e); n=np.bincount(t[base],minlength=len(g['S'])); mu=np.bincount(t[base],e[base],minlength=len(g['S']))/np.maximum(n,1); ff=flag&(n[t]>0); x=(e-mu[t])[ff]; u,ix=np.unique(t[ff],return_inverse=True); c=np.bincount(ix); s=np.bincount(ix,x); G=[];a=[0,0.]
    for k in range(len(u)):
        a=[a[0]+c[k],a[1]+s[k]]
        if a[0]>=5: G.append(a[1]/a[0]); a=[0,0.]
    mm,se=g['nw'](G); return dict(rows=int(ff.sum()),groups=len(G),effect=100*(np.exp(mm)-1),lo=100*(np.exp(mm-1.96*se)-1),hi=100*(np.exp(mm+1.96*se)-1))
ma=m&g['ano']; S('placebo routine only',plc(ma&rt&~anyR2&~r3,ma&~rt&~anyR2&~r3)); S('placebo routine, any row, no results',plc(ma&rt&~ev,ma&~rt&~ev))
for nm,fl in(('next',nx),('any results flag next/today',nx|td)):
    for sh in(30,20,40):
        ks=(t[fl&kn&(t>=sh)]-sh).astype(np.int64)*N+g['i'][fl&kn&(t>=sh)]; f=np.isin(key,ks); S(f'placebo {nm} moved {sh} earlier',plc(m&f&~anyR2,m&~f&~anyR2))
for a,b in((2022,2023),(2024,2026)):
    yy=o.astype('datetime64[Y]').astype(int)+1970; w=(yy>=a)&(yy<=b); ks=(t[nx&kn&(t>=30)]-30).astype(np.int64)*N+g['i'][nx&kn&(t>=30)]; f=np.isin(key,ks); S(f'placebo next moved 30, {a}-{b}',plc(m&w&f&~anyR2,m&w&~f&~anyR2))
# (b) moved meetings
h=load('feat_fix.npz'); assert len(h['t'])==len(t); d=(h['nx']!=g['nx'])|(h['td']!=g['td']); print('liquid known holdout rows whose next/today flag changes with the moved-date fix',int((d&m).sum()))
f1=h['walk']('R2','2018-02-09','2026-11-10',U,pools=False)['y']; S('moved-date fix, event',h['event'](f1,r1,m&h['ev']))
wr=m&nx&~h['nx']&~h['td']; mi=m&h['nx']&~nx&~td
for n_,w in(('false next flag (package)',wr),('missed next flag (package)',mi)): print(n_,int(w.sum()),'mean resid vs R1 %+.3f'%np.nanmean(e[w]) if w.any() else '')

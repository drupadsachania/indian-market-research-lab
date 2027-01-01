"""M1 and M2 (spec section 8), own code, on already-seen data only."""
import _db, numpy as np
z=np.load('feat.npz'); S,t=z['S'],z['t']; D=np.datetime64; o=np.append(S[1:],D('2099-01-01'))[t]
w=(z['med']>=5e7)&np.isfinite(z['y'])&(S[t]>=D('2021-11-08')); X=z['X'][w]; y=z['y'][w]; t=t[w]; o=o[w]; k=np.isfinite(X).all(1); X,y,t,o=X[k],y[k],t[k],o[k]
tr=o<D('2024-07-01'); te=(o>=D('2024-07-01'))&(o<=D('2026-12-11')); one=np.ones(len(y))
def fit(c,a,b): A=np.column_stack([one,X[:,c]]); return A[b]@np.linalg.lstsq(A[a],y[a],rcond=None)[0]
for n,c in(('HAR',[0,1,2]),('13 inputs',list(range(13)))): p=fit(c,tr,te); print('M1',n,'rows',int(te.sum()),'R2 %.4f'%(1-np.mean((y[te]-p)**2)/np.mean((y[te]-y[tr].mean())**2)),'(own-mean R2 %.4f)'%(1-np.mean((y[te]-p)**2)/np.var(y[te])))
ts=np.unique(t[te]); e={}
for n,c in(('HAR',[0,1,2]),('13',list(range(13)))):
    r=np.full(len(y),np.nan)
    for b in range(0,len(ts),63): bl=ts[b:b+63]; q=te&(t>=bl[0])&(t<=bl[-1]); r[q]=fit(c,t+1<=bl[0],q)
    l=(y-r)[te]**2; u,ix=np.unique(t[te],return_inverse=True); e[n]=(np.bincount(ix,l)/np.bincount(ix)).mean()
print('M2 HAR loss above R1 by %.2f%% (spec 2.5%%)'%(100*(e['HAR']/e['13']-1)))

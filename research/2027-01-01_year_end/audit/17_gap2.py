import numpy as np
p=np.load('pkg_panel.npz'); z=np.load('mat.npz'); S,iid,T=z['S'],z['iid'],z['T']; so=S.astype('datetime64[D]').astype(int)+719163; f=np.load('feat.npz'); N=len(iid)
ix={k:n for n,k in enumerate(iid)}; pj=np.array([ix.get(k,-1) for k in p['iid']]); ps=np.searchsorted(so,p['so']); ok=np.isfinite(p['L_63'])&np.isfinite(p['y'])
mine=set((f['t'].astype(np.int64)*N+f['i'])[f['med']>=5e7].tolist()); k=ps.astype(np.int64)*N+pj; r=np.array([a and b not in mine for a,b in zip(ok,k.tolist())]); c=np.vstack([np.zeros((1,N)),np.cumsum(np.isfinite(T),0)])
n=(c[ps+1,pj]-c[np.maximum(ps-59,0),pj])[r]; print('package-only rows',r.sum(),'sessions traded in the last 60: quantiles',np.quantile(n,[0,.1,.25,.5,.75,.9,1]),'below 50:',int((n<50).sum()),'stocks',len(np.unique(pj[r])),'pj missing',int((pj<0).sum()))
yr=S[ps[r]].astype('datetime64[Y]').astype(int)+1970; print(dict(zip(*np.unique(yr,return_counts=True)))); e=p['y'][r]-p['y1'][r]; print('R1 mse on them (holdout)',np.nanmean(e**2))

"""Row-by-row comparison of the package's panel with mine: where the small gaps come from."""
import numpy as np
p=np.load('pkg_panel.npz'); z=np.load('feat.npz'); Y=np.load('yh.npz'); S,iid,t,i,X,y,F=[z[k] for k in('S','iid','t','i','X','y','F')]; fn=list(z['fn']); so=(S.astype('datetime64[D]').astype(int)+719163)
ix={k:n for n,k in enumerate(iid)}; pj=np.array([ix.get(k,-1) for k in p['iid']]); ps=np.searchsorted(so,p['so']); N=len(iid); pk=ps.astype(np.int64)*N+pj
u=z['med']>=5e7; mk=(t.astype(np.int64)*N+i)
cols=['L_1','L_5','L_21','L_63','fall','rise','V_anom','V_anom_lag1','mkt_L_1','mkt_L_5','mkt_L_21','mkt_fall','mkt_rise']
pv=np.column_stack([p[c] for c in cols]); pok=np.isfinite(pv).all(1)&np.isfinite(p['y']); mok=np.isfinite(X).all(1)&np.isfinite(y)&u
hi=so[-1]; lim=p['so'].max(); mok&=so[t]<=lim
a=set(pk[pok].tolist()); b=set(mk[mok].tolist()); print('usable rows package',len(a),'mine',len(b),'both',len(a&b),'package only',len(a-b),'mine only',len(b-a))
po=np.argsort(pk); pos=np.searchsorted(pk[po],mk); pos=np.minimum(pos,len(pk)-1); hit=(pk[po][pos]==mk)&mok&pok[po][pos]; q=po[pos]
only=np.array(sorted(a-b)); r=np.flatnonzero(np.isin(mk,only)); print('of package-only rows: in my 1cr list',len(r),'| of these below 5cr on session windows',int((~u[r]).sum()),'| input missing on session windows',int((~np.isfinite(X[r]).all(1)).sum()),'| not in my list at all (under 50 of the last 60 sessions)',len(only)-len(r))
print('common rows',int(hit.sum()))
for k,c in enumerate(cols): d=np.abs(X[hit,k]-pv[q[hit],k]); print(f'  {c:12s} share differing {100*np.mean(d>1e-6):.2f}%  max {d.max():.3f}')
d=np.abs(y[hit]-p['y'][q[hit]]); print('  target differing',int((d>1e-9).sum()))
kn=(z['state'][t]==0); pk_kn=p['state'][q]=='known'; print('calendar state differs on sessions',np.unique(S[t[hit&(kn!=pk_kn)]]))
both=hit&kn&pk_kn
for c in('results_next','results_today','results_prev','other_next','other_today','outcome','deal','capital','people_legal','query','routine'):
    m=F[:,fn.index(c)][both]; g=p[c][q[both]]>.5; print(f'  {c:14s} both {int((m&g).sum()):6d} mine only {int((m&~g).sum()):4d} package only {int((g&~m).sum()):4d}')
e=hit&np.isfinite(Y['R2'])&np.isfinite(p['y2'][q]); print('R2 forecast corr',np.corrcoef(Y['R2'][e],p['y2'][q[e]])[0,1],'mean abs diff',np.abs(Y['R2'][e]-p['y2'][q[e]]).mean())

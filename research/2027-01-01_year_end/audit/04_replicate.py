"""Independent walk-forward, pools and gates from spec sections 3-6. No package code."""
import numpy as np, json, sys
z=np.load('feat.npz'); S,t,i,X,y,med,state,anok,lock=[z[k] for k in ('S','t','i','X','y','med','state','anok','lock')]; TR,up=z['TR'],z['up']
fn=list(z['fn']); F=z['F']; f=lambda n:F[:,fn.index(n)]
D=np.datetime64; o=np.append(S[1:],D('2099-01-01'))[t]; xok=np.isfinite(X).all(1); ok=xok&np.isfinite(y); kn=state[t]==0; ano=anok[t]
LN2=np.log(2); nx,td,pv=f('results_next'),f('results_today'),f('results_prev'); ev=nx|td|pv
R2F=F[:,[fn.index(n) for n in('results_next','results_today','results_prev','other_next','other_today')]].astype(float)
R3F=F[:,[fn.index(n) for n in('outcome','deal','capital','people_legal','query')]].astype(float)
COL={'R0':X[:,:3],'NM':X[:,:8],'R1':X,'R2':np.hstack([X,R2F]),'R3':np.hstack([X,R2F,R3F])}
std=np.zeros(len(t))
def nw(x,L=10):
    x=np.asarray(x); n=len(x); e=x-x.mean(); g=e@e/n
    for l in range(1,L+1): g+=2*(1-l/(L+1))*(e[l:]@e[:-l])/n
    return x.mean(),np.sqrt(g/n)
def walk(layer,start,end,uni,step=63,pools=True,extra=None):
    """start/end are OUTCOME dates. Refit at the first session of each 63-session block."""
    use=ok&uni
    if layer in('R2','R3'): use&=kn
    if layer=='R3': use&=ano
    A=COL[layer] if extra is None else np.hstack([COL[layer],extra])
    win=ok&uni&(o>=D(start))&(o<=D(end)); ts=np.unique(t[win]); yh=np.full(len(t),np.nan); lo=yh.copy(); hi=yh.copy(); pd=yh.copy()
    As=np.column_stack([np.ones(len(t)),A])
    for b in range(0,len(ts),step):
        blk=ts[b:b+step]; t0=blk[0]
        tr=use&(t+1<=t0)                      # outcome session index t+1 already known at t0
        beta=np.linalg.lstsq(As[tr],y[tr],rcond=None)[0]
        p=use&(t>=t0)&(t<=blk[-1])&(o<=D(end)); yh[p]=As[p]@beta
        if not pools or b<125: continue
        past=np.isfinite(yh)&(t+1<=t0)&(t>=ts[0]); e=y-yh; q=yh-X[:,2]
        ut=np.unique(t[past]); ordn=past&(t>=ut[max(0,len(ut)-250)])&~(nx|td); evw=past&(t>=ut[max(0,len(ut)-500)])
        def cuts(m,k): return np.quantile(q[m],np.arange(1,k)/k)
        def fill(rows,err):
            if not rows.any(): return
            s=np.sort(err); a,c=np.quantile(s,[.1,.9]); lo[rows]=yh[rows]+a; hi[rows]=yh[rows]+c
            pd[rows]=1-np.searchsorted(s,X[rows,2]+LN2-yh[rows],side='left')/len(s)
        ce=cuts(ordn,10); bo=np.digitize(q,ce)
        rowsE={}
        if layer in('R2','R3'):
            both=evw&(nx|td)
            for nm,g in(('n',nx),('t',td&~nx)):
                m=evw&g; r=p&g
                if m.sum()>=150:
                    c3=cuts(m,3); bb=np.digitize(q,c3)
                    for k in range(3):
                        pool=m&(bb==k); fill(r&(bb==k),e[pool] if pool.sum()>=150 else e[m])
                elif both.sum()>=150: fill(r,e[both])
                else:
                    for k in range(10): fill(r&(bo==k),e[ordn&(bo==k)])
            rest=p&~(nx|td)
        else: rest=p
        for k in range(10): fill(rest&(bo==k),e[ordn&(bo==k)])
    return dict(y=yh,lo=lo,hi=hi,pd=pd)
def daily(a,b,m,yy=None,L=10):
    yy=y if yy is None else yy; m=m&np.isfinite(a)&np.isfinite(b)&np.isfinite(yy); u,ix=np.unique(t[m],return_inverse=True); n=np.bincount(ix)
    la=np.bincount(ix,(yy-a)[m]**2)/n; lb=np.bincount(ix,(yy-b)[m]**2)/n; mu,se=nw(lb-la,L); return dict(rows=int(m.sum()),sess=len(u),cut=100*(1-la.mean()/lb.mean()),t=mu/se)
def event(a,b,m,yy=None):
    yy=y if yy is None else yy; m=m&np.isfinite(a)&np.isfinite(b)&np.isfinite(yy); u,ix=np.unique(t[m],return_inverse=True); n=np.bincount(ix); ea=np.bincount(ix,(yy-a)[m]**2); eb=np.bincount(ix,(yy-b)[m]**2)
    G=[];c=[0,0,0]
    for k in range(len(u)):
        c=[c[0]+n[k],c[1]+ea[k],c[2]+eb[k]]
        if c[0]>=5: G.append(c); c=[0,0,0]
    if c[0]: G[-1]=[G[-1][k]+c[k] for k in range(3)]
    G=np.array(G,float); la,lb=G[:,1]/G[:,0],G[:,2]/G[:,0]; mu,se=nw(lb-la); return dict(rows=int(m.sum()),groups=len(G),cut=100*(1-la.mean()/lb.mean()),t=mu/se)
def qlike(a,b,m):
    fin=np.isfinite(a)&np.isfinite(b)&np.isfinite(y); nS=len(S)
    def bias(h):
        s=np.bincount(t[fin]+1,np.exp(2*(y-h)[fin]),minlength=nS+1); n=np.bincount(t[fin]+1,minlength=nS+1); cs,cn=np.cumsum(s),np.cumsum(n); return np.where(cn>=50,cs/np.maximum(cn,1),1.)
    def q(h): r=np.exp(2*(y-h))/bias(h)[t]; return r-np.log(r)-1
    d=(q(b)-q(a)); m=m&fin; u,ix=np.unique(t[m],return_inverse=True); mu,se=nw(np.bincount(ix,d[m])/np.bincount(ix)); return dict(diff=mu,t=mu/se)
def cal(w,m):
    m=m&np.isfinite(w['pd'])&np.isfinite(y); dbl=(y-X[:,2]>=LN2)[m]; yh=w['y'][m]; p=w['pd'][m]; top=p>=np.quantile(p,.9)
    r=dict(n=int(m.sum()),slope=np.polyfit(yh,y[m],1)[0],cov=100*np.mean((y[m]>=w['lo'][m])&(y[m]<=w['hi'][m])),top_ratio=dbl[top].mean()/p[top].mean(),lift=dbl[top].mean()/dbl.mean(),base=dbl.mean())
    for nme,g in(('next',nx),('today',td)):
        k=m&g; r['g4e_'+nme]=((y-X[:,2]>=LN2)[k].mean()/w['pd'][k].mean()) if k.sum() else None
    return r
def show(k,v): print(f'{k:34s}',{a:(round(float(b),4) if isinstance(b,(float,np.floating)) else b) for a,b in v.items()},flush=True)
if __name__=='__main__':
    out={}
    def rec(k,v): show(k,v); out[k]={a:(float(b) if b is not None else None) for a,b in v.items()}
    U=med>=5e7
    for nme,uu in(('5cr',U),('1cr',med>=1e7)):
        w={k:walk(k,'2018-02-09','2021-11-04',uu) for k in('R0','NM','R1')}; m=ok&uu&(o>=D('2018-02-09'))&(o<=D('2021-11-04'))
        rec(f'A {nme} R1 vs R0',daily(w['R1']['y'],w['R0']['y'],m)); rec(f'A {nme} nomkt vs R0',daily(w['NM']['y'],w['R0']['y'],m)); rec(f'A {nme} qlike',qlike(w['R1']['y'],w['R0']['y'],m)); rec(f'A {nme} cal',cal(w['R1'],m))
        if nme=='5cr':
            for Y in range(2018,2022): rec(f'A R1 vs R0 {Y}',daily(w['R1']['y'],w['R0']['y'],m&(o.astype('datetime64[Y]')==D(str(Y)))))
            rec('A true range',daily(w['R1']['y'],w['R0']['y'],m,TR)); dfr=w
            lk=uu&xok&lock&(o>=D('2018-02-09'))&(o<=D('2021-11-04')); print('locked rows',int(lk.sum()))
    W={k:walk(k,'2018-02-09','2026-11-10',U) for k in('R1','R2','R3')}
    m=ok&U&kn&(o>=D('2022-01-01'))&(o<=D('2026-11-10')); r1,r2,r3=W['R1'],W['R2'],W['R3']
    print('sessions',len(np.unique(t[m])),'next',int((m&nx).sum()),'today',int((m&td).sum()))
    rec('C R2 vs R1 event',event(r2['y'],r1['y'],m&ev)); us=np.unique(t[m]); mid=us[len(us)//2]
    rec('C half1',event(r2['y'],r1['y'],m&ev&(t<mid))); rec('C half2',event(r2['y'],r1['y'],m&ev&(t>=mid)))
    rec('C other',daily(r2['y'],r1['y'],m&~ev)); rec('C qlike event',qlike(np.where(m,r2['y'],np.nan),np.where(m,r1['y'],np.nan),m&ev)); rec('C cal R2',cal(r2,m)); rec('C event true range',event(r2['y'],r1['y'],m&ev,TR))
    for nm,g in(('next',nx),('today',td&~nx),('prev',pv&~nx&~td)): rec('C only '+nm,event(r2['y'],r1['y'],m&g))
    for Y in range(2022,2027): rec(f'C event {Y}',event(r2['y'],r1['y'],m&ev&(o.astype('datetime64[Y]')==D(str(Y)))))
    fl=(R3F>0).any(1); m3=m&ano; rec('C R3 vs R2 flagged',event(r3['y'],r2['y'],m3&fl)); rec('C R3 other',daily(r3['y'],r2['y'],m3&~fl))
    print('--- raw uplift of y over the R1 forecast, holdout'); e=y-r1['y']; base=m&~ev&~(R2F>0).any(1)
    for nm,g in(('next',nx),('today',td),('prev',pv),('any results',ev),('no flag',base)):
        k=m&g&np.isfinite(e); ub=np.bincount(t[base],e[base],minlength=len(S))/np.maximum(np.bincount(t[base],minlength=len(S)),1); ex=e-ub[t]
        mse1=np.mean(e[k]**2); bias2=ex[k].mean()**2; print(f'{nm:12s} n {k.sum():7d} mean resid {e[k].mean():+.4f} (range {100*(np.exp(e[k].mean())-1):+.1f}%) excess vs same-day unflagged {ex[k].mean():+.4f} R1 mse {mse1:.4f} sd {e[k].std():.3f}; mean shift alone would cut loss {100*bias2/mse1:.1f}%')
    np.savez('yh.npz',**{k:W[k]['y'] for k in W},pd2=W['R2']['pd']); json.dump(out,open('replication.json','w'),indent=1)

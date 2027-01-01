"""Independent feature panel. Session-aligned windows (a gap in trading counts as a missing session)."""
import numpy as np, re, time, sys
from _db import con
t0=time.time()
z=np.load('mat.npz'); S,iid=z['S'],z['iid']; nS,nI=len(S),len(iid)
H,Lo,C,T,ok,R,B=[z[k] for k in ('H','L','C','T','ok','R','B')]; mh,ml,mr=z['mh'],z['ml'],z['mr']
def rmean(x,w,mn):
    x=x.reshape(nS,-1); g=np.isfinite(x); v=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(np.where(g,x,0),0)]); n=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(g,0)])
    a=np.maximum(np.arange(nS)+1-w,0); b=np.arange(nS)+1; s=v[b]-v[a]; k=n[b]-n[a]
    with np.errstate(all='ignore'): return np.where(k>=mn,s/k,np.nan)
with np.errstate(all='ignore'):
    L=np.log(np.log(np.maximum(H/Lo,1.002))); R=np.where(np.abs(R)<.6,R,np.nan); V=np.where(T>0,np.log(T),np.nan)
    L5,L21,L63=rmean(L,5,3),rmean(L,21,15),rmean(L,63,45); zz=np.clip(R/np.exp(L21),-4,4)
    va=np.clip(V-rmean(V,21,15),-3,3); val=np.vstack([np.full((1,nI),np.nan),va[:-1]])
    M=np.log(np.log(np.maximum(mh/ml,1.002))); mr=np.where(np.abs(mr)<.6,mr,np.nan); M5,M21=rmean(M,5,4)[:,0],rmean(M,21,16)[:,0]; mz=np.clip(mr/np.exp(M21),-4,4)
med=np.full((nS,nI),np.nan)
for j0 in range(0,nI,400):
    w=np.lib.stride_tricks.sliding_window_view(np.vstack([np.full((59,min(400,nI-j0)),np.nan),T[:,j0:j0+400]]).astype(np.float32),60,axis=0)
    w=np.sort(w,axis=2); n=np.isfinite(w).sum(2); lo=np.maximum((n-1)//2,0); hi=np.minimum(n//2,59)
    m=(np.take_along_axis(w,lo[...,None],2)+np.take_along_axis(w,hi[...,None],2))[...,0]/2
    med[:,j0:j0+400]=np.where(n>=50,m,np.nan)
print('med',time.time()-t0)
with np.errstate(all='ignore'):
    nx=lambda a: np.vstack([a[1:],np.full((1,nI),np.nan)])
    hn,ln=nx(H),nx(Lo); lock=hn<=1.0005*ln; Y=np.where(hn>1.0005*ln,np.log(np.log(hn/ln)),np.nan)
    bn=nx(B); TR=np.log(np.log(np.maximum(hn,bn)/np.minimum(ln,bn))); RN=nx(R)
elig1=ok&(C>=20)&(med>=1e7)
t,i=np.nonzero(elig1)
mk=lambda a:a[t]
X=np.column_stack([L[t,i],L5[t,i],L21[t,i],L63[t,i],np.maximum(-zz,0)[t,i],np.maximum(zz,0)[t,i],va[t,i],val[t,i],M[t],M5[t],M21[t],np.maximum(-mz,0)[t],np.maximum(mz,0)[t]])
# ---- calendar, from notices, symbol mapped on the file date
c=con(); d2i=lambda d:int(np.searchsorted(S,np.datetime64(d)))  # first session >= d
iix={k:n for n,k in enumerate(iid)}
pri="case e.series when 'EQ' then 0 when 'BE' then 1 when 'BZ' then 2 else 3 end"
rows=c.execute(f"""select m.file_date,m.meeting_date,m.symbol,arg_min(e.instrument_id,{pri}),m.purpose_text from board_meetings m
  join cm_bar_extras e on e.obs_date=m.file_date and e.symbol=m.symbol where m.file_date<m.meeting_date group by all""").fetchall() if False else c.execute(f"""
  with map as (select obs_date,symbol,arg_min(instrument_id,{pri}) k from cm_bar_extras e group by 1,2)
  select m.file_date,m.meeting_date,map.k,m.purpose_text from board_meetings m join map on map.obs_date=m.file_date and map.symbol=m.symbol order by 1""").fetchall()
import datetime as _d
_in=re.compile(r':\s*(\d{1,2}-[A-Za-z]{3}-\d{4})\s*:')
def _fx(f,m,k,p):
    g=_in.search(p)
    if g:
        try: m=_d.datetime.strptime(g.group(1).title(),'%d-%b-%Y').date()
        except ValueError: pass
    return f,m,k,p
rows=[r for r in (_fx(*r) for r in rows) if r[0]<r[1]]
mv=re.compile(r're-?\s?scheduled|postponed|cancel|revised',re.I)
by={}
for f,m,k,p in rows:
    if k in iix: by.setdefault(k,[]).append((f,m,'result' in p.lower(),p))
F={n:np.zeros((nS,nI),bool) for n in ('results_next','results_today','results_prev','other_next','other_today')}
nmove=0
for k,ev in by.items():
    j=iix[k]; spans=[]  # [meeting, results, first known session idx, dropped-from idx]
    for f in sorted({e[0] for e in ev}):
        day=[e for e in ev if e[0]==f]; fi=d2i(f)
        if any(mv.search(e[3]) for e in day):
            nmove+=1
            for s in spans:
                if s[0]>=f and s[3]>fi: s[3]=fi
        for e in day:
            if 'cancel' in e[3].lower(): continue
            spans.append([e[1],e[2],fi,10**9])
    for m,res,a,b in spans:
        mi=d2i(m)   # session of meeting, or first session after it
        on = mi<nS and S[mi]==np.datetime64(m)
        q=mi-1      # meeting in (t,t+1]
        if 0<=q<nS and a<=q<b: F['results_next' if res else 'other_next'][q,j]=True
        if on:
            if a<=mi<b and a<mi+0: F['results_today' if res else 'other_today'][mi,j]=True
            if res and mi+1<nS and a<=mi+1<b: F['results_prev'][mi+1,j]=True
print('moves',nmove)
st={m:{np.datetime64(d):s for d,s in c.execute("select file_date,status from pr_file_status where member=?",[m]).fetchall()} for m in ('an','bm')}
bad=np.array([st['bm'].get(d,'missing') in('empty','missing') for d in S]); cb=np.r_[0,np.cumsum(bad)]; n17=np.array([cb[a+1]-cb[max(0,a-16)] for a in range(nS)])
state=np.where(n17==0,0,np.where(n17<=4,1,2)); anok=np.array([st['an'].get(d)=='loaded' for d in S])
G={'outcome':['results','board_outcome','press_release'],'deal':['acquisition','order_win','merger','capacity'],'capital':['fund_raising','allotment','buyback','bonus_split','dividend'],'people_legal':['management_change','litigation','material_issue','credit_rating'],'query':['exchange_clarification'],'routine':None}
an=c.execute(f"""with map as (select obs_date,symbol,arg_min(instrument_id,{pri}) k from cm_bar_extras e group by 1,2)
  select distinct a.file_date,map.k,a.subcategory,a.is_routine from pr_announcements a join map on map.obs_date=a.file_date and map.symbol=a.symbol""").fetchall()
for g in G: F[g]=np.zeros((nS,nI),bool)
s2g={s:g for g,v in G.items() if v for s in v}; six={d.item():n for n,d in enumerate(S)}
for d,k,s,r in an:
    if k in iix and d in six:
        g='routine' if r else s2g.get(s)
        if g: F[g][six[d],iix[k]]=True
F['outcome']&=~F['results_today']
np.savez('feat_fix.npz',S=S,iid=iid,t=t,i=i,X=X,y=Y[t,i],lock=lock[t,i],traded=np.isfinite(hn[t,i]),TR=TR[t,i],up=RN[t,i],med=med[t,i],state=state,anok=anok,fn=np.array(list(F)),F=np.column_stack([F[n][t,i] for n in F]))
u5=med[t,i]>=5e7; kn=state[t]==0
yr=S[t].astype('datetime64[Y]').astype(int)+1970; print('median universe',{y:int(np.median(np.bincount(t[(yr==y)&u5])[np.unique(t[(yr==y)&u5])])) for y in (2016,2022,2026)})
o=np.append(S[1:],np.datetime64('2099-01-01'))[t]; rn=F['results_next'][t,i]
for a,b in (('2018-02-09','2021-12-31'),('2022-01-01','2026-11-10')):
    w=(o>=np.datetime64(a))&(o<=np.datetime64(b)); ss=np.unique(t[w]); print(a,'sessions',len(ss),'known/partial/unknown',[int((state[ss]==k).sum()) for k in range(3)],'results_next',int((w&u5&rn).sum()),'known',int((w&u5&rn&kn).sum()))
print('full-window results_next 2015-2021',int((u5&rn&(o<np.datetime64('2022-01-01'))).sum()),'empty/missing bm',int(bad.sum()),'pre-2022',int(bad[S<np.datetime64('2022-01-01')].sum()),time.time()-t0)

"""Independent extraction from base tables into session x instrument matrices (spec section 1, 3.2)."""
import numpy as np, time
from _db import con
c=con(); t0=time.time()
S=[r[0] for r in c.execute("select distinct obs_date from price_bars where instrument_id like 'NSE:EQ:%' and isodow(obs_date)<=5 order by 1").fetchall()]
si={d:i for i,d in enumerate(S)}
c.execute("create temp table ses as select obs_date d, (row_number() over(order by obs_date)-1)::int i from (select distinct obs_date from price_bars where instrument_id like 'NSE:EQ:%' and isodow(obs_date)<=5)")
c.execute("""create temp table ins as select instrument_id, (row_number() over(order by instrument_id)-1)::int j from
 (select distinct b.instrument_id from price_bars b join cm_bar_extras e using(instrument_id,obs_date,source_id)
  where e.series='EQ' and e.isin like 'INE%' and b.turnover>=1e7)""")
iid=[r[0] for r in c.execute("select instrument_id from ins order by j").fetchall()]
nS,nI=len(S),len(iid); print(nS,nI)
r=c.execute("""select s.i,n.j,b.high,b.low,b.close,b.turnover,(e.series='EQ' and e.isin like 'INE%') as ok
 from price_bars b join cm_bar_extras e using(instrument_id,obs_date,source_id) join ses s on s.d=b.obs_date join ins n using(instrument_id)
 where not (b.obs_date='2024-07-05' and b.source_id='nse_cm_bhavcopy_legacy' and exists(select 1 from price_bars x where x.instrument_id=b.instrument_id and x.obs_date=b.obs_date and x.source_id='nse_cm_bhavcopy'))""").fetchnumpy()
i,j=r['i'],r['j']; assert len(np.unique(i.astype(np.int64)*nI+j))==len(i)
def M(v):
    a=np.full((nS,nI),np.nan); a[i,j]=np.ma.filled(v.astype(float),np.nan); return a
H,Lo,C,T=M(r['high']),M(r['low']),M(r['close']),M(r['turnover'])
ok=np.zeros((nS,nI),bool); ok[i,j]=r['ok']
q=c.execute("""select s.i,n.j,max(r.ret_log) v,max(r.base_close) bc from returns_daily r join ses s on s.d=r.obs_date join ins n using(instrument_id)
 where r.quality='validated' and not (r.obs_date='2024-07-05' and r.source_id='nse_cm_bhavcopy_legacy' ) group by 1,2""").fetchnumpy()
R=np.full((nS,nI),np.nan); R[q['i'],q['j']]=np.ma.filled(q['v'],np.nan)
B=np.full((nS,nI),np.nan); B[q['i'],q['j']]=np.ma.filled(q['bc'],np.nan)
m=c.execute("""select s.i, b.high h,b.low l,r.ret_log v from price_bars b join ses s on s.d=b.obs_date left join returns_daily r on r.instrument_id=b.instrument_id and r.obs_date=b.obs_date and r.quality='validated'
 where b.instrument_id='NSE_IDX:NIFTY_500'""").fetchnumpy()
mh,ml,mr=[np.full(nS,np.nan) for _ in range(3)]; mh[m['i']]=m['h']; ml[m['i']]=m['l']; mr[m['i']]=np.ma.filled(m['v'],np.nan)
np.savez('mat.npz',S=np.array(S,dtype='datetime64[D]'),iid=np.array(iid),H=H,L=Lo,C=C,T=T,ok=ok,R=R,B=B,mh=mh,ml=ml,mr=mr)
print('bars',len(i),time.time()-t0)

"""L1 on the package's own code and the real data: physically cut every table after t, rebuild, compare with the full build at t."""
import numpy as np, time, datetime as dt
from _db import con
from imrl.roughness import features as Fe
COLS=Fe.R1_COLS+Fe.R2_BASE_COLS+Fe.R3_FLAG_COLS+('routine','log_tv_std','calendar_state','an_loaded','r1_valid')
c0=con(); ses=[r[0] for r in c0.execute("select distinct obs_date from price_bars where instrument_id='NSE_IDX:NIFTY_50' and isodow(obs_date)<=5 order by 1").fetchall()]
rg=np.random.default_rng(20270101); pick=sorted(rg.choice(np.arange(80,len(ses)-2),9,replace=False))
# one of them a heavy results evening
days=[ses[k] for k in pick]+[dt.date(2024,8,12)]; c0.close()
tot={}
for d in sorted(days):
    t0=time.time(); c=con(); full=Fe.build_panel(c,start_date=d,end_date=d); c.close()
    c=con()
    for tb,col in (('price_bars','obs_date'),('cm_bar_extras','obs_date'),('returns_daily','obs_date'),('board_meetings','file_date'),('pr_announcements','file_date'),('pr_file_status','file_date')):
        c.execute(f"create temp view {tb} as select * from frozen.main.{tb} where {col}<=DATE '{d}'")
    assert c.execute("select max(obs_date) from price_bars").fetchone()[0]==d and c.execute("select max(file_date) from board_meetings").fetchone()[0]<=d
    cut=Fe.build_panel(c,start_date=d,end_date=d); c.close()
    assert full['n']==cut['n'] and (full['instrument_id']==cut['instrument_id']).all()
    bad={}
    for k in COLS:
        a,b=full[k],cut[k]
        ne=(a!=b) if a.dtype==object or a.dtype==bool else ~(np.isclose(a,b,rtol=1e-9,atol=1e-9,equal_nan=True))
        if ne.any(): bad[k]=(int(ne.sum()),'full raised',int(np.sum(a[ne].astype(float)>0)) if a.dtype!=object else '', 'cut raised',int(np.sum(b[ne].astype(float)>0)) if a.dtype!=object else '')
    print(d,'rows',full['n'],'state',full['calendar_state'][0],'| full flags next',int(full['results_next'].sum()),'today',int(full['results_today'].sum()),'| cut next',int(cut['results_next'].sum()),'| DIFF',bad or 'none',f'{time.time()-t0:.0f}s',flush=True)

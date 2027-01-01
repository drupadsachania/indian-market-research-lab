"""Package code on the frozen DB, no ledger: (1) does the committed code give the reported numbers, (2) L2/L6 on real data, (3) V-b/V-c rule."""
import numpy as np, datetime as dt, json, time, pickle
from _db import con
from imrl.config import load_yaml
from imrl.roughness import features as Fe, model as M, evaluate as E, score as Sc
from pathlib import Path
cfg=load_yaml(Path('../../../config/roughness.yaml')); D=dt.date; t0=time.time()
def sh(k,v): print(k,json.dumps(v,default=str)[:900],f'[{time.time()-t0:.0f}s]',flush=True)
rep=json.load(open("C:/Users/Drupad/Quants Finance/indian-market-research-lab/storage/roughness/v1_validation_report.json"))
def cmp(a,b,p=''):
    """largest relative difference between two result trees"""
    w=(0,'')
    if isinstance(a,dict):
        for k in a:
            if k in b: w=max(w,cmp(a[k],b[k],p+'/'+str(k)))
    elif isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)): w=(abs(a-b)/max(1e-9,abs(b)),p)
    return w
c=con(); a1,a2=D(2018,2,9),D(2021,11,4)
pa=Fe.build_panel(c,max_data_date=a2,include_calendar=False); wa={k:M.run_walkforward(pa,k,score_start=a1,score_end=a2) for k in('R0','R1','R1_nomkt')}
ra=E._check_r1_gates(pa,wa['R1'],wa['R0'],wa['R1_nomkt'],cfg); sh('A',ra['mse_comparison']); sh('A largest rel diff to report',cmp(ra,rep['step_a']['R1']))
c1,c2=D(2022,1,1),D(2026,11,10); pc=Fe.build_panel(c,max_data_date=c2); kw=dict(score_start=c1,score_end=c2,pool_warmup_start=a1)
w1=M.run_walkforward(pc,'R1',**kw); w2=M.run_walkforward(pc,'R2',**kw); w3=M.run_walkforward(pc,'R3',**kw)
r2=E._evaluate_r2_on_panel(pc,w2,w1,cfg); r3=E._evaluate_r3_on_panel(pc,w3,w2,cfg); sh('C R2',r2['event_mse']); sh('C R2 rel diff',cmp(r2,rep['step_c']['R2'])); sh('C R3 rel diff',cmp(r3,rep['step_c']['R3'])); sh('G0',r2['g0_placebos'])
so=np.array([d.toordinal() for d in pc['session_date']]); no=np.array([0 if d is None else d.toordinal() for d in pc['next_session']])
np.savez('pkg_panel.npz',so=so,no=no,iid=pc['instrument_id'].astype(str),y=pc['y_next'],state=(pc['calendar_state'].astype(str)),y1=w1['y_hat'],y2=w2['y_hat'],**{k:pc[k] for k in Fe.R1_COLS+Fe.R2_BASE_COLS+Fe.R3_FLAG_COLS+('routine',)})
# L2/L6: scramble every outcome dated after the cut; anything made at or before the cut must not move
rg=np.random.default_rng(3)
for cut in (D(2019,3,14),D(2021,7,8),D(2023,5,17),D(2024,8,13),D(2026,2,5)):
    q=dict(pc); fut=no>cut.toordinal(); y=pc['y_next'].copy(); y[fut]=rg.normal(0,5,fut.sum()); q['y_next']=y
    for lay,w in(('R1',w1),('R2',w2),('R3',w3)):
        v=M.run_walkforward(q,lay,**kw); pre=so<=cut.toordinal(); post=~pre
        d={k:float(np.nanmax(np.abs(v[k][pre]-w[k][pre]),initial=0)) for k in('y_hat','p10','p90','p_double')}; nanp=int(np.sum(np.isfinite(v['y_hat'][pre])!=np.isfinite(w['y_hat'][pre])))
        sh(f'L2/L6 {cut} {lay} max change before cut',dict(**d,nan_pattern=nanp,after_cut_moved=bool(np.nanmax(np.abs(v['y_hat'][post]-w['y_hat'][post]))>.01)))

"""Run the package's live writer against a TEMP copy of its output table (the frozen DB stays read-only)."""
import datetime as dt,time
from pathlib import Path
from _db import con
from imrl.config import load_settings
from imrl.roughness import score as S
st=load_settings(Path('../../..').resolve()); c=con(); c.execute("create temp table roughness_forecasts (made_at_utc timestamp, session_date date, instrument_id varchar, layer varchar, model_version varchar, range_median double, times_normal double, range_p10 double, range_p90 double, p_double double, drivers varchar, calendar_state varchar, primary key(session_date,instrument_id,layer,model_version,made_at_utc))")
FROM='2025-02-15'   # about 425 sessions up to the test date, to keep memory small
for tb,col in (('price_bars','obs_date'),('cm_bar_extras','obs_date'),('returns_daily','obs_date'),('board_meetings','file_date'),('pr_announcements','file_date'),('pr_file_status','file_date')):
    c.execute(f"create temp view {tb} as select * from frozen.main.{tb} where {col}>=DATE '{FROM}'")
def q(s): return c.execute(s).fetchall()
d=dt.date(2026,11,4)
print('due next session by notices, all stocks:',q("select count(distinct instrument_id) from board_meetings where is_results and file_date<='2026-11-04' and file_date<meeting_date and meeting_date='2026-11-05'"))
for k in range(2):
    print(S.write_promoted_forecasts(st,c,as_of_date=d)); time.sleep(1.1)
print('copies per stock/layer after two runs:',q("select layer,count(*),count(distinct instrument_id),count(distinct made_at_utc),min(made_at_utc),min(session_date) from roughness_forecasts group by 1 order by 1"))
print('R2 rows with a next-session results driver:',q("select count(*) from roughness_forecasts where layer='R2' and drivers like '%results due tomorrow%'"),'with a today driver:',q("select count(*) from roughness_forecasts where layer='R2' and drivers like '%results meeting today%'"))
print('R2/R1 median ratio for stocks due 5 Nov:',q("with due as (select distinct instrument_id from board_meetings where is_results and file_date<='2026-11-04' and file_date<meeting_date and meeting_date='2026-11-05') select count(distinct a.instrument_id),median(a.range_median/b.range_median),median(a.p_double) from roughness_forecasts a join roughness_forecasts b using(instrument_id,made_at_utc) join due using(instrument_id) where a.layer='R2' and b.layer='R1'"))
print('realised / R2 forecast range for them:',q("with due as (select distinct instrument_id from board_meetings where is_results and file_date<='2026-11-04' and file_date<meeting_date and meeting_date='2026-11-05') select median(ln(p.high/p.low)/a.range_median),avg((ln(p.high/p.low)>=2*a.range_median/a.times_normal)::int),avg(a.p_double) from roughness_forecasts a join due using(instrument_id) join price_bars p on p.instrument_id=a.instrument_id and p.obs_date='2026-11-05' where a.layer='R2' and p.high>p.low"))
print('non-session as_of (25 Dec):',S.write_promoted_forecasts(st,c,as_of_date=dt.date(2026,12,25)))

from _db import con
c=con()
def q(s,*p):
    r=c.execute(s,list(p)); print('--',s[:150].replace('\n',' ')); print([d[0] for d in r.description])
    for x in r.fetchall()[:40]: print(x)
for t in ['price_bars','cm_bar_extras','returns_daily','board_meetings','pr_announcements','pr_file_status','roughness_forecasts']:
    q(f"select count(*) from {t}"); print([(r[0],r[1]) for r in c.execute(f"describe {t}").fetchall()])
q("select source_id,min(obs_date),max(obs_date),count(*) from price_bars where instrument_id like 'NSE:EQ:%' group by 1")
q("select instrument_id,source_id,min(obs_date),max(obs_date),count(*),count(distinct obs_date) from price_bars where instrument_id in ('NSE_IDX:NIFTY_50','NSE_IDX:NIFTY_500') group by 1,2")
q("select quality,method_version,count(*) from returns_daily group by 1,2")
q("select member,status,count(*) from pr_file_status group by 1,2 order by 1,2")
q("select session_date,made_at_utc,layer,calendar_state,count(*),avg(range_median),count(p_double) from roughness_forecasts group by 1,2,3,4")
q("select max(file_date) from pr_file_status")
q("with b as (select distinct obs_date d from price_bars where instrument_id like 'NSE:EQ:%' and isodow(obs_date)<=5), n as (select distinct obs_date d from price_bars where instrument_id='NSE_IDX:NIFTY_50' and isodow(obs_date)<=5) select 'bhav not nifty',b.d from b left join n using(d) where n.d is null union all select 'nifty not bhav', n.d from n left join b using(d) where b.d is null")
q("with n as (select distinct obs_date d from price_bars where instrument_id='NSE_IDX:NIFTY_50' and isodow(obs_date)<=5) select s.file_date,isodow(s.file_date),s.status,s.rows from pr_file_status s left join n on n.d=s.file_date where s.member='bm' and n.d is null order by 1")
q("with n as (select distinct obs_date d from price_bars where instrument_id='NSE_IDX:NIFTY_50') select n.d from n left join (select * from pr_file_status where member='bm') s on n.d=s.file_date where s.file_date is null order by 1")
q("select count(*) filter(where instrument_id is null),count(*) from board_meetings")
q("select count(*) filter(where instrument_id is null),count(*) from pr_announcements")

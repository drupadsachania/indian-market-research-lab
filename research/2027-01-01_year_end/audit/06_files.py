"""PR file timing, notices outside the session loop, order of meetings, coverage."""
from _db import con
c=con()
def q(t,s):
    print('\n##',t); r=c.execute(s); print([d[0] for d in r.description]); [print(x) for x in r.fetchall()[:45]]
c.execute("create temp table n as select d,lead(d) over(order by d) nx from (select distinct obs_date d from price_bars where instrument_id='NSE_IDX:NIFTY_50' and isodow(obs_date)<=5)")
q('files whose own stamp is later than 09:00 on t+1, by status',"select member,status,count(*),min(file_date),max(file_date) from pr_file_status s join n on n.d=s.file_date where generated_at_ist>nx+interval 9 hour group by 1,2")
q('stamped later than 20:30 on t but used',"select member,status,file_date,nx,generated_at_ist from pr_file_status s join n on n.d=s.file_date where generated_at_ist>d+interval '20 hours 30 minutes' and status in('loaded','thin') and member<>'bh' order by 3")
q('last ones: nx null',"select * from pr_file_status s left join n on n.d=s.file_date where n.d is null and member='bm' order by file_date")
q('stamp earlier than 15:30 on t',"select member,count(*) from pr_file_status where generated_at_ist<file_date+interval '15 hours 30 minutes' group by 1")
q('examples early',"select file_date,member,generated_at_ist,status,rows from pr_file_status where generated_at_ist<file_date+interval '15 hours 30 minutes' and member<>'bh' order by 1 limit 30")
q('null stamp',"select * from pr_file_status where generated_at_ist is null or status='missing'")
q('stamp hour by year',"select year(file_date) y,quantile_cont(hour(generated_at_ist)+minute(generated_at_ist)/60,[.01,.5,.99,1.0]) from pr_file_status where member='bm' group by 1 order by 1")
q('meeting rows with file_date>=meeting_date (ignored)',"select count(*) filter(where file_date>=meeting_date),count(*) from board_meetings")
q('filings in an-file t whose text carries a later date? n/a; thin/empty an by year',"select year(file_date),status,count(*) from pr_file_status where member='an' and status<>'loaded' group by 1,2 order by 1,2")
q('empty an bytes',"select file_date,bytes,rows from pr_file_status where member='an' and status='empty' order by bytes desc limit 12")
q('spec thin rule on all non-missing an files',"with w as (select *,median(bytes) over(order by file_date rows between 250 preceding and 1 preceding) m,count(*) over(order by file_date rows between 250 preceding and 1 preceding) k from pr_file_status where member='an' and status<>'missing') select count(*) filter(where bytes<.35*m) all_thin,count(*) filter(where bytes<.35*m and status='empty') of_which_empty,count(*) filter(where bytes<.35*m and status='loaded') labelled_loaded,count(*) filter(where status='empty' and bytes>=.35*m) empty_not_small from w")
q('spec thin, excluding empties and with good bm',"with w as (select *,median(bytes) over(order by file_date rows between 250 preceding and 1 preceding) m from pr_file_status where member='an' and status<>'missing') select count(*),count(*) filter(where b.status='loaded') good_bm from w join pr_file_status b on b.file_date=w.file_date and b.member='bm' where w.bytes<.35*m")
q('notices in files on non-weekday-session dates (never read by the package loop)',"select m.file_date,count(*),count(*) filter(where is_results) from board_meetings m left join n on n.d=m.file_date where n.d is null and m.file_date<m.meeting_date group by 1 order by 1")
q('weekday bhavcopy sessions with no Nifty50 row',"select distinct obs_date from price_bars where instrument_id like 'NSE:EQ:%' and isodow(obs_date)<=5 and obs_date not in(select d from n) order by 1")
q('sessions Dec 2026 on',"select * from n where d>='2026-12-15'")
q('live rows',"select layer,count(*),sum((drivers like '%results due tomorrow%')::int) nxt,sum((drivers like '%results meeting today%')::int) tod,max(p_double),min(range_p10) from roughness_forecasts group by 1")

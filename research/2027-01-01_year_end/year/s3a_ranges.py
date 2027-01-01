"""Stock-day range table per block of years -> scratchpad (kept under a minute each)."""
import sys
from common import *
c = con()
for y in map(int, sys.argv[1:]):
    a, b = (dt.date(y - 1, 7, 15) if y > 2016 else dt.date(2015, 11, 2)), dt.date(y, 12, 31)
    c.execute(f"""COPY (WITH b AS (SELECT e.isin, e.symbol, e.obs_date d, b.close, b.turnover tv, CASE WHEN b.high>=b.low AND b.low>0 THEN ln(b.high/b.low) END r, b.high<=1.0005*b.low locked
       FROM cm_bar_extras e JOIN price_bars b USING(instrument_id,obs_date,source_id)
       WHERE e.series='EQ' AND e.isin LIKE 'INE%' AND b.close>0 AND (e.source_id='nse_cm_bhavcopy' OR e.obs_date<DATE '2024-07-05') AND dayofweek(e.obs_date) NOT IN (0,6)
         AND e.obs_date BETWEEN DATE '{a}' AND DATE '{b}'),
     s AS (SELECT *, median(tv) OVER (PARTITION BY isin ORDER BY d ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) mt, count(*) OVER (PARTITION BY isin ORDER BY d ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) nt,
       median(r) OVER (PARTITION BY isin ORDER BY d ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING) norm, count(r) OVER (PARTITION BY isin ORDER BY d ROWS BETWEEN 60 PRECEDING AND 1 PRECEDING) nn FROM b)
     SELECT isin,symbol,d,r,norm,locked FROM s WHERE d>=DATE '{y}-01-01' AND close>=20 AND mt>=5e7 AND nt>=50 AND nn>=50 AND norm>0 AND r IS NOT NULL) TO '{TMP}/rng_{y}.parquet' (FORMAT parquet)""")
    print(y, c.execute(f"SELECT count(*), count(DISTINCT d), count(DISTINCT isin), median(r), avg((r>=2*norm)::int) FROM '{TMP}/rng_{y}.parquet'").fetchone(), flush=True)

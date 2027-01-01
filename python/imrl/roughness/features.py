"""Feature & target panel builder for Roughness Forecaster v1 (spec v1.1 §1, §3.2)."""
from __future__ import annotations

from datetime import date
from typing import Any

import duckdb
import numpy as np

from imrl.roughness import calendar as cal

R0_COLS: tuple[str, ...] = ("L_1", "L_5", "L_21")
R1_NOMKT_COLS: tuple[str, ...] = (
    "L_1",
    "L_5",
    "L_21",
    "L_63",
    "fall",
    "rise",
    "V_anom",
    "V_anom_lag1",
)
R1_COLS: tuple[str, ...] = R1_NOMKT_COLS + (
    "mkt_L_1",
    "mkt_L_5",
    "mkt_L_21",
    "mkt_fall",
    "mkt_rise",
)
R2_BASE_COLS: tuple[str, ...] = ("results_next", "results_today", "results_prev", "other_next", "other_today")
R2_VB_COLS: tuple[str, ...] = ("vb_next", "vb_today", "vb_prev")
R2_VC_COLS: tuple[str, ...] = ("vc_next", "vc_today", "vc_prev")
R3_FLAG_COLS: tuple[str, ...] = ("outcome", "deal", "capital", "people_legal", "query")


def build_panel(
    con: duckdb.DuckDBPyConnection,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    max_data_date: date | None = None,
    min_turnover: float = 5e7,
    include_calendar: bool = True,
    next_session: date | None = None,
) -> dict[str, Any]:
    """Build point-in-time panel of universe-eligible stock-sessions (strictly <= max_data_date).

    `next_session`: scheduled date of the session after the last loaded one (live use). Only calendar flags use it."""
    max_sql = "AND obs_date <= ?" if max_data_date is not None else ""
    params_dt = [max_data_date] if max_data_date is not None else []

    sessions = [
        r[0]
        for r in con.execute(
            f"""SELECT DISTINCT obs_date FROM price_bars
                WHERE instrument_id = 'NSE_IDX:NIFTY_50' AND isodow(obs_date) <= 5 {max_sql}
                ORDER BY 1""",
            params_dt,
        ).fetchall()
    ]
    if len(sessions) < 2:
        return {"n": 0, "sessions": sessions}
    if next_session is not None and next_session <= sessions[-1]:
        raise ValueError(f"next_session {next_session} is not after the last loaded session {sessions[-1]}")

    con.execute("CREATE OR REPLACE TEMP TABLE _r_sess (session_date DATE, next_session DATE)")
    con.executemany(
        "INSERT INTO _r_sess VALUES (?, ?)",
        [(sessions[i], sessions[i + 1]) for i in range(len(sessions) - 1)] + [(sessions[-1], None)],
    )

    # Deduplicated equity bars + extras (handles 2024-07-05 UDiFF/legacy overlap)
    pb_filter = "AND p.obs_date <= ?" if max_data_date is not None else ""
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _eq_bars AS
            WITH pb AS (
                SELECT p.instrument_id, p.obs_date, p.source_id, p.high, p.low, p.close, p.turnover,
                       ROW_NUMBER() OVER (
                           PARTITION BY p.instrument_id, p.obs_date
                           ORDER BY CASE p.source_id WHEN 'nse_cm_bhavcopy' THEN 0 ELSE 1 END
                       ) AS rn
                FROM price_bars p
                WHERE p.instrument_id LIKE 'NSE:EQ:%' AND isodow(p.obs_date) <= 5 {pb_filter}
            ),
            ex AS (
                SELECT e.instrument_id, e.obs_date, e.symbol, e.series, e.isin,
                       ROW_NUMBER() OVER (
                           PARTITION BY e.instrument_id, e.obs_date
                           ORDER BY CASE e.source_id WHEN 'nse_cm_bhavcopy' THEN 0 ELSE 1 END
                       ) AS rn
                FROM cm_bar_extras e
                WHERE e.instrument_id LIKE 'NSE:EQ:%' AND isodow(e.obs_date) <= 5 {pb_filter.replace('p.', 'e.')}
            )
            SELECT pb.instrument_id, pb.obs_date, pb.high, pb.low, pb.close, pb.turnover,
                   ex.symbol, ex.series, ex.isin
            FROM pb
            JOIN ex ON ex.instrument_id = pb.instrument_id AND ex.obs_date = pb.obs_date AND ex.rn = 1
            WHERE pb.rn = 1""",
        params_dt * 2,
    )

    ret_filter = "AND obs_date <= ?" if max_data_date is not None else ""
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _eq_ret AS
            SELECT instrument_id, obs_date, base_close, ret_log, quality
            FROM (
                SELECT instrument_id, obs_date, base_close, ret_log, quality,
                       ROW_NUMBER() OVER (
                           PARTITION BY instrument_id, obs_date
                           ORDER BY CASE source_id WHEN 'nse_cm_bhavcopy' THEN 0 ELSE 1 END
                       ) AS rn
                FROM returns_daily
                WHERE instrument_id LIKE 'NSE:EQ:%' AND isodow(obs_date) <= 5 {ret_filter}
            ) WHERE rn = 1""",
        params_dt,
    )

    # Nifty 500 market features (inputs 9-13)
    con.execute(
        f"""CREATE OR REPLACE TEMP TABLE _mkt_feat AS
            WITH m AS (
                SELECT p.obs_date,
                       CASE WHEN p.low > 0 AND p.high > 0 THEN ln(ln(GREATEST(p.high / p.low, 1.002))) ELSE NULL END AS m_l,
                       CASE WHEN r.quality = 'validated' AND abs(r.ret_log) < 0.6 THEN r.ret_log ELSE NULL END AS m_r
                FROM price_bars p
                LEFT JOIN returns_daily r ON r.instrument_id = p.instrument_id AND r.obs_date = p.obs_date
                WHERE p.instrument_id = 'NSE_IDX:NIFTY_500' AND isodow(p.obs_date) <= 5 {pb_filter}
            ),
            w AS (
                SELECT obs_date, m_l AS mkt_L_1,
                       CASE WHEN count(m_l) OVER (ORDER BY obs_date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) >= 4
                            THEN avg(m_l) OVER (ORDER BY obs_date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) END AS mkt_L_5,
                       CASE WHEN count(m_l) OVER (ORDER BY obs_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) >= 16
                            THEN avg(m_l) OVER (ORDER BY obs_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) END AS mkt_L_21,
                       m_r
                FROM m
            ),
            z AS (
                SELECT obs_date, mkt_L_1, mkt_L_5, mkt_L_21,
                       CASE WHEN m_r IS NOT NULL AND mkt_L_21 IS NOT NULL
                            THEN LEAST(GREATEST(m_r / exp(mkt_L_21), -4.0), 4.0) END AS mz
                FROM w
            )
            SELECT obs_date, mkt_L_1, mkt_L_5, mkt_L_21,
                   GREATEST(-mz, 0.0) AS mkt_fall,
                   GREATEST(mz, 0.0) AS mkt_rise
            FROM z""",
        params_dt,
    )

    date_bounds = []
    bound_sql = []
    if start_date is not None:
        bound_sql.append("f.obs_date >= ?")
        date_bounds.append(start_date)
    if end_date is not None:
        bound_sql.append("f.obs_date <= ?")
        date_bounds.append(end_date)
    where_bounds = ("AND " + " AND ".join(bound_sql)) if bound_sql else ""

    res = con.execute(
        f"""WITH stock_base AS (
                SELECT b.instrument_id, b.obs_date, b.symbol, b.series, b.isin, b.close, b.turnover,
                       CASE WHEN b.low > 0 AND b.high > 0 THEN ln(ln(GREATEST(b.high / b.low, 1.002))) ELSE NULL END AS l_in,
                       CASE WHEN b.turnover > 0 THEN ln(b.turnover) ELSE NULL END AS v_in,
                       CASE WHEN r.quality = 'validated' AND abs(r.ret_log) < 0.6 THEN r.ret_log ELSE NULL END AS r_in
                FROM _eq_bars b
                LEFT JOIN _eq_ret r ON r.instrument_id = b.instrument_id AND r.obs_date = b.obs_date
            ),
            w1 AS (
                SELECT *,
                       count(turnover) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) AS n60,
                       median(turnover) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) AS med60,
                       l_in AS L_1,
                       CASE WHEN count(l_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) >= 3
                            THEN avg(l_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) END AS L_5,
                       CASE WHEN count(l_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) >= 15
                            THEN avg(l_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) END AS L_21,
                       CASE WHEN count(l_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 62 PRECEDING AND CURRENT ROW) >= 45
                            THEN avg(l_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 62 PRECEDING AND CURRENT ROW) END AS L_63,
                       CASE WHEN v_in IS NOT NULL AND count(v_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW) >= 15
                            THEN LEAST(GREATEST(v_in - avg(v_in) OVER (PARTITION BY instrument_id ORDER BY obs_date ROWS BETWEEN 20 PRECEDING AND CURRENT ROW), -3.0), 3.0) END AS V_anom
                FROM stock_base
            ),
            w2 AS (
                SELECT *,
                       LAG(V_anom, 1) OVER (PARTITION BY instrument_id ORDER BY obs_date) AS V_anom_lag1,
                       CASE WHEN r_in IS NOT NULL AND L_21 IS NOT NULL
                            THEN LEAST(GREATEST(r_in / exp(L_21), -4.0), 4.0) END AS z_in
                FROM w1
            ),
            feat AS (
                SELECT w2.instrument_id, w2.obs_date, w2.symbol, w2.med60,
                       w2.L_1, w2.L_5, w2.L_21, w2.L_63,
                       GREATEST(-w2.z_in, 0.0) AS fall,
                       GREATEST(w2.z_in, 0.0) AS rise,
                       w2.V_anom, w2.V_anom_lag1,
                       m.mkt_L_1, m.mkt_L_5, m.mkt_L_21, m.mkt_fall, m.mkt_rise,
                       s.next_session
                FROM w2
                JOIN _r_sess s ON s.session_date = w2.obs_date
                JOIN _mkt_feat m ON m.obs_date = w2.obs_date
                WHERE w2.series = 'EQ' AND w2.isin LIKE 'INE%%'
                  AND w2.close >= 20.0 AND w2.n60 >= 50 AND w2.med60 >= ?
            )
            SELECT f.obs_date, f.next_session, f.instrument_id, f.symbol, ln(f.med60) AS log_med60,
                   f.L_1, f.L_5, f.L_21, f.L_63, f.fall, f.rise, f.V_anom, f.V_anom_lag1,
                   f.mkt_L_1, f.mkt_L_5, f.mkt_L_21, f.mkt_fall, f.mkt_rise,
                   CASE WHEN nb.low > 0 AND nb.high > 1.0005 * nb.low THEN ln(ln(nb.high / nb.low)) ELSE NULL END AS y_next,
                   CASE WHEN nb.low > 0 AND nb.high > 0 THEN (nb.high <= 1.0005 * nb.low) ELSE NULL END AS is_locked_next,
                   CASE WHEN nb.instrument_id IS NOT NULL THEN TRUE ELSE FALSE END AS traded_next,
                   CASE WHEN nr.quality = 'validated' AND nr.base_close > 0
                             AND GREATEST(nb.high, nr.base_close) > 1.0005 * LEAST(nb.low, nr.base_close)
                        THEN ln(ln(GREATEST(nb.high, nr.base_close) / LEAST(nb.low, nr.base_close))) ELSE NULL END AS tr_next,
                   CASE WHEN nr.quality = 'validated' AND nr.base_close > 0 AND nb.close IS NOT NULL
                        THEN (nb.close > nr.base_close) ELSE NULL END AS close_up_next
            FROM feat f
            LEFT JOIN _eq_bars nb ON nb.instrument_id = f.instrument_id AND nb.obs_date = f.next_session
            LEFT JOIN _eq_ret nr ON nr.instrument_id = f.instrument_id AND nr.obs_date = f.next_session
            WHERE 1=1 {where_bounds}
            ORDER BY f.obs_date, f.instrument_id""",
        [min_turnover, *date_bounds],
    )
    names = [d[0] for d in res.description]
    got = res.fetchnumpy()   # column arrays: a third of the memory of a million Python tuples
    cols_raw = [got.pop(nm) for nm in names]

    n = len(cols_raw[0])
    if n == 0:
        return {"n": 0, "sessions": sessions}

    def _dates(a: Any) -> np.ndarray:
        """Object array of `date` (None where missing), one shared object per distinct day."""
        days = np.ma.getdata(a).astype("datetime64[D]")
        u, inv = np.unique(days, return_inverse=True)
        out_d = u.astype(object)[inv]
        out_d[np.ma.getmaskarray(a) | np.isnat(days)] = None
        return out_d

    obs_dates = _dates(cols_raw[0])
    next_dates = _dates(cols_raw[1])
    iids = np.ma.getdata(cols_raw[2]).astype(object)
    syms = np.ma.getdata(cols_raw[3]).astype(object)
    log_med60 = np.ma.getdata(cols_raw[4]).astype(np.float64)

    # Cross-sectionally standardize log_med60 per session_date (for V-c)
    log_tv_std = np.zeros(n, dtype=np.float64)
    idx_start = 0
    while idx_start < n:
        d_cur = obs_dates[idx_start]
        idx_end = idx_start + 1
        while idx_end < n and obs_dates[idx_end] == d_cur:
            idx_end += 1
        sl = log_med60[idx_start:idx_end]
        sd = float(np.std(sl))
        log_tv_std[idx_start:idx_end] = (sl - float(np.mean(sl))) / sd if sd > 1e-12 else 0.0
        idx_start = idx_end

    def _farr(c_idx: int) -> np.ndarray:
        return np.ma.filled(np.ma.asarray(cols_raw[c_idx], dtype=np.float64), np.nan)

    def _barr(c_idx: int) -> np.ndarray:
        return np.ma.filled(np.ma.asarray(cols_raw[c_idx], dtype=bool), False)

    out: dict[str, Any] = {
        "n": n,
        "sessions": sessions,
        "session_date": obs_dates,
        "next_session": next_dates,
        "instrument_id": iids,
        "symbol": syms,
        "log_med60": log_med60,
        "log_tv_std": log_tv_std,
        "L_1": _farr(5),
        "L_5": _farr(6),
        "L_21": _farr(7),
        "L_63": _farr(8),
        "fall": _farr(9),
        "rise": _farr(10),
        "V_anom": _farr(11),
        "V_anom_lag1": _farr(12),
        "mkt_L_1": _farr(13),
        "mkt_L_5": _farr(14),
        "mkt_L_21": _farr(15),
        "mkt_fall": _farr(16),
        "mkt_rise": _farr(17),
        "y_next": _farr(18),
        "is_locked_next": _barr(19),
        "traded_next": _barr(20),
        "tr_next": _farr(21),
        "close_up_next": _barr(22),
        "has_close_up": ~np.ma.getmaskarray(cols_raw[22]),
    }

    r1_ok = np.ones(n, dtype=bool)
    for col in R1_COLS:
        r1_ok &= np.isfinite(out[col])
    out["r1_valid"] = r1_ok
    out["target_valid"] = r1_ok & np.isfinite(out["y_next"])

    # Attach calendar & R3 flags
    cal_state_arr = np.full(n, "unknown", dtype=object)
    an_ok_arr = np.zeros(n, dtype=bool)
    flag_cols = ("results_next", "results_today", "results_prev", "other_next", "other_today", *R3_FLAG_COLS, "routine")
    for fc in flag_cols:
        out[fc] = np.zeros(n, dtype=np.float64)

    if include_calendar:
        has_pr = con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'pr_file_status'"
        ).fetchone()[0] > 0
        if has_pr:
            cal_sess = [s for s in sessions if max_data_date is None or s <= max_data_date]
            states = cal.calendar_states(con, cal_sess)
            flags_map = cal.build_session_flags(con, cal_sess, max_date=max_data_date, next_session=next_session)
            an_status = dict(
                con.execute(
                    f"SELECT file_date, status FROM pr_file_status WHERE member = 'an' {max_sql.replace('obs_date', 'file_date')}",
                    params_dt,
                ).fetchall()
            )
            for i in range(n):
                d_i = obs_dates[i]
                cal_state_arr[i] = states.get(d_i, "unknown")
                an_ok_arr[i] = an_status.get(d_i) == "loaded"
                rec = flags_map.get((d_i, iids[i])) or flags_map.get((d_i, syms[i]))
                if rec:
                    for fc in flag_cols:
                        out[fc][i] = float(rec.get(fc, 0))

    out["calendar_state"] = cal_state_arr
    out["an_loaded"] = an_ok_arr
    return out

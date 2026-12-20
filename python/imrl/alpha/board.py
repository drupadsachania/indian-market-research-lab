"""Opportunity board and locked forward baskets.

Board: for each (universe, horizon) with at least one signal at the evidence levels in
config/alpha.yaml, rank today's universe by the mean cross-sectional percentile of those signals
(direction from the in-sample IC). Validated signals are used when any exist; otherwise weakened
signals, and the board is labelled as such. The board shows history, not a forecast for any one name.

Baskets: the board's top quintile (capped at board.max_names) is locked as an equal-weight basket:
written once with a SHA-256 and a read-only JSON copy before its entry session, then scored after
`horizon` sessions against the universe and Nifty 500, net of the cost estimate stored at lock time.
Entry = close of the first session dated after both the signal date and the creation date (IST), so
a basket can never be entered at a price known when it was made."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from datetime import date, timedelta

import numpy as np
from scipy import stats as sps

from imrl.alpha import costs, engine, signals
from imrl.alpha.panel import Panel
from imrl.config import utc_now

IST = timedelta(hours=5, minutes=30)


def _universe_now(p: Panel, t: int, ucfg: dict) -> np.ndarray:
    """Universe at the latest session (no t+1 yet): same filters as the backtest minus tradability at t+1."""
    ok = ~np.isnan(p.close[t]) & p.eq[t]
    if p.kind == "stocks":
        lo = max(0, t - 59)
        ok &= (~np.isnan(p.close[lo:t + 1])).sum(0) >= ucfg["min_traded_sessions_60"]
        ok &= p.close[t] >= ucfg["min_price_inr"]
        ok &= signals.median_turnover(p, t) >= ucfg["min_median_turnover_inr"]
    return ok


def build(con, cfg: engine.Config, run_id: str, panels: dict[str, Panel], out: dict) -> list[dict]:
    boards = []
    levels = cfg.board["include_status"]
    for u, p in panels.items():
        for hname in cfg.horizons:
            chosen = {}
            for lvl in levels:
                # Only signals whose out-of-sample mean NET excess is positive can drive a board (rule added
                # 2026-11-14: a weakened signal with negative net economics must not outrank a candidate).
                chosen = {sid: out["results"][(sid, uu, hh)] for (sid, uu, hh), (st, econ) in out["verdicts"].items()
                          if uu == u and hh == hname and st == lvl and econ.startswith("net_positive")}
                if chosen:
                    level = lvl
                    break
            if not chosen:
                continue
            t = len(p.dates) - 1
            ok = _universe_now(p, t, cfg.universes[u])
            pct = {}
            for sid, summ in chosen.items():
                s = signals.compute(sid, p, t)
                ok &= np.isfinite(s)
                direction = 1.0 if summ["in_sample"].leg == "top" else -1.0
                pct[sid] = direction * s
            idx = np.flatnonzero(ok)
            if len(idx) < cfg.quantiles * 2:
                continue
            P = {sid: (sps.rankdata(v[idx]) - 0.5) / len(idx) for sid, v in pct.items()}
            sids = sorted(P)
            mat = np.vstack([P[sid] for sid in sids])
            if len(sids) > 1:
                with np.errstate(divide="ignore", invalid="ignore"):
                    corr = np.corrcoef(mat)
                corr = np.where(np.isfinite(corr), corr, 0.0)
                np.fill_diagonal(corr, 1.0)
                w_raw = 1.0 / np.maximum(np.maximum(corr, 0.0).sum(axis=1), 1e-12)
                w = w_raw / w_raw.sum()
            else:
                w = np.ones(1, float)
            comp = (w[:, None] * mat).sum(axis=0)
            weights = {sid: round(float(wi), 3) for sid, wi in zip(sids, w)}
            order = np.argsort(-comp)
            n_top = max(1, len(idx) // cfg.quantiles)
            n_show = min(n_top, cfg.board["max_names"])
            vol = signals.daily_vol(p, t)
            adv = signals.median_turnover(p, t)
            rt = (np.full(len(p.ids), cfg.costs["index_round_trip"]) if u == "sectors"
                  else costs.round_trip(cfg.costs, vol, adv))
            mc = p.meta.get("mcap")
            rows = []
            for rank, j in enumerate(order[:n_show], 1):
                i = idx[j]
                rows.append({"rank": rank, "instrument_id": p.ids[i], "name": p.names[i], "composite": float(comp[j]),
                             "percentiles": {sid: round(float(P[sid][j]), 3) for sid in P},
                             "median_turnover": float(adv[i]) if np.isfinite(adv[i]) else None,
                             "daily_vol": float(vol[i]) if np.isfinite(vol[i]) else None,
                             "round_trip_cost": float(rt[i]) if np.isfinite(rt[i]) else None,
                             "market_cap": float(mc[t, i]) if mc is not None and np.isfinite(mc[t, i]) else None})
            con.executemany("INSERT INTO alpha_board VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            [[run_id, p.dates[t], u, hname, level, r["rank"], r["instrument_id"], r["name"], r["composite"],
                              json.dumps(r["percentiles"]), r["median_turnover"], r["daily_vol"], r["round_trip_cost"],
                              ",".join(sorted(chosen)), r["market_cap"]] for r in rows])
            oos = [chosen[sid]["out_of_sample"] for sid in sids]
            exp = float(np.sum(w * np.array([s.net for s in oos])))
            lo_vals = [s.net_pred_ci[0] if np.isfinite(s.net_pred_ci[0]) else s.net_ci[0] for s in oos]
            hi_vals = [s.net_pred_ci[1] if np.isfinite(s.net_pred_ci[1]) else s.net_ci[1] for s in oos]
            lo = float(np.sum(w * np.array(lo_vals)))
            hi = float(np.sum(w * np.array(hi_vals)))
            members = [r["instrument_id"] for r in rows]
            est_cost = float(np.nanmean([r["round_trip_cost"] for r in rows if r["round_trip_cost"] is not None]))
            boards.append({"universe": u, "horizon": hname, "h": cfg.horizons[hname], "level": level,
                           "as_of": p.dates[t], "signals": sids, "weights": weights, "rows": rows, "members": members,
                           "universe_members": [p.ids[i] for i in idx], "expected": exp, "ci": (lo, hi),
                           "est_cost": est_cost, "n_universe": len(idx)})
    return boards


def _canonical(rec: dict) -> str:
    return json.dumps({k: (v.isoformat() if isinstance(v, date) else v) for k, v in rec.items()},
                      sort_keys=True, ensure_ascii=False)


def lock(settings, con, boards: list[dict], now_utc=None) -> list[str]:
    """Lock one basket per board unless one already exists for that (signal date, universe, horizon)."""
    now = now_utc or utc_now()
    ids = []
    for b in boards:
        exists = con.execute("""SELECT count(*) FROM alpha_baskets WHERE signal_date = ? AND universe = ? AND horizon = ?
                                AND method_version = ?""", [b["as_of"], b["universe"], b["horizon"], engine.METHOD_VERSION]).fetchone()[0]
        if exists:
            continue
        rec = {"basket_id": uuid.uuid4().hex, "created_at_utc": now.isoformat(), "signal_date": b["as_of"],
               "universe": b["universe"], "horizon": b["horizon"], "horizon_sessions": b["h"],
               "evidence_level": b["level"], "signals_used": ",".join(b["signals"]), "members": b["members"],
               "universe_members": b["universe_members"], "expected_net_excess": b["expected"],
               "expected_ci_low": b["ci"][0], "expected_ci_high": b["ci"][1], "est_cost": b["est_cost"],
               "method_version": engine.METHOD_VERSION}
        text = _canonical(rec)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        path = settings.root / "storage" / "alpha_baskets" / f"{rec['basket_id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(path, stat.S_IREAD)
        con.execute("INSERT INTO alpha_baskets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [rec["basket_id"], now, b["as_of"], b["universe"], b["horizon"], b["h"], b["level"], rec["signals_used"],
                     json.dumps(b["members"]), json.dumps(b["universe_members"]), b["expected"], b["ci"][0], b["ci"][1],
                     b["est_cost"], engine.METHOD_VERSION, digest])
        ids.append(rec["basket_id"])
    return ids


def verify(settings, con) -> list[str]:
    """Basket ids whose stored hash no longer matches the JSON copy (empty list = intact)."""
    bad = []
    for bid, digest in con.execute("SELECT basket_id, content_sha256 FROM alpha_baskets").fetchall():
        path = settings.root / "storage" / "alpha_baskets" / f"{bid}.json"
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(bid)
    return bad


def score(con, panels: dict[str, Panel]) -> int:
    """Score every basket whose holding period has ended and that has no outcome yet."""
    n = 0
    rows = con.execute("""SELECT b.basket_id, b.created_at_utc, b.signal_date, b.universe, b.horizon_sessions, b.members,
                                 b.universe_members, b.est_cost, b.expected_ci_low, b.expected_ci_high, b.method_version
                          FROM alpha_baskets b
                          WHERE NOT EXISTS (SELECT 1 FROM alpha_basket_outcomes o WHERE o.basket_id = b.basket_id)""").fetchall()
    for bid, created, sig_date, u, h, members, umembers, est_cost, lo, hi, mver in rows:
        p = panels[u]
        created_ist = (created + IST).date()
        after = max(sig_date, created_ist)
        entry = next((k for k, d in enumerate(p.dates) if d > after), None)
        if entry is None or entry + h >= len(p.dates):
            continue
        col = {iid: j for j, iid in enumerate(p.ids)}

        def basket_ret(ids):
            js = [col[i] for i in json.loads(ids) if i in col]
            w = p.r[entry + 1:entry + 1 + h, js]
            return float(np.mean(np.expm1(np.nansum(w, 0)))), len(js)
        b_ret, nm = basket_ret(members)
        u_ret, _ = basket_ret(umembers)
        bench = float(np.expm1(np.nansum(p.bench[entry + 1:entry + 1 + h])))
        gross = b_ret - u_ret
        # Same convention as the backtest: a continuing investor pays round-trip cost on the share of the
        # basket replaced since the previous basket of this universe and horizon (a first basket pays in full).
        prev = con.execute("""SELECT members FROM alpha_baskets WHERE universe = ? AND horizon_sessions = ?
                              AND method_version = ? AND signal_date < ? ORDER BY signal_date DESC LIMIT 1""",
                           [u, h, mver, sig_date]).fetchone()
        turnover = costs.one_way_turnover(set(json.loads(prev[0])) if prev else set(), set(json.loads(members)))
        net = gross - turnover * (est_cost or 0.0)
        con.execute("INSERT INTO alpha_basket_outcomes VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    [bid, utc_now(), p.dates[entry], p.dates[entry + h], nm, b_ret, u_ret, bench, gross, net,
                     bool(lo is not None and hi is not None and lo <= net <= hi)])
        n += 1
    return n

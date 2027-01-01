"""news_items -> events + event_entities (machine interpretation, append-only per version).

Interpretation rules (extractor v2; v1 treated FinBERT 'neutral' on boilerplate official filings as a
neutral impact, which the first Claude review showed was wrong):
* category/sub/routine/entities: deterministic rules (events.rules, config/events.yaml).
* sentiment: local FinBERT on "title. summary" for non-routine items; routine filings are not scored.
* direction of potential impact: routine filings 'neutral'. Official filings (boilerplate text): the
  filing-type prior or phrase rule if one applies (confidence low: size unknown), else FinBERT only when
  it is positive/negative with probability >= direction_min (medium), else 'unclear' (low).
  Publisher/SEBI prose: FinBERT label when its probability >= direction_min, else 'unclear'.
  This is the TONE of the text, not a market forecast.
* interpretation_confidence: high = probability >= high_confidence_min AND a specific category rule
  (score >= 2) AND >= 1 entity; medium = probability >= direction_min AND (category or entity);
  low otherwise. Source reliability is stored separately (official | secondary).
* session_date: the first NSE session the item could affect: same day if published before 15:30 IST on a
  session day, else the next weekday that is not a listed holiday."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import duckdb

from imrl.config import load_yaml, utc_now
from imrl.events import rules as R
from imrl.events import sentiment as S

EXTRACTOR_VERSION = "v3"
IST = ZoneInfo("Asia/Kolkata")
CLOSE = time(15, 30)


def _holidays(settings) -> set[date]:
    """config/market_holidays.yaml `nse_equity` (weekday holidays of the covered years)."""
    cfg = load_yaml(settings.config_dir / "market_holidays.yaml") or {}
    return {d if isinstance(d, date) else date.fromisoformat(str(d)) for d in (cfg.get("nse_equity") or [])}


def session_for(ts_utc: datetime | None, precision: str, sessions: set[date], last_session: date | None,
                holidays: set[date]) -> date | None:
    if ts_utc is None:
        return None
    ist = ts_utc.replace(tzinfo=timezone.utc).astimezone(IST)
    d = ist.date()

    def is_session(x: date) -> bool:
        if last_session is not None and x <= last_session:
            return x in sessions
        return x.isoweekday() <= 5 and x not in holidays

    if precision == "second" and ist.time() < CLOSE and is_session(d):
        return d
    if precision != "second" and is_session(d):          # date-only items: assume the same session
        return d
    nxt = d + timedelta(days=1)
    for _ in range(10):
        if is_session(nxt):
            return nxt
        nxt += timedelta(days=1)
    return None


def _direction(cls: dict, ents: list, sent: dict | None, cfg: dict, *, title: str = "",
               summary: str | None = "") -> tuple[str, str]:
    if cls["routine"]:
        return "neutral", "medium"
    if cls.get("official_filing"):
        if cls.get("prior"):
            return cls["prior"], "low"
        if sent and sent["label"] != "neutral" and sent[sent["label"]] >= cfg["direction_min"]:
            return sent["label"], "medium"
        return "unclear", "low"
    if cls.get("category") in cfg.get("macro_categories", []):
        text = f"{title} {summary or ''}".lower()
        tone_rules = cfg.get("macro_tone_rules", {})
        neg_hit = any(p in text for p in tone_rules.get("negative", []))
        pos_hit = any(p in text for p in tone_rules.get("positive", []))
        if pos_hit and neg_hit:
            return "unclear", "low"
        if neg_hit:
            return "negative", "medium"
        if pos_hit:
            return "positive", "medium"
        if not sent:
            return "unclear", "low"
        p = sent[sent["label"]]
        if p >= max(cfg["direction_min"], 0.75):
            return sent["label"], "medium"
        return "unclear", "low"
    if not sent:
        return "unclear", "low"
    p = sent[sent["label"]]
    direction = sent["label"] if p >= cfg["direction_min"] else "unclear"
    specific = cls["score"] >= 2
    if p >= cfg["high_confidence_min"] and specific and ents:
        conf = "high"
    elif p >= cfg["direction_min"] and (specific or ents):
        conf = "medium"
    else:
        conf = "low"
    return direction, conf


def run(settings, con: duckdb.DuckDBPyConnection, limit: int | None = None) -> dict:
    rules = R.Rules.load(settings, con)
    todo = con.execute(f"""SELECT n.item_id, n.source_id, n.title, n.summary, n.link, n.published_at_utc,
                                  n.published_precision FROM news_items n
                           WHERE NOT EXISTS (SELECT 1 FROM events e WHERE e.item_id = n.item_id
                                             AND e.extractor_version = ?)
                           ORDER BY n.published_at_utc NULLS LAST {f'LIMIT {int(limit)}' if limit else ''}""",
                       [EXTRACTOR_VERSION]).fetchall()
    if not todo:
        return {"new_events": 0, "sentiment": "not needed"}
    cal = [d for (d,) in con.execute("SELECT obs_date FROM price_bars WHERE instrument_id = 'NSE_IDX:NIFTY_50'").fetchall()]
    sessions, last_session, hol = set(cal), (max(cal) if cal else None), _holidays(settings)
    parsed = []
    for item_id, src, title, summary, link, ts, prec in todo:
        cls = R.classify(src, title, summary, rules)
        ents = R.entities(src, title, summary, link, rules)
        parsed.append((item_id, src, title, summary, ts, prec, cls, ents))
    need = [i for i, p in enumerate(parsed) if not p[6]["routine"]]
    cached = {
        row[0]: (
            {"label": row[1], "positive": row[2], "negative": row[3], "neutral": row[4]},
            row[5],
        )
        for row in con.execute(
            """SELECT item_id, sentiment_label, sentiment_positive, sentiment_negative,
                      sentiment_neutral, sentiment_model
               FROM events
               WHERE sentiment_model LIKE 'ProsusAI/finbert%'
               QUALIFY row_number() OVER (PARTITION BY item_id ORDER BY created_at_utc DESC) = 1"""
        ).fetchall()
    } if need else {}
    scores, item_models, unscored = {}, {}, []
    for i in need:
        item_id = parsed[i][0]
        if item_id in cached:
            scores[i], item_models[i] = cached[item_id]
        else:
            unscored.append(i)
    model, model_desc = (S.load(settings, rules.sentiment["model"], int(settings.duckdb_threads))
                         if unscored else (None, "cached" if scores else "not needed"))
    if model is not None:
        texts = [f"{parsed[i][2]}. {parsed[i][3] or ''}"[:600] for i in unscored]
        for i, sc in zip(unscored, model.score(texts)):
            scores[i] = sc
            item_models[i] = model_desc
    ev_rows, ent_rows, now = [], [], utc_now()
    for k, (item_id, src, title, summary, ts, prec, cls, ents) in enumerate(parsed):
        sent = scores.get(k)
        direction, conf = _direction(cls, ents, sent, rules.sentiment, title=title, summary=summary)
        ev_date = ts.replace(tzinfo=timezone.utc).astimezone(IST).date() if ts else None
        evidence = [f"category: {cls['evidence']}"]
        if ents:
            evidence.append("entities: " + ", ".join(f"{e[1]} ({e[3]})" for e in ents[:12]))
        if sent:
            evidence.append(f"FinBERT +{sent['positive']:.2f} -{sent['negative']:.2f} 0:{sent['neutral']:.2f}")
        smodel = ("skipped: routine filing" if cls["routine"] else item_models.get(k, model_desc))
        ev_rows.append([item_id, EXTRACTOR_VERSION, cls["category"], cls["sub"], ev_date,
                        "announcement" if src in ("nse_announcements", "nse_financial_results", "bse_announcements") else "publication",
                        session_for(ts, prec, sessions, last_session, hol), src,
                        rules.reliability.get(src, "secondary"),
                        sent["label"] if sent else None, sent["positive"] if sent else None,
                        sent["negative"] if sent else None, sent["neutral"] if sent else None, smodel,
                        direction, conf, "; ".join(evidence), now])
        ent_rows += [[item_id, EXTRACTOR_VERSION, *e] for e in ents]
    con.execute("BEGIN")
    try:
        con.executemany(f"INSERT INTO events VALUES ({','.join('?' * 18)})", ev_rows)
        if ent_rows:
            con.executemany("INSERT INTO event_entities VALUES (?,?,?,?,?,?)", ent_rows)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {"new_events": len(ev_rows), "entities": len(ent_rows), "scored": len(scores),
            "cached": sum(1 for i in need if parsed[i][0] in cached), "sentiment": model_desc}

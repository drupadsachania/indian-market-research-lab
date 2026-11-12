"""Second-opinion review of machine interpretations by Claude Code, run as a local scheduled task
(user decision 2026-11-12: no paid API). The pipeline never calls a model service itself:

  1. `imrl review-export` writes storage/reviews/pending/<batch>.json: unreviewed, non-routine events
     (official filings with an identified company first), each with its machine interpretation, plus
     the allowed values and the exact output format.
  2. The scheduled Claude Code task reads that file, judges each item from its headline and summary
     only, and writes storage/reviews/pending/<batch>.review.json.
  3. `imrl review-import <file>` validates the file strictly (known batch, known items, allowed values,
     a rationale for every item) and appends rows to event_reviews. Events are never modified; the
     review file is archived read-only with its SHA-256.
The reviewer judges interpretation, not prices: it must not produce market statistics."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from pathlib import Path
from datetime import timezone
from zoneinfo import ZoneInfo

import duckdb

from imrl.config import utc_now
from imrl.events.extract import EXTRACTOR_VERSION

IST = ZoneInfo("Asia/Kolkata")
CATEGORIES = ["rbi_policy", "government_policy", "regulatory", "economic_release", "corporate_earnings",
              "corporate_announcement", "ipo", "global_economy", "geopolitics", "industry_specific", "technology",
              "market_commentary", "other"]
DIRECTIONS = ["positive", "negative", "neutral", "unclear"]
CONFIDENCE = ["low", "medium", "high"]
INSTRUCTIONS = (
    "For each item, judge the machine interpretation from the headline and summary ONLY (do not browse). "
    "category: the best single category. direction: the likely tone of the news for the named entities "
    "(positive | negative | neutral | unclear); this is not a price forecast. confidence: how clear the text "
    "is. agrees = true only if you agree with BOTH category and direction. rationale: one or two sentences "
    "citing words in the text. entities: list NSE symbols or entity ids only if the machine list is wrong, "
    "else null. Never invent facts, numbers or prices; if the text is ambiguous say 'unclear'.")


def _dirs(settings):
    base = settings.root / "storage" / "reviews"
    for d in ("pending", "imported"):
        (base / d).mkdir(parents=True, exist_ok=True)
    return base


def export(settings, con: duckdb.DuckDBPyConnection, limit: int = 120) -> tuple[str | None, int]:
    rows = con.execute("""
        SELECT e.item_id, n.source_id, e.source_reliability, n.title, n.summary, n.link, n.published_at_utc,
               e.category, e.subcategory, e.direction, e.sentiment_label, e.sentiment_positive,
               e.sentiment_negative, e.sentiment_neutral, e.interpretation_confidence, e.evidence,
               (SELECT list(x.entity_type || ':' || x.entity_id) FROM event_entities x
                 WHERE x.item_id = e.item_id AND x.extractor_version = e.extractor_version) AS ents
        FROM events e JOIN news_items n USING (item_id)
        WHERE e.extractor_version = ? AND coalesce(e.sentiment_model, '') NOT LIKE 'skipped%'
          AND NOT EXISTS (SELECT 1 FROM event_reviews r WHERE r.item_id = e.item_id AND r.extractor_version = e.extractor_version)
          AND NOT EXISTS (SELECT 1 FROM review_queue q WHERE q.item_id = e.item_id)
        ORDER BY -- materiality first: substantive filings, then publisher news naming an entity, then the rest
                 CASE WHEN e.subcategory IN ('results','order_win','acquisition','merger','buyback','dividend','bonus_split',
                                             'fund_raising','credit_rating','litigation','material_issue',
                                             'exchange_clarification') THEN 0
                      WHEN e.source_reliability = 'secondary' AND e.category NOT IN ('market_commentary', 'other')
                           AND EXISTS (SELECT 1 FROM event_entities y WHERE y.item_id = e.item_id) THEN 1
                      WHEN e.source_reliability = 'secondary' AND e.category NOT IN ('market_commentary', 'other') THEN 2
                      WHEN e.subcategory IN ('management_change','press_release','other') THEN 4
                      ELSE 3 END,
                 e.interpretation_confidence = 'low' DESC, n.published_at_utc DESC
        LIMIT ?""", [EXTRACTOR_VERSION, limit]).fetchall()
    if not rows:
        return None, 0
    batch = f"{utc_now():%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"
    items = []
    for (iid, src, rel, title, summ, link, ts, cat, sub, dirn, lab, pp, pn, p0, conf, ev, ents) in rows:
        items.append({"item_id": iid, "source": src, "source_reliability": rel, "title": title, "summary": summ,
                      "link": link,
                      "published_ist": ts.replace(tzinfo=timezone.utc).astimezone(IST).isoformat() if ts else None,
                      "machine": {"category": cat, "subcategory": sub, "direction": dirn, "confidence": conf,
                                  "entities": ents or [],
                                  "finbert": None if lab is None else {"label": lab, "positive": round(pp, 3),
                                                                        "negative": round(pn, 3), "neutral": round(p0, 3)},
                                  "evidence": ev}})
    out = _dirs(settings) / "pending" / f"{batch}.json"
    doc = {"batch_id": batch, "extractor_version": EXTRACTOR_VERSION, "created_at_utc": utc_now().isoformat(),
           "instructions": INSTRUCTIONS,
           "allowed": {"category": CATEGORIES, "direction": DIRECTIONS, "confidence": CONFIDENCE},
           "output_file": str(out.with_suffix(".review.json")),
           "output_format": {"batch_id": batch, "reviewer": "claude-code scheduled task (model name if known)",
                             "reviews": [{"item_id": "...", "agrees": True, "category": "...", "direction": "...",
                                          "confidence": "...", "entities": None, "rationale": "..."}]},
           "items": items}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    now = utc_now()
    con.executemany("INSERT INTO review_queue VALUES (?, ?, ?)", [[it["item_id"], batch, now] for it in items])
    return str(out), len(items)


class ReviewError(ValueError):
    pass


def import_file(settings, con: duckdb.DuckDBPyConnection, path: str) -> int:
    raw = Path(path).read_bytes()
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ReviewError(f"not valid JSON: {e}") from e
    batch = doc.get("batch_id")
    pending = _dirs(settings) / "pending" / f"{batch}.json"
    if not batch or not pending.exists():
        raise ReviewError(f"unknown batch {batch!r} (no {pending.name})")
    exported = {it["item_id"] for it in json.loads(pending.read_text(encoding="utf-8"))["items"]}
    reviewer = str(doc.get("reviewer") or "").strip()
    if not reviewer:
        raise ReviewError("reviewer is required")
    reviews = doc.get("reviews")
    if not isinstance(reviews, list) or not reviews:
        raise ReviewError("reviews must be a non-empty list")
    seen, rows, digest, now = set(), [], hashlib.sha256(raw).hexdigest(), utc_now()
    for i, r in enumerate(reviews):
        iid = r.get("item_id")
        where = f"review {i} ({iid})"
        if iid not in exported:
            raise ReviewError(f"{where}: item was not in batch {batch}")
        if iid in seen:
            raise ReviewError(f"{where}: duplicate item")
        seen.add(iid)
        if r.get("category") not in CATEGORIES:
            raise ReviewError(f"{where}: category {r.get('category')!r} not allowed")
        if r.get("direction") not in DIRECTIONS:
            raise ReviewError(f"{where}: direction {r.get('direction')!r} not allowed")
        if r.get("confidence") not in CONFIDENCE:
            raise ReviewError(f"{where}: confidence {r.get('confidence')!r} not allowed")
        if not isinstance(r.get("agrees"), bool):
            raise ReviewError(f"{where}: agrees must be true or false")
        if not str(r.get("rationale") or "").strip():
            raise ReviewError(f"{where}: rationale is required")
        ents = r.get("entities")
        if ents is not None and not (isinstance(ents, list) and all(isinstance(x, str) for x in ents)):
            raise ReviewError(f"{where}: entities must be null or a list of strings")
        rows.append([uuid.uuid4().hex, iid, EXTRACTOR_VERSION, batch, now, reviewer, r["agrees"], r["category"],
                     r["direction"], r["confidence"], None if ents is None else json.dumps(ents),
                     str(r["rationale"]).strip()[:1000], digest])
    con.executemany(f"INSERT INTO event_reviews VALUES ({','.join('?' * 13)})", rows)
    dest = _dirs(settings) / "imported" / f"{batch}.review.json"
    if not dest.exists():
        dest.write_bytes(raw)
        os.chmod(dest, stat.S_IREAD)
    if os.path.abspath(path) != os.path.abspath(dest):
        try:
            os.remove(path)
        except OSError:
            pass
    return len(rows)

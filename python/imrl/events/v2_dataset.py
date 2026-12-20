"""Read-only FinBERT-India-v2 dataset exporter (spec v1.1).

Exports `imrl_nlp_v2.parquet`, `holdout_manifest.json`, `export_report.json`, and
(when present) `prospective_gold.parquet` from `imrl.duckdb` using `read_only=True`.
Uses DuckDB native Parquet I/O so no extra Python Parquet library is required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb

EXTRACTOR_VERSION = "v3"
PILOT_BATCH_IDS = frozenset({"20261112T160040_b8016c", "20261112T160118_18d679"})

TRAIN_END = date(2026, 11, 29)
VAL_START = date(2026, 11, 30)
VAL_END = date(2026, 12, 6)
TEST_START = date(2026, 12, 7)
PROSPECTIVE_START = date(2026, 12, 21)

# Naive UTC cutoff matching event_reviews.reviewed_at_utc (spec §3 L5 & §9 Flag 1).
HOLDOUT_CUTOFF_UTC = datetime(2026, 12, 20, 9, 2, 52)

TURNOVER_FLOOR_INR = 1e7
MIN_PRIOR_RETURNS = 40
VOL_WINDOW = 60
TURNOVER_WINDOW = 20
Z_THRESHOLD = 2.0

AUDIT_BASELINES: dict[str, int] = {
    "null_session_date": 13,
    "pilot_reviews": 70,
    "train_gold": 1697,
    "val_gold": 506,
    "test_gold": 610,
    "head_v_train_non_routine_n": 1182,
    "head_v_train_non_routine_pos": 142,
    "head_v_train_routine_n": 1467,
    "head_v_train_routine_pos": 137,
}

_INFO_ABSENT_RE = re.compile(
    r"attachment|not stated|does not (?:say|state)|no (?:terms|details)|subject only|awaited",
    re.IGNORECASE,
)
_MIXED_RE = re.compile(
    r"mixed|offset|against|but |however|balanced",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"\w+")

_PARQUET_SCHEMA_SQL = """
CREATE OR REPLACE TEMP TABLE v2_export (
    item_id VARCHAR,
    session_date DATE,
    split VARCHAR,
    source_id VARCHAR,
    published_ist TIMESTAMP,
    time_bucket VARCHAR,
    title VARCHAR,
    summary VARCHAR,
    text_model VARCHAR,
    text_raw VARCHAR,
    company_masked BOOLEAN,
    dedup_cluster_id VARCHAR,
    dedup_dropped_from_eval BOOLEAN,
    is_routine_v3 BOOLEAN,
    category_v3 VARCHAR,
    subcategory_v3 VARCHAR,
    direction_v3 VARCHAR,
    gold_direction VARCHAR,
    gold_category VARCHAR,
    gold_confidence VARCHAR,
    gold_batch_id VARCHAR,
    gold_excluded_pilot BOOLEAN,
    unclear_reason VARCHAR,
    volshock_eligible BOOLEAN,
    linked_symbols VARCHAR[],
    z_adj_max DOUBLE,
    volshock_label INTEGER,
    prosus_probs DOUBLE[],
    prior_sigma_60d DOUBLE,
    prior_med_tv20 DOUBLE,
    manifest_sha256 VARCHAR
)
"""

_PROSPECTIVE_SCHEMA_SQL = """
CREATE OR REPLACE TEMP TABLE v2_prospective (
    item_id VARCHAR,
    session_date DATE,
    source_id VARCHAR,
    published_ist TIMESTAMP,
    time_bucket VARCHAR,
    text_model VARCHAR,
    text_raw VARCHAR,
    company_masked BOOLEAN,
    is_routine_v3 BOOLEAN,
    category_v3 VARCHAR,
    subcategory_v3 VARCHAR,
    direction_v3 VARCHAR,
    gold_direction VARCHAR,
    gold_category VARCHAR,
    gold_confidence VARCHAR,
    gold_batch_id VARCHAR,
    reviewed_at_utc TIMESTAMP,
    unclear_reason VARCHAR
)
"""


class DatabaseLockedError(RuntimeError):
    """Raised when imrl.duckdb is locked by another process (L8)."""


class AuditMismatchError(RuntimeError):
    """Raised when re-derived counts deviate from spec v1.1 baselines by > 2%."""


def open_readonly_db(db_path: Path) -> duckdb.DuckDBPyConnection:
    """Open DuckDB strictly read-only; raise DatabaseLockedError if locked (L8)."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}")
    try:
        return duckdb.connect(str(db_path), read_only=True)
    except (duckdb.IOException, duckdb.ConnectionException) as exc:
        msg = str(exc).lower()
        if any(
            tok in msg
            for tok in ("lock", "conflicting", "already open", "used by another", "different configuration")
        ):
            raise DatabaseLockedError(
                f"Database {db_path} is locked (scheduled 09:00/19:00 IST `imrl news` run may be active). "
                "Retry once the job finishes; never copy or force-unlock the file."
            ) from exc
        raise


def _company_name_variants(company_name: str) -> list[str]:
    """Generate surface variants for NSE company names, ordered longest-first."""
    base = re.sub(r"\s+", " ", company_name.strip())
    if not base:
        return []
    candidates: set[str] = {base}
    if base.endswith("."):
        candidates.add(base[:-1].strip())

    # Expand Private Limited <-> Pvt. Ltd. / Pvt Ltd and Limited <-> Ltd. / Ltd
    replacements = [
        (r"\bPrivate\s+Limited\.?$", ("Private Limited", "Pvt. Ltd.", "Pvt Ltd", "Pvt. Ltd", "Private Ltd.", "Private Ltd")),
        (r"\bPvt\.?\s+Ltd\.?$", ("Private Limited", "Pvt. Ltd.", "Pvt Ltd", "Pvt. Ltd", "Private Ltd.", "Private Ltd")),
        (r"\bLimited\.?$", ("Limited", "Ltd.", "Ltd")),
        (r"\bLtd\.?$", ("Limited", "Ltd.", "Ltd")),
    ]
    for pattern, subs in replacements:
        if re.search(pattern, base, flags=re.IGNORECASE):
            for s in subs:
                v = re.sub(pattern, s, base, flags=re.IGNORECASE).strip()
                if v:
                    candidates.add(v)
                    if v.endswith("."):
                        candidates.add(v[:-1].strip())
    return sorted((c for c in candidates if c), key=len, reverse=True)


def _variant_pattern(variant: str) -> str:
    """Escape regex metacharacters and apply word-boundary guards only at \\w edges."""
    escaped = re.escape(variant)
    # Allow flexible internal whitespace if name had spaces
    escaped = re.sub(r"\\\s+", r"\\s+", escaped)
    prefix = r"(?<!\w)" if variant[0].isalnum() or variant[0] == "_" else ""
    suffix = r"(?!\w)" if variant[-1].isalnum() or variant[-1] == "_" else ""
    return f"{prefix}{escaped}{suffix}"


def mask_company_name(title: str, summary: str | None) -> tuple[str, bool]:
    """Mask every occurrence of company name (and Ltd/Limited variants) in summary with [CO]."""
    text = (summary or "").strip()
    variants = _company_name_variants(title)
    if not text or not variants:
        return text, True
    combined = re.compile("|".join(_variant_pattern(v) for v in variants), flags=re.IGNORECASE)
    masked = combined.sub("[CO]", text)
    return masked, True


def format_model_text(source_id: str, title: str, summary: str | None) -> tuple[str, str, bool]:
    """Return (text_model, text_raw, company_masked) per spec §1.4."""
    clean_title = (title or "").strip()
    clean_summary = (summary or "").strip()
    text_raw = f"{clean_title} — {clean_summary}" if clean_summary else clean_title
    if source_id in ("nse_announcements", "bse_announcements"):
        mask_title = clean_title
        if source_id == "bse_announcements":
            mask_title = re.sub(r"-\$+$", "", re.sub(r"\s*\(\d{5,6}\)\s*$", "", clean_title)).strip()
        masked_summary, masked_flag = mask_company_name(mask_title, clean_summary)
        text_model = (
            f"[SRC: {source_id}] [CO] — {masked_summary}"
            if masked_summary
            else f"[SRC: {source_id}] [CO]"
        )
        return text_model, text_raw, masked_flag
    text_model = (
        f"[SRC: {source_id}] {clean_title} — {clean_summary}"
        if clean_summary
        else f"[SRC: {source_id}] {clean_title}"
    )
    return text_model, text_raw, False


def classify_unclear_reason(gold_direction: str | None, rationale: str | None) -> str | None:
    """Derive diagnostic `unclear_reason` per spec §1.1 (never a training target)."""
    if gold_direction != "unclear":
        return None
    text = rationale or ""
    has_info_absent = bool(_INFO_ABSENT_RE.search(text))
    has_mixed = bool(_MIXED_RE.search(text))
    if has_info_absent and not has_mixed:
        return "info_absent"
    if has_mixed and not has_info_absent:
        return "mixed"
    return "other"


def classify_review_l7(
    session_date: date | None,
    reviewed_at_utc: datetime | None,
    batch_id: str | None,
    cutoff_utc: datetime = HOLDOUT_CUTOFF_UTC,
) -> str:
    """Route a gold review row per L1, F3, and L7."""
    if batch_id in PILOT_BATCH_IDS:
        return "pilot_excluded"
    if session_date is None:
        return "null_session"
    if reviewed_at_utc is not None and reviewed_at_utc > cutoff_utc:
        return "prospective" if session_date >= PROSPECTIVE_START else "unused"
    if session_date <= TRAIN_END:
        return "train"
    if session_date <= VAL_END:
        return "val"
    return "holdout"


def split_for_session_date(session_date: date) -> str:
    """Assign chronological split per L1."""
    if session_date <= TRAIN_END:
        return "train"
    if session_date <= VAL_END:
        return "val"
    return "test"


def compute_holdout_manifest_sha256(holdout_items: list[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 over sorted frozen holdout gold items (L5)."""
    canonical = sorted(
        (
            {
                "item_id": str(it["item_id"]),
                "session_date": str(it["session_date"]),
                "source_id": str(it["source_id"]),
                "gold_direction": str(it["gold_direction"]),
                "gold_category": str(it["gold_category"]),
                "gold_batch_id": str(it["gold_batch_id"]),
                "dedup_dropped_from_eval": bool(it["dedup_dropped_from_eval"]),
            }
            for it in holdout_items
        ),
        key=lambda x: x["item_id"],
    )
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _build_session_index(con: duckdb.DuckDBPyConnection, item_dates: list[date]) -> dict[date, int]:
    """Map every session_date to a dense trading-session ordinal."""
    cal = [
        r[0]
        for r in con.execute(
            "SELECT DISTINCT obs_date FROM price_bars WHERE instrument_id = 'NSE_IDX:NIFTY_50' ORDER BY 1"
        ).fetchall()
    ]
    cal_set = set(cal)
    max_item_date = max(item_dates) if item_dates else date(2026, 12, 31)
    if cal:
        cur = cal[-1] + timedelta(days=1)
        while cur <= max_item_date:
            if cur.isoweekday() <= 5 and cur not in cal_set:
                cal.append(cur)
                cal_set.add(cur)
            cur += timedelta(days=1)
    all_dates = sorted(cal_set | set(item_dates))
    return {d: idx for idx, d in enumerate(all_dates)}


@dataclass
class _UnionFind:
    parent: list[int]

    @classmethod
    def create(cls, n: int) -> "_UnionFind":
        return cls(list(range(n)))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def assign_dedup_clusters(
    rows: list[dict[str, Any]],
    session_idx: dict[date, int],
) -> tuple[list[str], list[bool]]:
    """Assign L2 same-story dedup clusters and mark direct earlier-split edges dropped (v1.2).

    Edges (spec §3 L2 amended v1.2):
    - Two items are linked ONLY if abs(session_ord[i] - session_ord[j]) <= 3 AND either:
      (a) 5-gram Jaccard >= 0.8 on lowercased \\w+ tokens of `text_raw` (or identical tokens if < 5), or
      (b) same company (linked stock symbol or normalized NSE title) AND same `subcategory_v3`.
    - `dedup_dropped_from_eval = True` ONLY if an item has a DIRECT edge to an earlier split.
    - `dedup_cluster_id` = connected components of these time-bounded edges.
    """
    n = len(rows)
    if n == 0:
        return [], []
    uf = _UnionFind.create(n)
    split_rank = {"train": 0, "val": 1, "test": 2}
    s_ords = [session_idx[r["session_date"]] for r in rows]
    ranks = [split_rank[r["split"]] for r in rows]
    has_earlier_split_edge = [False] * n

    def _add_edge(a: int, b: int) -> None:
        if abs(s_ords[a] - s_ords[b]) > 3:
            return
        uf.union(a, b)
        if ranks[a] < ranks[b]:
            has_earlier_split_edge[b] = True
        elif ranks[b] < ranks[a]:
            has_earlier_split_edge[a] = True

    # 1. Exact token-tuple grouping + 5-gram prefix-filtered Jaccard >= 0.8 (time-bounded <= 3 sessions)
    exact_groups: dict[tuple[str, ...], list[int]] = {}
    for i, r in enumerate(rows):
        toks = tuple(_TOKEN_RE.findall((r["text_raw"] or "").lower()))
        exact_groups.setdefault(toks, []).append(i)

    group_keys: list[tuple[str, ...]] = []
    group_lists: list[list[int]] = []
    fivegrams_per_group: list[frozenset[tuple[str, ...]] | None] = []
    df: dict[tuple[str, ...], int] = {}

    for toks, idxs in exact_groups.items():
        idxs_sorted = sorted(idxs, key=lambda idx: (s_ords[idx], idx))
        # Direct time-bounded edges within exact-text group
        for a_pos in range(len(idxs_sorted)):
            row_a = idxs_sorted[a_pos]
            for b_pos in range(a_pos + 1, len(idxs_sorted)):
                row_b = idxs_sorted[b_pos]
                if s_ords[row_b] - s_ords[row_a] > 3:
                    break
                _add_edge(row_a, row_b)
        g_idx = len(group_keys)
        group_keys.append(toks)
        group_lists.append(idxs_sorted)
        if len(toks) >= 5:
            grams = frozenset(toks[k : k + 5] for k in range(len(toks) - 4))
            fivegrams_per_group.append(grams)
            for g in grams:
                df[g] = df.get(g, 0) + 1
        else:
            fivegrams_per_group.append(None)

    # Prefix-filtered inverted index over distinct token-tuple groups with >= 5 tokens
    inv: dict[tuple[str, ...], list[int]] = {}
    sorted_g_idxs = sorted(
        (g_i for g_i in range(len(group_keys)) if fivegrams_per_group[g_i] is not None),
        key=lambda g_i: len(fivegrams_per_group[g_i]),  # type: ignore[arg-type]
    )
    for g_i in sorted_g_idxs:
        grams = fivegrams_per_group[g_i]
        assert grams is not None
        ordered = sorted(grams, key=lambda g: (df[g], g))
        prefix_len = min(len(ordered), int(0.2 * len(ordered)) + 1)
        candidates: set[int] = set()
        for g in ordered[:prefix_len]:
            for prev_g in inv.get(g, ()):
                candidates.add(prev_g)
        for cand_g in candidates:
            g_cand = fivegrams_per_group[cand_g]
            assert g_cand is not None
            if len(g_cand) < 0.8 * len(grams):
                continue
            inter = len(grams & g_cand)
            union_sz = len(grams) + len(g_cand) - inter
            if union_sz > 0 and (inter / union_sz) >= 0.8:
                # Two-pointer time-bounded join between group_lists[g_i] and group_lists[cand_g]
                la, lb = group_lists[g_i], group_lists[cand_g]
                b_start = 0
                for row_a in la:
                    oa = s_ords[row_a]
                    while b_start < len(lb) and s_ords[lb[b_start]] < oa - 3:
                        b_start += 1
                    b_pos = b_start
                    while b_pos < len(lb) and s_ords[lb[b_pos]] <= oa + 3:
                        _add_edge(row_a, lb[b_pos])
                        b_pos += 1
        for g in ordered[:prefix_len]:
            inv.setdefault(g, []).append(g_i)

    # 2. Same company + same subcategory within 3 trading sessions
    comp_sub_buckets: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for i, r in enumerate(rows):
        sub = (r.get("subcategory_v3") or "").strip()
        if not sub:
            continue
        s_ord = s_ords[i]
        companies: set[str] = set(r.get("linked_symbols") or ())
        if r["source_id"] == "nse_announcements":
            norm_co = re.sub(r"\s+", " ", (r.get("_title") or r.get("title") or "").strip().lower())
            if norm_co:
                companies.add(f"TITLE:{norm_co}")
        for co in companies:
            comp_sub_buckets.setdefault((co, sub), []).append((s_ord, i))

    for entries in comp_sub_buckets.values():
        if len(entries) < 2:
            continue
        entries.sort()
        for a_idx in range(len(entries)):
            ord_a, row_a = entries[a_idx]
            for b_idx in range(a_idx + 1, len(entries)):
                ord_b, row_b = entries[b_idx]
                if ord_b - ord_a > 3:
                    break
                _add_edge(row_a, row_b)

    # 3. Connected components of time-bounded edges -> dedup_cluster_id
    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(uf.find(i), []).append(i)

    cluster_ids = [""] * n
    for members in clusters.values():
        min_date = min(rows[m]["session_date"] for m in members)
        min_item = min(rows[m]["item_id"] for m in members)
        cid = hashlib.sha256(f"{min_date.isoformat()}|{min_item}".encode("utf-8")).hexdigest()[:16]
        for m in members:
            cluster_ids[m] = cid
    return cluster_ids, has_earlier_split_edge


def _check_audit_baselines(counts: dict[str, int]) -> list[str]:
    """Compare re-derived counts against spec v1.1 AUDIT_BASELINES (±2% tolerance)."""
    failures: list[str] = []
    for key, expected in AUDIT_BASELINES.items():
        actual = counts[key]
        tol = max(1.0, 0.02 * expected)
        if abs(actual - expected) > tol:
            pct = ((actual - expected) / expected) * 100.0 if expected else 0.0
            failures.append(f"{key}: expected {expected} (±2%), got {actual} ({pct:+.2f}%)")
    return failures


def export_v2_dataset(
    db_path: Path,
    out_dir: Path,
    *,
    verify_audit_baselines: bool = True,
    cutoff_utc: datetime = HOLDOUT_CUTOFF_UTC,
) -> dict[str, Any]:
    """Read imrl.duckdb read-only and write Parquet + frozen holdout manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    con = open_readonly_db(db_path)
    try:
        null_session_count = con.execute(
            "SELECT COUNT(*) FROM events WHERE extractor_version = ? AND session_date IS NULL",
            [EXTRACTOR_VERSION],
        ).fetchone()[0]

        # Latest review per item_id (spec §1.2)
        reviews_rows = con.execute(
            """
            SELECT item_id, batch_id, category, direction, confidence, rationale, reviewed_at_utc
            FROM event_reviews
            QUALIFY row_number() OVER (PARTITION BY item_id ORDER BY reviewed_at_utc DESC) = 1
            """
        ).fetchall()
        reviews_by_item: dict[str, dict[str, Any]] = {
            r[0]: {
                "batch_id": r[1],
                "category": r[2],
                "direction": r[3],
                "confidence": r[4],
                "rationale": r[5],
                "reviewed_at_utc": r[6],
            }
            for r in reviews_rows
        }

        # Causal Head V query (spec §2.4, L3: all windows strictly 1 PRECEDING)
        item_rows = con.execute(
            f"""
            WITH sym_map AS (
                SELECT symbol, arg_max(instrument_id, obs_date) AS instrument_id
                FROM cm_bar_extras
                WHERE series = 'EQ'
                GROUP BY 1
            ),
            r_all AS (
                SELECT instrument_id, obs_date, arg_max(ret_log, source_id = 'nse_cm_bhavcopy') AS ret
                FROM returns_daily
                WHERE quality = 'validated'
                GROUP BY 1, 2
            ),
            nifty AS (
                SELECT obs_date, ret AS nifty_ret
                FROM r_all
                WHERE instrument_id = 'NSE_IDX:NIFTY_50'
            ),
            tv AS (
                SELECT instrument_id, obs_date, max(turnover) AS turnover
                FROM price_bars
                GROUP BY 1, 2
            ),
            stock_adj AS (
                SELECT r.instrument_id,
                       r.obs_date,
                       (r.ret - n.nifty_ret) AS r_adj,
                       stddev_samp(r.ret - n.nifty_ret) OVER w60 AS sigma_adj,
                       count(r.ret - n.nifty_ret) OVER w60 AS n_prior,
                       median(tv.turnover) OVER w20 AS med_tv20
                FROM r_all r
                JOIN nifty n USING (obs_date)
                LEFT JOIN tv USING (instrument_id, obs_date)
                WINDOW w60 AS (
                           PARTITION BY r.instrument_id
                           ORDER BY r.obs_date
                           ROWS BETWEEN {VOL_WINDOW} PRECEDING AND 1 PRECEDING
                       ),
                       w20 AS (
                           PARTITION BY r.instrument_id
                           ORDER BY r.obs_date
                           ROWS BETWEEN {TURNOVER_WINDOW} PRECEDING AND 1 PRECEDING
                       )
            ),
            ev AS (
                SELECT e.item_id,
                       e.session_date,
                       e.source_id,
                       coalesce(e.sentiment_model, '') LIKE 'skipped%' AS is_routine_v3,
                       e.category AS category_v3,
                       e.subcategory AS subcategory_v3,
                       e.direction AS direction_v3,
                       e.sentiment_positive,
                       e.sentiment_negative,
                       e.sentiment_neutral,
                       n.title,
                       n.summary,
                       n.published_at_utc + INTERVAL 330 MINUTE AS pub_ist
                FROM events e
                JOIN news_items n USING (item_id)
                WHERE e.extractor_version = ?
                  AND e.session_date IS NOT NULL
            ),
            st AS (
                SELECT DISTINCT item_id, entity_id AS symbol
                FROM event_entities
                WHERE extractor_version = ?
                  AND entity_type = 'stock'
            ),
            st_agg AS (
                SELECT item_id, list(symbol ORDER BY symbol) AS linked_symbols
                FROM st
                GROUP BY 1
            ),
            hv_eligible AS (
                SELECT ev.item_id,
                       MAX(ABS(sa.r_adj / NULLIF(sa.sigma_adj, 0))) AS z_adj_max,
                       MAX(sa.sigma_adj) AS prior_sigma_60d,
                       MAX(sa.med_tv20) AS prior_med_tv20
                FROM ev
                JOIN st USING (item_id)
                JOIN sym_map m ON m.symbol = st.symbol
                JOIN stock_adj sa ON sa.instrument_id = m.instrument_id AND sa.obs_date = ev.session_date
                WHERE ev.source_id = 'nse_announcements'
                  AND ev.pub_ist IS NOT NULL
                  AND (CAST(ev.pub_ist AS TIME) < TIME '09:15:00' OR CAST(ev.pub_ist AS TIME) >= TIME '15:30:00')
                  AND sa.n_prior >= {MIN_PRIOR_RETURNS}
                  AND sa.sigma_adj > 0
                  AND sa.med_tv20 >= {TURNOVER_FLOOR_INR}
                GROUP BY 1
            )
            SELECT ev.item_id,
                   ev.session_date,
                   ev.source_id,
                   ev.pub_ist,
                   CASE
                     WHEN ev.pub_ist IS NULL THEN NULL
                     WHEN CAST(ev.pub_ist AS TIME) < TIME '09:15:00' THEN 'pre'
                     WHEN CAST(ev.pub_ist AS TIME) < TIME '15:30:00' THEN 'intraday'
                     ELSE 'after'
                   END AS time_bucket,
                   ev.title,
                   ev.summary,
                   ev.is_routine_v3,
                   ev.category_v3,
                   ev.subcategory_v3,
                   ev.direction_v3,
                   ev.sentiment_positive,
                   ev.sentiment_negative,
                   ev.sentiment_neutral,
                   coalesce(sa.linked_symbols, CAST([] AS VARCHAR[])) AS linked_symbols,
                   hv.z_adj_max,
                   hv.prior_sigma_60d,
                   hv.prior_med_tv20
            FROM ev
            LEFT JOIN st_agg sa USING (item_id)
            LEFT JOIN hv_eligible hv USING (item_id)
            ORDER BY ev.session_date, ev.item_id
            """,
            [EXTRACTOR_VERSION, EXTRACTOR_VERSION],
        ).fetchall()

        records: list[dict[str, Any]] = []
        prospective_records: list[dict[str, Any]] = []
        pilot_count = 0
        unused_count = 0

        for row in item_rows:
            (
                item_id,
                session_date,
                source_id,
                pub_ist,
                time_bucket,
                title,
                summary,
                is_routine_v3,
                category_v3,
                subcategory_v3,
                direction_v3,
                s_pos,
                s_neg,
                s_neu,
                linked_symbols,
                z_adj_max,
                prior_sigma_60d,
                prior_med_tv20,
            ) = row

            split = split_for_session_date(session_date)
            text_model, text_raw, company_masked = format_model_text(source_id, title or "", summary)

            rev = reviews_by_item.get(item_id)
            gold_direction = None
            gold_category = None
            gold_confidence = None
            gold_batch_id = None
            gold_excluded_pilot = False
            unclear_reason = None

            if rev is not None:
                route = classify_review_l7(session_date, rev["reviewed_at_utc"], rev["batch_id"], cutoff_utc)
                if route == "pilot_excluded":
                    pilot_count += 1
                    gold_excluded_pilot = True
                    gold_batch_id = rev["batch_id"]
                elif route == "prospective":
                    prospective_records.append(
                        {
                            "item_id": item_id,
                            "session_date": session_date,
                            "source_id": source_id,
                            "published_ist": pub_ist,
                            "time_bucket": time_bucket,
                            "text_model": text_model,
                            "text_raw": text_raw,
                            "company_masked": company_masked,
                            "is_routine_v3": bool(is_routine_v3),
                            "category_v3": category_v3,
                            "subcategory_v3": subcategory_v3,
                            "direction_v3": direction_v3,
                            "gold_direction": rev["direction"],
                            "gold_category": rev["category"],
                            "gold_confidence": rev["confidence"],
                            "gold_batch_id": rev["batch_id"],
                            "reviewed_at_utc": rev["reviewed_at_utc"],
                            "unclear_reason": classify_unclear_reason(rev["direction"], rev["rationale"]),
                        }
                    )
                elif route == "unused":
                    unused_count += 1
                else:
                    gold_direction = rev["direction"]
                    gold_category = rev["category"]
                    gold_confidence = rev["confidence"]
                    gold_batch_id = rev["batch_id"]
                    unclear_reason = classify_unclear_reason(gold_direction, rev["rationale"])

            hv_eligible = z_adj_max is not None
            hv_label = int(z_adj_max >= Z_THRESHOLD) if hv_eligible else None
            prosus_probs = (
                [float(s_pos), float(s_neg), float(s_neu)]
                if (s_pos is not None and s_neg is not None and s_neu is not None)
                else None
            )

            records.append(
                {
                    "item_id": item_id,
                    "session_date": session_date,
                    "split": split,
                    "source_id": source_id,
                    "published_ist": pub_ist,
                    "time_bucket": time_bucket,
                    "title": (title or "").strip(),
                    "summary": (summary or "").strip(),
                    "text_model": text_model,
                    "text_raw": text_raw,
                    "company_masked": company_masked,
                    "dedup_cluster_id": "",
                    "dedup_dropped_from_eval": False,
                    "is_routine_v3": bool(is_routine_v3),
                    "category_v3": category_v3,
                    "subcategory_v3": subcategory_v3,
                    "direction_v3": direction_v3,
                    "gold_direction": gold_direction,
                    "gold_category": gold_category,
                    "gold_confidence": gold_confidence,
                    "gold_batch_id": gold_batch_id,
                    "gold_excluded_pilot": gold_excluded_pilot,
                    "unclear_reason": unclear_reason,
                    "volshock_eligible": hv_eligible,
                    "linked_symbols": list(linked_symbols or []),
                    "z_adj_max": float(z_adj_max) if hv_eligible else None,
                    "volshock_label": hv_label,
                    "prosus_probs": prosus_probs,
                    "prior_sigma_60d": float(prior_sigma_60d) if prior_sigma_60d is not None else None,
                    "prior_med_tv20": float(prior_med_tv20) if prior_med_tv20 is not None else None,
                    "manifest_sha256": "",
                    "_title": title or "",
                }
            )

        session_idx = _build_session_index(con, [r["session_date"] for r in records])
    finally:
        con.close()

    # L2 Same-story dedup
    cluster_ids, dropped_flags = assign_dedup_clusters(records, session_idx)
    for rec, cid, drop_flag in zip(records, cluster_ids, dropped_flags):
        rec["dedup_cluster_id"] = cid
        rec["dedup_dropped_from_eval"] = drop_flag

    # Audit counts
    train_gold = sum(1 for r in records if r["split"] == "train" and r["gold_direction"] is not None)
    val_gold = sum(1 for r in records if r["split"] == "val" and r["gold_direction"] is not None)
    holdout_items = [r for r in records if r["split"] == "test" and r["gold_direction"] is not None]
    test_gold = len(holdout_items)

    hv_train_nr = [r for r in records if r["split"] == "train" and r["volshock_eligible"] and not r["is_routine_v3"]]
    hv_train_r = [r for r in records if r["split"] == "train" and r["volshock_eligible"] and r["is_routine_v3"]]

    audit_counts = {
        "null_session_date": int(null_session_count),
        "pilot_reviews": int(pilot_count),
        "train_gold": int(train_gold),
        "val_gold": int(val_gold),
        "test_gold": int(test_gold),
        "head_v_train_non_routine_n": len(hv_train_nr),
        "head_v_train_non_routine_pos": sum(int(r["volshock_label"] or 0) for r in hv_train_nr),
        "head_v_train_routine_n": len(hv_train_r),
        "head_v_train_routine_pos": sum(int(r["volshock_label"] or 0) for r in hv_train_r),
    }

    if verify_audit_baselines:
        failures = _check_audit_baselines(audit_counts)
        if failures:
            raise AuditMismatchError(
                "Audit baseline mismatch (>2% vs spec v1.1):\n  - " + "\n  - ".join(failures)
            )

    manifest_sha256 = compute_holdout_manifest_sha256(holdout_items)
    for r in records:
        r["manifest_sha256"] = manifest_sha256

    # Write Parquet using DuckDB native I/O (zero pyarrow dependency)
    parquet_path = out_dir / "imrl_nlp_v2.parquet"
    manifest_path = out_dir / "holdout_manifest.json"
    prospective_path = out_dir / "prospective_gold.parquet"
    report_path = out_dir / "export_report.json"

    mem = duckdb.connect(":memory:")
    try:
        mem.execute(_PARQUET_SCHEMA_SQL)
        insert_rows = [
            (
                r["item_id"],
                r["session_date"],
                r["split"],
                r["source_id"],
                r["published_ist"],
                r["time_bucket"],
                r["title"],
                r["summary"],
                r["text_model"],
                r["text_raw"],
                r["company_masked"],
                r["dedup_cluster_id"],
                r["dedup_dropped_from_eval"],
                r["is_routine_v3"],
                r["category_v3"],
                r["subcategory_v3"],
                r["direction_v3"],
                r["gold_direction"],
                r["gold_category"],
                r["gold_confidence"],
                r["gold_batch_id"],
                r["gold_excluded_pilot"],
                r["unclear_reason"],
                r["volshock_eligible"],
                r["linked_symbols"],
                r["z_adj_max"],
                r["volshock_label"],
                r["prosus_probs"],
                r["prior_sigma_60d"],
                r["prior_med_tv20"],
                r["manifest_sha256"],
            )
            for r in records
        ]
        mem.executemany(
            f"INSERT INTO v2_export VALUES ({','.join('?' * 31)})",
            insert_rows,
        )
        mem.execute(f"COPY v2_export TO '{parquet_path.as_posix()}' (FORMAT PARQUET)")

        if prospective_records:
            mem.execute(_PROSPECTIVE_SCHEMA_SQL)
            mem.executemany(
                f"INSERT INTO v2_prospective VALUES ({','.join('?' * 18)})",
                [
                    (
                        p["item_id"],
                        p["session_date"],
                        p["source_id"],
                        p["published_ist"],
                        p["time_bucket"],
                        p["text_model"],
                        p["text_raw"],
                        p["company_masked"],
                        p["is_routine_v3"],
                        p["category_v3"],
                        p["subcategory_v3"],
                        p["direction_v3"],
                        p["gold_direction"],
                        p["gold_category"],
                        p["gold_confidence"],
                        p["gold_batch_id"],
                        p["reviewed_at_utc"],
                        p["unclear_reason"],
                    )
                    for p in prospective_records
                ],
            )
            mem.execute(f"COPY v2_prospective TO '{prospective_path.as_posix()}' (FORMAT PARQUET)")
    finally:
        mem.close()

    # Write frozen holdout manifest (L5)
    manifest_doc = {
        "spec_version": "1.2",
        "manifest_sha256": manifest_sha256,
        "cutoff_utc": cutoff_utc.isoformat(),
        "holdout_count": len(holdout_items),
        "items": sorted(
            (
                {
                    "item_id": str(it["item_id"]),
                    "session_date": str(it["session_date"]),
                    "source_id": str(it["source_id"]),
                    "gold_direction": str(it["gold_direction"]),
                    "gold_category": str(it["gold_category"]),
                    "gold_batch_id": str(it["gold_batch_id"]),
                    "dedup_dropped_from_eval": bool(it["dedup_dropped_from_eval"]),
                    "dedup_cluster_id": str(it["dedup_cluster_id"]),
                }
                for it in holdout_items
            ),
            key=lambda x: x["item_id"],
        ),
    }
    manifest_path.write_text(json.dumps(manifest_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Compute L2 & L6 diagnostic summary
    train_symbols = {
        sym
        for r in records
        if r["split"] == "train"
        for sym in r["linked_symbols"]
    }
    holdout_eval_gold = [r for r in holdout_items if not r["dedup_dropped_from_eval"]]
    unseen_holdout_gold = [
        r for r in holdout_eval_gold if r["linked_symbols"] and not (set(r["linked_symbols"]) & train_symbols)
    ]

    report = {
        "total_rows": len(records),
        "splits": {
            s: sum(1 for r in records if r["split"] == s) for s in ("train", "val", "test")
        },
        "audit_counts": audit_counts,
        "audit_verified": verify_audit_baselines,
        "dedup": {
            "n_clusters": len({r["dedup_cluster_id"] for r in records}),
            "dropped_from_eval_total": sum(1 for r in records if r["dedup_dropped_from_eval"]),
            "dropped_from_val_gold": sum(
                1 for r in records if r["split"] == "val" and r["gold_direction"] and r["dedup_dropped_from_eval"]
            ),
            "dropped_from_test_gold": sum(
                1 for r in records if r["split"] == "test" and r["gold_direction"] and r["dedup_dropped_from_eval"]
            ),
        },
        "l7_post_cutoff": {
            "prospective_gold": len(prospective_records),
            "unused_pre_prospective": unused_count,
        },
        "l6_holdout_unseen_company_gold": len(unseen_holdout_gold),
        "manifest_sha256": manifest_sha256,
        "outputs": {
            "parquet": str(parquet_path),
            "manifest": str(manifest_path),
            "prospective_parquet": str(prospective_path) if prospective_records else None,
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export FinBERT-India-v2 Parquet dataset (read-only).")
    parser.add_argument("--db", type=Path, required=True, help="Path to imrl.duckdb")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory (under storage/)")
    parser.add_argument("--no-audit-check", action="store_true", help="Skip ±2% audit baseline assertions")
    args = parser.parse_args(argv)

    try:
        report = export_v2_dataset(
            args.db,
            args.out_dir,
            verify_audit_baselines=not args.no_audit_check,
        )
    except DatabaseLockedError as exc:
        print(f"ERROR (L8 lock): {exc}", file=sys.stderr)
        return 2
    except AuditMismatchError as exc:
        print(f"ERROR (audit): {exc}", file=sys.stderr)
        return 3

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

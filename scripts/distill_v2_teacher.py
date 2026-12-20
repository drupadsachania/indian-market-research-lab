"""Offline 5W1H Teacher -> Reasoning LLM distillation pipeline for FinBERT-India-v2 (Track A).

Runs locally against the frozen `imrl_nlp_v2.parquet` export (strictly `split == 'train'`, L4):
  - Pass 1: `gemini-decision-2` (v1beta Decisions API) for calibrated 4-head soft probabilities.
  - Pass 2: `gemini-4-hydrogen` / `gemini-3.5-flash-lite` (Interactions API structured 5W1H JSON)
            on RSS/SEBI items (resolving word traps, India macro framing, and Head C categories)
            plus uncertain/hard corporate filings.

No pandas, pyarrow, or scikit-learn required: uses DuckDB + NumPy + lazy `google-genai`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

_REPO_PYTHON = Path(__file__).resolve().parents[1] / "python"
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from imrl.events.v2_metrics import (  # noqa: E402
    CATEGORY_LABELS,
    TONE_LABELS,
    TONE_TO_IDX,
    top_label_ece,
)

OFFICIAL_FILING_SOURCES = frozenset({"nse_announcements", "bse_announcements"})
RSS_SECONDARY_SOURCES = frozenset({"et_markets", "bs_markets", "mint_markets", "bl_markets", "sebi_rss"})

PREAMBLE = (
    "You are labelling Indian market news items for a research dataset. Judge ONLY the text given below "
    "(source, headline, summary). Do not use outside knowledge about the company, the date, prices, or later "
    "events. This is not a price forecast."
)

FEW_SHOT_EXEMPLARS = """Examples:
1. SOURCE: nse_announcements | HEADLINE: [CO] | SUMMARY: [CO] wins Rs 150 crore EPC order from state utility. -> is_noise=no, is_systemic_event=no, polarity=positive
2. SOURCE: nse_announcements | HEADLINE: [CO] | SUMMARY: [CO] has informed the Exchange regarding Credit Rating (details in attachment). -> is_noise=no, is_systemic_event=no, polarity=unclear
3. SOURCE: nse_announcements | HEADLINE: [CO] | SUMMARY: [CO] allotted 12,500 equity shares under ESOP scheme. -> is_noise=yes, is_systemic_event=no, polarity=neutral
4. SOURCE: nse_announcements | HEADLINE: [CO] | SUMMARY: Clarification sought by Exchange regarding spurt in volume; reply awaited. -> is_noise=no, is_systemic_event=no, polarity=unclear
5. SOURCE: nse_announcements | HEADLINE: [CO] | SUMMARY: [CO] defaults on NCD interest payment; SEBI imposes penalty. -> is_noise=no, is_systemic_event=no, polarity=negative
6. SOURCE: mint_markets | HEADLINE: Nifty ends flat as IT gains offset bank losses | SUMMARY: Benchmark indices consolidated with mixed sectoral cues. -> is_noise=no, is_systemic_event=yes, polarity=unclear
7. SOURCE: et_markets | HEADLINE: RBI MPC holds repo rate steady at 6.5% | SUMMARY: Monetary Policy Committee voted 5-1 to keep policy rate and stance unchanged as expected. -> is_noise=no, is_systemic_event=yes, polarity=neutral
8. SOURCE: nse_announcements | HEADLINE: [CO] | SUMMARY: [CO] has informed the Exchange about Bagging/Receiving of orders/contracts |SUBJECT: Bagging/Receiving of orders/contracts -> is_noise=no, is_systemic_event=no, polarity=positive
9. SOURCE: mint_markets | HEADLINE: What the revised GST slabs mean for household goods | SUMMARY: An explainer on the new rate structure and the product categories it covers. -> is_noise=no, is_systemic_event=yes, polarity=neutral"""

DECISION_QUESTIONS: dict[str, dict[str, Any]] = {
    "is_noise": {
        "type": "choice",
        "instructions": "Is this a routine administrative disclosure that by its nature carries no new information about the business or its value?",
        "criteria": {
            "yes": "Trading-window closure, newspaper copies of notices, loss of share certificates, investor or analyst meet schedules, ESOP/ESPS allotment, compliance certificates (e.g. Reg 74(5), Reg 40(9)), RTA or address changes.",
            "no": "Anything that states results, orders, ratings, deals, defaults, penalties, policy decisions, or any market or macro news.",
            "unknown": "The text alone does not show whether it is routine.",
        },
    },
    "is_systemic_event": {
        "type": "choice",
        "instructions": "Is the item mainly about the market or economy as a whole rather than one company or a few companies?",
        "criteria": {
            "yes": "RBI policy, government, budget or tax policy, economic data releases (CPI, GDP, IIP, PMI), global economy or foreign central banks, geopolitics, broad market commentary (index wraps, FII/DII flows), and regulation that applies to an entire sector.",
            "no": "Company-specific items, including large companies.",
            "unknown": "Unclear from the text.",
        },
    },
    "polarity": {
        "type": "choice",
        "instructions": (
            "The tone of the news for the named entity (for systemic items, for Indian markets). RULES: An action "
            "whose direction is inherent keeps it when its size or value is missing (an order win is positive; a "
            "default or penalty is negative). An action whose direction depends on its terms (acquisition, fund "
            'raising, allotment, an unnamed rating action, results without figures) is "unclear" when the terms are '
            'missing, never "neutral". Do not answer "unclear" merely because an item has no tone: a complete text '
            'with no implication is "neutral".'
        ),
        "criteria": {
            "positive": "The text states something favourable: order win or letter of award (also when the order value is not stated), buyback, dividend, bonus, rating upgrade, stated profit growth, approval received; favourable data or policy.",
            "negative": "Delay, default, penalty, rating downgrade, stated loss or decline, fraud, adverse ruling, suspension; unfavourable data or policy.",
            "neutral": "The text is COMPLETE and has no favourable or unfavourable implication: ESOP allotment, incorporation of or capital infusion into its own subsidiary, procedural timeline change, rating reaffirmed, scheduled meeting; and informational items (explainers, watch-lists, data releases or reports) stated without a favourable or unfavourable reading.",
            "unclear": '(a) The deciding facts are not in the text: subject-line-only filings such as "Credit Rating", "Acquisition", "Allotment of Securities" without terms, results without figures, "update on earlier intimation" without the update, or exchange clarification or volume queries awaiting a reply; or (b) the text states both favourable and unfavourable drivers with no clear net tone.',
        },
    },
    "vol_impact": {
        "type": "score",
        "instructions": "How likely is this news, as written, to cause an unusually large one-day move in the named stock (or in the Nifty for systemic items)? If the text is info-absent, score from what is stated only.",
        "criteria": [
            "0 = no plausible effect",
            "1 = minor",
            "2 = material for a small or mid cap",
            "3 = likely large move (major order relative to company size, stated results surprise, default, fraud, downgrade below investment grade, large M&A)",
        ],
    },
}

SYSTEM_5W1H = (
    "You are an Indian equities research annotator extracting a structured 5W1H event frame and classifying "
    "category and tone. Judge ONLY from the provided SOURCE, HEADLINE, and SUMMARY. Do not use outside "
    "knowledge about prices, dates, or later outcomes.\n\n"
    "Follow these rules strictly:\n"
    "1. 5W1H extraction: identify WHO (entity/actor and affected Indian stock/sector/market), WHAT (concrete "
    "action/metric), WHEN/WHERE (explicit timing/jurisdiction in text, or 'not stated'), and HOW (economic "
    "mechanism).\n"
    "2. Indian macro/commodity framing: for systemic commodity/FX news, judge from Indian equities' perspective "
    "(e.g., Brent/WTI crude spikes or supply disruptions are NEGATIVE for India as a net oil importer unless "
    "explicitly benefiting an upstream producer; two-way commodity moves like 'pares gains ... eyes weekly rise' "
    "with offsetting drivers are UNCLEAR).\n"
    "3. Resist surface-positive word traps in negative risk/enforcement stories: leveraged retail speculation "
    "during a selloff, settling a SEBI violation by paying a penalty ('successfully resolved ... pays Rs X'), "
    "or stretched-valuation warnings are NEGATIVE, not positive.\n"
    "4. Info-absence rule: if deciding numbers or terms are missing (e.g. 'details in attachment', 'reply "
    "awaited', subject-only filing) OR if favourable and unfavourable drivers offset with no clear net tone, "
    "polarity MUST be 'unclear', never 'neutral'."
)

SCHEMA_5W1H: dict[str, Any] = {
    "type": "object",
    "properties": {
        "who": {"type": "string"},
        "what": {"type": "string"},
        "when_where": {"type": "string"},
        "how_mechanism": {"type": "string"},
        "deciding_terms_present": {"type": "boolean"},
        "has_offsetting_drivers": {"type": "boolean"},
        "category": {"type": "string", "enum": list(CATEGORY_LABELS)},
        "polarity": {"type": "string", "enum": list(TONE_LABELS)},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": [
        "who",
        "what",
        "when_where",
        "how_mechanism",
        "deciding_terms_present",
        "has_offsetting_drivers",
        "category",
        "polarity",
        "confidence",
        "rationale",
    ],
}


# Spec §4.0 (v1.4): the rubric version stamps every teacher call; cached answers are reused only under the same
# version, and a report from another version cannot drive distillation.
RUBRIC_VERSION = "v1.4"
MAX_QUAL_ROUNDS = 2
PROMPT_SHA256 = hashlib.sha256(
    json.dumps([PREAMBLE, FEW_SHOT_EXEMPLARS, DECISION_QUESTIONS, SYSTEM_5W1H, SCHEMA_5W1H], sort_keys=True,
               ensure_ascii=False).encode("utf-8")
).hexdigest()


class LeakageError(RuntimeError):
    """Raised on any L4 train-only or manifest invariant violation."""


class QualificationError(RuntimeError):
    """Raised when §4.0 teacher qualification fails or is missing."""


def assert_train_only(rows: list[dict[str, Any]]) -> None:
    """Enforce spec L4: never send val or test rows to any teacher."""
    bad = [r.get("item_id") for r in rows if r.get("split") != "train"]
    if bad:
        raise LeakageError(f"L4 violation: non-train items passed to teacher: {bad[:5]}")


def extract_prompt_fields(row: dict[str, Any]) -> tuple[str, str]:
    """Return (headline, summary) respecting [CO] masking for corporate filings."""
    src = str(row.get("source_id") or "")
    if src in OFFICIAL_FILING_SOURCES:
        tm = str(row.get("text_model") or "")
        summary = tm.split("[CO] — ", 1)[1] if "[CO] — " in tm else ""
        return "[CO]", summary
    return str(row.get("title") or "").strip(), str(row.get("summary") or "").strip()


def build_decision2_prompt(row: dict[str, Any]) -> str:
    headline, summary = extract_prompt_fields(row)
    return (
        f"{PREAMBLE}\n\n{FEW_SHOT_EXEMPLARS}\n\n"
        f"SOURCE: {row['source_id']}\n"
        f"HEADLINE: {headline}\n"
        f"SUMMARY: {summary}\n"
    )


def build_5w1h_prompt(row: dict[str, Any]) -> str:
    headline, summary = extract_prompt_fields(row)
    return (
        f"SOURCE: {row['source_id']}\n"
        f"HEADLINE: {headline}\n"
        f"SUMMARY: {summary}\n\n"
        "Extract the 5W1H frame and classify `category` and `polarity` strictly from the text above."
    )


def _dump_obj(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return json.loads(json.dumps(obj, default=str))


def parse_decision2_response(row: dict[str, Any], prompt: str, res: Any, sdk_version: str) -> dict[str, Any]:
    """Validate §9 Flag 3 invariants and build the JSONL audit record."""
    a_noise = res.answers["is_noise"]
    a_sys = res.answers["is_systemic_event"]
    a_pol = res.answers["polarity"]
    a_vol = res.answers["vol_impact"]

    probs = {k: float(v) for k, v in a_pol.probabilities.items()}
    prob_sum = sum(probs.values())
    dropped = abs(prob_sum - 1.0) > 1e-3
    if not dropped:
        best_lbl = max(probs, key=lambda k: probs[k])
        if a_pol.choice != best_lbl:
            raise ValueError(f"Choice != argmax(probs) for {row['item_id']}: {a_pol.choice} vs {probs}")
    v_probs = {str(k): float(v) for k, v in a_vol.probabilities.items()}
    return {
        "item_id": row["item_id"],
        "sdk_version": sdk_version,
        "model": "gemini-decision-2",
        "rubric_version": RUBRIC_VERSION,
        "prompt_sha256": PROMPT_SHA256,
        "dropped": dropped,
        "request": {"input": prompt, "questions": DECISION_QUESTIONS},
        "answers": {
            "is_noise": {"choice": a_noise.choice, "probabilities": {k: float(v) for k, v in a_noise.probabilities.items()}},
            "is_systemic_event": {"choice": a_sys.choice, "probabilities": {k: float(v) for k, v in a_sys.probabilities.items()}},
            "polarity": {"choice": a_pol.choice, "probabilities": probs},
            "vol_impact": {
                "score": int(a_vol.score),
                "probabilities": v_probs,
                "confidence": float(a_vol.confidence),
                "max_prob": max(v_probs.values()) if v_probs else 0.0,
            },
        },
        "raw_response": _dump_obj(res),
    }


def parse_5w1h_response(
    row: dict[str, Any],
    prompt: str,
    raw_text: str,
    model_name: str,
    thinking_level: str,
    sdk_version: str,
) -> dict[str, Any]:
    """Parse structured JSON output from Interactions API and validate enums."""
    parsed = json.loads(raw_text)
    if parsed.get("polarity") not in TONE_LABELS:
        raise ValueError(f"Invalid 5W1H polarity {parsed.get('polarity')!r} for {row['item_id']}")
    if parsed.get("category") not in CATEGORY_LABELS:
        parsed["category"] = "other"
    return {
        "item_id": row["item_id"],
        "sdk_version": sdk_version,
        "model": model_name,
        "rubric_version": RUBRIC_VERSION,
        "prompt_sha256": PROMPT_SHA256,
        "thinking_level": thinking_level,
        "request": {"input": prompt},
        "parsed": parsed,
        "raw_output_text": raw_text,
    }


def fuse_teacher_outputs(
    d2_rec: dict[str, Any] | None,
    r_rec: dict[str, Any] | None,
    source_id: str,
    eps: float = 0.1,
) -> tuple[np.ndarray, str | None, str] | None:
    """Combine Pass 1 (gemini-decision-2) and Pass 2 (5W1H reasoning) into (q_tone, teacher_cat, source)."""
    q_d2 = None
    if d2_rec and not d2_rec.get("dropped"):
        p_map = d2_rec["answers"]["polarity"]["probabilities"]
        q_d2 = np.array([float(p_map[lbl]) for lbl in TONE_LABELS], dtype=np.float64)
        q_d2 = q_d2 / q_d2.sum()

    q_r = None
    t_cat = None
    parsed = None
    if r_rec and r_rec.get("parsed"):
        parsed = r_rec["parsed"]
        pol_idx = TONE_TO_IDX[parsed["polarity"]]
        q_r = np.full(4, eps / 3.0, dtype=np.float64)
        q_r[pol_idx] = 1.0 - eps
        t_cat = str(parsed["category"]) if parsed.get("category") in CATEGORY_LABELS else "other"

    if q_d2 is None and q_r is None:
        return None
    if q_d2 is not None and q_r is None:
        return q_d2, None, "decision2_only"
    if q_d2 is None and q_r is not None:
        return q_r, t_cat, "reasoning_5w1h_only"

    assert q_d2 is not None and q_r is not None and parsed is not None
    if int(np.argmax(q_d2)) == int(np.argmax(q_r)):
        q_fused = 0.5 * q_d2 + 0.5 * q_r
    elif (
        (not bool(parsed.get("deciding_terms_present", True)))
        or bool(parsed.get("has_offsetting_drivers", False))
        or (source_id in RSS_SECONDARY_SOURCES)
    ):
        q_fused = 0.25 * q_d2 + 0.75 * q_r
    else:
        q_fused = 0.5 * q_d2 + 0.5 * q_r
    q_fused = q_fused / q_fused.sum()
    return q_fused, t_cat, "hybrid_5w1h"


def cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 4) -> float:
    """Pure-NumPy multiclass Cohen's kappa."""
    n = len(y_true)
    if n == 0:
        return 0.0
    cm = np.zeros((n_classes, n_classes), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1.0
    po = float(np.trace(cm)) / n
    pe = float(np.sum(cm.sum(axis=0) * cm.sum(axis=1))) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return (po - pe) / (1.0 - pe)


def fit_isotonic_pava(x: np.ndarray, y: np.ndarray) -> dict[str, list[float]]:
    """Exact Pool Adjacent Violators Algorithm (PAVA) bounded to [0, 1]."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) == 0:
        return {"x": [0.0, 1.0], "y": [0.5, 0.5]}
    order = np.argsort(x_arr, kind="mergesort")
    xs = x_arr[order]
    ys = y_arr[order]

    # Merge duplicate x values first
    ux, uy, uw = [], [], []
    for xi, yi in zip(xs, ys):
        if ux and abs(xi - ux[-1]) < 1e-12:
            n_prev = uw[-1]
            uy[-1] = (uy[-1] * n_prev + yi) / (n_prev + 1.0)
            uw[-1] = n_prev + 1.0
        else:
            ux.append(float(xi))
            uy.append(float(yi))
            uw.append(1.0)

    blocks: list[list[float]] = [[xi, xi, yi, wi] for xi, yi, wi in zip(ux, uy, uw)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][2] > blocks[i + 1][2]:
            w_new = blocks[i][3] + blocks[i + 1][3]
            y_new = (blocks[i][2] * blocks[i][3] + blocks[i + 1][2] * blocks[i + 1][3]) / w_new
            blocks[i] = [blocks[i][0], blocks[i + 1][1], y_new, w_new]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1

    pts_x, pts_y = [], []
    for xmin, xmax, val, _ in blocks:
        v = float(np.clip(val, 0.0, 1.0))
        pts_x.extend([xmin, xmax])
        pts_y.extend([v, v])
    return {"x": pts_x, "y": pts_y}


def predict_isotonic_pava(model: dict[str, list[float]], x_new: np.ndarray) -> np.ndarray:
    xs = np.asarray(model["x"], dtype=np.float64)
    ys = np.asarray(model["y"], dtype=np.float64)
    return np.clip(np.interp(np.asarray(x_new, dtype=np.float64), xs, ys), 0.0, 1.0)


def load_parquet_rows(dataset_path: Path, where_sql: str = "") -> list[dict[str, Any]]:
    con = duckdb.connect(":memory:")
    q = f"SELECT * FROM read_parquet('{dataset_path.as_posix()}')"
    if where_sql:
        q += f" WHERE {where_sql}"
    cur = con.execute(q)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def load_jsonl_cache(
    path: Path, *, skip_dropped: bool = True, rubric_version: str | None = RUBRIC_VERSION
) -> dict[str, dict[str, Any]]:
    """Cached teacher answers for one rubric version (records without a version are pre-v1.4: v1.3)."""
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if skip_dropped and rec.get("dropped"):
            continue
        if rubric_version is not None and rec.get("rubric_version", "v1.3") != rubric_version:
            continue
        cache[rec["item_id"]] = rec
    return cache


def all_sent_ids(*paths: Path, other_than_version: str | None = None) -> set[str]:
    """Item ids ever sent to any teacher (spec §4.0 fresh-sample rule). With other_than_version, only ids sent
    under a different rubric version, so an interrupted round under the current version resumes its own sample."""
    out: set[str] = set()
    for path in paths:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if other_than_version is None or rec.get("rubric_version", "v1.3") != other_than_version:
                        out.add(rec["item_id"])
    return out


def load_qual_history(out_dir: Path, *logs: Path) -> list[dict[str, Any]]:
    """Qualification rounds so far. A pre-v1.4 report without history counts as round 1 (rubric v1.3), with
    every item already in the logs as its sample."""
    hist_path = out_dir / "qualification_history.json"
    if hist_path.exists():
        return json.loads(hist_path.read_text(encoding="utf-8"))
    rep_path = out_dir / "qualification_report.json"
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        return [{
            "round": 1,
            "rubric_version": rep.get("rubric_version", "v1.3"),
            "prompt_sha256": rep.get("prompt_sha256"),
            "passed": bool(rep.get("passed")),
            "kappa": rep.get("kappa"),
            "item_ids": sorted(all_sent_ids(*logs)),
        }]
    return []


def _append_jsonl(path: Path, lock: threading.Lock, rec: dict[str, Any]) -> None:
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with lock:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)


def _retry_call(fn, max_retries: int = 4) -> Any:
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            is_transient = any(tok in msg for tok in ("429", "rate", "quota", "500", "502", "503", "504", "timeout"))
            if not is_transient or attempt == max_retries - 1:
                raise
            time.sleep(min(30.0, (2.0 ** attempt) + random.uniform(0.1, 0.8)))
    raise RuntimeError("Unreachable")


def _run_batch(
    rows: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    log_path: Path,
    worker_fn,
    workers: int,
    label: str,
) -> dict[str, dict[str, Any]]:
    assert_train_only(rows)
    todo = [r for r in rows if r["item_id"] not in cache]
    if not todo:
        return cache
    lock = threading.Lock()
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {pool.submit(_retry_call, lambda row=r: worker_fn(row)): r["item_id"] for r in todo}
        for fut in as_completed(futs):
            rec = fut.result()
            _append_jsonl(log_path, lock, rec)
            if not rec.get("dropped"):
                cache[rec["item_id"]] = rec
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"[{label}] {done}/{len(todo)} completed", flush=True)
    return cache


def select_qualification_sample(
    train_gold: list[dict[str, Any]], per_class: int = 75, seed: int = 42, exclude_ids: set[str] | frozenset = frozenset()
) -> list[dict[str, Any]]:
    assert_train_only(train_gold)
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for lbl in TONE_LABELS:
        bucket = [r for r in train_gold if r.get("gold_direction") == lbl and r["item_id"] not in exclude_ids]
        bucket.sort(key=lambda r: str(r["item_id"]))
        if len(bucket) < per_class:
            raise ValueError(f"Qualification class {lbl!r} has only {len(bucket)} train gold items (< {per_class}).")
        out.extend(rng.sample(bucket, per_class))
    return out


def select_active_mining_pool(
    pool_rows: list[dict[str, Any]],
    budget: int = 5000,
    p1_probs_by_id: dict[str, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """§4.2 active mining with strict diversity caps (<=1/cluster, <=25%/subcat, <=2/company)."""
    assert_train_only(pool_rows)
    scored: list[tuple[float, dict[str, Any]]] = []
    for r in pool_rows:
        p1 = p1_probs_by_id.get(r["item_id"]) if p1_probs_by_id else None
        surprise = 1.0 if (bool(r.get("volshock_eligible")) and r.get("volshock_label") == 1) else 0.0
        if p1 is not None:
            p = np.clip(np.asarray(p1, dtype=np.float64), 1e-9, 1.0)
            p = p / p.sum()
            h_norm = float(-np.sum(p * np.log(p)) / math.log(4.0))
            surprise *= float(p[2] + p[3])
            if r.get("source_id") in OFFICIAL_FILING_SOURCES or not r.get("prosus_probs"):
                s = 0.8 * h_norm + 0.2 * surprise
            else:
                p_m = np.array([p[0], p[1], p[2] + p[3]])
                q_pro = np.clip(np.array(r["prosus_probs"], dtype=np.float64), 1e-9, 1.0)
                q_pro = q_pro / q_pro.sum()
                m = 0.5 * (p_m + q_pro)
                js = 0.5 * float(np.sum(p_m * np.log(p_m / m)) + np.sum(q_pro * np.log(q_pro / m)))
                s = 0.5 * h_norm + 0.3 * js + 0.2 * surprise
        else:
            q_pro_raw = r.get("prosus_probs")
            if q_pro_raw:
                q_pro = np.clip(np.array(q_pro_raw, dtype=np.float64), 1e-9, 1.0)
                q_pro = q_pro / q_pro.sum()
                h_pro = float(-np.sum(q_pro * np.log(q_pro)) / math.log(3.0))
            else:
                h_pro = 0.5
            rss_boost = 0.35 if r.get("source_id") in RSS_SECONDARY_SOURCES else 0.0
            s = 0.5 * h_pro + rss_boost + 0.2 * surprise
        scored.append((s, r))

    scored.sort(key=lambda x: (-x[0], str(x[1]["item_id"])))
    cap = min(budget, len(scored))
    max_per_sub = max(1, int(0.25 * cap))
    selected, seen_clusters, co_counts, sub_counts = [], set(), {}, {}
    for _, r in scored:
        if len(selected) >= cap:
            break
        cid = str(r.get("dedup_cluster_id") or r["item_id"])
        if cid in seen_clusters:
            continue
        sub = str(r.get("subcategory_v3") or "other")
        if sub_counts.get(sub, 0) >= max_per_sub:
            continue
        syms = list(r.get("linked_symbols") or [])
        cos = syms if syms else [str(r.get("title") or r["item_id"])]
        if any(co_counts.get(c, 0) >= 2 for c in cos):
            continue
        seen_clusters.add(cid)
        sub_counts[sub] = sub_counts.get(sub, 0) + 1
        for c in cos:
            co_counts[c] = co_counts.get(c, 0) + 1
        selected.append(r)
    return selected


def evaluate_qualification(
    qual_rows: list[dict[str, Any]],
    d2_cache: dict[str, dict[str, Any]],
    r_cache: dict[str, dict[str, Any]],
    mode: str,
) -> tuple[dict[str, Any], dict[str, list[float]]]:
    assert_train_only(qual_rows)
    y_true, p_list, srcs, cat_hits, v3_cat_hits = [], [], [], [], []
    for row in qual_rows:
        iid = row["item_id"]
        d2_rec = d2_cache.get(iid) if mode in ("hybrid", "decision2") else None
        r_rec = r_cache.get(iid) if mode in ("hybrid", "reasoning") else None
        fused = fuse_teacher_outputs(d2_rec, r_rec, str(row["source_id"]))
        if fused is None:
            continue
        q_tone, t_cat, _ = fused
        y_true.append(TONE_TO_IDX[row["gold_direction"]])
        p_list.append(q_tone)
        srcs.append(str(row["source_id"]))
        if t_cat is not None and row.get("gold_category"):
            cat_hits.append(float(t_cat == row["gold_category"]))
            v3_cat_hits.append(float(row.get("category_v3") == row["gold_category"]))

    y_arr = np.array(y_true, dtype=np.int64)
    p_arr = np.vstack(p_list) if p_list else np.zeros((0, 4), dtype=np.float64)
    pred = np.argmax(p_arr, axis=1) if len(y_arr) else np.zeros(0, dtype=np.int64)
    kappa = cohen_kappa(y_arr, pred)
    unc_rec = float(np.mean(pred[y_arr == 3] == 3)) if np.any(y_arr == 3) else 0.0
    polar = (y_arr == 0) | (y_arr == 1)
    flips = ((y_arr == 0) & (pred == 1)) | ((y_arr == 1) & (pred == 0))
    flip_rate = float(np.sum(flips) / np.sum(polar)) if np.any(polar) else 0.0
    ece = top_label_ece(y_arr, p_arr, n_bins=15) if len(y_arr) else 1.0

    passed = bool(len(y_arr) > 0 and kappa >= 0.60 and unc_rec >= 0.70 and flip_rate <= 0.03)
    iso_model = fit_isotonic_pava(np.max(p_arr, axis=1), (pred == y_arr).astype(np.float64)) if len(y_arr) else {"x": [0.0, 1.0], "y": [0.5, 0.5]}
    manifest_sha = str(qual_rows[0].get("manifest_sha256") or "") if qual_rows else ""

    report = {
        "manifest_sha256": manifest_sha,
        "mode": mode,
        "n_evaluated": int(len(y_arr)),
        "kappa": kappa,
        "unclear_recall": unc_rec,
        "sign_flip_rate": flip_rate,
        "ece": ece,
        "head_c_acc": float(np.mean(cat_hits)) if cat_hits else None,
        "v3_cat_acc": float(np.mean(v3_cat_hits)) if v3_cat_hits else None,
        "passed": passed,
        "rubric_version": RUBRIC_VERSION,
        "prompt_sha256": PROMPT_SHA256,
    }
    return report, iso_model


def write_targets_parquet(rows_out: list[dict[str, Any]], out_path: Path) -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        """CREATE TABLE targets (
            item_id VARCHAR,
            manifest_sha256 VARCHAR,
            q_tone DOUBLE[],
            w_tone DOUBLE,
            teacher_category VARCHAR,
            w_cat DOUBLE,
            teacher_source VARCHAR,
            who VARCHAR,
            what VARCHAR,
            when_where VARCHAR,
            how_mechanism VARCHAR,
            deciding_terms_present BOOLEAN,
            has_offsetting_drivers BOOLEAN
        )"""
    )
    if rows_out:
        con.executemany(
            "INSERT INTO targets VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                [
                    r["item_id"],
                    r["manifest_sha256"],
                    r["q_tone"],
                    r["w_tone"],
                    r["teacher_category"],
                    r["w_cat"],
                    r["teacher_source"],
                    r["who"],
                    r["what"],
                    r["when_where"],
                    r["how_mechanism"],
                    r["deciding_terms_present"],
                    r["has_offsetting_drivers"],
                ]
                for r in rows_out
            ],
        )
    con.execute(f"COPY targets TO '{out_path.as_posix()}' (FORMAT PARQUET)")


DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env_file(path: Path = DEFAULT_ENV_FILE) -> list[str]:
    """Load KEY=VALUE lines from a .env file into os.environ (no dependency). A variable already set in the
    environment wins. Blank lines, '#' comments and an 'export ' prefix are allowed; one pair of matching
    quotes around a value is removed. Returns the names it set (never the values)."""
    if not path.is_file():
        return []
    set_names = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not key.replace("_", "").isalnum():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if key not in os.environ and value:
            os.environ[key] = value
            set_names.append(key)
    return set_names


def _make_live_clients(reasoning_model: str, thinking_level: str):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is required unless --dry-run or --replay is set: set it in your terminal, or put "
            f"GEMINI_API_KEY=... in {DEFAULT_ENV_FILE} (see .env.example)."
        )
    from google import genai  # lazy import so offline tests/dry-runs work without google-genai

    sdk_ver = getattr(genai, "__version__", "unknown")
    d2_client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    r_client = genai.Client(api_key=api_key)

    def call_d2(row: dict[str, Any]) -> dict[str, Any]:
        prompt = build_decision2_prompt(row)
        res = d2_client.decisions.create(model="gemini-decision-2", input=prompt, questions=DECISION_QUESTIONS)
        return parse_decision2_response(row, prompt, res, sdk_ver)

    def call_5w1h(row: dict[str, Any]) -> dict[str, Any]:
        prompt = build_5w1h_prompt(row)
        inter = r_client.interactions.create(
            model=reasoning_model,
            input=prompt,
            system_instruction=SYSTEM_5W1H,
            store=False,
            generation_config={"thinking_level": thinking_level},
            response_format={"type": "text", "mime_type": "application/json", "schema": SCHEMA_5W1H},
        )
        return parse_5w1h_response(row, prompt, inter.output_text, reasoning_model, thinking_level, sdk_ver)

    return call_d2, call_5w1h


def cmd_qualify(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d2_log = out_dir / "gemini_decision2_calls.jsonl"
    r_log = out_dir / "reasoning_5w1h_calls.jsonl"

    hist_path = out_dir / "qualification_history.json"

    train_gold = load_parquet_rows(Path(args.dataset), "split = 'train' AND gold_direction IS NOT NULL")
    history = load_qual_history(out_dir, d2_log, r_log)

    if args.replay:
        # Re-evaluate the latest round from its cached answers only; never calls the teacher.
        if not history:
            raise QualificationError("Nothing to replay: no qualification round has run.")
        last = history[-1]
        ids = set(last["item_ids"])
        qual_rows = [r for r in train_gold if r["item_id"] in ids]
        rubric = last["rubric_version"]
        rnd = last["round"]
    else:
        rnd = len(history) + 1
        if any(h["passed"] for h in history):
            raise QualificationError(f"Round {history[-1]['round']} already passed; no further qualification is needed.")
        if rnd > MAX_QUAL_ROUNDS:
            raise QualificationError(f"Qualification failed {len(history)} time(s); spec §4.0 allows {MAX_QUAL_ROUNDS} rounds. Phase 2 stops.")
        if history and history[-1]["rubric_version"] == RUBRIC_VERSION:
            raise QualificationError(f"Round {rnd} needs a rubric change first: the last round already used {RUBRIC_VERSION}.")
        exclude = {i for h in history for i in h["item_ids"]} | all_sent_ids(d2_log, r_log, other_than_version=RUBRIC_VERSION)
        qual_rows = select_qualification_sample(train_gold, per_class=args.per_class, seed=41 + rnd, exclude_ids=exclude)
        rubric = RUBRIC_VERSION
    assert_train_only(qual_rows)

    d2_cache = load_jsonl_cache(d2_log, rubric_version=rubric)
    r_cache = load_jsonl_cache(r_log, skip_dropped=False, rubric_version=rubric)

    if args.dry_run:
        todo_d2 = sum(1 for r in qual_rows if r["item_id"] not in d2_cache) if args.mode in ("hybrid", "decision2") else 0
        todo_r = sum(1 for r in qual_rows if r["item_id"] not in r_cache) if args.mode in ("hybrid", "reasoning") else 0
        n_excl = 0 if args.replay else len(exclude)
        print(f"DRY RUN qualify: round={rnd}, rubric={rubric}, n={len(qual_rows)}, excluded_already_used={n_excl}, "
              f"mode={args.mode}, todo_d2={todo_d2}, todo_5w1h={todo_r}")
        return 0

    if not args.replay:
        call_d2, call_5w1h = _make_live_clients(args.reasoning_model, args.thinking_level)
        if args.mode in ("hybrid", "decision2"):
            _run_batch(qual_rows, d2_cache, d2_log, call_d2, args.workers, "qual-d2")
        if args.mode in ("hybrid", "reasoning"):
            _run_batch(qual_rows, r_cache, r_log, call_5w1h, args.workers, "qual-5w1h")

    report, iso_model = evaluate_qualification(qual_rows, d2_cache, r_cache, args.mode)
    report.update({"round": rnd, "rubric_version": rubric, "item_ids": sorted(r["item_id"] for r in qual_rows)})
    if args.replay:
        report["prompt_sha256"] = history[-1].get("prompt_sha256")
    else:
        history.append({k: report[k] for k in ("round", "rubric_version", "prompt_sha256", "passed", "kappa", "item_ids")})
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / f"qualification_report_round{rnd}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "qualification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "isotonic_w_map.json").write_text(json.dumps(iso_model, indent=2), encoding="utf-8")
    shown = {k: v for k, v in report.items() if k != "item_ids"}
    print("Qualification Report:", json.dumps(shown, indent=2))
    if not report["passed"] and not args.allow_failed_qual:
        return 1
    return 0


def cmd_distill(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qual_path = out_dir / "qualification_report.json"
    iso_path = out_dir / "isotonic_w_map.json"

    pool_rows = load_parquet_rows(
        Path(args.dataset),
        "split = 'train' AND is_routine_v3 = FALSE AND gold_direction IS NULL",
    )
    assert_train_only(pool_rows)
    manifest_sha = str(pool_rows[0]["manifest_sha256"]) if pool_rows else ""

    if not args.dry_run:
        if not qual_path.exists() or not iso_path.exists():
            raise QualificationError(f"Qualification report/map missing in {out_dir}. Run `qualify` first.")
        qual = json.loads(qual_path.read_text(encoding="utf-8"))
        if qual.get("manifest_sha256") != manifest_sha:
            raise QualificationError("Qualification manifest_sha256 does not match dataset.")
        if qual.get("rubric_version") != RUBRIC_VERSION or qual.get("prompt_sha256") != PROMPT_SHA256:
            raise QualificationError(
                f"Qualification used rubric {qual.get('rubric_version')} / prompt {str(qual.get('prompt_sha256'))[:12]}, "
                f"but this script is {RUBRIC_VERSION} / {PROMPT_SHA256[:12]}: re-qualify (spec §4.0)."
            )
        if not qual.get("passed") and not args.allow_failed_qual:
            raise QualificationError("§4.0 teacher qualification failed; refusing to distill.")

    p1_probs = None
    if args.p1_train_preds:
        p1_rows = load_parquet_rows(Path(args.p1_train_preds))
        p1_probs = {r["item_id"]: np.array(r["p_tone"], dtype=np.float64) for r in p1_rows}

    mined_rows = select_active_mining_pool(pool_rows, budget=args.budget, p1_probs_by_id=p1_probs)
    assert_train_only(mined_rows)

    d2_log = out_dir / "gemini_decision2_calls.jsonl"
    r_log = out_dir / "reasoning_5w1h_calls.jsonl"
    d2_cache = load_jsonl_cache(d2_log)
    r_cache = load_jsonl_cache(r_log, skip_dropped=False)

    if args.dry_run:
        rss_n = sum(1 for r in mined_rows if r["source_id"] in RSS_SECONDARY_SOURCES)
        off_n = len(mined_rows) - rss_n
        print(f"DRY RUN distill: pool={len(pool_rows)}, mined={len(mined_rows)} (RSS/SEBI={rss_n}, filings={off_n}), mode={args.mode}")
        return 0

    iso_model = json.loads(iso_path.read_text(encoding="utf-8"))
    if not args.replay:
        call_d2, call_5w1h = _make_live_clients(args.reasoning_model, args.thinking_level)
        if args.mode in ("hybrid", "decision2"):
            _run_batch(mined_rows, d2_cache, d2_log, call_d2, args.workers, "distill-d2")
        if args.mode == "reasoning":
            r_targets = mined_rows[: args.max_reasoning] if args.max_reasoning else mined_rows
            _run_batch(r_targets, r_cache, r_log, call_5w1h, args.workers, "distill-5w1h")
        elif args.mode == "hybrid":
            rss_rows = [r for r in mined_rows if r["source_id"] in RSS_SECONDARY_SOURCES]
            uncertain_filings = []
            for r in mined_rows:
                if r["source_id"] not in RSS_SECONDARY_SOURCES:
                    rec = d2_cache.get(r["item_id"])
                    if rec and max(rec["answers"]["polarity"]["probabilities"].values()) < args.uncertainty_threshold:
                        uncertain_filings.append(r)
            r_targets = rss_rows + uncertain_filings
            if args.max_reasoning:
                r_targets = r_targets[: args.max_reasoning]
            _run_batch(r_targets, r_cache, r_log, call_5w1h, args.workers, "distill-5w1h")

    targets_out = []
    for row in mined_rows:
        iid = row["item_id"]
        d2_rec = d2_cache.get(iid) if args.mode in ("hybrid", "decision2") else None
        r_rec = r_cache.get(iid) if args.mode in ("hybrid", "reasoning") else None
        fused = fuse_teacher_outputs(d2_rec, r_rec, str(row["source_id"]))
        if fused is None:
            continue
        q_tone, t_cat, t_src = fused
        w_tone = float(predict_isotonic_pava(iso_model, np.array([float(np.max(q_tone))]))[0])
        parsed = (r_rec or {}).get("parsed") or {}
        w_cat = float(np.clip(float(parsed.get("confidence", 0.8)), 0.1, 1.0)) if t_cat else 0.0
        targets_out.append({
            "item_id": iid,
            "manifest_sha256": manifest_sha,
            "q_tone": [float(x) for x in q_tone],
            "w_tone": w_tone,
            "teacher_category": t_cat,
            "w_cat": w_cat,
            "teacher_source": t_src,
            "who": parsed.get("who"),
            "what": parsed.get("what"),
            "when_where": parsed.get("when_where"),
            "how_mechanism": parsed.get("how_mechanism"),
            "deciding_terms_present": parsed.get("deciding_terms_present"),
            "has_offsetting_drivers": parsed.get("has_offsetting_drivers"),
        })

    out_parquet = out_dir / "phase2_teacher_targets.parquet"
    write_targets_parquet(targets_out, out_parquet)
    print(f"Exported {len(targets_out)} teacher targets -> {out_parquet}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline 5W1H Teacher -> Reasoning LLM distillation for FinBERT-India-v2.")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("qualify", "distill"):
        sp = sub.add_parser(name)
        sp.add_argument("--dataset", default="storage/finbert_v2/imrl_nlp_v2.parquet")
        sp.add_argument("--out-dir", default="storage/finbert_v2/teacher_labels")
        sp.add_argument("--mode", choices=("hybrid", "decision2", "reasoning"), default="hybrid")
        sp.add_argument("--reasoning-model", default="gemini-4-hydrogen")
        sp.add_argument("--thinking-level", choices=("low", "medium", "high", "xhigh"), default="medium")
        sp.add_argument("--workers", type=int, default=4)
        sp.add_argument("--dry-run", action="store_true")
        sp.add_argument("--replay", action="store_true")
        sp.add_argument("--allow-failed-qual", action="store_true")
        if name == "qualify":
            sp.add_argument("--per-class", type=int, default=75)
        else:
            sp.add_argument("--budget", type=int, default=5000)
            sp.add_argument("--uncertainty-threshold", type=float, default=0.80)
            sp.add_argument("--max-reasoning", type=int, default=None)
            sp.add_argument("--p1-train-preds", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    loaded = load_env_file()
    if loaded:
        print(f"Loaded from {DEFAULT_ENV_FILE.name}: {', '.join(loaded)}")
    if args.cmd == "qualify":
        return cmd_qualify(args)
    return cmd_distill(args)


if __name__ == "__main__":
    raise SystemExit(main())

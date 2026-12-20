# FinBERT-India-v2: Engineering & Validation Spec

* Status: **v1.4, approved for implementation.** v1.0 was audited by Antigravity and its flags are decided in §9.
  v1.1 was built in commit `35ec036` and reviewed in `docs/finbert_india_v2_review_2026-12-20.md`; the
  amendments from that review are listed in §10. v1.3 (§11) follows Colab run 1 and adds a val-gate preview, a
  holdout budget, run provenance and a calibration check. v1.4 (§12) follows the failed first teacher
  qualification: it states the rubric's precedence rule precisely and allows one re-qualification on a fresh sample.
  Owner of taxonomy, rubric, reward and gates: Claude (Opus 5.5).
* Written 2026-12-20 from `storage/imrl.duckdb` (read-only) and the 48 archived review files in
  `storage/reviews/imported/`. Every number below marked *(measured)* was measured for this spec; Antigravity's
  exporter must re-derive each one and fail loudly on a mismatch above 2%.
* Scope: v2 in FP16 on a Colab T4. ONNX/INT8 and Kairos integration stay deferred until v2 passes §7.

---

## 0. Findings that changed the proposal

| # | Finding *(measured)* | Consequence |
|---|---|---|
| F1 | ProsusAI/finbert labels **414 of 425** gold-positive NSE filings (almost all order wins) and **883 of 950** gold-unclear NSE filings as `neutral`. | ProsusAI soft scores are **excluded from all training targets** (§1.3). |
| F2 | On RSS, ProsusAI is usable on polar items (gold pos→pos 374/502, gold neg→neg 324/380) but calls 127 of 152 gold-unclear (mostly "mixed") items polar. | ProsusAI is used only as an RSS baseline and as an RSS mining-disagreement signal. |
| F3 | Two pilot batches (`20261112T160040_b8016c`, `20261112T160118_18d679`, 70 items, interactive) have 99% low confidence and 49% agreement, against 86% in later NSE batches. | Excluded (§1.2). No other batch drifts: per-subcategory labels from the Opus 4.6, 4.8 and 5.5 batches match (credit_rating, fund_raising and exchange_clarification are always `unclear`; order_win is always `positive`). |
| F4 | `unclear` covers two different things: **info-absent** filings (subject-line only; ~659 NSE rationales cite a missing attachment or terms) and **mixed** RSS items (~99 rationales cite offsetting drivers). | Keep 4 classes; add a derived `unclear_reason` column, used only for diagnostic slices (§1.1). |
| F5 | NSE gold has only **31 negatives**; 380 of the 411 gold negatives are RSS. | Negative recall is gated per stratum. Do not expect NSE negatives to be learned in v2. |
| F6 | RSS intraday items that name a stock have a **21.2%** shock rate in train, against 6.4% for all stocks and 12.8% for NSE non-routine pre/after-hours filings. RSS headlines report moves ("shares jump 8%"). | Head V trains on **NSE official filings published pre-market or after hours only**. RSS is masked (§2.4). |
| F7 | `returns_daily` ends **2026-12-11**, so the holdout (≥ 2026-12-07) has 5 return sessions and **~2 positive** NSE pre/after shocks. | Head V cannot be gated now. It ships disabled until returns are backfilled (§7, G9). |
| F8 | On the 2026-12-07 to 12-11 RSS pre/after slice, raw \|z\|≥2 is 19.4% but market-adjusted is 5.6%: a market-wide day inflates raw shocks. | Use the **market-adjusted** z (§2.4). |
| F9 | Reviews are exported materiality-first (`review.py` ORDER BY), so gold is **not a random sample** of non-routine items. | Holdout metrics describe the material-first mix. A random audit stratum is requested going forward (§8). |
| F10 | `Vansh180/FinBERT-India-v1` is `BertForSequenceClassification` from `yiyanghkust/finbert-tone` (vocab 30,873), `id2label = {0: positive, 1: neutral, 2: negative}`. ProsusAI's order differs. | Map baseline labels **by name, never by index** (§6). |

---

## 1. Label taxonomy

### 1.1 Tone classes (Head T): keep 4

`positive | negative | neutral | unclear`. Definitions are the `imrl-news-review` rubric, made explicit where
the gold disagreed with itself (8 near-duplicate conflicts, all `neutral` vs `unclear` on allotments and
acquisitions):

| Class | Rule (judged from the text only; not a price forecast) |
|---|---|
| `positive` | Text states something favourable for the named entity: order win or LoA (**also when its value is not stated**), buyback, dividend, bonus, rating upgrade, stated profit growth, approval received; for macro items, favourable data or policy. |
| `negative` | Delay, default, penalty, rating downgrade, stated loss or decline, fraud, adverse ruling, suspension; for macro items, unfavourable data or policy. |
| `neutral` | The text is **complete** and its content has no favourable or unfavourable implication: ESOP/ESPS allotment, incorporation of or capital infusion into the company's own subsidiary, procedural timeline change, rating reaffirmed (stated), scheduled meeting; and **informational items** (explainers, watch-lists, data releases or reports) stated without a favourable or unfavourable reading. |
| `unclear` | (a) **info-absent**: the substance is not in the text, e.g. subject-line-only filings ("Credit Rating", "Acquisition", "Allotment of Securities" without terms, results without figures, "Update on earlier intimation" without the update), or exchange clarification and volume queries awaiting a response; or (b) **mixed**: the text states both favourable and unfavourable drivers with no clear net tone. |

**Precedence (amended v1.4):** an action whose direction is **inherent** keeps that direction when its size or
value is missing: an order win is positive, a default or penalty negative. An action whose direction **depends
on its terms** (acquisition, fund raising, allotment, an unnamed rating action, results without figures) is
`unclear` when the terms are missing, never `neutral`. A complete text with no implication is `neutral`:
`unclear` is never used merely because an item has no tone. These rules state the convention the reviews
already follow (369 of 371 reviewed NSE order-win filings are labelled `positive` *(measured)*); they do not relabel any gold.

Derived column `unclear_reason ∈ {info_absent, mixed, other}` for gold `unclear` rows, assigned by regex on
the review rationale (`attachment|not stated|does not (say|state)|no (terms|details)|subject only|awaited` → `info_absent`;
`mixed|offset|against|but |however|balanced` → `mixed`; both or neither → `other`). It is for diagnostics only, never a training target.

### 1.2 Gold set and weights

* Source: `event_reviews` (2,830 rows = 2,830 distinct items *(measured)*). If an item ever has more than one review, keep the latest.
* **Exclude** the 70 rows from the two pilot batches in F3. Train gold ≈ 1,697.
* **Equal weight** for all remaining reviews. Do **not** down-weight `confidence = low`: 566 of 758 low-confidence
  reviews are `unclear` *(measured)*, so down-weighting would bias the model against `unclear`.
* Tone class weights: `w_c = sqrt(N / (4·N_c))`, computed on train gold only, then normalised to mean 1.

### 1.3 ProsusAI/finbert cached scores

**Omitted from every training target in Phase 1 and Phase 2** (F1, F2). Allowed uses: (i) baseline, (ii) the
RSS-only disagreement term in active mining (§4.2).

### 1.4 Model input

```
NSE filings:  "[SRC: nse_announcements] [CO] — {summary with every occurrence of the company name replaced by [CO]}"
All others:   "[SRC: {source_id}] {title} — {summary}"
max_length = 256 (v1.3; run 1 used 192), truncation = "only_first"; log the truncation rate per source (expected < 1%).
```

The `[CO]` mask stops the model memorising frequent filers over six weeks of data. Plain-text tags are used;
no new special tokens are added. Baselines get their native input, `"{title} — {summary}"`, with no tags or mask.

---

## 2. Heads

The shared encoder is `Vansh180/FinBERT-India-v1` (CLS pooled). Each head is a `Linear(768→k)` with dropout 0.1.

### 2.1 Head T: tone (4-class softmax), primary
Targets come from gold only (§1.2). Loss is cross-entropy with class weights.

### 2.2 Head C: event category (13-class softmax), added
* Classes: `review.CATEGORIES` (13).
* Targets: reviewer `category` (weight 1.0); otherwise the v3 extractor `category` for non-routine items (weight 0.3). Routine items are masked.
* **`is_systemic` is derived, not a head:** `P_sys = Σ P(c)` over `c ∈ {rbi_policy, economic_release, government_policy, global_economy, geopolitics, market_commentary}` (the same set as `association.MARKET_CATS`).

### 2.3 Head N: routine noise (sigmoid)
* Target: `events.sentiment_model LIKE 'skipped%'` (v3), on all items.
* This head distils a regex. Its value is in generalising to phrasing the regex misses, so it is gated for sanity only (G8), and its disagreements with the regex go to the review queue.

### 2.4 Head V: causal vol-shock (sigmoid)
* **Eligible rows:** `source_id = 'nse_announcements'` (routine and non-routine); published `< 09:15` or `≥ 15:30` IST;
  a linked `stock` entity with series `EQ`; at least 40 prior returns; median turnover over the previous 20 sessions ≥ ₹1 crore.
  If several stocks are linked, the label is 1 if any linked stock shocks.
* **Excluded:** RSS (F6). NSE intraday filings are excluded too: their day-t return mixes pre- and post-release
  moves, and t+1 measures continuation rather than reaction. Keep them as a diagnostic slice only.
* **Target:** `|z_adj| ≥ 2.0` on `events.session_date` (which already rolls forward past 15:30), where
  `z_adj = (r_i,t − r_NIFTY50,t) / σ_i` and `σ_i` = sample stdev of `(r_i − r_NIFTY50)` over the 60 prior sessions, **ending at t−1**. β = 1; a sector-adjusted variant is deferred.
* Loss: unweighted BCE, kept unweighted to preserve calibration.
* Turnover is stored in rupees, so the floor is `median_turnover_prev20 ≥ 1e7`.
* **Audit baseline (train, with the floor):** non-routine 1,182 rows, 142 positives (12.0%); routine 1,467 rows, 137 positives (9.3%). These are Antigravity's counts; Claude's independent recount (1,169/138 and 1,456/136) is within 1.1%. The exporter asserts these within ±2%.

### 2.5 Combined loss (Phase 1)

```
L = 1.0·CE_T + 0.3·CE_C + 0.2·BCE_N + 0.5·BCE_V      (each term masked to rows that have that target)
```

---

## 3. Phase 1 training (Colab T4, FP16)

```json
{
  "base_model": "Vansh180/FinBERT-India-v1",
  "max_length": 192, "batch_size": 32, "fp16": true,
  "epoch_1": {"train": "heads only, encoder frozen", "lr_heads": 1e-3},
  "epochs_2_5": {"train": "full", "lr_encoder": 2e-5, "lr_heads": 2e-4, "layerwise_lr_decay": 0.9},
  "optimizer": "AdamW", "weight_decay": 0.01, "warmup_ratio": 0.06, "scheduler": "linear",
  "seeds": [13, 42, 7],
  "checkpoint_selection": "max val tone Macro-F1 (gold, 4-class)",
  "calibration": "per-head temperature scaling fitted on val only, on float64 logits; must pass the B4 check (§11)",
  "report": "all three seeds (mean ± sd); promote the best val seed"
}
```

### Splits and leakage assertions (all must pass, or the run aborts)

| ID | Assertion |
|---|---|
| L1 | Split by `events.session_date`: train ≤ 2026-11-29, val 2026-11-30 to 12-06, test ≥ 2026-12-07. Rows with NULL `session_date` (13 *(measured)*) are dropped. |
| L2 | **Same-story dedup (amended v1.2).** It removes only *the same story* reported twice; recurring events and recurring boilerplate are separate items, and production will see them too. **Edge:** two items are linked only if their trading-session ordinals differ by **≤ 3** **and** either (a) their 5-gram Jaccard on lowercased `\w+` tokens of `text_raw` is ≥ 0.8, or (b) they share a company (a linked stock symbol, or the normalised NSE title) and `subcategory_v3`. No edge without the time condition. **Drop:** an item gets `dedup_dropped_from_eval = True` only if it has a **direct edge** to an item in an earlier split (train < val < test). Membership of a connected cluster is not enough. **Cluster id:** connected components of these time-bounded edges, used only as the bootstrap resampling unit. Report the drops per split. On the current data, expect single-digit holdout drops (the v1.1 build dropped 55; 2 of those were genuine). |
| L3 | Every σ, turnover and return window ends strictly before `session_date`. Unit test: shifting any future return must not change any label. |
| L4 | The active-mining pool and every teacher call use **train-period items only**. No val or test item is ever sent to the teacher. |
| L5 | Temperatures, the decision rule and checkpoints are fitted on val only. The holdout is gold with `session_date ≥ 2026-12-07` **and** `reviewed_at_utc ≤ 2026-12-20 09:02:52` (610 items, through batch `20261220T090113_994027`). Its item_ids and gold labels are frozen to a SHA-256 manifest **before** the first holdout evaluation. Holdout scoring is a separate script, not a notebook cell. It refuses to run without the manifest and appends every run (candidate, time, metrics) to an append-only ledger. Each candidate is scored once. Each ledger row also records the SHA-256 of the predictions file and of every baseline predictions file. The scorer refuses a predictions hash already in the ledger, whatever the candidate is called. |
| L6 | Report an **unseen-company** holdout slice (companies with no train item). |
| L7 | Gold reviews created after the freeze cutoff never enter train, val or the holdout. Those with `session_date ≥ 2026-12-21` form the prospective set (§7). Those with an earlier `session_date` are unused. |
| L8 | The exporter opens `imrl.duckdb` with `read_only=True`. If the file is locked (the scheduled `imrl news` run holds it at about 09:00 and 19:00 IST), it exits with a clear message and never copies or forces the file. |
| L9 | **Val-gate preview (v1.3).** A candidate may be scored on the holdout only if its val report shows it passing G1–G6, G8 and G10 and the RSS part of G7, on val eval gold (non-dropped), computed with `v2_metrics` against the same baselines. The scorer refuses a candidate without a passing val report. Passing on val is necessary, not sufficient: val was also used to choose the epoch and seed. |
| L10 | **Holdout budget (v1.3).** At most **3** candidates may ever be scored on this holdout (manifest `e3ae5e06…`). The scorer refuses a 4th. After that, promotion evidence comes only from the prospective set (§7). Used so far: 0. |

---

## 4. Phase 2: teacher distillation (`gemini-decision-2`)

> API mapping (decided in §9, Flag 3): all four questions go in one request per item. Q1 and Q2 use `choice` with
> the keys `yes | no | unknown`; Q3 uses `choice` with the four tone keys; Q4 uses `score` 0..3. `noul` is not
> used. The run manifest records the SDK version and each raw response.

### 4.0 Teacher qualification gate (Phase 2 does not run unless it passes)

Run the teacher **blind** on 300 train-split gold items, stratified 75 per tone class and drawn from both NSE and RSS. Required:
Cohen's κ ≥ 0.60 on 4-class polarity; `unclear` recall ≥ 0.70; sign-flip rate (pos↔neg) ≤ 3%.
Fit an isotonic map from teacher confidence to empirical accuracy on these 300 items; that map gives `w(x)` in §4.3.

**Re-qualification (v1.4).** A failed qualification burns its sample: its items are now known and may not be
used to judge a revised teacher. At most **one** re-qualification is allowed. It needs a rubric change written
into this spec first, and runs on a fresh stratified sample (75 per class) that excludes **every item ever sent
to the teacher**. If it fails, Phase 2 stops for v2. Each qualification report records its round, the rubric
version, the SHA-256 of the exact prompt and question set, and the item ids. Cached teacher answers are reused
only under the same rubric version. Distillation refuses a report whose rubric version differs from the script's.

### 4.1 Teacher instructions (exact text)

```text
You are labelling Indian market news items for a research dataset. Judge ONLY the text given below
(source, headline, summary). Do not use outside knowledge about the company, the date, prices, or later
events. This is not a price forecast.

SOURCE: {source_id}
HEADLINE: {title}
SUMMARY: {summary}

Q1 is_noise [yes | no | unknown]
Is this a routine administrative disclosure that by its nature carries no new information about the
business or its value? YES: trading-window closure, newspaper copies of notices, loss of share certificates,
investor or analyst meet schedules, ESOP/ESPS allotment, compliance certificates (e.g. Reg 74(5), Reg 40(9)),
RTA or address changes. NO: anything that states results, orders, ratings, deals, defaults, penalties,
policy decisions, or any market or macro news. UNKNOWN: the text alone does not show whether it is routine.

Q2 is_systemic_event [yes | no | unknown]
Is the item mainly about the market or economy as a whole rather than one company or a few companies?
YES: RBI policy, government, budget or tax policy, economic data releases (CPI, GDP, IIP, PMI), global
economy or foreign central banks, geopolitics, broad market commentary (index wraps, FII/DII flows), and
regulation that applies to an entire sector. NO: company-specific items, including large companies.

Q3 polarity [positive | negative | neutral | unclear]
The tone of the news for the named entity (for systemic items, for Indian markets).
- positive: the text states something favourable: order win or letter of award (also when the order value
  is not stated), buyback, dividend, bonus, rating upgrade, stated profit growth, approval received;
  favourable data or policy.
- negative: delay, default, penalty, rating downgrade, stated loss or decline, fraud, adverse ruling,
  suspension; unfavourable data or policy.
- neutral: the text is COMPLETE and has no favourable or unfavourable implication: ESOP allotment,
  incorporation of or capital infusion into its own subsidiary, procedural timeline change, rating reaffirmed,
  scheduled meeting; and informational items (explainers, watch-lists, data releases or reports) stated
  without a favourable or unfavourable reading.
- unclear: (a) the deciding facts are not in the text: subject-line-only filings such as "Credit Rating",
  "Acquisition", "Allotment of Securities" without terms, results without figures, "update on earlier
  intimation" without the update, or exchange clarification or volume queries awaiting a reply; or
  (b) the text states both favourable and unfavourable drivers with no clear net tone.
RULES: An action whose direction is inherent keeps it when its size or value is missing (an order win is
positive; a default or penalty is negative). An action whose direction depends on its terms (acquisition, fund
raising, allotment, an unnamed rating action, results without figures) is "unclear" when the terms are missing,
never "neutral". Do not answer "unclear" merely because an item has no tone: a complete text with no
implication is "neutral".

Q4 vol_impact [score 0..3]
How likely is this news, as written, to cause an unusually large one-day move in the named stock (or in the
Nifty for systemic items)? 0 = no plausible effect; 1 = minor; 2 = material for a small or mid cap;
3 = likely large move (major order relative to company size, stated results surprise, default, fraud,
downgrade below investment grade, large M&A). If the text is info-absent, score from what is stated only.
```

**Few-shot exemplars** (templated, no publisher text): include one each of order win → positive; "Credit Rating"
subject only → unclear; ESOP allotment → neutral; exchange volume query awaiting response → unclear; stated
default or penalty → negative; market wrap with offsetting drivers → unclear; RBI holds rate, text complete → neutral.
v1.4 adds two: a subject-only order-win filing with no value → positive; an explainer with no favourable or
unfavourable reading → neutral. Exemplars are synthetic; none may quote an item from any split.

### 4.2 Active mining (train-period, non-routine, unreviewed items only)

```
s(x) = 0.5·H(p_P1,T)/ln4  +  0.3·JS(p_P1 ‖ p_ProsusAI)  +  0.2·surprise(x)
  JS:        RSS only. P1 neutral+unclear are merged to compare with 3-class ProsusAI. For NSE this term is 0 and its weight moves to H (0.8·H + 0.2·surprise).
  surprise:  1[|z_adj| ≥ 2, NSE pre/after-hours, as in §2.4] × (p_P1(neutral) + p_P1(unclear))
Diversity per batch: at most 2 items per company, at most 25% per subcategory, at most 1 item per dedup cluster (L2).
```

The train pool is roughly the size of the 4–6k budget, so in practice nearly all of it gets labelled. The
ordering matters only when the budget is capped and as the corpus grows.

### 4.3 Phase 2 objective (epochs 6–8)

```
L2 = CE_T(gold) + 0.5 · w(x) · KL(q_teacher ‖ p_θ)  +  0.1 · KL(p_ref ‖ p_θ)      [p_ref = frozen calibrated Phase-1 model]
     + the Phase-1 C/N/V terms on their usual targets (prevents drift)
q_teacher: the teacher's probabilities if returned, else the one-hot choice smoothed with ε = 0.1.
w(x):      the isotonic-calibrated teacher accuracy from §4.0.
lr_encoder 1e-5, 3 epochs, same checkpoint rule and calibration as Phase 1.
```

Q1, Q2 and Q4 answers are **logged for audit and as v3 candidates; in v2 they are never training targets.**
Market outcomes are the ground truth for Head V, not a teacher's opinion of impact.

### 4.4 Rejected: training-time asymmetric reward alignment

Maximising the expected reward `E_{a∼π}[R(y*,a)]` drives π toward a deterministic argmax. That destroys the
calibration that G5 requires, and it rewards learning the cost matrix instead of the text. **The decision:**
train for calibrated probabilities, then apply R **at decision time** (§5). This is exact, has zero variance,
and R can be retuned later without retraining.

---

## 5. Asymmetric payoff matrix and decision rule

```json
{
  "actions": ["positive", "negative", "neutral", "unclear"],
  "R": {
    "positive": [ 1.0, -2.0, -0.3, -0.2],
    "negative": [-3.0,  1.0, -0.3, -0.2],
    "neutral":  [-1.0, -1.0,  0.3,  0.2],
    "unclear":  [-1.0, -1.0,  0.2,  0.3]
  },
  "rows": "true label y*", "cols": "action a",
  "decision": "a* = argmax_a Σ_y p_cal(y|x) · R(y, a)"
}
```

* A sign flip that buys into bad news costs −3, and avoiding good news costs −2: the asymmetry suits a long-biased book.
* A polar call on a non-polar item costs −1, because it trades noise.
* Abstaining on a true polar item costs only −0.2, a missed opportunity.
* Confusing neutral with unclear is nearly free; neither is a signal.
* Implied threshold: act on `positive` only when the calibrated P(pos) is above about 0.52 with no negative mass, rising as P(neg) grows.
* R is tuned on **val** only. Report the mean realised payoff `mean R(y*, a*)` on the holdout as a metric (G6).

---

## 6. Baselines (identical holdout, identical metrics)

| Baseline | Notes |
|---|---|
| `Vansh180/FinBERT-India-v1` | 3-class; map labels by name. |
| `ProsusAI/finbert` | 3-class; map labels by name. Use fresh inference, not the cached scores (to rule out version skew). |
| v3 rules extractor | `events.direction` as stored. It has no probabilities: it is scored on Macro-F1, `unclear` recall, sign-flip and payoff (using its label as the action), and it is left out of G5. |
| Non-text LR (Head V only) | Features: subcategory one-hot, routine flag, log prior-60d σ, log prior-20d turnover, weekday. L2-regularised logistic regression, fitted on train eligible rows, with C chosen on val. G9's ΔAUROC CI is a **paired** clustered bootstrap (same resample for v2 and the LR). |

**4-class adapter for the 3-class baselines (amended v1.2).** Fit a multinomial logistic regression on **val gold**
that maps the baseline's three log-probabilities to the four tone classes. Use L2 regularisation, with C chosen by
5-fold CV inside val, folds grouped by dedup cluster. Its output is the baseline's `p_tone` for every metric:
Macro-F1, ECE, Brier and the argmax-R payoff. It is the "fit on val" step that §6 requires, and it gives the
baselines honest, calibrated probabilities. Do not use hand-built `unclear` mass (the v1.1 `clip(1 − max_p/τ, 0.55, 1)`
construction). τ_b (the `max p < τ` abstention threshold tuned on val) is still computed and reported as a
diagnostic, but no gate uses it.

---

## 7. Go / No-Go gates

All gates are measured on the **frozen holdout gold** (§L5) and reported overall, for NSE and for RSS. CIs come
from 2,000 bootstrap resamples stratified by source and clustered by dedup cluster (L2 components). Every delta
CI is **paired**: candidate and comparator are scored on the same resample. With 610 holdout items, the Macro-F1 95% CI
half-width is roughly ±0.04, so small deltas are tested for non-inferiority rather than superiority.

### Phase 1: required for any promotion

| Gate | Metric | Threshold |
|---|---|---|
| G1 | Tone Macro-F1, 4-class | ≥ 0.65 **and** ≥ best baseline + 0.08, with the CI lower bound of the delta > 0 |
| G2 | `unclear` recall / precision | recall ≥ 0.75 overall and ≥ 0.80 on NSE; precision ≥ 0.65 |
| G3 | Sign-flip rate (pos↔neg among gold polar) | ≤ 3% and ≤ the best baseline |
| G4 | `negative` recall, RSS | ≥ 0.70 |
| G5 | Calibration (tone) | top-label ECE (15 equal-mass bins) ≤ 0.05; multiclass Brier < every baseline's |
| G6 | Mean payoff under R (§5) | > 0 and ≥ the best baseline |
| G7 | Robustness | RSS Macro-F1 ≥ ProsusAI's RSS Macro-F1. Unseen-company slice (L6): always reported, but gated (Macro-F1 ≥ overall − 0.07) only when the slice has **≥ 100** eval items. The current holdout has 28, so the gate is informational for v2. |
| G8 | Head N (sanity) | PR-AUC vs the regex ≥ 0.97; export the 50 largest disagreements to the review queue |
| G9 | Head V (separate switch) | evaluated only once the holdout has ≥ 100 positive eligible rows (needs `returns_daily` backfilled well past 2026-12-11). AUROC ≥ 0.60 **and** ΔAUROC ≥ +0.02 over the non-text LR, with CI lower bound > 0. Until then, or on failure, **ship with Head V outputs suppressed**. This does not block tone promotion. |
| G10 | Head C | accuracy against gold category ≥ the v3 extractor's accuracy on the same items |

### Phase 2: promoted over Phase 1 only if

1. The §4.0 teacher qualification passed.
2. It is **non-inferior** to Phase 1 on every gate: Macro-F1 ≥ P1 − 0.01, `unclear` recall ≥ P1 − 0.02, ECE ≤ P1 + 0.01, sign-flip ≤ P1 + 0.5 pp.
3. It is **better** on at least one of: Macro-F1 +0.02, mean payoff +0.03, ECE −0.01, with bootstrap P(Δ > 0) ≥ 0.90.

Otherwise ship Phase 1.

### Prospective gate (before quantisation or Kairos)

Freeze the promoted model, then score the next **10 NSE sessions** (`session_date ≥ 2026-12-21`), using as gold
the `imrl-news-review` labels made after the L5 cutoff (expect about 1,000 items). The model must still meet the G1–G3 point
thresholds. Only then start INT8 work; that later step must stay within 0.01 Macro-F1 and 0.01 ECE of FP16.

---

## 8. Exporter output contract (Parquet, one row per item)

```json
{
  "item_id": "str", "session_date": "date", "split": "train|val|test", "source_id": "str",
  "published_ist": "timestamp", "time_bucket": "pre|intraday|after",
  "text_model": "str (§1.4)", "text_raw": "str (title — summary)",
  "company_masked": "bool", "dedup_cluster_id": "str", "dedup_dropped_from_eval": "bool",
  "is_routine_v3": "bool", "category_v3": "str", "subcategory_v3": "str", "direction_v3": "str",
  "gold_direction": "str|null", "gold_category": "str|null", "gold_confidence": "str|null",
  "gold_batch_id": "str|null", "gold_excluded_pilot": "bool", "unclear_reason": "str|null",
  "volshock_eligible": "bool", "linked_symbols": "list<str>", "z_adj_max": "float|null", "volshock_label": "int|null",
  "prosus_probs": "list<float>|null  (baseline and mining only)",
  "manifest_sha256": "str"
}
```

---

## 9. Audit decisions (2026-12-20, v1.1)

**Flag 1: 60 new holdout reviews. Accepted.** Batch `20261220T090113_994027` (09:02 UTC, `session_date`
2026-12-15 to 12-21) is in the holdout, which now has 610 items under the L5 cutoff. Train (1,697) and val
(506) are unchanged. Small shifts in the §0 F1 ratios from this batch (for example 423/434) are expected and are
not regressions. After this cutoff, new reviews go only to the prospective set (L7).

**Flag 2: liquidity floor. Keep `≥ ₹1 crore` (1e7).**
* The rows it removes have a **higher** shock rate: 15.7% for non-routine, against 11.8% for liquid names *(measured)*. Below about ₹1 crore a day, a "shock" is largely microstructure noise (thin books, circuit filters, a noisy σ). Keeping those rows would teach Head V to spot illiquid tickers rather than to read the text.
* Such names cannot be traded at size anyway.
* The cost is about 25% of rows on a head that ships suppressed until G9.
* The audit baseline is updated in §2.4.

**Flag 3: Gemini API mapping. Accepted, with conditions:**
1. Q1 and Q2 use `choice` with the keys `yes`, `no` and `unknown`, using the §4.1 wording verbatim as the criteria text. Both are audit-only in v2.
2. Q3 uses `choice` with the four tone keys. `q_teacher = answer.probabilities` exactly as returned, with no renormalisation unless the sum differs from 1 by more than 1e-3; such items are logged and dropped. Assert that `answer.choice == argmax(probabilities)`.
3. Q4 uses `score` 0..3. Log `answer.score`, `answer.probabilities`, `answer.confidence` and `max(probabilities)`. It stays diagnostic only.
4. The vendor's calibration is not trusted. `w(x)` is an isotonic map from `max(q_teacher)` to empirical correctness on the 300 qualification items. Also report the teacher's ECE there, for information.
5. Every request and raw response is stored (JSONL, with the SDK version and model id), so the qualification can be replayed without new calls.

**Conditions on Antigravity's build plan (approved):**
* Outputs (the Parquet file, manifests, the holdout ledger and checkpoints) go under `storage/` and are never committed. Code, tests and the notebook are committed.
* Holdout scoring is the separate, ledgered script from L5. The notebook computes **val metrics only**.
* `tests/test_v2_dataset.py` must include: the L3 future-return perturbation; a check that L2 dedup removes later cluster members from eval splits; the L5 manifest-required refusal; the L7 cutoff split between holdout, prospective and unused; and `[CO]` masking of names that contain regex metacharacters and of the "Limited"/"Ltd" variants.
* After code changes, run `graphify update .` (as the project CLAUDE.md requires).

Follow-ups outside this spec, for the user to decide:
1. Add a random stratum (for example 10 random non-routine items per batch) to `imrl review-export`, so that future gold is not only materiality-first (F9).
2. Backfill `returns_daily` past 2026-12-11 so G9 can be evaluated.
3. Sending headlines and summaries to Gemini departs from the 2026-11-12 "no paid API" decision for interpretation, and it passes publisher text to a third party. This is your call; nothing in Phase 1 depends on it.

---

## 10. Amendments in v1.2 (2026-12-20, after review of commit 35ec036)

| # | Section | Change | Why |
|---|---|---|---|
| A1 | L2 | Edges are time-bounded (≤ 3 sessions) for **both** rules. Drop only on a direct edge to an earlier split. Cluster id = time-bounded components. | The v1.1 wording allowed chaining. The build dropped 55 holdout items, and 53 of them were separate later events (35 order-win positives). |
| A2 | L5 | The ledger stores predictions-file SHA-256s and refuses a repeated hash. | Renaming a candidate could otherwise re-score the same predictions unseen. |
| A3 | §6 | Baselines get a val-fitted multinomial LR adapter from 3 to 4 classes. The hand-built `unclear` mass is removed. The v3-rules baseline is left out of G5. The Head V LR is specified, with a paired CI. | The v1.1 adapter invented probabilities, which distorted G5/G6 in v2's favour. |
| A4 | §7 | Every delta CI is paired. Holdout size is updated to 610. | Unpaired CIs on deltas are too wide and can flip the gate. |
| A5 | G7 | The unseen-company slice gates only at n ≥ 100 (currently 28). | 28 items cannot support a gate. |
| A6 | §4.3 | The anchor is `KL(p_ref ‖ p_θ)` (the distillation direction), as implemented. | It matches the notebook; either direction anchors to Phase 1. |

**Required build fixes that need no spec change** (details in the review file):
* Notebook: pin `pandas>=2.2,<3`; cast the stripped columns to `object` before nulling them; no `is False` identity checks.
* Phase 2 teacher request (§4.1):
  * send the full preamble with every request;
  * send `HEADLINE: {title}` and `SUMMARY: {summary}` as separate fields;
  * include the few-shot exemplars;
  * log all four answers and the raw response (§9 Flag 3, conditions 3 and 5).
* Phase 2 has not been run. Before any teacher call it needs the qualification loop and gate, the isotonic `w(x)`, §4.2 mining with diversity caps and §4.3 distillation.
* G9: implement the non-text LR. Remove the hard-coded `0.0` deltas.
* Tests to add:
  * the same company and subcategory 20 sessions apart, across splits, is **not** dropped;
  * identical boilerplate 10 sessions apart is **not** linked;
  * a renamed candidate with a repeated predictions hash is refused;
  * the baseline adapter's probabilities sum to 1 and are fitted only on val.

**After the fixes:** regenerate the export. The manifest hash will change from `76e5dad2…50c7bc`. Then confirm that
the audit counts are unchanged (L2 does not affect them) and record the new hash in this section before any holdout scoring.

* **Recorded v1.2 export (2026-12-20):**
  * `manifest_sha256`: `e3ae5e06f18dee3d176eec551dc9930ef85aa146d3615f4163799f65c5642078`
  * Audit counts unchanged (`13 / 70 / 1,697 / 506 / 610 / 1,182 / 142 / 1,467 / 137`, `audit_verified: true`)
  * L2 dedup: `13,179` clusters, `1,286` dropped total (`16` val gold, `2` test gold; down from `34` / `55`)
  * L6 unseen-company holdout gold: `29` items (`< 100`, informational per G7)

---

## 11. Amendments in v1.3 (2026-12-20, after Colab run 1)

### Run 1 record (Phase 1, max_length 192, manifest `e3ae5e06…`)

* Training worked. Val tone Macro-F1 by seed (best epoch): 13 → 0.781, 42 → **0.785**, 7 → 0.779 (mean 0.782 ± 0.003). Best seed: 42 (epoch 5).
* **Calibration failed silently.** All four temperatures were exactly 1.0. The logits were float32, so L-BFGS-B's finite-difference step changed nothing and the optimizer stopped at the starting point after 0 iterations (reproduced locally). Fixed in commit `d2d8fd3` (cast to float64, bounded scalar search).
* **`preds_phase1_best.parquet` from run 1 is invalid and must never be scored.** It is uncalibrated, and its provenance is not recorded.
* Val gate preview for seed 42. These are argmax metrics, so recalibration will not change them:

  | Gate | Run 1 (val) | Required | |
  |---|---|---|---|
  | G1 Macro-F1 | 0.785 | ≥ 0.717 (v3 rules) + 0.08 = 0.797 | **fail (−0.012)** |
  | G2 `unclear` recall | 0.804 | ≥ 0.75 (NSE ≥ 0.80 not yet reported) | pass so far |
  | G3 sign-flip | 5.3% | ≤ 3% and ≤ best baseline (v1: 2.6%) | **fail** |
  | G6 payoff | 0.340 | ≥ best baseline (v3 rules: 0.234) | pass (recheck once calibrated) |

  Val baselines: v3 rules 0.717 Macro-F1, FinBERT-India-v1 0.576, ProsusAI 0.561.

### Amendments

| # | Section | Change | Why |
|---|---|---|---|
| B1 | L9 | Val-gate preview required before any holdout scoring. | Run 1 already fails G1 and G3 on val; scoring it would spend a holdout look to learn nothing. |
| B2 | L10 | Holdout budget: at most 3 scored candidates on this manifest. | Every look at the holdout feeds later choices. A hard cap keeps the final number honest. |
| B3 | L5 | Each predictions file has a sidecar `<file>.provenance.json` containing `run_id`, `manifest_sha256`, the notebook git commit, seed and epoch, the checkpoint SHA-256, all temperatures, `max_length` and `created_at_utc`. The scorer refuses a file without a sidecar whose `manifest_sha256` matches. The val report records the same fields. | Run 1's predictions could not be tied to a dataset or a code version. |
| B4 | §3 | Calibration check: fit on float64 logits; log the val NLL at T = 1 and at the fitted T. Abort if any fitted T is within 1e-3 of a search bound, or is exactly 1.0 (a real fit almost never lands there). | It would have caught run 1's silent failure. |
| B5 | §1.4 | `max_length = 256` for new candidates. | Run 1 truncated 5.5% of `bs_markets` and 2.5% of `sebi_rss` texts at 192. |
| B6 | §9 | Run outputs go to `storage/finbert_v2/runs/<run_id>/`, for example `run1_seed42`. `finbert_v2_colab/` in the repo root is gitignored. | Prediction data must never be committed. |

### Decisions on G1 and the rules baseline (Claude)

* **G1 and G3 stay as written.** Relaxing a gate after seeing that a candidate misses it is moving the goalposts.
* **Known bias, recorded:** the reviewer was shown the v3 machine direction before labelling, so the v3 rules baseline's
  agreement with gold is inflated by anchoring. That makes G1 harder than true merit would; it does not make it unfair to v2.
* **The v3 rules direction must not be a model input.** Because the gold labels are anchored on it, feeding it in would make the G1 comparison circular.
* Follow-up outside this spec: a blind review stratum, where `imrl review-export` hides the machine direction for a random 20% of items, so future gold is not anchored.

### Order of next candidates (all selection on val; holdout only per L9 and L10)

1. **Run 1 recalibrated**: no retraining. Re-run from cell 6 on the seed-42 checkpoint to get calibrated predictions and the full val report (including NSE `unclear` recall, ECE and Brier, and the sign-flip list). Claude reviews the val sign flips. This candidate is expected to fail L9 and will not be scored.
2. **Phase 2** (§4), once the §4.0 teacher qualification passes. It starts from the seed-42 Phase 1 checkpoint.
3. **Phase 1.1** only if Phase 2 also fails L9. Permitted changes, chosen on val:
   * `max_length` 256 (B5);
   * up to 8 epochs with early stopping on val;
   * fixes for error classes identified in the sign-flip review.

   No new input features.

---

## 12. Amendments in v1.4 (2026-12-20, after teacher qualification round 1)

### Round 1 record (rubric v1.3, `gemini-decision-2`, `--mode decision2`, 300 train gold items, seed 42)

* **Failed:** κ **0.551** (required ≥ 0.60). `unclear` recall 0.987 and sign-flip rate 1.3% passed. ECE 0.133 (informational). No answer was dropped.
* The teacher chose `unclear` 157 times for 75 gold-unclear items; that explains 83 of its 101 errors:
  * 25 gold-positive NSE order wins with no stated value, where the teacher put `unclear` at about 0.54–0.61;
  * 34 gold-neutral items: complete RSS explainers, watch-lists and data reports, and NSE subsidiary incorporations;
  * 18 gold-negative items, mostly RSS stories with mixed drivers.

  It reversed polarity only 4 times.
* **Cause:** the v1.3 wording of the precedence rule ("if any figure that decides the tone is missing, answer unclear")
  read literally overrides the order-win example, and the `neutral` definition did not cover complete informational
  items. The reviews themselves never followed that literal reading. Some disagreements are gold noise (a few "Allotment of
  Securities" filings labelled `neutral` that this rubric calls `unclear`) or genuine judgment calls; those are not changed.

### Amendments

| # | Section | Change | Why |
|---|---|---|---|
| C1 | §1.1, §4.1 | Precedence rule split into inherent-direction actions (keep their direction without a value) and terms-dependent actions (`unclear` without terms). `neutral` explicitly covers complete informational items and subsidiary incorporation. `unclear` is not a default for "no tone". | States the review convention the v1.3 wording failed to express. |
| C2 | §4.1 | Two synthetic exemplars added: subject-only order win → positive; explainer → neutral. | Shows the teacher both corrected boundaries. |
| C3 | §4.0 | One re-qualification on a fresh sample that excludes every item ever sent to the teacher. Reports record round, rubric version, prompt hash and item ids. Cached answers are reused only under the same rubric version. A second failure ends Phase 2 for v2. | Round 1's items were read during diagnosis, so passing on them would prove nothing. |
| C4 | §4.0 | `--allow-failed-qual` must not be used for any run whose outputs train a candidate. | The gate is not advisory. |

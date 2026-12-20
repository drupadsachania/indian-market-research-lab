# FinBERT-India-v2: review of commit 35ec036 (Antigravity build)

* Reviewer: Claude (Opus 5.5), 2026-12-20. Reviewed against spec v1.1 (`docs/finbert_india_v2_spec.md`).
* **Verdict: not yet ready to train.** Phase 1 is close: fix R1 and R2 first. Phase 2 is a stub (R3).
* Spec v1.2 (§10 of the spec) adopts R1, R5, R6 and the G7 change. Build against v1.2.
* No holdout scoring has happened yet (there is no ledger in `storage/finbert_v2/`), so regenerating the manifest after R1 is free.

## Verified

| Check | Result |
|---|---|
| Reproducibility | Re-ran the exporter independently: identical counts and identical manifest SHA-256 `76e5dad2…50c7bc`. |
| Audit baselines | All 9 counts match spec v1.1 exactly (13 / 70 / 1,697 / 506 / 610 / 1,182 / 142 / 1,467 / 137). |
| Test suite | 128 passed (9 in `test_v2_dataset.py`), run against the worktree code. |
| L3 no look-ahead | The perturbation test is real: future returns ×250 and turnover ×1e5 leave the Head V label and features unchanged. Windows are `1 PRECEDING`. |
| L5 / L7 / L8 / F3 | Cutoff routing, pilot exclusion, NULL-session drop, read-only open with clean lock exit, manifest refusal, ledger append: all correct. |
| §2.4 Head V | NSE only; pre/after-hours by IST time; β=1 market-adjusted z; σ over 60 prior sessions; ₹1 crore floor on the 20-day prior median. Correct. |
| §1.4 masking | 2.4% of NSE gold rows (34/1,412) keep a short-form name (e.g. "Ducol", "KAMOPAINTS"). Acceptable. |
| Metrics | ECE (equal-mass), Brier, AUROC (tie-aware), PR-AUC, κ, payoff matrix R and argmax-R decision all match the spec. |
| Notebook Phase 1 | Holdout labels are stripped on load; checkpoint selection and temperatures use val only; class weights, loss weights, LR schedule, layer-wise decay and seeds match §3; baseline labels are mapped by name; L4 assert on teacher calls. |

## Required fixes

### R1. L2 dedup chains unrelated events (must fix before training)

`assign_dedup_clusters` takes the transitive closure of its edges, and the Jaccard edge has no time limit. So:

* a company that files order wins every few days becomes one cluster spanning weeks;
* the same boilerplate filed weeks apart (ESOP allotments, for example) is merged.

766 cross-split clusters span more than 14 days (8,479 rows); the largest spans 39 days.

**Effect:** 55 holdout gold items are dropped, but only 2 have an earlier-split match within about 3 sessions. The other
53 are separate, later events, 35 of them order-win positives (for example, Eppeltone's 21 Dec order win is dropped
because of its 13 Nov order win). In val, 18 of 34 drops are wrong. Bootstrap clusters are also inflated, which widens every CI.

The spec text was ambiguous here (my fault). The amended rule:

* An edge joins two items only if they are **within 3 sessions** of each other **and** they either have text 5-gram Jaccard ≥ 0.8 on `text_raw` or share a company and subcategory.
* `dedup_dropped_from_eval = True` only if the item has a **direct edge** to an item in an earlier split. Do not use cluster membership.
* `dedup_cluster_id` (used for bootstrap) = connected components of the time-bounded edges.
* Add a test: the same company with the same subcategory 20 sessions apart, across splits, must not be dropped.
* Regenerate the manifest. The new hash replaces `76e5dad2…`.

### R2. Notebook cell 2 crashes on pandas 3 (fix before training)

`df.loc[test_mask, 'is_routine_v3'] = None` raises `TypeError: Invalid value 'nan' for dtype 'bool'` on pandas 3.1. The
pin is only `pandas>=2.2`. On pandas 2.2 it works, and the 5,348 weak-category targets are used, but it relies on
`r['is_routine_v3'] is False`, an identity check that only holds after the object upcast. Fix: pin `pandas>=2.2,<3` **and**
cast the stripped columns to `object` explicitly before nulling them. Replace `is False` with `== False` (`notna` first).

### R3. Phase 2 does not meet spec §4 or §9 Flag 3 (fix before any teacher call)

* The §4.1 preamble is missing ("Judge ONLY the text … Do not use outside knowledge about the company, the date, prices, or later events. This is not a price forecast."). This matters: the teacher may know what happened after Nov 2026, which would leak hindsight into the labels.
* The prompt sends `HEADLINE: {text_raw}`. Send `HEADLINE: {title}` and `SUMMARY: {summary}` separately.
* Only the polarity answer is logged. Flag 3 conditions 3 and 5 require all four answers, Q4 `score` / `probabilities` / `confidence` / `max(probabilities)`, and **the raw response**, with the SDK version and model id.
* The §4.1 few-shot exemplars are missing.
* Not implemented yet: the qualification loop and κ / unclear-recall / sign-flip gate, the isotonic `w(x)`, §4.2 mining with diversity caps, and §4.3 distillation. This does not block Phase 1.

## Should fix before the first holdout scoring

* **R4. G9 is stubbed.** `delta_auroc_vs_lr` and `delta_ci_low` are hard-coded to 0.0, so G9 can never pass. It fails safe (Head V stays suppressed), but the §6 non-text LR baseline and a paired bootstrap must exist before returns are backfilled.
* **R5. The baseline 4-class adapter invents probabilities.** Setting `unclear` mass to `clip(1 − max_p/τ, 0.55, 1)` is an arbitrary construction. It distorts baseline Brier, ECE and payoff, and so the G5 and G6 comparisons, in v2's favour. Replace it with a multinomial logistic regression from the baseline's 3 log-probabilities to the 4 classes, fitted on val gold. That gives honest calibrated baseline probabilities and satisfies §6's "temperature scaling on val". Keep τ_b only as a reported diagnostic. Also add the v3-rules baseline (§6).
* **R6. The ledger does not record a hash of the predictions file.** A renamed candidate with the same predictions could be scored again without anyone noticing. Store `sha256(predictions file)` and refuse a repeat.

## Spec amendments (v1.2, Claude to write)

* L2 rewritten as in R1.
* G7: the unseen-company slice has only **28** holdout items, too few to gate. Report it, but gate on it only when n ≥ 100.

---

## Re-review of the v1.2 fixes (uncommitted working tree, 2026-12-20)

**Verdict: accepted, pending three fixes below.** Everything from R1 to R6 and §10 is done and verified:
* Dedup holdout drops fell from 55 to 2, and val from 34 to 16, matching Claude's independent count of genuine near-boundary duplicates.
* The re-export reproduces `manifest_sha256 = e3ae5e06…5642078` with unchanged audit counts.
* 129 tests pass, including the four new required tests.

### F1. Crash: scikit-learn `multi_class` (must fix)
Notebook cell 7, `fit_multinomial_adapter_val`: `LogisticRegression(C=c, multi_class='multinomial', max_iter=1000)` (two calls)
raises `TypeError: unexpected keyword argument 'multi_class'` on scikit-learn 1.9.1, where the argument has been removed; it was
deprecated in 1.5. The pin `scikit-learn>=1.5` allows 1.9. **Fix:** delete `multi_class='multinomial'` from both calls (with
`lbfgs`, multinomial is already the default for multiclass) and pin `scikit-learn>=1.5,<2`. Add an assertion in the test that
checks the notebook source does not contain `multi_class`.

### F2. The ledger is missing the baseline prediction hashes (spec L5, v1.2)
`score_v2_holdout.py` records `predictions_sha256` for the candidate only. Also record
`baseline_predictions_sha256: {name: sha256}` for every `--baseline` file in the ledger row. The refusal rule is unchanged
(it applies to the candidate's hash only).

### F3. Mask the company name in the teacher prompt for NSE filings (§4.1)
`query_teacher` sends `HEADLINE: {row['title']}`, which for `nse_announcements` is the real company name, and the
`SUMMARY` also contains it. The few-shot examples use `[CO]`. The company name is what would let the teacher draw on
knowledge of events after the item date, which is exactly the hindsight the preamble forbids. **Fix:** for
`nse_announcements`, send `HEADLINE: [CO]` and the `[CO]`-masked summary, i.e. the part of `text_model` after `"[CO] — "`.
Leave RSS items unchanged. This must be done before the first teacher call: the 300-item qualification has to see the
same input format as the mined items.

### Spec change by Claude (no code change)
§4.3 now specifies the anchor as `KL(p_ref ‖ p_θ)`, which is what the notebook implements
(`F.kl_div(log_p, ref_probs)`). It is the standard distillation-direction anchor.

### Not yet verified
The notebook has not been executed. Phase 1 training, baseline inference and every `gemini-decision-2` call are unrun. After
F1–F3, the first Colab run should save its full cell output (or the log) next to the checkpoints, so it can be reviewed before any holdout scoring.

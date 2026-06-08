# Pre-Training Predictions

Written before training began. Scored in `04_scorecard.md` after results.

---

## Chinchilla Derivation

**Corpus:** FineWeb-Edu `sample-10BT` — ~10B tokens available

**Chinchilla law:** `optimal_tokens = 20 × model_params`

**Our model:** ~100M parameters (d_model=768, n_layers=12, GQA 12/4 heads)

**Derivation:**
```
Optimal tokens for 100M params = 20 × 100M = 2.0B tokens
Rounding up to shard boundary  = 2.34B tokens (23 × 100M train shards)
Corpus budget                  = 10B available → we use 23.4%
```

**Decision:** Train on **2.34B tokens** — Chinchilla-optimal for our model size.
FineWeb-Edu has sufficient data; no model downscaling needed.

---

## Prediction 1 — Data

> *What is your corpus's total token count? What is the Chinchilla-optimal model size for this budget?*

- FineWeb-Edu 10BT → **~10B Mistral-tokenized tokens**
- Chinchilla-optimal N for 10B tokens: **~500M parameters**
- Our 100M model is Chinchilla-optimal at: **2.0B–2.34B tokens**
- We train on 2.34B tokens → compute-optimal for our size ✓

---

## Prediction 2 — Architecture (Perplexity)

> *What WikiText-103 perplexity at 500M tokens? At full budget?*

- At 500M tokens (~22% of budget): **PPL ≈ 28–35**
  Model is still in mid-training; loss declining but syntactic patterns forming
- At 2.34B tokens (full): **PPL ≈ 15–20**
  Comparable to GPT-2 Small (~PPL 29 on WT-103) given modern architecture gains

*Note: These assume in-domain evaluation (training and eval text from same distribution).*

---

## Prediction 3 — Training Instability

> *What instability will occur first? At what step?*

- **Predicted instability:** Loss spike at step **800–1200**
- **Cause:** LR warmup-to-cosine transition; model has just reached LR_max
- **Metric signature:** `grad_norm > 3.0`, loss increases +0.3–0.5, recovers in ~50 steps
- **Warmup ends at step 89** (2% of 4,463 total steps)

---

## Prediction 4 — Evaluation

> *LAMBADA or BLiMP — which will score higher relative to chance?*

**Prediction: BLiMP will score higher relative to chance.**

- BLiMP (binary choice): chance = 50%
- LAMBADA (open vocab): chance ≈ 0%

**Reasoning:**
BLiMP tests grammatical acceptability via log-probability comparison — a task
that emerges early from statistical patterns in text. A 100M model trained on
clean educational text should learn morphology and syntax reliably.

LAMBADA requires predicting the exact last word of a fiction passage using
long-range coreference — very hard for small models, and especially penalised
by training on educational text (no narrative fiction in FineWeb-Edu).

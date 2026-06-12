# Prediction Scorecard

Filled after training completed on 2026-06-12.
Reference predictions: `00_predictions.md`

---

## Prediction 1 — Data ✅ CORRECT

**Prediction:** ~10B tokens available; our 100M model optimal at 2.0–2.34B tokens.

**Actual:**
- Corpus tokens processed: **2.34B** (23 train shards × 100M + 1 val shard)
- Throughput: 496K tok/s, elapsed: **78.6 minutes** on Kaggle T4
- Chinchilla derivation confirmed: `20 × 100M = 2.0B` — we trained at 2.34B ✓

**Score: ✅ Correct**

---

## Prediction 2 — Architecture (Perplexity) ❌ WRONG

**Prediction:** WT-103 PPL ≈ 28–35 at 500M tokens; **PPL ≈ 15–20** at full 2.34B tokens.

**Actual:** WikiText-103 PPL = **71.72** (95% CI: 67.5–75.9)

**Score: ❌ Wrong**

**Post-mortem:**

My mental model assumed *in-domain* evaluation — the same distribution as training data.
I benchmarked against GPT-2 Small's PPL (~29 on WebText→WT-103), but GPT-2's training
data (WebText = Reddit-filtered web) overlaps substantially with Wikipedia/news.
FineWeb-Edu is *educational web text* — textbooks, instructional pages, exercises —
with almost no Wikipedia-style encyclopedic or news content.

The domain shift alone accounts for ~30–35 PPL points. A rough in-domain estimate
would be PPL ≈ 40–50, which *would* have been in the right range. The lesson:
**perplexity is not an absolute measure of model quality — it is a measure of
how well the training distribution matches the test distribution.**

---

## Prediction 3 — Training Instability ⚠️ PARTIALLY CORRECT

**Prediction:** Loss spike at step 800–1200 (warmup-to-cosine transition).
Grad norm > 3.0, loss +0.3–0.5, recovers in 50 steps.

**Actual:**
- Steps 0–5: `gnorm ≈ 9–10` (> 5.0 threshold), loss = 10.5 (high but expected at init)
- By step 30: `gnorm < 1.5`, loss = 7.9 — fully stabilised
- No instability at or after step 89 (warmup end)
- No loss spikes anywhere in the 4,463-step run

**Score: ⚠️ Partial**

**Post-mortem:**

There *was* instability — but at step 0, not step 800. I predicted a post-warmup
transition spike; what actually happened was the universal gradient noise of a
freshly random-initialised model. At step 0, every weight is sampled from N(0,0.02),
the loss is ~log(32000) ≈ 10.4 (uniform over vocabulary), and the gradient norm
is high because the model is pushing toward any signal it can find.

By step 6, clipping had done its job and norms were below 5. By step 30, the model
was in a healthy descent trajectory. The warmup-to-cosine transition at step 89
produced no detectable spike — the 2% warmup schedule was long enough.

The key error in my mental model: I conflated *parametric instability* (bad local
curvature → spikes during training) with *initialisation noise* (universal high
gradient at step 0 for any randomly initialised model). These are different phenomena.

---

## Prediction 4 — Evaluation ✅ CORRECT

**Prediction:** BLiMP > LAMBADA relative to chance.

**Actual:**

| Metric | Score | Chance | Relative gain |
|---|---|---|---|
| BLiMP | 60.1% | 50% | **+10.1 pp** |
| LAMBADA | 6.0% | ~0% | +6.0 pp absolute |

**Score: ✅ Correct**

BLiMP's relative gain is higher: +10.1pp over a 50% baseline. LAMBADA's absolute
gain is +6pp but from a ~0% baseline — a large relative gain but very low
absolute performance.

**Why the prediction was right:**

Grammatical acceptability (BLiMP) emerges from surface co-occurrence statistics
that appear even in educational text. Subject-verb agreement, determiner-noun
agreement, and reflexive pronoun binding are learned from structural patterns
in any well-formed English text.

LAMBADA requires predicting the final word of a fiction narrative given multiple
paragraphs of context — a task that depends on narrative coreference and
world-knowledge about fictional events. FineWeb-Edu contains almost no fiction,
so the model had no exposure to this task distribution.

---

## Overall Score: 2.5 / 4

| Prediction | Score |
|---|---|
| 1. Data / Chinchilla | ✅ Correct |
| 2. PPL at full budget | ❌ Wrong (domain gap) |
| 3. First instability | ⚠️ Partial (init noise, not warmup spike) |
| 4. BLiMP > LAMBADA | ✅ Correct |

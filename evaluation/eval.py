"""
evaluation/eval.py
==================
Deliverable 3 — The Evaluation Report

Benchmarks:
  WikiText-103  Perplexity (language modelling, lower = better)
  LAMBADA       Accuracy   (long-range word prediction)
  BLiMP         Accuracy   (grammatical acceptability, 65 paradigms)

For each benchmark:
  - Hash-based contamination check against training corpus
  - Score + 1000-sample bootstrap 95% confidence interval
  - LAMBADA: failure mode analysis on 20 examples
    (short-range / long-range / world-knowledge / tokenization)

Usage:
  python evaluation/eval.py \\
      --checkpoint checkpoints/ckpt_step0004463_final.pt \\
      --config     configs/single_gpu.json
"""

import argparse
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["DATASETS_VERBOSITY"]     = "error"

sys.path.insert(0, str(Path(__file__).parent.parent))
from model.gpt import GPT, GPTConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
log = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

TOKENIZER_ID = "mistralai/Mistral-7B-v0.1"
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BLIMP_PARADIGMS = [
    "adjunct_island", "anaphor_gender_agreement", "anaphor_number_agreement",
    "animate_subject_passive", "animate_subject_trans", "causative",
    "complex_NP_island", "determiner_noun_agreement_1", "determiner_noun_agreement_2",
    "determiner_noun_agreement_irregular_1", "determiner_noun_agreement_irregular_2",
    "determiner_noun_agreement_with_adj_2", "determiner_noun_agreement_with_adj_irregular_1",
    "determiner_noun_agreement_with_adj_irregular_2", "determiner_noun_agreement_with_adjective_1",
    "distractor_agreement_relational_noun", "distractor_agreement_relative_clause",
    "drop_argument", "ellipsis_n_bar_1", "ellipsis_n_bar_2",
    "existential_there_object_raising", "existential_there_quantifiers_1",
    "existential_there_quantifiers_2", "existential_there_subject_raising",
    "expletive_it_object_raising", "inchoative", "intransitive",
    "irregular_past_participle_adjectives", "irregular_past_participle_verbs",
    "irregular_plural_subject_verb_agreement_1", "irregular_plural_subject_verb_agreement_2",
    "left_branch_island_echo_question", "left_branch_island_simple_question",
    "matrix_question_npi_licensor_present", "npi_present_1", "npi_present_2",
    "only_npi_licensor_present", "only_npi_scope", "passive_1", "passive_2",
    "principle_A_c_command", "principle_A_case_1", "principle_A_case_2",
    "principle_A_domain_1", "principle_A_domain_2", "principle_A_domain_3",
    "principle_A_reconstruction", "regular_plural_subject_verb_agreement_1",
    "regular_plural_subject_verb_agreement_2", "sentential_negation_npi_licensor_present",
    "sentential_negation_npi_scope", "sentential_subject_island",
    "superlative_quantifiers_1", "superlative_quantifiers_2",
    "tough_vs_raising_1", "tough_vs_raising_2", "transitive", "wh_island",
    "wh_questions_object_gap", "wh_questions_subject_gap",
    "wh_questions_subject_gap_long_distance", "wh_vs_that_no_gap",
    "wh_vs_that_no_gap_long_distance", "wh_vs_that_with_gap",
    "wh_vs_that_with_gap_long_distance",
]


# ── Utilities ─────────────────────────────────────────────────────────────────

def load_model(checkpoint: str, cfg: dict) -> GPT:
    model_cfg = GPTConfig(**{k: cfg[k] for k in GPTConfig.__dataclass_fields__ if k in cfg})
    model = GPT(model_cfg)
    ckpt  = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval().to(DEVICE)
    log.info(f"Loaded checkpoint from step {ckpt.get('step', '?')}")
    return model


def doc_hash(text: str) -> str:
    return hashlib.sha256(text[:256].lower().strip().encode()).hexdigest()


def bootstrap_ci(
    scores:      list[float],
    n_resamples: int   = 1000,
    alpha:       float = 0.05,
) -> tuple[float, float, float]:
    arr     = np.array(scores)
    mean    = float(arr.mean())
    samples = np.array([
        np.random.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_resamples)
    ])
    lo = float(np.percentile(samples, 100 * alpha / 2))
    hi = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return mean, lo, hi


# ── WikiText-103 ──────────────────────────────────────────────────────────────

def eval_wikitext103(
    model:           GPT,
    tokenizer,
    context_len:     int = 2048,
    max_chunks:      int = 500,
    training_hashes: Optional[set] = None,
) -> dict:
    log.info("Evaluating WikiText-103 perplexity...")
    ds   = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    text = "\n\n".join(d["text"] for d in ds if d["text"].strip())
    ids  = torch.tensor(tokenizer.encode(text, add_special_tokens=False))

    contaminated = sum(
        1 for d in ds
        if training_hashes and doc_hash(d["text"]) in training_hashes
    )

    chunk_nll = []
    with torch.no_grad():
        for i in range(min((len(ids) - 1) // context_len, max_chunks)):
            x = ids[i * context_len : (i+1) * context_len].unsqueeze(0).to(DEVICE)
            y = ids[i * context_len + 1 : (i+1) * context_len + 1].unsqueeze(0).to(DEVICE)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _ = model(x)
            chunk_nll.append(
                F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)).item()
            )

    mean_nll, lo, hi = bootstrap_ci(chunk_nll)
    result = {
        "metric":              "WikiText-103 Perplexity",
        "nll":                 round(mean_nll, 4),
        "perplexity":          round(math.exp(mean_nll), 2),
        "ppl_95ci":            [round(math.exp(lo), 2), round(math.exp(hi), 2)],
        "n_chunks":            len(chunk_nll),
        "contamination_check": f"{contaminated} contaminated docs out of {len(ds)}",
    }
    log.info(f"WikiText-103 PPL: {result['perplexity']:.2f}  "
             f"95%CI: {result['ppl_95ci']}")
    return result


# ── LAMBADA ───────────────────────────────────────────────────────────────────

_LAMBADA_MODES = ("short_range", "long_range", "world_knowledge", "tokenization")


def _classify_failure(context: str, answer: str) -> str:
    sents  = context.strip().split(".")
    a_lc   = answer.lower().strip()
    if a_lc in (sents[-1].lower() if sents else ""):
        return "short_range"
    if len(sents) > 5 and any(a_lc in s.lower() for s in sents[:-3]):
        return "long_range"
    if a_lc not in context.lower():
        return "world_knowledge"
    return "tokenization"


def eval_lambada(
    model:           GPT,
    tokenizer,
    max_examples:    int = 1000,
    training_hashes: Optional[set] = None,
) -> dict:
    log.info("Evaluating LAMBADA accuracy...")
    ds = load_dataset("EleutherAI/lambada_openai", split="test")

    correct_flags    = []
    failure_analysis = []
    contaminated     = 0

    with torch.no_grad():
        for i, ex in enumerate(ds):
            if i >= max_examples:
                break
            text = ex.get("text", "")
            if training_hashes and doc_hash(text) in training_hashes:
                contaminated += 1
                continue

            parts = text.rsplit(" ", 1)
            if len(parts) < 2:
                continue
            context, answer = parts[0], parts[1].strip()
            ans_ids = tokenizer.encode(" " + answer, add_special_tokens=False)
            ctx_ids = tokenizer.encode(context, add_special_tokens=False)

            cur = torch.tensor(ctx_ids[-2047:], dtype=torch.long).unsqueeze(0).to(DEVICE)
            pred_ids = []
            for _ in range(len(ans_ids)):
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, _ = model(cur[:, -2047:])
                nxt = logits[0, -1, :].argmax().item()
                pred_ids.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], device=DEVICE)], dim=1)

            correct = int(pred_ids == ans_ids)
            correct_flags.append(float(correct))

            if not correct and len(failure_analysis) < 20:
                mode = _classify_failure(context, answer)
                failure_analysis.append({
                    "index":      i,
                    "context":    context[-150:] + "…",
                    "answer":     answer,
                    "predicted":  tokenizer.decode(pred_ids).strip(),
                    "mode":       mode,
                    "hypothesis": {
                        "short_range":     "Model attended to surface patterns in last sentence only.",
                        "long_range":      "KV attention failed to propagate early coreference chains.",
                        "world_knowledge": "Answer requires external knowledge absent from training data.",
                        "tokenization":    "Multi-token answer: first token already wrong.",
                    }[mode],
                })

    mean, lo, hi = bootstrap_ci(correct_flags)
    result = {
        "metric":           "LAMBADA Accuracy",
        "accuracy":         round(mean, 4),
        "accuracy_pct":     round(mean * 100, 2),
        "95ci_pct":         [round(lo * 100, 2), round(hi * 100, 2)],
        "n_examples":       len(correct_flags),
        "contaminated":     contaminated,
        "failure_modes":    {m: sum(1 for f in failure_analysis if f["mode"] == m)
                             for m in _LAMBADA_MODES},
        "failure_analysis": failure_analysis,
    }
    log.info(f"LAMBADA: {mean*100:.1f}%  95%CI: [{lo*100:.1f}%, {hi*100:.1f}%]")
    return result


# ── BLiMP ─────────────────────────────────────────────────────────────────────

def eval_blimp(
    model:           GPT,
    tokenizer,
    training_hashes: Optional[set] = None,
) -> dict:
    log.info(f"Loading {len(BLIMP_PARADIGMS)} BLiMP paradigms...")
    examples = []
    for p in BLIMP_PARADIGMS:
        try:
            for ex in load_dataset("nyu-mll/blimp", p, split="train"):
                ex["linguistics_term"] = p
                examples.append(ex)
        except Exception as e:
            log.warning(f"  Skipping {p}: {e}")
    log.info(f"Loaded {len(examples):,} BLiMP pairs")

    def sentence_logprob(text: str) -> float:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < 2:
            return 0.0
        t = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, _ = model(t)
        lp = F.log_softmax(logits[0, :-1, :], dim=-1)
        return lp[torch.arange(len(ids) - 1), t[0, 1:]].sum().item()

    correct_flags: list[float] = []
    paradigm_scores: dict[str, list] = {}
    contaminated = 0

    with torch.no_grad():
        for ex in examples:
            good = ex.get("sentence_good", "")
            bad  = ex.get("sentence_bad",  "")
            p    = ex.get("linguistics_term", "unknown")
            if not good or not bad:
                continue
            if training_hashes and (
                doc_hash(good) in training_hashes or doc_hash(bad) in training_hashes
            ):
                contaminated += 1
                continue
            correct = float(sentence_logprob(good) > sentence_logprob(bad))
            correct_flags.append(correct)
            paradigm_scores.setdefault(p, []).append(correct)

    mean, lo, hi = bootstrap_ci(correct_flags)
    paradigm_summary = {p: round(np.mean(s) * 100, 1) for p, s in paradigm_scores.items()}
    result = {
        "metric":           "BLiMP Accuracy",
        "accuracy":         round(mean, 4),
        "accuracy_pct":     round(mean * 100, 2),
        "95ci_pct":         [round(lo * 100, 2), round(hi * 100, 2)],
        "n_pairs":          len(correct_flags),
        "contaminated":     contaminated,
        "paradigm_scores":  paradigm_summary,
        "hardest_paradigm": min(paradigm_summary, key=paradigm_summary.get) if paradigm_summary else "N/A",
        "easiest_paradigm": max(paradigm_summary, key=paradigm_summary.get) if paradigm_summary else "N/A",
    }
    log.info(f"BLiMP: {mean*100:.1f}%  95%CI: [{lo*100:.1f}%, {hi*100:.1f}%]")
    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    with open(args.config) as f:
        cfg = json.load(f)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, use_fast=True)
    model     = load_model(args.checkpoint, cfg)

    training_hashes: Optional[set] = None
    if args.training_hashes:
        training_hashes = set(json.loads(Path(args.training_hashes).read_text()))
        log.info(f"Loaded {len(training_hashes):,} training hashes for contamination check.")

    results = {
        "checkpoint":  args.checkpoint,
        "wikitext103": eval_wikitext103(model, tokenizer, cfg["context_len"], training_hashes=training_hashes),
        "lambada":     eval_lambada(model, tokenizer, training_hashes=training_hashes),
        "blimp":       eval_blimp(model, tokenizer, training_hashes=training_hashes),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    log.info(f"\nEvaluation report → {out}")

    print("\n" + "=" * 54)
    print("  EVALUATION SUMMARY")
    print("=" * 54)
    wt = results["wikitext103"]
    la = results["lambada"]
    bl = results["blimp"]
    print(f"  WikiText-103 PPL : {wt['perplexity']:.2f}  95%CI {wt['ppl_95ci']}")
    print(f"  LAMBADA Accuracy : {la['accuracy_pct']:.1f}%  95%CI {la['95ci_pct']}")
    print(f"  BLiMP Accuracy   : {bl['accuracy_pct']:.1f}%  95%CI {bl['95ci_pct']}")
    print("=" * 54)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",      required=True)
    parser.add_argument("--config",          required=True)
    parser.add_argument("--out",             default="results/evaluation_report.json")
    parser.add_argument("--training_hashes", default=None)
    main(parser.parse_args())

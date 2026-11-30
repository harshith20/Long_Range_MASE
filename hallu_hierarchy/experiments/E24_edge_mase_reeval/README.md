# E24 — Edge-MASE re-evaluated (pre-thesis long-range NLI detector)

**Date** 2026-11-29 · commit ac656a5 · stage `edge_mase`, config `configs/edge_mase.yaml` · GPU on (T4) ·
kernel v17 · 9 min · ✅ PASS · report `reports/2026-11-29_edge_mase_reeval_edge_mase_v17.md`

## Why
For the progress talk we audited the Edge-MASE numbers (recall 12% / 40% / 41%, retrieval recall@5 42.5%). The
audit found three problems:
1. **Detection had no negatives.** It was scored on 50 *hallucinated* HaluEval summaries only, so false alarms
   were never counted.
2. **The baseline alarm fired on the wrong thing.** It fired on the *entropy* of the adjacent NLI
   distribution, i.e. when NLI is unsure, not when it sees a contradiction.
3. **The committed engine crashes** (`device=` passed to `MASEEngine`). The "top-k only" configuration is not
   in the code, so 40% / 41% cannot be reproduced.

This run re-implements the same pipeline (MiniLM embeddings, exact top-k inner product, roberta-large-mnli)
with a sound protocol.

## Results
**A. Detection:** 1,000 HaluEval summarization documents, hallucinated vs. correct summary, 13,588 NLI pairs.

| score (max over sentences) | AUROC | recall @0.40 | false alarm @0.40 |
|---|---|---|---|
| adjacent NLI entropy (old baseline) | 0.338 | 29.4% | 50.5% |
| adjacent contradiction | 0.340 | 17.2% | 33.4% |
| top-k contradiction | 0.340 | 23.2% | 41.3% |
| combined 0.1·H + 0.9·C | 0.339 | 23.3% | 42.8% |

- Mean top-k contradiction: correct 0.38, hallucinated 0.21.
- Within equal sentence count the AUROC is still 0.33–0.40, so length (3.8 vs 3.4 sentences) is not the
  cause.

**B. Retrieval recall@k:** original protocol, 2,466 valid texts.

| | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| MiniLM | 12.8% | 42.1% | 63.9% | 0.259 |
| BGE-small | 10.3% | 36.2% | 58.5% | 0.222 |

This reproduces the earlier 42.5% / 36.6%.

**C. NLI examples (roberta-large-mnli):**
- Correct: a direct contradiction, a time conflict (Manmohan Singh 2004–14 vs 2016), a pronoun case, and the
  multi-hop case once the missing premise is added.
- Wrong: quantity (two fifths vs two thirds → entailment), world knowledge (Chandrayaan-3 south pole vs
  equator → entailment), Washington 1780 (neutral), multi-hop without context (neutral).

## Insights
- **Contradiction between sentences of the output is not a factual-hallucination signal.** On HaluEval the
  hallucinations are wrong w.r.t. the source but self-consistent, so the detector scores *correct* summaries
  higher (AUROC 0.34).
- The earlier "41% recall" counted alarms on hallucinated texts only. With correct texts included, the
  detector flags 41% of those too.
- Retrieval works as reported, but misses the evidence more than half of the time at k = 5. Instruction-tuned
  BGE is worse at every k.
- NLI fails exactly where the conflict needs arithmetic, world knowledge or a missing premise. This supports
  the move to internal model signals.
- Threat: HaluEval summaries are not long-form generations of a small model. The original self-contradiction
  question (long outputs of an SLM) was never tested on real SLM outputs.

## Next steps
None planned. Edge-MASE stays as motivation in the thesis (chapter 1), reported with these corrected numbers.

## Follow-up: random baseline for retrieval (kernel v18, commit 87952f3, PASS, 8 min)
Report `reports/2026-11-30_edge_mase_retrieval_edge_mase_v18.md`. Same 2,466 passages (seed 0).
Passages have a median of 32 sentences (IQR 22–46, range 10–133). Random recall@k = mean(k/n):

| k | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| MiniLM | 12.8% | 22.9% | 42.1% | 63.9% |
| BGE-small | 10.3% | 18.3% | 36.2% | 58.5% |
| random | 3.5% | 7.1% | 17.7% | 35.5% |

Retrieval is 1.8–3.6× better than random, but at Edge-MASE's k = 2 the contradicting sentence is missed 77% of
the time.

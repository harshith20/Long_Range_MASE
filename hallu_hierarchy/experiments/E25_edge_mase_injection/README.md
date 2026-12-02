# E25 — Edge-MASE test D: controlled long-range contradiction benchmark

**Date** 2026-11-30 · commit e75fcb4 · stage `edge_mase`, config `configs/edge_mase_injection.yaml` · GPU on (T4) ·
kernel v20 · 7.5 min · ✅ PASS · report `reports/2026-11-30_edge_mase_injection_edge_mase_v20.md`

Failed attempt: v19 (commit 1504e84), only 15/300 biographies usable (texts too short) → generator asks for
~15 sentences / 600 tokens, min 8 sentences, distance adapts to text length (e75fcb4).

## Why
E24 showed HaluEval summaries are wrong but self-consistent, so they cannot test what Edge-MASE was built for.
This test measures it directly: does top-k retrieval + NLI catch a contradiction of an earlier sentence at
distance d, where adjacent-only NLI (MASE paragraph level) cannot?

## Setup
- Qwen2.5-3B-Instruct writes biographies of 300 popular PopQA place-of-birth subjects (greedy).
- Source = a fact-bearing sentence among the first 4. At distance d ∈ {1, 3, 6, 10} after it, insert one of:
  consistent paraphrase (negative), contradiction (`contra`, one fact changed), paraphrased contradiction
  (`contra_para`). Rewrites by Qwen, validated by fact-token rules.
- Score of a text = max p(contradiction) of the inserted sentence vs adjacent / top-2 / top-5 / all earlier
  sentences (MiniLM retrieval, roberta-large-mnli).

## Results
233 usable biographies (median 8 sentences; 67 too short), 211 valid items, 2,724 NLI pairs.
Positives per d: 57 / 47 / 90 / 17.

| positive = contra | AUROC | recall @5% FPR | by d = 1 / 3 / 6 / 10 |
|---|---|---|---|
| adjacent | 0.779 | 41% | 98 / 23 / 19 / 18% |
| top-2 | **0.990** | **95%** | 98 / 96 / 94 / 88% |
| top-5 | 0.986 | 94% | 96 / 94 / 94 / 88% |
| all pairs | 0.986 | 95% | 96 / 94 / 96 / 88% |

`contra_para`: adjacent 0.788, top-2 0.980 (93% recall), all pairs 0.971. Source sentence retrieved in top-2
for 100% of items at every d. At the deployed threshold 0.40: top-2 recall 95%, false alarm 4.3% (inserted
consistent paraphrase). Natural rate (unmodified biographies, top-2): 25.1% of texts alarm at 0.40, 8.1% at 0.90.

## Insights
- **The mechanism works when the conflict is explicit and lexically close:** top-2 = all pairs at 2 NLI calls per
  sentence instead of t − 1; adjacent-only drops from 98% (d = 1) to ~20% for d ≥ 3. This is the blind spot the
  summer report described, now measured.
- **Retrieval is easy here by design** (100% hit): the inserted sentence shares the subject and fact slot with its
  source. On naturally occurring conflicts (E24 test B) top-2 retrieval finds the evidence only 23% of the time.
  The 95% is an upper bound for retrieval + NLI, not a real-world detection rate.
- **False alarms on real text are high:** 25% of unmodified biographies alarm. Of the top 10 alarms, ~2 are real
  self-contradictions by Qwen (Ko Wen-je loses then wins the presidency; Labuschagne plays for Queensland and
  South Africa); most are NLI errors on temporal sequences (professor at Halle, later at Greifswald).
- Small n at d = 10 (17 positives); texts stayed short (median 8 sentences, asked for ~15).
- **Label noise (spot check after the run, no manual review):** in ~101/211 contradictions the rewrite also changed
  the person's name (Carlos Nieto → Carlos Lopez), i.e. arguably a different person; most top-2 misses are such
  items, where NLI is right. 13 "consistent" paraphrases replaced "born" by "conceived" (meaning changed) and
  account for most top-2 false alarms. Without name-change items: top-2 AUROC 0.998, adjacent 0.741.
- Only the inserted sentence is scored, and the 5%-FPR threshold is set on the same negatives: optimistic.
- "Adjacent" = NLI on neighbouring sentences: an NLI analogue of MASE's paragraph level, which actually uses a
  discourse-relation classifier (PDTB) plus a diversity term (checked in the paper, 2026-12-02). Not the full MASE.
- **Honest reading:** the mechanism works for explicit, lexically close long-range contradictions; the AUROC is an
  upper bound, not a real-world rate. Report the distance curve, not 0.99, as the headline.

## Next steps
1. Slide / report: add the distance curve (adjacent vs top-2) as the positive Edge-MASE result, with the two
   caveats (easy retrieval, 25% natural alarms).
2. If continued: longer texts (d up to 20–30) and conflicts phrased differently from the source, to measure
   retrieval where it is hard; a temporal-sequence filter for NLI false alarms.

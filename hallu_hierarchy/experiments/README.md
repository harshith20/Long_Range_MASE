# Experiment log

One folder per experiment (CLAUDE.md §13). Raw reports: `../reports/`.

| ID | Date | Question | Outcome |
|---|---|---|---|
| [E01](E01_m1_dev200/) | 2026-11-16 | Does the pipeline run end to end on Kaggle? | Yes; 17% accuracy; matching and refusal problems found |
| [E02](E02_m1-5_correctness_dev200/) | 2026-11-17 | Do the M1.5 correctness fixes behave on the 200? | 18.0% correct, 13 refusals separated; ambiguity heuristic flags ~50% |
| [E03](E03_full-popqa_generation/) | 2026-11-17 | Generate all 14,267 PopQA questions | Done in ~2.9 h; 13.6% strict accuracy; relation confounder visible |
| [E04](E04_m1-6_correctness/) | 2026-11-18 | M1.6 labels (head words, `partial`) on all PopQA | PASS; 14.3% correct, 1.2% partial; closed 35% vs open 5% |
| [E05](E05_m1-6b_correctness/) | 2026-11-18 | Religion head words; can H5 be tested within relation? | WARN (capital of refusals); 14.9% correct; only 5/16 relations usable, all closed-set |
| [E06](E06_open-set_label_audit/) | 2026-11-18 | Are open-set "wrong" labels really wrong? (50 audited) | ~2% matching misses; 2 missed refusals; many ambiguous short titles |
| [E07](E07_m1-6c_folds_refusals/) | 2026-11-18 | Labels with 5-fold CV + "not specified" refusals | WARN (capital of); 13/16 relations now usable; abstain 6.6% |
| [E08](E08_subject_states/) | 2026-11-18 | Subject-token hidden states for H4 | PASS; 14,264/14,267 subjects found; 0.057 s/question |
| [E09](E09_m1-6_labels_regenerated/) | 2026-11-19 | Regenerate final labels (with folds) from the generations | WARN (capital of); identical to E07 |
| [E10](E10_m2_prep_lens-check_dry-run/) | 2026-11-19 | Is hidden-state index 36 final-normed? Does M2 run end to end? (local) | Yes (lens = real output, 99.77% top-1); dry run passes |
| [E11](E11_m2_subset200/) | 2026-11-19 | M2 features on 200 questions (real NLI) | WARN (capital of, fp32 fallback); SE AUROC 0.876; levels redundant; subject attention strong |
| [E12](E12_m2_full/) | 2026-11-19 | M2 features on all 14,267 questions | WARN (capital of); within-rel AUROC tok_max 0.797, SE 0.781 (pooled ~0.90); subject attention ≈0.68 within-rel |
| [E13](E13_m3_dev200/) | 2026-11-21 | M3 dev: does the Wikipedia proxy work? (200 wrong + 50 correct, local) | WARN (AH < 30); gold on page 96.5%; AH 8.5% (page rule), almost all closed-set; `disambig_exists` too blunt |
| [E14](E14_m3_full/) | 2026-11-21 | M3 on all 11,113 wrong answers (page rule, ambiguity check, local) | PASS; gold on page 97%; AH 947 before / 740 (`answer_on_disambig`) / 510 (`disambig_exists`); 7 relations allow within-relation AH vs FA |
| [E16](E16_m4_probes/) | 2026-11-22 | M4: can single-pass probes replace sampled entropies? H2/H4 first look (E15 = manual check, pending) | WARN (capital of; seq_nll gap); SE probe 0.827 within-rel > sampled SE 0.781; correctness probe 0.893; familiarity FA = AH > UH (H4) |
| [E17](E17_m5_classifier/) | 2026-11-22 | M5: classifier, feature ablations, baselines (local; M3 without manual check) | WARN; hierarchy 0.860 within > sampled SE 0.787 (H1b) but < correctness probe 0.900; FA vs AH 0.68, not recovered by lens/attention/familiarity (H2 yes, H3 no); FA vs AH pooled = relation-only (H5) |
| [E18](E18_m5_diagnostics/) | 2026-11-23 | Why does the correctness probe split FA vs AH but not AH vs UH? 3-class with the probe (local analysis) | Two axes: SEP splits UH from {FA, AH}, correctness probe splits FA from {AH, UH}; SEP + probe 3-class 0.814; probe's FA vs AH signal is mostly at the answer token and partly answer identity (same answer: 0.61) |

Summary across experiments, by hypothesis: [HYPOTHESES.md](HYPOTHESES.md).
| [E19](E19_ah_mechanism_tests/) | 2026-11-23 | Four AH mechanism tests: probe transfer, direct FA-vs-AH probe, association strength, type/role (local) | Direct FA-vs-AH probe 0.82 but 0.55 with identical answers, closed → open 0.59 → mostly answer identity; gold mentioned half as often for AH (fact salience 0.686 ≈ entropy); 38% overshadowing; 12% role swaps |
| [E20](E20_m7_data_generator/) | 2026-11-24 | M7: synthetic biography generator, token budget, 1% dry run (local CPU) | Dry run OK (224 people, 9.5M tokens, all checks pass); full design ≈ 681M tokens, over the 200–300M target → cut needed before E21/E23 |
| [E21](E21_m7_kaggle_smoke/) | 2026-11-26 | M7 Kaggle smoke: does generate → DDP train → evaluate run on 2 × T4? tokens/s? | runs end to end on 2 × T4 (v13 launch bug fixed; v14 bf16 emulation fixed); v15 fp16: 44.8k tokens/s → full run ≈ 2.5–3 h |
| [E22](E22_m7_s124_full/) | 2026-11-26 | M7 full run: S124 from scratch, 249M tokens, FA/AH/UH vs exposure and competitor ratio (Kaggle 2 × T4) | PASS; QA extraction works (exp 10+ ≈ 100%, held-out paraphrase too); errors only at exp 1–3; AH share of wrong rises 5% → 28% with ratio 0 → 30 (H11); completion prompt undercounts (first-token artefact, to check) |
| [E23](E23_m7_local_analysis/) | 2026-11-26 | M7 local analysis of E22: completion artefact, recency, entropy and probes at exp 1–3, AH by familiarity (local CPU) | completion = QA when scored as most likely city (no H19 gap); recency explains exp-1 accuracy; entropy FA vs wrong 0.84, FA vs AH 0.77 (H13 not supported), linear probes at chance; H12 supported (AH 37% vs 19% by familiarity) |
| [E24](E24_edge_mase_reeval/) | 2026-11-29 | Edge-MASE re-evaluated with correct summaries as negatives; retrieval recall@k; NLI failure examples (Kaggle T4) | detection AUROC 0.34 (fires more on correct summaries; old 41% recall had no negatives); retrieval R@5 42.1% MiniLM / 36.2% BGE reproduces; NLI fails on quantity, world knowledge, missing premise |
| [E25](E25_edge_mase_injection/) | 2026-11-30 | Edge-MASE test D: contradiction of an earlier sentence inserted at distance d in Qwen biographies; adjacent vs top-k vs all pairs (Kaggle T4) | PASS (v20; v19 FAIL too few texts); top-2 AUROC 0.990 = all pairs, recall 95% at 5% FPR; adjacent 98% at d = 1 → ~20% at d ≥ 3; retrieval easy by design (100% hit); 25% of unmodified texts alarm, mostly NLI errors on temporal sequences |

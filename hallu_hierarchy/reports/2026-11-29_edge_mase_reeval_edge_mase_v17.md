==================== REPORT START ====================
STATUS: ✅ PASS
Milestone: pre-thesis (Edge-MASE) |  bge-small-en-v1.5 | HaluEval summarization + halueval-llm-spans | n=2000 | stages: edge_mase | commit ac656a5

CHECKS
✅ test A scored 2000 summaries (expected 2000)
✅ test B: 2466 valid retrieval samples
✅ test B finished within the time limit

KEY NUMBERS
  [edge_mase]
  device cuda | examples 32s | detection 0.7 min | retrieval 7.8 min
  A. detection: 1000 HaluEval docs, hallucinated vs right summary, 13,588 NLI pairs, multi-sentence summaries 97%
     score                AUROC  recall@0.4  false-alarm@0.4
     adj_entropy          0.338   29.4%      50.5%
     adj_contradiction    0.340   17.2%      33.4%
     topk_contradiction   0.340   23.2%      41.3%
     combined             0.339   23.3%      42.8%
  B. retrieval: 2466 valid samples (of 3397 with a conflict span and >= 10 source sentences)
     MiniLM    MRR 0.259 | R@1 12.8%  R@2 22.9%  R@3 30.5%  R@5 42.1%  R@7 52.0%  R@10 63.9%
     BGE-small MRR 0.222 | R@1 10.3%  R@2 18.3%  R@3 26.0%  R@5 36.2%  R@7 46.8%  R@10 58.5%
  C. NLI examples (label, p(contradiction)):
     sanity: direct contradiction premise 1            contradiction 1.00
     multi-hop              premise 1            neutral       0.00
     multi-hop              premise 2            contradiction 0.99
     multi-hop              all premises joined  contradiction 1.00
     time                   premise 1            contradiction 0.92
     pronoun                premise 1            contradiction 1.00
     quantity               premise 1            entailment    0.30
     world knowledge        premise 1            entailment    0.04
     original: multi-hop    premise 1            neutral       0.00
     original: multi-hop    premise 2            contradiction 0.99
     original: multi-hop    all premises joined  contradiction 0.99
     original: time         premise 1            neutral       0.01

FOR CLAUDE (paste everything between the markers)
  Milestone: pre-thesis (Edge-MASE) |  bge-small-en-v1.5 | HaluEval summarization + halueval-llm-spans | n=2000 | stages: edge_mase | commit ac656a5
  status=pass run=edge_mase_reeval seed=0 model=roberta-large-mnli + all-MiniLM-L6-v2 / bge-small-en-v1.5 run_time=543s
  output=/kaggle/working/outputs/edge_mase_reeval
  [edge_mase] 543.4s
    {"detection": {"n_docs": 1000, "n_pairs": 13588, "multi_sentence_share": 0.973, "adj_entropy": {"auroc": 0.33847550000000004, "recall_at_thr": 0.294, "false_alarm_at_thr": 0.505}, "adj_contradiction": {"auroc": 0.3400695, "recall_at_thr": 0.172, "false_alarm_at_thr": 0.334}, "topk_contradiction": {"auroc": 0.33967, "recall_at_thr": 0.232, "false_alarm_at_thr": 0.413}, "combined": {"auroc": 0.33924, "recall_at_thr": 0.233, "false_alarm_at_thr": 0.428}}, "retrieval": {"valid": 2466, "scanned_with_conflict_span": 3397, "stopped_by_time": false, "recall": {"MiniLM": {"1": 0.12773722627737227, "2": 0.22911597729115976, "3": 0.30454176804541766, "5": 0.4205190592051906, "7": 0.5198702351987023, "10": 0.6386861313868614}, "BGE-small": {"1": 0.10259529602595296, "2": 0.18288726682887266, "3": 0.2599351175993512, "5": 0.36212489862124897, "7": 0.4683698296836983, "10": 0.5851581508515815}}, "mrr": {"MiniLM": 0.2585185507022494, "BGE-small": 0.22153590416972432}}}
  warnings/failures: none
==================== REPORT END ======================

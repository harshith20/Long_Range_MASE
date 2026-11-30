==================== REPORT START ====================
STATUS: ✅ PASS
Milestone: pre-thesis (Edge-MASE) |  bge-small-en-v1.5 | halueval-llm-spans | n=2466 | stages: edge_mase | commit 87952f3

CHECKS
✅ test B: 2466 valid retrieval samples
✅ test B finished within the time limit

KEY NUMBERS
  [edge_mase]
  device cuda | tests retrieval | examples 29s | detection 0.0 min | retrieval 7.5 min
  B. retrieval: 2466 valid samples (of 3397 with a conflict span and >= 10 source sentences)
     sentences per passage: median 32, mean 36.2, IQR 22-46, range 10-133
     MiniLM    MRR 0.259 | R@1 12.8%  R@2 22.9%  R@3 30.5%  R@5 42.1%  R@7 52.0%  R@10 63.9%
     BGE-small MRR 0.222 | R@1 10.3%  R@2 18.3%  R@3 26.0%  R@5 36.2%  R@7 46.8%  R@10 58.5%
     random    (k/n)     | R@1 3.5%  R@2 7.1%  R@3 10.6%  R@5 17.7%  R@7 24.8%  R@10 35.5%

FOR CLAUDE (paste everything between the markers)
  Milestone: pre-thesis (Edge-MASE) |  bge-small-en-v1.5 | halueval-llm-spans | n=2466 | stages: edge_mase | commit 87952f3
  status=pass run=edge_mase_retrieval seed=0 model=roberta-large-mnli + all-MiniLM-L6-v2 / bge-small-en-v1.5 run_time=479s
  output=/kaggle/working/outputs/edge_mase_retrieval
  [edge_mase] 478.6s
    {"detection": {}, "retrieval": {"valid": 2466, "scanned_with_conflict_span": 3397, "stopped_by_time": false, "recall": {"MiniLM": {"1": 0.12773722627737227, "2": 0.22911597729115976, "3": 0.30454176804541766, "5": 0.4205190592051906, "7": 0.5198702351987023, "10": 0.6386861313868614}, "BGE-small": {"1": 0.10259529602595296, "2": 0.18288726682887266, "3": 0.2599351175993512, "5": 0.36212489862124897, "7": 0.4683698296836983, "10": 0.5851581508515815}}, "mrr": {"MiniLM": 0.2585185507022494, "BGE-small": 0.22153590416972432}, "n_sentences": {"median": 32.0, "mean": 36.24452554744526, "p25": 22.0, "p75": 46.0, "min": 10, "max": 133}, "random_recall": {"1": 0.035456420535465966, "2": 0.07091284107093193, "3": 0.10636926160639788, "5": 0.17728210267732983, "7": 0.2481949437482618, "10": 0.35456420535465966}}}
  warnings/failures: none
==================== REPORT END ======================

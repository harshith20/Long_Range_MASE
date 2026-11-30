==================== REPORT START ====================
STATUS: ❌ FAIL
Milestone: pre-thesis (Edge-MASE) | qwen2.5-3b (text) + roberta-large-mnli + all-minilm-l6-v2 | PopQA place-of-birth subjects (biographies generated) | n=15 | stages: edge_mase | commit 1504e84

CHECKS
❌ test D: 15 valid items (of 15 usable biographies, 300 people)

KEY NUMBERS
  [edge_mase]
  device cuda | test D injection 4.7 min | 285 NLI pairs
  D. inserted sentence: consistent paraphrase (negative) vs contradiction (positive); 15 items x 3 variants; distances [1, 3, 6, 10]
     positive = contra:   method    AUROC  recall@5%FPR  by distance d=1/3/6/10   recall@0.40  false-alarm@0.40
        adjacent  0.689   13.3%       100% / 0% / 0% / 0%          6.7%        0.0%
        topk2     0.969   93.3%       100% / 100% / 100% / 83%         86.7%        0.0%
        topk5     0.982   86.7%       50% / 100% / 100% / 83%         86.7%        6.7%
        allpairs  0.973   86.7%       50% / 100% / 100% / 83%         86.7%        6.7%
        source sentence retrieved, top-2 by d: 100% / 100% / 100% / 100% | top-5: 100% / 100% / 100% / 100%
     positive = contra_para:   method    AUROC  recall@5%FPR  by distance d=1/3/6/10   recall@0.40  false-alarm@0.40
        adjacent  0.693   20.0%       50% / 0% / 25% / 17%         20.0%        0.0%
        topk2     0.969   93.3%       100% / 100% / 100% / 83%         86.7%        0.0%
        topk5     0.942   86.7%       50% / 100% / 100% / 83%         86.7%        6.7%
        allpairs  0.938   86.7%       50% / 100% / 100% / 83%         86.7%        6.7%
        source sentence retrieved, top-2 by d: 100% / 100% / 100% / 100% | top-5: 100% / 100% / 100% / 100%
     natural rate (unmodified biographies, top-2): alarm@0.40 33.3%, alarm@0.90 13.3% of 15 texts (top 25 in natural_alarms_review.csv)

FOR CLAUDE (paste everything between the markers)
  Milestone: pre-thesis (Edge-MASE) | qwen2.5-3b (text) + roberta-large-mnli + all-minilm-l6-v2 | PopQA place-of-birth subjects (biographies generated) | n=15 | stages: edge_mase | commit 1504e84
  status=fail run=edge_mase_injection seed=0 model=Qwen2.5-3B-Instruct (text) + roberta-large-mnli + all-MiniLM-L6-v2 run_time=312s
  output=/kaggle/working/outputs/edge_mase_injection
  [edge_mase] 312.1s
    {"people": 300, "bios_usable": 15, "items_valid": 15, "n_pairs": 285, "contra": {"adjacent": {"auroc": 0.6888888888888889, "thr_fpr5": 0.09444622918963427, "recall_fpr5": 0.13333333333333333, "recall_fpr5_by_d": {"1": 1.0, "3": 0.0, "6": 0.0, "10": 0.0}, "recall_at_0.40": 0.06666666666666667, "false_alarm_at_0.40": 0.0}, "topk2": {"auroc": 0.9688888888888889, "thr_fpr5": 0.03182980753481387, "recall_fpr5": 0.9333333333333333, "recall_fpr5_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 0.8333333333333334}, "recall_at_0.40": 0.8666666666666667, "false_alarm_at_0.40": 0.0}, "topk5": {"auroc": 0.9822222222222223, "thr_fpr5": 0.3627007409930221, "recall_fpr5": 0.8666666666666667, "recall_fpr5_by_d": {"1": 0.5, "3": 1.0, "6": 1.0, "10": 0.8333333333333334}, "recall_at_0.40": 0.8666666666666667, "false_alarm_at_0.40": 0.06666666666666667}, "allpairs": {"auroc": 0.9733333333333334, "thr_fpr5": 0.4914852619171136, "recall_fpr5": 0.8666666666666667, "recall_fpr5_by_d": {"1": 0.5, "3": 1.0, "6": 1.0, "10": 0.8333333333333334}, "recall_at_0.40": 0.8666666666666667, "false_alarm_at_0.40": 0.06666666666666667}, "hit_2_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}, "hit_5_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}}, "contra_para": {"adjacent": {"auroc": 0.6933333333333334, "thr_fpr5": 0.09444622918963427, "recall_fpr5": 0.2, "recall_fpr5_by_d": {"1": 0.5, "3": 0.0, "6": 0.25, "10": 0.16666666666666666}, "recall_at_0.40": 0.2, "false_alarm_at_0.40": 0.0}, "topk2": {"auroc": 0.9688888888888889, "thr_fpr5": 0.03182980753481387, "recall_fpr5": 0.9333333333333333, "recall_fpr5_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 0.8333333333333334}, "recall_at_0.40": 0.8666666666666667, "false_alarm_at_0.40": 0.0}, "topk5": {"auroc": 0.9422222222222223, "thr_fpr5": 0.3627007409930221, "recall_fpr5": 0.8666666666666667, "recall_fpr5_by_d": {"1": 0.5, "3": 1.0, "6": 1.0, "10": 0.8333333333333334}, "recall_at_0.40": 0.8666666666666667, "false_alarm_at_0.40": 0.06666666666666667}, "allpairs": {"auroc": 0.9377777777777778, "thr_fpr5": 0.4914852619171136, "recall_fpr5": 0.8666666666666667, "recall_fpr5_by_d": {"1": 0.5, "3": 1.0, "6": 1.0, "10": 0.8333333333333334}, "recall_at_0.40": 0.8666666666666667, "false_alarm_at_0.40": 0.06666666666666667}, "hit_2_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}, "hit_5_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}}, "natural": {"texts": 15, "alarm_at_0.40": 0.3333333333333333, "alarm_at_0.90": 0.13333333333333333}}
  warnings/failures: 
    ❌ test D: 15 valid items (of 15 usable biographies, 300 people)
==================== REPORT END ======================

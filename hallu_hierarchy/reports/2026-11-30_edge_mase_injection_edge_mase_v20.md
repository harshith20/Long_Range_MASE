==================== REPORT START ====================
STATUS: ✅ PASS
Milestone: pre-thesis (Edge-MASE) | qwen2.5-3b (text) + roberta-large-mnli + all-minilm-l6-v2 | PopQA place-of-birth subjects (biographies generated) | n=211 | stages: edge_mase | commit e75fcb4

CHECKS
✅ test D: 211 valid items (of 233 usable biographies, 300 people)

KEY NUMBERS
  [edge_mase]
  device cuda | test D injection 7.0 min | 2,724 NLI pairs
     biographies: median 8 sentences | rejected {'too_short': 67, 'ok': 233} | rewrites rejected 22 | items per distance {3: 52, 6: 100, 1: 62, 10: 19}
  D. inserted sentence: consistent paraphrase (negative) vs contradiction (positive); 211 items x 3 variants; distances [1, 3, 6, 10]
     positive = contra:   method    AUROC  recall@5%FPR  by distance d=1/3/6/10   recall@0.40  false-alarm@0.40
        adjacent  0.779   41.2%       98% / 23% / 19% / 18%         41.2%        5.2%
        topk2     0.990   95.3%       98% / 96% / 94% / 88%         95.3%        4.3%
        topk5     0.986   94.3%       96% / 94% / 94% / 88%         95.3%        7.6%
        allpairs  0.986   94.8%       96% / 94% / 96% / 88%         95.7%        8.5%
        source sentence retrieved, top-2 by d: 100% / 100% / 100% / 100% | top-5: 100% / 100% / 100% / 100%
     positive = contra_para:   method    AUROC  recall@5%FPR  by distance d=1/3/6/10   recall@0.40  false-alarm@0.40
        adjacent  0.788   42.7%       95% / 23% / 23% / 24%         43.1%        5.2%
        topk2     0.980   92.9%       96% / 91% / 92% / 88%         92.4%        4.3%
        topk5     0.973   89.6%       93% / 85% / 91% / 82%         93.4%        7.6%
        allpairs  0.971   89.6%       93% / 85% / 91% / 82%         93.4%        8.5%
        source sentence retrieved, top-2 by d: 100% / 100% / 100% / 100% | top-5: 100% / 100% / 100% / 100%
     natural rate (unmodified biographies, top-2): alarm@0.40 25.1%, alarm@0.90 8.1% of 211 texts (top 25 in natural_alarms_review.csv)

FOR CLAUDE (paste everything between the markers)
  Milestone: pre-thesis (Edge-MASE) | qwen2.5-3b (text) + roberta-large-mnli + all-minilm-l6-v2 | PopQA place-of-birth subjects (biographies generated) | n=211 | stages: edge_mase | commit e75fcb4
  status=pass run=edge_mase_injection seed=0 model=Qwen2.5-3B-Instruct (text) + roberta-large-mnli + all-MiniLM-L6-v2 run_time=449s
  output=/kaggle/working/outputs/edge_mase_injection
  [edge_mase] 449.1s
    {"people": 300, "bios_usable": 233, "bio_sentences_median": 8.0, "rejected": {"too_short": 67, "ok": 233}, "distance_counts": {"3": 52, "6": 100, "1": 62, "10": 19}, "items_valid": 211, "rewrite_rejected": 22, "n_pairs": 2724, "contra": {"adjacent": {"auroc": 0.7785314795265155, "thr_fpr5": 0.40792594850063324, "recall_fpr5": 0.41232227488151657, "recall_fpr5_by_d": {"1": 0.9824561403508771, "3": 0.23404255319148937, "6": 0.18888888888888888, "10": 0.17647058823529413}, "recall_at_0.40": 0.41232227488151657, "false_alarm_at_0.40": 0.052132701421800945}, "topk2": {"auroc": 0.9899597942543968, "thr_fpr5": 0.3335709422826767, "recall_fpr5": 0.95260663507109, "recall_fpr5_by_d": {"1": 0.9824561403508771, "3": 0.9574468085106383, "6": 0.9444444444444444, "10": 0.8823529411764706}, "recall_at_0.40": 0.95260663507109, "false_alarm_at_0.40": 0.04265402843601896}, "topk5": {"auroc": 0.986365984591541, "thr_fpr5": 0.6788420975208282, "recall_fpr5": 0.943127962085308, "recall_fpr5_by_d": {"1": 0.9649122807017544, "3": 0.9361702127659575, "6": 0.9444444444444444, "10": 0.8823529411764706}, "recall_at_0.40": 0.95260663507109, "false_alarm_at_0.40": 0.07582938388625593}, "allpairs": {"auroc": 0.9856023000381842, "thr_fpr5": 0.6788420975208282, "recall_fpr5": 0.9478672985781991, "recall_fpr5_by_d": {"1": 0.9649122807017544, "3": 0.9361702127659575, "6": 0.9555555555555556, "10": 0.8823529411764706}, "recall_at_0.40": 0.957345971563981, "false_alarm_at_0.40": 0.08530805687203792}, "hit_2_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}, "hit_5_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}}, "contra_para": {"adjacent": {"auroc": 0.7883695334785831, "thr_fpr5": 0.40792594850063324, "recall_fpr5": 0.4265402843601896, "recall_fpr5_by_d": {"1": 0.9473684210526315, "3": 0.23404255319148937, "6": 0.23333333333333334, "10": 0.23529411764705882}, "recall_at_0.40": 0.4312796208530806, "false_alarm_at_0.40": 0.052132701421800945}, "topk2": {"auroc": 0.9795152849217224, "thr_fpr5": 0.3335709422826767, "recall_fpr5": 0.9289099526066351, "recall_fpr5_by_d": {"1": 0.9649122807017544, "3": 0.9148936170212766, "6": 0.9222222222222223, "10": 0.8823529411764706}, "recall_at_0.40": 0.9241706161137441, "false_alarm_at_0.40": 0.04265402843601896}, "topk5": {"auroc": 0.9728442757350464, "thr_fpr5": 0.6788420975208282, "recall_fpr5": 0.8957345971563981, "recall_fpr5_by_d": {"1": 0.9298245614035088, "3": 0.851063829787234, "6": 0.9111111111111111, "10": 0.8235294117647058}, "recall_at_0.40": 0.933649289099526, "false_alarm_at_0.40": 0.07582938388625593}, "allpairs": {"auroc": 0.9709126030412615, "thr_fpr5": 0.6788420975208282, "recall_fpr5": 0.8957345971563981, "recall_fpr5_by_d": {"1": 0.9298245614035088, "3": 0.851063829787234, "6": 0.9111111111111111, "10": 0.8235294117647058}, "recall_at_0.40": 0.933649289099526, "false_alarm_at_0.40": 0.08530805687203792}, "hit_2_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}, "hit_5_by_d": {"1": 1.0, "3": 1.0, "6": 1.0, "10": 1.0}}, "natural": {"texts": 211, "alarm_at_0.40": 0.25118483412322273, "alarm_at_0.90": 0.08056872037914692}}
  warnings/failures: none
==================== REPORT END ======================

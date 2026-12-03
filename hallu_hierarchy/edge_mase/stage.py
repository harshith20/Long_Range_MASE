"""`--stages edge_mase`: re-evaluate Edge-MASE (top-k sparse NLI graph) with a sound protocol.

The original scripts (repo root `evaluate_mase.py`, `experiments/faisis_testing_halueval_roberta.py`) have problems:
  * detection was scored on 50 hallucinated HaluEval summaries only: no clean texts, so false alarms were never
    counted (an always-alarm detector would get 100% "recall");
  * the "baseline" alarm used the *entropy* of the adjacent NLI distribution, which is high when NLI is unsure,
    not when it sees a contradiction;
  * `ExtendedMASEEngine` passes `device=` to `MASEEngine`, which does not accept it (the committed code crashes).
This stage re-implements the same pipeline (all-MiniLM-L6-v2 embeddings, exact inner-product top-k = what FAISS
IndexFlatIP computes, roberta-large-mnli) without importing the old code, and runs three tests:

  A  detection: hallucinated vs right summaries of the same HaluEval documents (AUROC, recall and false-alarm
     rate at the original threshold 0.40) for: adjacent NLI entropy (original baseline), adjacent contradiction,
     top-k contradiction only, original combined risk 0.1·H_adj + 0.9·C_long
  B  retrieval recall@k (original protocol of faisis_testing_halueval_roberta.py) for MiniLM and BGE-small
  C  NLI on hand-written failure examples (for the slides), with and without the missing context

Config section (configs/edge_mase.yaml):
    edge_mase:
      n_docs: 1000          # test A: documents (each gives one hallucinated and one right summary)
      max_retrieval: 2500   # test B: valid samples
      k: 2
      threshold: 0.40
      time_limit_min: 90    # test B stops early after this
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import run_dir

NLI_MODEL = "roberta-large-mnli"
EMBEDDERS = {"MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "mean", 256),
             "BGE-small": ("BAAI/bge-small-en-v1.5", "cls", 512)}

# test C: (case, premise sentences, hypothesis). Each case is run per premise sentence and with all premises joined.
NLI_CASES = [
    ("sanity: direct contradiction", ["Sachin Tendulkar was born in Mumbai."], "Sachin Tendulkar was born in Chennai."),
    ("multi-hop", ["India won the 2011 Cricket World Cup.", "MS Dhoni was India's captain in 2011."],
     "The captain of the team that won the 2011 Cricket World Cup was Sourav Ganguly."),
    ("time", ["Manmohan Singh was Prime Minister of India from 2004 to 2014."],
     "In 2016, Prime Minister Manmohan Singh announced demonetisation."),
    ("pronoun", ["The Election Commission refused the party permission to hold a rally."],
     "They supported the party's plan to hold the rally."),
    ("quantity", ["Two fifths of the students passed the board exam."],
     "Two thirds of the students passed the board exam."),
    ("world knowledge", ["Chandrayaan-3 landed near the Moon's south pole in 2023."],
     "India's 2023 lunar mission touched down close to the lunar equator."),
    ("original: multi-hop", ["The 2015 MVP was Buddy Hield.", "Hield plays for GSW."], "The 2015 MVP plays for the Lakers."),
    ("original: time", ["Washington was Commander (1775-1783) and President (1789-1797)."],
     "During the battle in 1780, President Washington gave a speech."),
]


# ------------------------------------------------------------------ helpers (unit-tested without models)
def split_sentences(text: str) -> list[str]:
    try:
        import nltk
        try:
            return [s for s in nltk.sent_tokenize(text) if s.strip()]
        except LookupError:
            for res in ("punkt", "punkt_tab"):
                nltk.download(res, quiet=True)
            return [s for s in nltk.sent_tokenize(text) if s.strip()]
    except Exception:
        return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def entropy3(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(-1)


def topk_previous(emb: np.ndarray, t: int, k: int) -> list[int]:
    """Indices of the k most similar earlier sentences (exact inner product on normalised vectors)."""
    if t == 0:
        return []
    sims = emb[:t] @ emb[t]
    return [int(i) for i in np.argsort(-sims, kind="stable")[:k]]


def summary_scores(n_sent: int, adj: dict[int, np.ndarray], long: dict[int, list[np.ndarray]], ci: int,
                   w_adj: float = 0.1, w_long: float = 0.9) -> dict[str, float]:
    """Per-summary score = max over sentences. adj[t] = NLI probs (prev → t); long[t] = NLI probs of top-k pairs."""
    h_adj = [float(entropy3(adj[t])) for t in range(1, n_sent)]
    c_adj = [float(adj[t][ci]) for t in range(1, n_sent)]
    c_long = [max((float(p[ci]) for p in long.get(t, [])), default=0.0) for t in range(1, n_sent)]
    comb = [w_adj * h + w_long * c for h, c in zip(h_adj, c_long)]
    m = lambda v: max(v) if v else 0.0  # noqa: E731
    return {"adj_entropy": m(h_adj), "adj_contradiction": m(c_adj), "topk_contradiction": m(c_long),
            "combined": m(comb)}


# ------------------------------------------------------------------ models
class NLI:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(NLI_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(device).eval()
        if device.type == "cuda":
            self.model.half()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ci, self.ni, self.ei = lab["contradiction"], lab["neutral"], lab["entailment"]

    def probs(self, pairs: list[tuple[str, str]], batch: int = 64) -> np.ndarray:
        out = []
        order = np.argsort([len(a) + len(b) for a, b in pairs])
        for i in range(0, len(pairs), batch):
            idx = order[i:i + batch]
            enc = self.tok([pairs[j][0] for j in idx], [pairs[j][1] for j in idx], truncation=True, max_length=256,
                           padding=True, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                p = self.model(**enc).logits.float().softmax(-1).cpu().numpy()
            out.append((idx, p))
        res = np.zeros((len(pairs), 3), dtype=np.float32)
        for idx, p in out:
            res[idx] = p
        return res


class Embedder:
    def __init__(self, name: str, device):
        import torch
        from transformers import AutoModel, AutoTokenizer
        model_id, self.pool, self.max_len = EMBEDDERS[name]
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    def __call__(self, sents: list[str], batch: int = 128) -> np.ndarray:
        outs = []
        for i in range(0, len(sents), batch):
            enc = self.tok(sents[i:i + batch], truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                h = self.model(**enc).last_hidden_state
            if self.pool == "cls":
                v = h[:, 0]
            else:
                m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp_min(1e-9)
            outs.append(self.torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, 1), dtype=np.float32)


# ------------------------------------------------------------------ test A
def test_detection(nli: NLI, emb: Embedder, n_docs: int, k: int, thr: float, seed: int) -> tuple[list[dict], dict]:
    from datasets import load_dataset
    from sklearn.metrics import roc_auc_score
    ds = load_dataset("pminervini/HaluEval", "summarization", split="data")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    texts = []
    for i in idx[:n_docs]:
        r = ds[i]
        texts.append((i, 1, split_sentences(str(r["hallucinated_summary"]))))
        texts.append((i, 0, split_sentences(str(r["right_summary"]))))
    pairs, where = [], []  # where: (text index, t, kind)
    for ti, (_, _, sents) in enumerate(texts):
        e = emb(sents) if len(sents) > 1 else None
        for t in range(1, len(sents)):
            pairs.append((sents[t - 1], sents[t]))
            where.append((ti, t, "adj"))
            for j in topk_previous(e, t, k):
                pairs.append((sents[j], sents[t]))
                where.append((ti, t, "long"))
    P = nli.probs(pairs)
    adj = [dict() for _ in texts]
    long = [dict() for _ in texts]
    for (ti, t, kind), p in zip(where, P):
        if kind == "adj":
            adj[ti][t] = p
        else:
            long[ti].setdefault(t, []).append(p)
    rows = []
    for ti, (doc, hal, sents) in enumerate(texts):
        rows.append({"doc": doc, "hallucinated": hal, "n_sent": len(sents),
                     **summary_scores(len(sents), adj[ti], long[ti], nli.ci)})
    y = np.array([r["hallucinated"] for r in rows])
    summ = {"n_docs": n_docs, "n_pairs": len(pairs),
            "multi_sentence_share": float(np.mean([r["n_sent"] > 1 for r in rows]))}
    for key in ("adj_entropy", "adj_contradiction", "topk_contradiction", "combined"):
        s = np.array([r[key] for r in rows])
        summ[key] = {"auroc": float(roc_auc_score(y, s)), "recall_at_thr": float((s[y == 1] >= thr).mean()),
                     "false_alarm_at_thr": float((s[y == 0] >= thr).mean())}
    return rows, summ


# ------------------------------------------------------------------ test B
def test_retrieval(nli: NLI, embs: dict[str, Embedder], max_valid: int, seed: int, time_limit_s: float) -> dict:
    from datasets import load_dataset
    ds = list(load_dataset("llm-semantic-router/halueval-llm-spans", split="train"))
    random.Random(seed).shuffle(ds)
    ks = [1, 2, 3, 5, 7, 10]
    hits = {n: {k: 0 for k in ks} for n in embs}
    mrr = {n: 0.0 for n in embs}
    valid = scanned = 0
    n_sent: list[int] = []  # sentences each valid passage offers to the index
    prev_dist: list[int] = []  # position of the evidence counted back from the end of the article
    t0 = time.time()
    for row in ds:
        if valid >= max_valid or time.time() - t0 > time_limit_s:
            break
        spans = row.get("labels", [])
        if isinstance(spans, str):
            try:
                spans = json.loads(spans)
            except Exception:
                continue
        span = next((s for s in spans if s.get("label", s.get("type", "")) == "Evident Conflict"), None)
        if not span:
            continue
        ans = str(row.get("answer", ""))
        lie = ans[span.get("start", span.get("start_char", 0)):span.get("end", span.get("end_char", 0))].strip()
        if len(lie) < 10:
            continue
        prompt = str(row.get("prompt", ""))
        if ":" in prompt[:100]:
            prompt = prompt.split(":", 1)[-1].strip()
        src = split_sentences(prompt)
        if len(src) < 10:
            continue
        cand = [i for i, s in enumerate(src) if len(s.strip()) > 5]
        scanned += 1
        p = nli.probs([(src[i], lie) for i in cand])[:, nli.ci]
        if p.max() < 0.75:  # original protocol: the NLI model must find the contradicting source sentence
            continue
        true_idx = cand[int(p.argmax())]
        valid += 1
        n_sent.append(len(src))
        # MASE-style window: the summary follows the article, so a neighbour-only check sees the last k sentences
        prev_dist.append(len(src) - true_idx)  # 1 = the evidence is the last article sentence
        for name, emb in embs.items():
            e = emb(src + [lie])
            order = np.argsort(-(e[:-1] @ e[-1]), kind="stable")[:10].tolist()
            if true_idx in order:
                r = order.index(true_idx) + 1
                mrr[name] += 1 / r
                for k in ks:
                    hits[name][k] += r <= k
    ns = np.array(n_sent if n_sent else [1])
    pd_ = np.array(prev_dist if prev_dist else [1])
    return {"previous_recall": {k: float(np.mean(pd_ <= k)) for k in ks},
            "evidence_from_end": {"median": float(np.median(pd_)), "p25": float(np.percentile(pd_, 25)),
                                  "p75": float(np.percentile(pd_, 75))},
            "valid": valid, "scanned_with_conflict_span": scanned,
            "stopped_by_time": time.time() - t0 > time_limit_s,
            "recall": {n: {k: hits[n][k] / max(valid, 1) for k in ks} for n in embs},
            "mrr": {n: mrr[n] / max(valid, 1) for n in embs},
            "n_sentences": {"median": float(np.median(ns)), "mean": float(ns.mean()),
                            "p25": float(np.percentile(ns, 25)), "p75": float(np.percentile(ns, 75)),
                            "min": int(ns.min()), "max": int(ns.max())},
            "random_recall": random_recall(ns, ks)}


def random_recall(n_sent: np.ndarray, ks: list[int]) -> dict[int, float]:
    """Expected recall@k when the k sentences are picked at random: mean over passages of min(k, n) / n."""
    n = np.asarray(n_sent, dtype=float)
    return {k: float(np.mean(np.minimum(k, n) / n)) for k in ks}


# ------------------------------------------------------------------ test C
def test_examples(nli: NLI) -> list[dict]:
    out = []
    for case, prem, hyp in NLI_CASES:
        variants = [(f"premise {i + 1}", p) for i, p in enumerate(prem)]
        if len(prem) > 1:
            variants.append(("all premises joined", " ".join(prem)))
        P = nli.probs([(p, hyp) for _, p in variants])
        for (v, p), pr in zip(variants, P):
            out.append({"case": case, "variant": v, "premise": p, "hypothesis": hyp,
                        "contradiction": float(pr[nli.ci]), "neutral": float(pr[nli.ni]),
                        "entailment": float(pr[nli.ei]),
                        "label": ["contradiction", "neutral", "entailment"][int(np.argmax(
                            [pr[nli.ci], pr[nli.ni], pr[nli.ei]]))]})
    return out


# ------------------------------------------------------------------ stage
def run(cfg: dict[str, Any], part: Any = None) -> None:
    import torch
    c = {"n_docs": 1000, "max_retrieval": 2500, "k": 2, "threshold": 0.40, "time_limit_min": 90, **cfg.get("edge_mase", {})}
    seed = int(cfg.get("seed", 0))
    out = run_dir(cfg) / "edge_mase"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    nli = NLI(device)
    embs = {n: Embedder(n, device) for n in EMBEDDERS}

    tests = c.get("tests", ["examples", "detection", "retrieval"])
    ex, rows, det = [], [], {}
    if "examples" in tests:
        ex = test_examples(nli)
        (out / "nli_examples.json").write_text(json.dumps(ex, indent=1), encoding="utf-8")
    t_ex = time.time() - t0

    if "detection" in tests:
        rows, det = test_detection(nli, embs["MiniLM"], c["n_docs"], c["k"], c["threshold"], seed)
        import pandas as pd
        pd.DataFrame(rows).to_csv(out / "detection_scores.csv", index=False)
    t_det = time.time() - t0 - t_ex

    ret = test_retrieval(nli, embs, c["max_retrieval"], seed, 60 * c["time_limit_min"]) if "retrieval" in tests else {}
    t_ret = time.time() - t0 - t_ex - t_det

    inj = {}
    if "injection" in tests:
        import pandas as pd
        from .injection import DISTANCES, METHODS, test_injection
        irows, inj, review = test_injection(nli, embs["MiniLM"], split_sentences, c.get("n_people", 300),
                                            c.get("max_sents", 16), seed)
        pd.DataFrame(inj.pop("_bio_log")).to_csv(out / "biographies.csv", index=False)
        pd.DataFrame(irows).to_csv(out / "injection_scores.csv", index=False)
        pd.DataFrame(review).to_csv(out / "natural_alarms_review.csv", index=False)
    t_inj = time.time() - t0 - t_ex - t_det - t_ret
    summary = {"config": c, "device": str(device), "detection": det, "retrieval": ret, "injection": inj,
               "seconds": {"examples": t_ex, "detection": t_det, "retrieval": t_ret, "injection": t_inj}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    if part is not None and "injection" in tests and "retrieval" not in tests:
        part.n = inj.get("items_valid", 0)
        part.hard(inj.get("items_valid", 0) >= 50, f"test D: {inj.get('items_valid', 0)} valid items "
                  f"(of {inj.get('bios_usable', 0)} usable biographies, {inj.get('people', 0)} people)")
        part.key.append(f"device {device} | test D injection {t_inj / 60:.1f} min | {inj['n_pairs']:,} NLI pairs")
        part.key.append(f"   biographies: median {inj['bio_sentences_median']:.0f} sentences | rejected {inj['rejected']} | "
                        f"rewrites rejected {inj['rewrite_rejected']} | items per distance {inj['distance_counts']}")
        part.key.append(f"D. inserted sentence: consistent paraphrase (negative) vs contradiction (positive); "
                        f"{inj['items_valid']} items x 3 variants; distances {DISTANCES}")
        for pos in ("contra", "contra_para"):
            b = inj[pos]
            part.key.append(f"   positive = {pos}:   {'method':9s} AUROC  recall@5%FPR  by distance d=" +
                            "/".join(map(str, DISTANCES)) + "   recall@0.40  false-alarm@0.40")
            for m in METHODS:
                r = b[m]
                part.key.append(f"      {m:9s} {r['auroc']:.3f}  {r['recall_fpr5']:6.1%}       " +
                                " / ".join(f"{r['recall_fpr5_by_d'][d]:.0%}" for d in DISTANCES) +
                                f"        {r['recall_at_0.40']:6.1%}      {r['false_alarm_at_0.40']:6.1%}")
            part.key.append("      source sentence retrieved, top-2 by d: " + " / ".join(
                f"{b['hit_2_by_d'][d]:.0%}" for d in DISTANCES) + " | top-5: " + " / ".join(
                f"{b['hit_5_by_d'][d]:.0%}" for d in DISTANCES))
        nat = inj["natural"]
        part.key.append(f"   natural rate (unmodified biographies, top-2): alarm@0.40 {nat['alarm_at_0.40']:.1%}, "
                        f"alarm@0.90 {nat['alarm_at_0.90']:.1%} of {nat['texts']} texts "
                        "(top 25 in natural_alarms_review.csv)")
        part.claude.append(json.dumps(inj))
        return

    if part is not None:
        part.n = ret["valid"]
        if "detection" in tests:
            part.hard(len(rows) == 2 * c["n_docs"], f"test A scored {len(rows)} summaries (expected {2 * c['n_docs']})")
        part.hard(ret["valid"] > 0, f"test B: {ret['valid']} valid retrieval samples")
        part.soft(not ret["stopped_by_time"], "test B finished within the time limit"
                  if not ret["stopped_by_time"] else f"test B stopped at the time limit ({ret['valid']} samples)")
        part.key.append(f"device {device} | tests {', '.join(tests)} | examples {t_ex:.0f}s | detection "
                        f"{t_det / 60:.1f} min | retrieval {t_ret / 60:.1f} min")
        if "detection" in tests:
            part.key.append(f"A. detection: {c['n_docs']} HaluEval docs, hallucinated vs right summary, "
                            f"{det['n_pairs']:,} NLI pairs, multi-sentence summaries {det['multi_sentence_share']:.0%}")
            part.key.append(f"   {'score':20s} AUROC  recall@{c['threshold']}  false-alarm@{c['threshold']}")
            for key in ("adj_entropy", "adj_contradiction", "topk_contradiction", "combined"):
                d = det[key]
                part.key.append(f"   {key:20s} {d['auroc']:.3f}  {d['recall_at_thr']:6.1%}     {d['false_alarm_at_thr']:6.1%}")
        ns = ret["n_sentences"]
        part.key.append(f"B. retrieval: {ret['valid']} valid samples (of {ret['scanned_with_conflict_span']} with a "
                        "conflict span and >= 10 source sentences)")
        part.key.append(f"   sentences per passage: median {ns['median']:.0f}, mean {ns['mean']:.1f}, "
                        f"IQR {ns['p25']:.0f}-{ns['p75']:.0f}, range {ns['min']}-{ns['max']}")
        for n in EMBEDDERS:
            part.key.append(f"   {n:9s} MRR {ret['mrr'][n]:.3f} | " + "  ".join(
                f"R@{k} {v:.1%}" for k, v in ret["recall"][n].items()))
        part.key.append("   random    (k/n)     | " + "  ".join(
            f"R@{k} {v:.1%}" for k, v in ret["random_recall"].items()))
        if "previous_recall" in ret:
            part.key.append("   previous k (MASE)   | " + "  ".join(
                f"R@{k} {v:.1%}" for k, v in ret["previous_recall"].items()))
            e = ret["evidence_from_end"]
            part.key.append(f"   evidence position from the end of the article: median {e['median']:.0f}, "
                            f"IQR {e['p25']:.0f}-{e['p75']:.0f}")
        if "examples" in tests:
            part.key.append("C. NLI examples (label, p(contradiction)):")
            for e in ex:
                part.key.append(f"   {e['case']:22s} {e['variant']:20s} {e['label']:13s} {e['contradiction']:.2f}")
        part.claude.append(json.dumps({"detection": det, "retrieval": {k: v for k, v in ret.items()}}))

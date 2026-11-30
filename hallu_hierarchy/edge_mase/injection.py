"""Test D: controlled long-range contradiction benchmark on real small-LM text (E25).

Question: in long outputs of a small LM, does Edge-MASE catch a contradiction that appears d sentences after the
fact it contradicts? (cf. Mündler et al., ICLR 2024, "Self-contradictory hallucinations of LLMs").

1. Qwen2.5-3B-Instruct writes a ~12-sentence biography for popular PopQA people (place-of-birth subjects).
2. A fact sentence s_i is taken from the first sentences. One sentence is inserted d sentences later:
     consistent    paraphrase of s_i (same meaning)                       -> negative
     contra        s_i with one name / place / date / number changed     -> positive
     contra_para   paraphrase of `contra` (low word overlap with s_i)    -> harder positive
   The three texts are identical except for the inserted sentence, so any score difference is caused by the
   contradiction itself.
3. Methods, scored at the inserted sentence (the moment the contradiction arrives):
     adjacent   NLI(previous sentence, inserted)          = old MASE coherence
     topk2/5    max NLI over the k most similar earlier sentences (MiniLM)  = Edge-MASE
     allpairs   max NLI over all earlier sentences        = O(N^2) upper bound
   plus `hit_k`: is s_i among the k retrieved sentences.
4. Natural rate: whole-text max top-2 contradiction on the unmodified biographies, top alarms saved for review.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any

import numpy as np

GEN_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DISTANCES = [1, 3, 6, 10]
VARIANTS = ["consistent", "contra", "contra_para"]
METHODS = ["adjacent", "topk2", "topk5", "allpairs"]

BIO_PROMPT = ("Write a factual biography of {name} in about 15 sentences. "
              "Use plain sentences only: no lists, no headings.")
MIN_SENTS = 8
CONTRA_PROMPT = ("Rewrite the sentence so that it is about the same person but states a different, incorrect fact: "
                 "change exactly one name, place, date or number. Output only the rewritten sentence.\n"
                 "Sentence: {s}")
PARA_PROMPT = ("Rewrite the sentence in different words with exactly the same meaning. "
               "Output only the rewritten sentence.\nSentence: {s}")


# ------------------------------------------------------------------ pure helpers (unit-tested)
def fact_tokens(s: str) -> set[str]:
    """Numbers and capitalised words after the first word: the tokens that carry a checkable fact."""
    words = re.findall(r"[A-Za-z][\w'-]*|\d+", s)
    return {w for w in words[1:] if w[0].isdigit() or w[0].isupper()}


def choose_source(sents: list[str], max_pos: int = 4) -> int | None:
    """First sentence among the first `max_pos` that carries a fact (a number or a capitalised name)."""
    for i, s in enumerate(sents[:max_pos]):
        if fact_tokens(s) and len(s.split()) >= 5:
            return i
    return None


def insert_at(sents: list[str], i: int, d: int, new: str) -> tuple[list[str], int]:
    """Insert `new` so that it is the d-th sentence after s_i (d = 1: right after s_i). Returns text, its index."""
    j = i + d
    return sents[:j] + [new] + sents[j:], j


def pick_distance(k: int, i: int | None, n: int) -> int | None:
    """Distance for item k: cycle through DISTANCES (balanced design); if it does not fit in the text, take the
    largest one that fits. None if not even d = 1 fits."""
    if i is None:
        return None
    d = DISTANCES[k % len(DISTANCES)]
    if i + d <= n:
        return d
    fits = [x for x in DISTANCES if i + x <= n]
    return max(fits) if fits else None


def valid_contra(src: str, contra: str) -> bool:
    """The rewrite must change a fact token and stay a short sentence (guards against refusals / long output)."""
    return bool(contra) and contra != src and fact_tokens(contra) != fact_tokens(src) \
        and 0.5 <= len(contra.split()) / max(len(src.split()), 1) <= 2.0


def valid_para(src: str, para: str) -> bool:
    """A paraphrase must keep every number of the source (a changed year would be a contradiction)."""
    nums = lambda s: set(re.findall(r"\d+", s))  # noqa: E731
    return bool(para) and para != src and nums(para) == nums(src) and 0.5 <= len(para.split()) / max(len(src.split()), 1) <= 2.0


def clean_line(text: str) -> str:
    t = text.strip().split("\n")[0].strip()
    t = re.sub(r"^(Rewritten sentence|Sentence)\s*:\s*", "", t, flags=re.I)
    return t.strip().strip('"').strip()


# ------------------------------------------------------------------ generation
class Generator:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(GEN_MODEL, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(
            GEN_MODEL, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32).to(device).eval()

    def __call__(self, prompts: list[str], max_new: int, batch: int = 16) -> list[str]:
        outs = []
        for b in range(0, len(prompts), batch):
            texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True) for p in prompts[b:b + batch]]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
            with self.torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                        pad_token_id=self.tok.eos_token_id)
            outs += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs

    def free(self):
        del self.model
        self.torch.cuda.empty_cache()


def popqa_people(n: int, seed: int) -> list[str]:
    from datasets import load_dataset
    ds = load_dataset("akariasai/PopQA", split="test")
    rows = [r for r in ds if r["prop"] == "place of birth"]
    rows.sort(key=lambda r: -int(r["s_pop"]))
    names = list(dict.fromkeys(r["subj"] for r in rows))[: 2 * n]
    random.Random(seed).shuffle(names)
    return names[:n]


# ------------------------------------------------------------------ the test
def test_injection(nli, emb, split_sentences, n_people: int, max_sents: int, seed: int) -> tuple[list[dict], dict, list[dict]]:
    import torch
    from sklearn.metrics import roc_auc_score
    gen = Generator(nli.device)
    names = popqa_people(n_people, seed)
    bios = gen([BIO_PROMPT.format(name=n) for n in names], max_new=600)
    items, bio_log = [], []
    for k, (name, bio) in enumerate(zip(names, bios)):
        sents = [s for s in split_sentences(bio.replace("\n", " ")) if len(s.split()) >= 3][:max_sents]
        i = choose_source(sents)
        d = pick_distance(k, i, len(sents))
        reason = ("too_short" if len(sents) < MIN_SENTS else "no_fact_sentence" if i is None
                  else "no_distance_fits" if d is None else "ok")
        bio_log.append({"name": name, "n_sent": len(sents), "reason": reason, "bio": bio})
        if reason == "ok":
            items.append({"name": name, "sents": sents, "i": i, "d": d})
    contra = [clean_line(t) for t in gen([CONTRA_PROMPT.format(s=it["sents"][it["i"]]) for it in items], max_new=80)]
    para = [clean_line(t) for t in gen([PARA_PROMPT.format(s=it["sents"][it["i"]]) for it in items], max_new=80)]
    cpara = [clean_line(t) for t in gen([PARA_PROMPT.format(s=c) for c in contra], max_new=80)]
    gen.free()
    from collections import Counter
    ns = [b["n_sent"] for b in bio_log]
    stats = {"people": len(names), "bios_usable": len(items),
             "bio_sentences_median": float(np.median(ns)) if ns else 0.0,
             "rejected": dict(Counter(b["reason"] for b in bio_log)),
             "distance_counts": dict(Counter(it["d"] for it in items))}
    kept = []
    for it, c, p, cp in zip(items, contra, para, cpara):
        src = it["sents"][it["i"]]
        if valid_contra(src, c) and valid_para(src, p) and valid_contra(src, cp):
            kept.append({**it, "consistent": p, "contra": c, "contra_para": cp})
    stats["items_valid"] = len(kept)
    stats["rewrite_rejected"] = len(items) - len(kept)

    rows, pairs, where = [], [], []
    for ii, it in enumerate(kept):
        for v in VARIANTS:
            text, j = insert_at(it["sents"], it["i"], it["d"], it[v])
            e = emb(text)
            sims = e[:j] @ e[j]
            order = np.argsort(-sims, kind="stable").tolist()
            row = {"item": ii, "name": it["name"], "variant": v, "d": it["d"], "n_sent": len(text),
                   "source": it["sents"][it["i"]], "inserted": it[v],
                   "hit_2": it["i"] in order[:2], "hit_5": it["i"] in order[:5]}
            rows.append(row)
            for p in range(j):  # every earlier sentence once; methods take maxima over subsets
                pairs.append((text[p], text[j]))
                where.append((len(rows) - 1, p, p == j - 1, order.index(p)))
    P = nli.probs(pairs)[:, nli.ci]
    for r in rows:
        r.update({m: 0.0 for m in METHODS})
    for (ri, p, is_adj, rank), c in zip(where, P):
        r = rows[ri]
        c = float(c)
        r["allpairs"] = max(r["allpairs"], c)
        if is_adj:
            r["adjacent"] = c
        if rank < 2:
            r["topk2"] = max(r["topk2"], c)
        if rank < 5:
            r["topk5"] = max(r["topk5"], c)

    # metrics: positives = contra / contra_para, negatives = consistent of the same items
    summ = {**stats, "n_pairs": len(pairs)}
    neg = [r for r in rows if r["variant"] == "consistent"]
    for pos_name in ("contra", "contra_para"):
        pos = [r for r in rows if r["variant"] == pos_name]
        block = {}
        for m in METHODS:
            sn, sp = np.array([r[m] for r in neg]), np.array([r[m] for r in pos])
            thr = float(np.quantile(sn, 0.95))  # 5% false alarms on the consistent insertions
            per_d = {}
            for d in DISTANCES:
                a = np.array([r[m] for r in pos if r["d"] == d])
                per_d[d] = float((a > thr).mean()) if len(a) else float("nan")
            y = np.r_[np.zeros(len(sn)), np.ones(len(sp))]
            block[m] = {"auroc": float(roc_auc_score(y, np.r_[sn, sp])), "thr_fpr5": thr,
                        "recall_fpr5": float((sp > thr).mean()), "recall_fpr5_by_d": per_d,
                        "recall_at_0.40": float((sp >= 0.40).mean()), "false_alarm_at_0.40": float((sn >= 0.40).mean())}
        block["hit_2_by_d"] = {d: float(np.mean([r["hit_2"] for r in pos if r["d"] == d] or [np.nan])) for d in DISTANCES}
        block["hit_5_by_d"] = {d: float(np.mean([r["hit_5"] for r in pos if r["d"] == d] or [np.nan])) for d in DISTANCES}
        summ[pos_name] = block

    # natural rate on the unmodified biographies (whole text, max over sentences, top-2)
    nat_pairs, nat_where = [], []
    for ii, it in enumerate(kept):
        s = it["sents"]
        e = emb(s)
        for t in range(1, len(s)):
            for p in np.argsort(-(e[:t] @ e[t]), kind="stable")[:2]:
                nat_pairs.append((s[int(p)], s[t]))
                nat_where.append(ii)
    Pn = nli.probs(nat_pairs)[:, nli.ci] if nat_pairs else np.zeros(0)
    best: dict[int, tuple[float, int]] = {}
    for k, (ii, c) in enumerate(zip(nat_where, Pn)):
        if c > best.get(ii, (-1.0, -1))[0]:
            best[ii] = (float(c), k)
    nat = np.array([best[ii][0] for ii in sorted(best)])
    summ["natural"] = {"texts": int(len(nat)), "alarm_at_0.40": float((nat >= 0.40).mean()),
                       "alarm_at_0.90": float((nat >= 0.90).mean())}
    top = sorted(best.items(), key=lambda kv: -kv[1][0])[:25]
    review = [{"name": kept[ii]["name"], "p_contradiction": c, "premise": nat_pairs[k][0], "sentence": nat_pairs[k][1]}
              for ii, (c, k) in top]
    summ["_bio_log"] = bio_log  # popped by the stage and saved as a file (not printed)
    return rows, summ, review

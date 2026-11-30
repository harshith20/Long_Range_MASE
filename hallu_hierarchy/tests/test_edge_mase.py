"""Edge-MASE stage helpers (no models, no downloads)."""
import numpy as np

from hallu_hierarchy.edge_mase.stage import entropy3, random_recall, split_sentences, summary_scores, topk_previous


def test_injection_helpers():
    from hallu_hierarchy.edge_mase.injection import (choose_source, clean_line, fact_tokens, insert_at,
                                                     valid_contra, valid_para)
    assert fact_tokens("Gandhi was born in Porbandar in 1869.") == {"Porbandar", "1869"}
    sents = ["He was a lawyer.", "Gandhi was born in Porbandar in 1869.", "c", "d"]
    assert choose_source(sents) == 1
    text, j = insert_at(sents, 1, 1, "X")
    assert j == 2 and text[2] == "X" and text[1] == sents[1]
    text, j = insert_at(sents, 1, 3, "X")
    assert j == 4 and text[-1] == "X"
    src = "Gandhi was born in Porbandar in 1869."
    assert valid_contra(src, "Gandhi was born in Rajkot in 1869.")
    assert not valid_contra(src, src)
    assert valid_para(src, "In 1869, Porbandar saw the birth of Gandhi.")
    assert not valid_para(src, "Gandhi was born in Porbandar in 1870.")
    assert clean_line('Rewritten sentence: "Gandhi was born in Rajkot."\nmore') == "Gandhi was born in Rajkot."


def test_pick_distance():
    from hallu_hierarchy.edge_mase.injection import pick_distance
    assert pick_distance(0, 1, 12) == 1           # cycle: k=0 -> d=1
    assert pick_distance(3, 1, 12) == 10          # k=3 -> d=10 fits (1 + 10 <= 12)
    assert pick_distance(3, 3, 10) == 6           # d=10 does not fit, largest that fits
    assert pick_distance(0, None, 12) is None
    assert pick_distance(0, 3, 3) is None         # not even d=1 fits


def test_random_recall():
    r = random_recall(np.array([10, 20]), [1, 5, 10, 20])
    assert abs(r[1] - (0.1 + 0.05) / 2) < 1e-9
    assert abs(r[10] - (1.0 + 0.5) / 2) < 1e-9
    assert r[20] == 1.0


def test_split_sentences():
    assert split_sentences("Ram went home. He slept!") == ["Ram went home.", "He slept!"]


def test_topk_previous_uses_only_earlier_sentences():
    e = np.eye(4, dtype=np.float32)
    e[3] = e[1]  # sentence 3 identical to sentence 1
    assert topk_previous(e, 0, 2) == []
    assert topk_previous(e, 3, 1) == [1]
    assert set(topk_previous(e, 3, 5)) == {0, 1, 2}


def test_entropy3():
    assert abs(entropy3(np.array([1 / 3] * 3)) - np.log(3)) < 1e-6
    assert entropy3(np.array([1.0, 0, 0])) < 1e-6


def test_summary_scores():
    ci = 0
    adj = {1: np.array([0.9, 0.05, 0.05]), 2: np.array([0.1, 0.8, 0.1])}
    long = {1: [np.array([0.9, 0.05, 0.05])], 2: [np.array([0.2, 0.7, 0.1]), np.array([0.6, 0.3, 0.1])]}
    s = summary_scores(3, adj, long, ci)
    assert abs(s["adj_contradiction"] - 0.9) < 1e-6
    assert abs(s["topk_contradiction"] - 0.9) < 1e-6
    assert s["adj_entropy"] == max(entropy3(adj[1]), entropy3(adj[2]))
    assert summary_scores(1, {}, {}, ci) == {"adj_entropy": 0.0, "adj_contradiction": 0.0,
                                             "topk_contradiction": 0.0, "combined": 0.0}

#!/usr/bin/env python3
"""
Onset-timing test (protocol: protocols/hyser.md, "Onset-timing test").
Re-runs the locked Hyser D2c models for one layout, keeping per-decision correctness, and bins the
reservoir's gain over LDA-TD by time since trial onset.

    cd <repo root>
    CH=16 WORKERS=4 uvx --with numpy --with scipy python -I hyser/onset.py
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as H  # noqa: E402

A = H.A
TRIAL = (8192 // 20) * 20            # samples per 4 s trial after framing (every hold trial is 8192 samples)
BINS = [(0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.01)]


class Acc(float):
    """an accuracy that also carries per-decision hits and onset times of the scored decisions"""


def acc_keep(scores_all, S, sess, idx, K):
    p = A.vote_seq(scores_all.argmax(1), K)
    hits = p[idx] == S[sess]["y"][idx]
    assert len(S[sess]["x"]) % TRIAL == 0
    a = Acc(float(np.mean(hits)))
    a.hits, a.t = hits, ((S[sess]["dec"][idx] - 1) % TRIAL + 1) / 2048.0
    return a


A.acc_of = acc_keep                   # every family scores through this


def tl(v):
    return tuple(tl(u) for u in v) if isinstance(v, list) else v


def job(p):
    _, out = H.subject(p)
    lock = json.load(open(os.path.join(H.OUT, "locked.json")))
    res = {}
    for fam in ("esn", "lda_td"):
        var, *rest = tl(lock[f"D2c|{fam}"])
        a = out[(fam, var)][("D2c", *rest)]
        res[fam] = (a.hits, a.t)
    return p, res


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "4"))) as ex:
        R = dict(ex.map(job, H.TEST))
    test = json.load(open(os.path.join(H.OUT, "test.json")))
    table = {}
    for s in H.TEST:
        he, te = R[s]["esn"]
        hl, tl_ = R[s]["lda_td"]
        assert np.array_equal(te, tl_)
        k = H.TEST.index(s)
        assert abs(he.mean() - test["D2c|esn"][k]) < 1e-9 and abs(hl.mean() - test["D2c|lda_td"][k]) < 1e-9, "does not reproduce the test run"
        row = [float(he[(te >= a) & (te < b)].mean() - hl[(te >= a) & (te < b)].mean()) for a, b in BINS]
        early = (te >= 0.2) & (te < 1.0)
        late = te >= 2.0
        row += [float((he[early].mean() - hl[early].mean()) - (he[late].mean() - hl[late].mean()))]
        row += [float(he[early].mean()), float(hl[early].mean()), float(he[late].mean()), float(hl[late].mean())]
        table[s] = row
    M = np.array([table[s] for s in H.TEST]) * 100
    from scipy.stats import wilcoxon
    print(f"onset test, {H.CH} electrodes, D2c, subjects 7-20 (reproduces the locked test run exactly; {time.time() - t0:.0f} s)")
    print("  gain (reservoir - LDA-TD, pts) by time since onset: " +
          "  ".join(f"{a:.1f}-{min(b, 4):.1f}s {M[:, i].mean():+.1f}" for i, (a, b) in enumerate(BINS)))
    print(f"  accuracy early (0.2-1 s): reservoir {M[:, 5].mean():.1f}  LDA {M[:, 6].mean():.1f} | "
          f"late (2-4 s): reservoir {M[:, 7].mean():.1f}  LDA {M[:, 8].mean():.1f}")
    d = M[:, 4]
    print(f"  early gain - late gain: {d.mean():+.2f} pts, positive for {int((d > 0).sum())}/14, Wilcoxon p = {wilcoxon(d).pvalue:.2g}")
    json.dump({"bins": BINS, "subjects": H.TEST, "rows": table}, open(os.path.join(H.OUT, "onset.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

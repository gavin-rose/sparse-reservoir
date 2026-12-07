#!/usr/bin/env python3
"""
Small neural-network baseline, stage 1: NN-frozen features vs the reservoir (protocol: protocols/nn-baseline.md). The network's 1000 tanh units replace the reservoir state in the
same ridge readout / recalibration code (A.ridge_family) on the same streams and decision frames.

    CH=16 WORKERS=3 python hyser/nn.py dev
    CH=16 WORKERS=3 ... nn.py test            (chosen configuration; CH=8 reuses it)
"""
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import signal
from scipy.stats import wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(os.path.dirname(HERE), "results", "hyser")
import run as H  # noqa: E402

A, E = H.A, H.E
CH = H.CH
OUT = os.path.join(RES, f"nn_ch{CH}")
CHOICE = os.path.join(RES, "nn_ch16", "choice.json")
SEEDS = (0, 1, 2)
SCENS = H.SCENS
NH = 1000
DIL = {"210ms": (1, 2, 3, 4), "1s": (1, 2, 4, 8, 16, 19)}
BASE = [dict(ch=c, rf=r, drop=d, epochs=e, lr=1e-3, wd=1e-4) for c in (32, 64) for r in ("210ms", "1s") for d in (0.0, 0.3) for e in (20, 60)]
X0 = dict(ch=64, rf="1s", drop=0.3, epochs=60, lr=1e-3, wd=1e-4)
GRID = BASE + [dict(X0, wd=1e-3), dict(X0, lr=3e-4), dict(X0, drop=0.5), dict(X0, epochs=120)]
assert len(GRID) == 20
CHUNK, NCHUNK = 256, 8                       # one optimization step: 8 stream windows of 256 frames (+ left context)


def build_full(ds, p):
    """A.build plus per-frame labels and validity (needed to train on every 10 ms frame)"""
    S, ncls = A.build(ds, p)
    sess, _ = ds.load(p)
    fs = ds.fs
    FR, WN = fs // 100, fs // 5
    for k, units in sess.items():
        rng = np.random.default_rng(1000 * p + 17 * k + 3)
        first = ds.first_reps.get(k, set())
        a = [u for u in units if u[2] in first]
        b = [u for u in units if u[2] not in first]
        units = [a[i] for i in rng.permutation(len(a))] + [b[i] for i in rng.permutation(len(b))]
        ys, rs, vs = [], [], []
        for x, y, r in units:
            n = (len(x) // FR) * FR
            ys.append(y[:n]); rs.append(np.broadcast_to(r, (n,)) if np.ndim(r) == 0 else np.asarray(r[:n]))
            v = np.ones(n, bool); v[:WN] = False
            vs.append(v)
        y, r, v = np.concatenate(ys), np.concatenate(rs), np.concatenate(vs)
        assert len(y) == len(S[k]["x"]) and np.array_equal(y[S[k]["dec"] - 1], S[k]["y"])
        last = np.arange(FR - 1, len(y), FR)          # last sample of each frame
        S[k]["fy"], S[k]["frep"], S[k]["fvalid"] = y[last], r[last], v[last]
    return S, ncls


def make_net(cfg, nin, ncls):
    import torch
    import torch.nn as nn

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            c = cfg["ch"]
            self.dil = DIL[cfg["rf"]]
            self.convs = nn.ModuleList([nn.Conv1d(nin if i == 0 else c, c, 3, dilation=d) for i, d in enumerate(self.dil)])
            self.drop = nn.Dropout(cfg["drop"])
            self.hid = nn.Linear(c, NH)
            self.head = nn.Linear(NH, ncls)
            self.rf = 1 + 2 * sum(self.dil)

        def trunk(self, x):                            # x (B, nin, T) -> (B, c, T - rf + 1), causal (valid conv)
            for i, conv in enumerate(self.convs):
                y = torch.relu(conv(x))
                x = y if i == 0 else y + x[:, :, x.shape[2] - y.shape[2]:]
            return x

        def features(self, x):
            return torch.tanh(self.hid(self.drop(self.trunk(x).transpose(1, 2))))   # (B, T', NH)

        def forward(self, x):
            return self.head(self.features(x))
    return TCN()


def train(cfg, seed, U0, fy, fmask, ncls):
    """U0 (frames, nin) day-1 stream inputs; fy frame labels; fmask frames used as training targets"""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = make_net(cfg, U0.shape[1], ncls)
    rf = net.rf
    pad = np.zeros((rf - 1, U0.shape[1]), np.float32)
    Up = torch.from_numpy(np.r_[pad, U0].astype(np.float32))
    yt = torch.from_numpy(np.where(fmask, fy, -1).astype(np.int64))
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    T = len(U0)
    steps = max(1, int(round(fmask.sum() / (CHUNK * NCHUNK))))
    lossf = torch.nn.CrossEntropyLoss(ignore_index=-1)
    net.train()
    for ep in range(cfg["epochs"]):
        for _ in range(steps):
            st = rng.integers(0, T - CHUNK, NCHUNK)
            xb = torch.stack([Up[s:s + CHUNK + rf - 1].T for s in st])
            yb = torch.stack([yt[s:s + CHUNK] for s in st])
            out = net(xb)
            loss = lossf(out.reshape(-1, ncls), yb.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def feats(net, U):
    import torch
    rf = net.rf
    with torch.no_grad():
        x = torch.from_numpy(np.r_[np.zeros((rf - 1, U.shape[1]), np.float32), U.astype(np.float32)]).T[None]
        return net.features(x)[0].numpy()


def subject(args):
    p, cfgs = args
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    t0 = time.time()
    ds = H.HYSER()
    S, ncls = build_full(ds, p)
    m0 = S[0]
    tr0 = A.sel(S, 0, {1, 2})
    U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
    Utr = U[0][(m0["dec"][tr0] // m0["FR"]) - 1]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    ci = A.sel(S, 1, {1})
    frc = (S[1]["dec"][ci] // S[1]["FR"]) - 1
    Un = {"day1": {k: ((u - mu) / sd).astype(np.float32) for k, u in U.items()}}
    Un["calib"] = {0: Un["day1"][0], 1: ((U[1] - U[1][frc].mean(0)) / (U[1][frc].std(0) + 1e-9)).astype(np.float32)}
    fmask = m0["fvalid"] & np.isin(m0["frep"], [1, 2])
    frs = {k: (S[k]["dec"] // S[k]["FR"]) - 1 for k in S}
    out = {}
    for ci_, cfg in cfgs:
        for seed in SEEDS:
            ts = time.time()
            net = train(cfg, seed, Un["day1"][0], m0["fy"], fmask, ncls)
            ttrain = time.time() - ts
            for norm in ("day1", "calib"):
                Z = {k: np.c_[np.ones(len(frs[k])), Un[norm][k][frs[k]], feats(net, Un[norm][k])[frs[k]]].astype(np.float64) for k in S}
                scens = SCENS if norm == "day1" else [s for s in SCENS if s[2]]
                r = A.ridge_family(S, Z, ncls, scens, A.ESN_RECAL, A.RIDGE)
                for key, v in r.items():
                    out.setdefault((ci_, norm) + key, []).append(v)
            out.setdefault(("train_s", ci_), []).append(ttrain)
    nparam = {ci_: sum(q.numel() for q in make_net(cfg, U[0].shape[1], ncls).parameters()) for ci_, cfg in cfgs}
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, {k: float(np.mean(v)) for k, v in out.items()} | {("spread",) + k: float(np.std(v)) for k, v in out.items() if k[0] != "train_s"}, nparam


def macs(cfg, nin):
    c, dil = cfg["ch"], DIL[cfg["rf"]]
    per_frame = nin * c * 3 + (len(dil) - 1) * c * c * 3
    return per_frame * 5 + c * NH


def main():
    mode = sys.argv[1]
    os.makedirs(OUT, exist_ok=True)
    subs = H.DEV if mode == "dev" else H.TEST
    if mode == "dev":
        assert CH == "16", "the configuration is chosen at 16 electrodes"
        cfgs = list(enumerate(GRID))
    else:
        ch = json.load(open(CHOICE))
        cfgs = [(ch["cfg_index"], GRID[ch["cfg_index"]])]
    nin = 2 * {"64": 64, "32": 32, "16": 16, "8": 8}.get(CH.rstrip("ab"), 16)
    cap = 675000
    for i, c in cfgs:
        assert macs(c, nin) <= cap * (nin / 32 if nin > 32 else 1), (i, macs(c, nin))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = {p: (r, npar) for p, r, npar in ex.map(subject, [(p, cfgs) for p in subs])}
    res = {p: R[p][0] for p in subs}
    keys = {k for k in res[subs[0]] if k[0] not in ("train_s", "spread") and k[2] == "D2c"}
    if mode == "dev":
        best = max(keys, key=lambda k: np.mean([res[s][k] for s in subs]))
        choice = {"cfg_index": best[0], "cfg": GRID[best[0]], "norm": best[1], "ridge": best[3], "recal": list(best[4]), "K": best[5],
                  "dev_D2c": float(np.mean([res[s][best] for s in subs]))}
        json.dump(choice, open(CHOICE, "w"), indent=1)
        L = [f"nn dev (16 electrodes, subjects 1-6, {time.time() - t0:.0f} s): best D2c per configuration (mean over 3 seeds):"]
        for i, c in enumerate(GRID):
            kk = [k for k in keys if k[0] == i]
            b = max(kk, key=lambda k: np.mean([res[s][k] for s in subs]))
            L.append(f"  [{i:2d}] {c}  D2c {np.mean([res[s][b] for s in subs]) * 100:.1f}  ({b[1]}, ridge {b[3]}, {b[4]}, K {b[5]}); "
                     f"train {np.mean([res[s][('train_s', i)] for s in subs]):.0f} s; MACs/decision {macs(c, nin) / 1e3:.0f}k; params {R[subs[0]][1][i]:,}")
        L.append(f"  chosen: {choice}")
        ref = json.load(open(os.path.join(RES, "out_ch16", "dev.json")))
        L.append(f"  reference (dev, locked): reservoir D2c {np.mean(ref['D2c|esn']) * 100:.1f}, LDA-TD {np.mean(ref['D2c|lda_td']) * 100:.1f}")
    else:
        ch = json.load(open(CHOICE))
        key = (ch["cfg_index"], ch["norm"], "D2c", ch["ridge"], tuple(ch["recal"]), ch["K"])
        nn_ = np.array([res[s][key] for s in subs])
        spread = np.array([res[s][("spread",) + key] for s in subs])
        lock = os.path.join(RES, "out" if CH == "64" else f"out_ch{CH}", "test.json")
        ref = json.load(open(lock))
        esn, lda = np.array(ref["D2c|esn"]), np.array(ref["D2c|lda_td"])
        d = (nn_ - esn) * 100
        L = [f"nn test, {CH} electrodes, subjects 7-20 ({time.time() - t0:.0f} s); configuration {ch['cfg']} ({ch['norm']}, ridge {ch['ridge']}, {ch['recal']}, K {ch['K']}); "
             f"params {R[subs[0]][1][ch['cfg_index']]:,}, MACs/decision {macs(ch['cfg'], nin) / 1e3:.0f}k",
             f"  D2c accuracy: NN-frozen {nn_.mean() * 100:.1f} (seed spread {spread.mean() * 100:.1f})  reservoir {esn.mean() * 100:.1f}  LDA-TD {lda.mean() * 100:.1f}",
             f"  NN-frozen - reservoir: {d.mean():+.2f} pts, NN better for {int((d > 0).sum())}/14, Wilcoxon p = {wilcoxon(nn_, esn).pvalue:.2g}",
             f"  NN-frozen - LDA-TD: {(nn_ - lda).mean() * 100:+.2f} pts, NN better for {int((nn_ > lda).sum())}/14, p = {wilcoxon(nn_, lda).pvalue:.2g}"]
        nwin = d.mean() >= 2 and (d > 0).sum() >= 10 and wilcoxon(nn_, esn).pvalue < 0.05
        rwin = -d.mean() >= 2 and (d < 0).sum() >= 10 and wilcoxon(nn_, esn).pvalue < 0.05
        L.append("  reading: " + ("NETWORK WINS" if nwin else "RESERVOIR WINS" if rwin else "MATCH"))
        json.dump({"subjects": subs, "nn": nn_.tolist(), "esn": esn.tolist(), "lda_td": lda.tolist(), "spread": spread.tolist(), "choice": ch},
                  open(os.path.join(OUT, "test.json"), "w"), indent=1)
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"{mode}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()

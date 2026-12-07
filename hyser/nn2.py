#!/usr/bin/env python3
"""
Small neural-network baseline, stage 2 (protocol: protocols/nn-baseline.md, "NN stage 2"):
fine-tuning, rejection of held-out gestures, rejection of free movement.

    CH=16 WORKERS=3 python hyser/nn2.py dev|test
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RES = os.path.join(os.path.dirname(HERE), "results", "hyser")
import nn as N  # noqa: E402
import grow as G  # noqa: E402
import free as F  # noqa: E402

H, A = N.H, N.A
H.HYSER.load = F._orig_load                       # importing free patched the loader; keep the plain one


class HYSERR(H.HYSER):
    load = F.load_with_random                      # day-2 stream with the random-task recordings interleaved


CH = N.CH
OUT = os.path.join(RES, f"nn_ch{CH}")
FT_PATH = os.path.join(RES, "nn_ch16", "finetune_choice.json")
FT_GRID = [(lr, ep, rp) for lr in (1e-4, 1e-3) for ep in (5, 20) for rp in (False, True)]
NG = G.NG


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def inputs(S):
    m0 = S[0]
    tr0 = A.sel(S, 0, {1, 2})
    U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
    Utr = U[0][(m0["dec"][tr0] // m0["FR"]) - 1]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    ci = A.sel(S, 1, {1})
    frc = (S[1]["dec"][ci] // S[1]["FR"]) - 1
    Un = {"day1": {k: ((u - mu) / sd).astype(np.float32) for k, u in U.items()}}
    Un["calib"] = {0: Un["day1"][0], 1: ((U[1] - U[1][frc].mean(0)) / (U[1][frc].std(0) + 1e-9)).astype(np.float32)}
    return Un


def finetune(net, cfg, seed, U0, fy0, m0mask, U1, fy1, m1mask, lr, epochs, replay):
    import torch
    torch.manual_seed(100 + seed)
    rng = np.random.default_rng(100 + seed)
    rf = net.rf
    pad = lambda U: torch.from_numpy(np.r_[np.zeros((rf - 1, U.shape[1]), np.float32), U])
    P0, P1 = pad(U0), pad(U1)
    Y0 = torch.from_numpy(np.where(m0mask, fy0, -1).astype(np.int64))
    Y1 = torch.from_numpy(np.where(m1mask, fy1, -1).astype(np.int64))
    hi1 = int(np.flatnonzero(m1mask).max()) + 1                     # calibration frames open the day-2 stream
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=cfg["wd"])
    lossf = torch.nn.CrossEntropyLoss(ignore_index=-1)
    steps = max(1, int(round(m1mask.sum() / (N.CHUNK * N.NCHUNK))))
    net.train()
    for _ in range(epochs):
        for _ in range(steps):
            n1 = N.NCHUNK // 2 if replay else N.NCHUNK
            st1 = rng.integers(0, max(1, hi1 - N.CHUNK), n1)
            xb = [P1[s:s + N.CHUNK + rf - 1].T for s in st1]
            yb = [Y1[s:s + N.CHUNK] for s in st1]
            if replay:
                st0 = rng.integers(0, len(U0) - N.CHUNK, N.NCHUNK - n1)
                xb += [P0[s:s + N.CHUNK + rf - 1].T for s in st0]
                yb += [Y0[s:s + N.CHUNK] for s in st0]
            out = net(torch.stack(xb))
            loss = lossf(out.reshape(-1, out.shape[-1]), torch.stack(yb).reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def logits(net, U):
    import torch
    with torch.no_grad():
        x = torch.from_numpy(np.r_[np.zeros((net.rf - 1, U.shape[1]), np.float32), U]).T[None]
        return net(x)[0].numpy()


def readout_fit(Z0, y0, Z1, y1, w1, lam, recal, base):
    """the network's locked readout (ridge on [1, u, h]; 'calib' = calibration rows only, 'pool' = weighted)
    and the locked Mahalanobis score on its outputs; returns distance function"""
    if recal[0] == "calib":
        Zs, ys, ws = Z1, y1, np.ones(len(y1))
    else:
        Zs, ys, ws = np.r_[Z0, Z1], np.r_[y0, y1], np.r_[np.ones(len(y0)), np.full(len(y1), w1)]
    G_ = (Zs * ws[:, None]).T @ Zs
    unit = np.trace(G_) / len(G_) if recal[0] == "calib" else np.trace(Z0.T @ Z0) / Z0.shape[1]
    W = np.linalg.solve(G_ + lam * unit * np.eye(len(G_)), (Zs * ws[:, None]).T @ A.onehot(ys, NG))[:, base]
    O = Zs @ W
    k = len(base)
    yi = np.searchsorted(base, ys)
    mu = np.stack([np.average(O[yi == i], 0, ws[yi == i]) for i in range(k)])
    R = O - mu[yi]
    SO = (R * ws[:, None]).T @ R / ws.sum()
    SOi = np.linalg.inv(0.99 * SO + 0.01 * np.trace(SO) / k * np.eye(k))

    def dist(Z):
        D = (Z @ W)[:, None, :] - mu[None]
        return np.einsum("nci,ij,ncj->nc", D, SOi, D).min(1)
    return dist


def subject(args):
    p, mode = args
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    t0 = time.time()
    ch = json.load(open(N.CHOICE))
    cfg, norm, lam, recal = ch["cfg"], ch["norm"], ch["ridge"], tuple(ch["recal"])
    out = {}
    # ---------------- 1. fine-tuning (and the plain stage-1 networks, reused for free movement)
    S, ncls = N.build_full(H.HYSER(), p)
    Un = inputs(S)
    m0, m1 = S[0], S[1]
    f0mask = m0["fvalid"] & np.isin(m0["frep"], [1, 2])
    f1mask = m1["fvalid"] & (m1["frep"] == 1)
    tst = A.sel(S, 1, {2})
    grid = FT_GRID if mode == "dev" else [tuple(json.load(open(FT_PATH))["setting"])]
    for seed in N.SEEDS:
        base_net = N.train(cfg, seed, Un["day1"][0], m0["fy"], f0mask, ncls)
        state = {k: v.clone() for k, v in base_net.state_dict().items()}
        for (lr, ep, rp) in grid:
            for nm in ("day1", "calib"):
                net = N.make_net(cfg, Un[nm][1].shape[1], ncls)
                net.load_state_dict(state)
                ts = time.time()
                finetune(net, cfg, seed, Un["day1"][0], m0["fy"], f0mask, Un[nm][1], m1["fy"], f1mask, lr, ep, rp)
                tt = time.time() - ts
                sc = logits(net, Un[nm][1])[(m1["dec"] // m1["FR"]) - 1]
                for K in (1, 3, 5):
                    out.setdefault(("ft", lr, ep, rp, nm, K), []).append(A.acc_of(sc, S, 1, tst, K))
                out.setdefault(("ft_time", lr, ep, rp, nm), []).append(tt)
    # ---------------- 2. rejection of held-out gestures (networks trained on the known gestures only)
    y0, y1 = m0["y"], m1["y"]
    tr0 = A.sel(S, 0, {1, 2})
    cal_all = A.sel(S, 1, {1})
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    frs = {k: (S[k]["dec"] // S[k]["FR"]) - 1 for k in S}
    for si, (base, new) in enumerate(G.splits(p, avail)):
        trb = tr0[np.isin(y0[tr0], base)]
        calb = cal_all[np.isin(y1[cal_all], base)]
        known, unk = tst[np.isin(y1[tst], base)], tst[np.isin(y1[tst], new)]
        fmask = f0mask & np.isin(m0["fy"], base)
        # calibration normalization from the known gestures only (as in the grow study)
        U1 = Un["day1"][1]
        if norm == "calib":
            fr = frs[1][calb]
            raw = A.frames(m1["x"], m1["FR"])
            U1 = ((raw - raw[fr].mean(0)) / (raw[fr].std(0) + 1e-9)).astype(np.float32)
        a = []
        for seed in N.SEEDS:
            net = N.train(cfg, seed, Un["day1"][0], m0["fy"], fmask, ncls)
            Z = {0: np.c_[np.ones(len(frs[0])), Un["day1"][0][frs[0]], N.feats(net, Un["day1"][0])[frs[0]]].astype(np.float64),
                 1: np.c_[np.ones(len(frs[1])), U1[frs[1]], N.feats(net, U1)[frs[1]]].astype(np.float64)}
            w1 = A.pool_w(recal[1], len(trb), [(0, {1, 2})], len(calb), (1, {1})) if recal[0] == "pool" else 1.0
            dist = readout_fit(Z[0][trb], y0[trb], Z[1][calb], y1[calb], w1, lam, recal, base)
            a.append(auroc(-dist(Z[1][known]), -dist(Z[1][unk])))
        out.setdefault(("heldout",), []).append(float(np.mean(a)))
    # ---------------- 3. rejection of free movement (networks trained on all gestures; random task in the stream)
    SR, _ = N.build_full(HYSERR(), p)
    UnR = inputs(SR)
    r0, r1 = SR[0], SR[1]
    assert np.array_equal(r0["y"], m0["y"])
    trR = A.sel(SR, 0, {1, 2})
    calR = A.sel(SR, 1, {1})
    trR, calR = trR[np.isin(r0["y"][trR], avail)], calR[np.isin(r1["y"][calR], avail)]
    knownR = A.sel(SR, 1, {2})
    knownR = knownR[np.isin(r1["y"][knownR], avail)]
    rnd = np.flatnonzero(r1["valid"] & (r1["rep"] >= F.RTAG))
    frR = {k: (SR[k]["dec"] // SR[k]["FR"]) - 1 for k in SR}
    a = []
    for seed in N.SEEDS:
        net = N.train(cfg, seed, UnR["day1"][0], r0["fy"], r0["fvalid"] & np.isin(r0["frep"], [1, 2]), ncls)
        Z = {k: np.c_[np.ones(len(frR[k])), UnR[norm][k][frR[k]], N.feats(net, UnR[norm][k])[frR[k]]].astype(np.float64) for k in SR}
        w1 = A.pool_w(recal[1], len(trR), [(0, {1, 2})], len(calR), (1, {1})) if recal[0] == "pool" else 1.0
        dist = readout_fit(Z[0][trR], r0["y"][trR], Z[1][calR], r1["y"][calR], w1, lam, recal, avail)
        a.append(auroc(-dist(Z[1][knownR]), -dist(Z[1][rnd])))
    out[("free",)] = [float(np.mean(a))]
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, {k: float(np.mean(v)) for k, v in out.items()}


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, [(p, mode) for p in subs]))
    L = [f"nn stage 2 ({mode}), {CH} electrodes, subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s)"]
    fts = [k for k in R[subs[0]] if k[0] == "ft"]
    if mode == "dev":
        assert CH == "16"
        best = max(fts, key=lambda k: np.mean([R[s][k] for s in subs]))
        json.dump({"setting": list(best[1:4]), "norm": best[4], "K": best[5], "dev": float(np.mean([R[s][best] for s in subs]))}, open(FT_PATH, "w"), indent=1)
        for k in sorted(fts, key=lambda k: -np.mean([R[s][k] for s in subs]))[:6]:
            L.append(f"  finetune lr {k[1]} epochs {k[2]} replay {k[3]} norm {k[4]} K {k[5]}: D2c {np.mean([R[s][k] for s in subs]) * 100:.1f}")
    ftc = json.load(open(FT_PATH))
    key = ("ft", *ftc["setting"], ftc["norm"], ftc["K"])
    tkey = ("ft_time", *ftc["setting"], ftc["norm"])
    sub_ref = "dev" if mode == "dev" else "test"
    lock = json.load(open(os.path.join(RES, "out" if CH == "64" else f"out_ch{CH}", f"{sub_ref}.json")))
    gr = json.load(open(os.path.join(RES, f"grow_ch{CH}", f"{sub_ref}.json"))) if os.path.exists(os.path.join(RES, f"grow_ch{CH}", f"{sub_ref}.json")) else None
    fr = json.load(open(os.path.join(RES, f"free_ch{CH}", f"{sub_ref}.json"))) if os.path.exists(os.path.join(RES, f"free_ch{CH}", f"{sub_ref}.json")) else None
    summ = {"subjects": subs, "finetune_choice": ftc}
    rows = [("NN-finetune D2c accuracy", np.array([R[s][key] for s in subs]), np.array(lock["D2c|esn"]), 2.0, 100),
            ("held-out gesture AUROC", np.array([R[s][("heldout",)] for s in subs]), np.array(gr["open|esn|dist|auroc"]) if gr else None, 0.02, 1),
            ("free movement AUROC", np.array([R[s][("free",)] for s in subs]), np.array(fr["esn|auroc"]) if fr else None, 0.02, 1)]
    for name, nnv, esn, margin, sc in rows:
        summ[name] = nnv.tolist()
        if esn is None:
            L.append(f"  {name}: NN {nnv.mean() * sc:.3f} (no reservoir reference for these subjects)")
            continue
        d = (nnv - esn) * sc
        p_ = wilcoxon(nnv, esn).pvalue
        verdict = "NETWORK WINS" if d.mean() >= margin and (d > 0).sum() >= 10 and p_ < 0.05 else \
                  "RESERVOIR WINS" if -d.mean() >= margin and (d < 0).sum() >= 10 and p_ < 0.05 else "MATCH"
        L.append(f"  {name}: NN {nnv.mean() * sc:.3f}  reservoir {esn.mean() * sc:.3f}  NN - reservoir {d.mean():+.3f}, NN better {int((d > 0).sum())}/{len(d)}, "
                 f"p = {p_:.2g} -> {verdict}")
    L.append(f"  fine-tuning time per recalibration: {np.mean([R[s][tkey] for s in subs]):.1f} s (laptop CPU, 2 threads)")
    if gr:
        L.append(f"  (LDA-TD held-out AUROC {np.mean(gr['open|lda_td|dist|auroc']):.3f}; free {np.mean(fr['lda_td|auroc']):.3f})" if fr else "")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"stage2_{mode}.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(OUT, f"stage2_{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

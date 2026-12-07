#!/usr/bin/env python3
"""
Unknown-gesture rejection, confirmation on GRABMyo (protocol: protocols/rejection.md).
Locked GRABMyo stream settings; nothing is tuned here.

    cd <repo root>
    WORKERS=4 python grabmyo/open.py dev|test
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import rankdata, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)
import emg_stream as S  # noqa: E402

E = S.E
NG, NDEC, REST = E.NG, E.NDEC, E.NG - 1
S.STREAMS = {k: v for k, v in S.STREAMS.items() if k in ("d0_all", "d1_t0", "d1_t1-6", "d2_t0", "d2_t1-6")}
LOCK = json.load(open("results/emg/stream-choice.json"))
OUT = os.path.join(ROOT, "results", "grabmyo", "open")
NKNOWN, SPLITS, Q, SPLIT_T = 11, 3, 20, E.NS // 2
SCORES = ("max", "margin", "dist")


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def splits(p):
    out = []
    for s in range(SPLITS):
        perm = np.random.default_rng(9000 + 31 * p + s).permutation(REST)
        out.append((np.sort(np.r_[perm[:NKNOWN], REST]), np.sort(perm[NKNOWN:])))
    return out


def lda(X, y, w, known, g):
    mu = np.stack([np.average(X[y == c], 0, w[y == c]) for c in known])
    yi = np.searchsorted(known, y)
    R = X - mu[yi]
    Sg = (R * w[:, None]).T @ R / w.sum()
    d = Sg.shape[0]
    Si = np.linalg.inv((1 - g) * Sg + g * np.trace(Sg) / d * np.eye(d))
    Wt = mu @ Si
    b = -0.5 * np.sum(Wt * mu, 1)
    return lambda F: F @ Wt.T + b, Si


def ridge(Za, ya, Zc, yc, wc, lam, known):
    G = Za.T @ Za
    unit = np.trace(G) / G.shape[0]
    W = np.linalg.solve(G + wc * Zc.T @ Zc + lam * unit * np.eye(len(G)), Za.T @ E.onehot(ya) + wc * Zc.T @ E.onehot(yc))[:, known]
    O = np.r_[Za @ W, Zc @ W]
    yy = np.r_[ya, yc]
    ww = np.r_[np.ones(len(ya)), np.full(len(yc), wc)]
    yi = np.searchsorted(known, yy)
    mu = np.stack([np.average(O[yi == i], 0, ww[yi == i]) for i in range(len(known))])
    R = O - mu[yi]
    SO = (R * ww[:, None]).T @ R / ww.sum()
    k = len(known)
    SOi = np.linalg.inv(0.99 * SO + 0.01 * np.trace(SO) / k * np.eye(k))
    return W, mu, SOi


def scores_esn(Z, W, mu, SOi):
    s = Z @ W
    D = s[:, None, :] - mu[None]
    return s, {"dist": -np.einsum("nci,ij,ncj->nc", D, SOi, D).min(1)}


def scores_lda(F, f, Si):
    s = f(F)
    q = np.einsum("ni,ij,nj->n", F, Si, F)
    return s, {"dist": -(q - 2 * s.max(1))}


def kinds(s, extra, softmax):
    out = dict(extra)
    if softmax:
        e = np.exp(s - s.max(1, keepdims=True))
        out["max"] = (e / e.sum(1, keepdims=True)).max(1)
    else:
        out["max"] = s.max(1)
    q = np.sort(s, 1)
    out["margin"] = q[:, -1] - q[:, -2]
    return out


def subject(p):
    t0 = time.time()
    X = E.load_subject(p)
    rms = np.sqrt((X[0, REST].reshape(-1, E.NCH) ** 2).mean(0))
    TD = E.td_features(X, (LOCK["lda_td"]["c"] * rms).astype(np.float32))
    Uraw = np.concatenate([E.frame_logmav(X), E.frame_logwl(X)], -1)
    del X
    cfg = LOCK["esn"]["cfg"]
    esn = E.make_esn(cfg["N"], Uraw.shape[-1], cfg["leak"], cfg["leak_min"], cfg["inp"], cfg["sr"])
    assert LOCK["esn"]["variant"] == ["mavwl", "calib"] and LOCK["esn"]["recal"][0] == "pool"
    assert LOCK["lda_td"]["gamma"][1] == "calib" and LOCK["lda_td"]["recal"][0] == "pool"
    lam, ae = LOCK["esn"]["ridge"], LOCK["esn"]["recal"][1]
    g, al = LOCK["lda_td"]["gamma"][0], LOCK["lda_td"]["recal"][1]
    n = Uraw.shape[-1]
    res = []
    for known, unknown in splits(p):
        mu, sd = Uraw[0][known].reshape(-1, n).mean(0), Uraw[0][known].reshape(-1, n).std(0) + 1e-9
        V = (Uraw - mu) / sd
        for d in (1, 2):
            c = Uraw[d][known][:, :1].reshape(-1, n)
            V[d] = (Uraw[d] - c.mean(0)) / (c.std(0) + 1e-9)
        Zd = S.stream_states(esn, V.astype(np.float32), p)
        for d in (1, 2):
            r = {}
            trn, cal, tst = "d0_all", f"d{d}_t0", f"d{d}_t1-6"
            yA, yC, yT = (S.trials_of(k)[2] for k in (trn, cal, tst))
            kA, kC = np.isin(yA, known), np.isin(yC, known)
            # reservoir
            Za, ya = E.flat(Zd[trn][kA], yA[kA])
            Zc, yc = E.flat(Zd[cal][kC], yC[kC])
            Zt, yt = E.flat(Zd[tst], yT)
            wc = ae * len(ya) / len(yc) / 7
            W, muO, SOi = ridge(Za, ya, Zc, yc, wc, lam, known)
            se, xe = scores_esn(Zt, W, muO, SOi)
            # LDA-TD (calibration normalization from the known classes' calibration trial)
            Ta, ta = E.flat(*S.take(TD, trn))
            Tc, tc = E.flat(*S.take(TD, cal))
            Tt, tt = E.flat(*S.take(TD, tst))
            assert np.array_equal(tt, yt) and np.array_equal(tc, E.flat(Zd[cal], yC)[1])
            ma, mc = np.isin(ta, known), np.isin(tc, known)
            m1, s1 = Ta[ma].mean(0), Ta[ma].std(0) + 1e-9
            m2, s2 = Tc[mc].mean(0), Tc[mc].std(0) + 1e-9
            Xa, Xc, Xt = (Ta[ma] - m1) / s1, (Tc[mc] - m2) / s2, (Tt - m2) / s2
            wl = al * ma.sum() / mc.sum() / 7
            f, Si = lda(np.r_[Xa, Xc], np.r_[ta[ma], tc[mc]], np.r_[np.ones(ma.sum()), np.full(mc.sum(), wl)], known, g)
            sl, xl = scores_lda(Xt, f, Si)
            ka = np.isin(yt, known) & (yt != REST)
            un = np.isin(yt, unknown)
            # out-of-fold calibration scores for the deployable threshold (split each calibration trial in time)
            tdec = np.tile(E.DEC_T, len(yC))
            oof = {"esn": [], "lda_td": []}
            for half in (tdec < SPLIT_T, tdec >= SPLIT_T):
                hc = half[np.repeat(kC, NDEC)]
                W2, mu2, S2i = ridge(Za, ya, Zc[hc], yc[hc], 2 * wc, lam, known)
                f2, Si2 = lda(np.r_[Xa, Xc[hc]], np.r_[ta[ma], tc[mc][hc]], np.r_[np.ones(ma.sum()), np.full(hc.sum(), 2 * wl)], known, g)
                act = (~hc) & (yc != REST)
                oof["esn"].append(scores_esn(Zc[act], W2, mu2, S2i)[1]["dist"])
                oof["lda_td"].append(scores_lda(Xc[act], f2, Si2)[1]["dist"])
            for fam, s, extra in (("esn", se, xe), ("lda_td", sl, xl)):
                pred = known[s.argmax(1)]
                correct = pred == yt
                ks = kinds(s, extra, fam == "lda_td")
                for k, v in ks.items():
                    thr = np.percentile(v[ka], 10)
                    r[(fam, k)] = dict(auroc=auroc(v[ka], v[un]), fire=float(np.mean(v[un] >= thr)))
                v = ks["dist"]
                thr = np.percentile(np.concatenate(oof[fam]), Q)
                acc = ka & (v >= thr)
                r[(fam, "deploy")] = dict(known_acc=float(np.mean(v[ka] >= thr)), fire=float(np.mean(v[un] >= thr)),
                                          grip_fire=float(np.mean((v >= thr)[un] & (pred[un] != REST))),
                                          acc_acc=float(correct[acc].mean()) if acc.any() else float("nan"),
                                          known_active_acc=float(correct[ka].mean()))
            res.append(r)
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, res


def main():
    mode = sys.argv[1]
    subs = E.TUNE if mode == "dev" else E.TEST
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "4"))) as ex:
        R = dict(ex.map(subject, subs))
    m = lambda s, key, fld: float(np.nanmean([r[key][fld] for r in R[s]]))
    summ = {"subjects": subs}
    L = [f"GRABMyo unknown-gesture rejection ({mode}), subjects {subs[0]}-{subs[-1]}, S2 days 2-3, 11 known + rest, 5 unknown ({time.time() - t0:.0f} s)"]
    L.append("  AUROC / unknown fire at 90% known-active accepted (test-set threshold):")
    for fam in ("esn", "lda_td"):
        for k in SCORES:
            for fld in ("auroc", "fire"):
                summ[f"{fam}|{k}|{fld}"] = [m(s, (fam, k), fld) for s in subs]
        L.append(f"    {fam:7s} " + "  ".join(f"{k} {np.mean(summ[f'{fam}|{k}|auroc']):.3f}/{np.mean(summ[f'{fam}|{k}|fire']) * 100:.0f}%" for k in SCORES))
    e, l = np.array(summ["esn|dist|auroc"]), np.array(summ["lda_td|dist|auroc"])
    L.append(f"    PRIMARY AUROC (dist) reservoir - LDA-TD: {np.mean(e - l):+.3f}, reservoir higher for {int((e > l).sum())}/{len(e)}, Wilcoxon p = {wilcoxon(e, l).pvalue:.2g}")
    L.append(f"  deployable threshold (q = {Q}): known-active accepted / unknown fire / unknown grip fire / accuracy of accepted / known-active accuracy:")
    for fam in ("esn", "lda_td"):
        for fld in ("known_acc", "fire", "grip_fire", "acc_acc", "known_active_acc"):
            summ[f"{fam}|deploy|{fld}"] = [m(s, (fam, "deploy"), fld) for s in subs]
        v = lambda fld: np.mean(summ[f"{fam}|deploy|{fld}"]) * 100
        L.append(f"    {fam:7s} {v('known_acc'):5.1f} / {v('fire'):5.1f} / {v('grip_fire'):5.1f} / {v('acc_acc'):5.1f} / {v('known_active_acc'):5.1f}")
    e, l = np.array(summ["esn|deploy|grip_fire"]), np.array(summ["lda_td|deploy|grip_fire"])
    L.append(f"    unknown grip fire reservoir - LDA-TD: {np.mean(e - l) * 100:+.1f} pts, reservoir lower for {int((e < l).sum())}/{len(e)}, p = {wilcoxon(e, l).pvalue:.2g}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"{mode}.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(OUT, f"{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

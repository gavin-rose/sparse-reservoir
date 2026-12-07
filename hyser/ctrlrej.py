#!/usr/bin/env python3
"""
Rejection controls (protocol: protocols/rejection.md, "Rejection controls"). Does rejection of unknown movement
need the reservoir's dynamics? Each accuracy control's features go through the reservoir's readout and
Mahalanobis distance score, with its own locked D2c settings. Nothing tuned.

    CH=16 WORKERS=3 uvx --with numpy --with scipy python -I hyser/ctrlrej.py dev|test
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
import grow as G  # noqa: E402
import free as F  # noqa: E402

A, E, H = G.A, G.E, G.H
H.HYSER.load = F._orig_load                       # importing free patched the loader; keep the plain one


class HYSERR(H.HYSER):
    load = F.load_with_random


CH, NG = G.CH, G.NG
OUT = os.path.join(H.ROOT, "results", "hyser", f"ctrlrej_ch{CH}")
FAMS = ("esn", "readout_u", "static", "lag_rf", "td_rf", "tdlag", "tdlag_rf")
LOCK = {}
for suf in ("", "_ctrl", "_ctrl2"):
    for k, v in json.load(open(os.path.join(H.ROOT, "results", "hyser", f"out_ch{CH}{suf}", "locked.json"))).items():
        sc, fam = k.split("|")
        if sc == "D2c" and fam in FAMS:
            LOCK.setdefault(fam, G.tl(v))


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def readout_dist(Z0, y0, Z1, y1, w1, lam, base):
    """pooled ridge on [features] (lambda in units of trace(Z0'Z0)/dim), Mahalanobis distance to nearest class"""
    Zs, ys, ws = np.r_[Z0, Z1], np.r_[y0, y1], np.r_[np.ones(len(y0)), np.full(len(y1), w1)]
    G_ = (Zs * ws[:, None]).T @ Zs
    unit = np.trace(Z0.T @ Z0) / Z0.shape[1]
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


class Feats:
    """features of every family for one stream set, per normalization; 'calib' uses the given calibration rows"""
    def __init__(self, S):
        self.S = S
        m0 = S[0]
        self.tr0 = A.sel(S, 0, {1, 2})
        rmsr = np.percentile(A.rms(m0["x"], m0["dec"][self.tr0], m0["WN"]), 10, axis=0) + 1e-12
        self.TD = {k: A.td(v["x"].astype(np.float64), v["dec"], v["WN"], 0.25 * rmsr) for k, v in S.items()}
        self.U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
        self.fr = {k: (S[k]["dec"] // S[k]["FR"]) - 1 for k in S}
        nin = self.U[0].shape[1]
        cfg = A.LOCK["cfg"]
        self.esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
        Utr = self.U[0][self.fr[0][self.tr0]]
        self.mu, self.sd = Utr.mean(0), Utr.std(0) + 1e-9
        self.cache = {}

    def get(self, fam, norm, cal_idx):
        key = (fam, norm, None if norm == "day1" else cal_idx.tobytes())
        if key not in self.cache:
            self.cache[key] = self._make(fam, norm, cal_idx)
        return self.cache[key]

    def _un(self, norm, cal_idx):
        Un = {}
        for k, u in self.U.items():
            if norm == "calib" and k == 1:
                f = self.fr[1][cal_idx]
                Un[k] = ((u - u[f].mean(0)) / (u[f].std(0) + 1e-9)).astype(np.float32)
            else:
                Un[k] = ((u - self.mu) / self.sd).astype(np.float32)
        return Un

    def _td(self, norm, cal_idx):
        td, tr0 = self.TD, self.tr0
        if norm == "calib":
            return {0: (td[0] - td[0][tr0].mean(0)) / (td[0][tr0].std(0) + 1e-9),
                    1: (td[1] - td[1][cal_idx].mean(0)) / (td[1][cal_idx].std(0) + 1e-9)}
        tm, ts_ = td[0][tr0].mean(0), td[0][tr0].std(0) + 1e-9
        return {k: (v - tm) / ts_ for k, v in td.items()}

    def _make(self, fam, norm, cal_idx):
        keys = sorted(self.S)
        if fam in ("esn", "readout_u", "static", "lag_rf"):
            Un = self._un(norm, cal_idx)
            base = {k: np.c_[np.ones(len(self.fr[k])), Un[k][self.fr[k]]] for k in keys}
            if fam == "readout_u":
                return {k: v.astype(np.float64) for k, v in base.items()}
            if fam == "lag_rf":
                lagged = {k: np.concatenate([Un[k][np.maximum(self.fr[k] - L, 0)] for L in range(0, 41, 5)], 1) for k in keys}
                return H.rf(lagged)
            W0, Win, b, a = self.esn
            esn = self.esn if fam == "esn" else (np.zeros_like(W0), Win, b, np.ones_like(a))
            X = dict(zip(keys, A.esn_run(esn, [Un[k] for k in keys], [self.fr[k] for k in keys])))
            return {k: np.c_[base[k], X[k]].astype(np.float64) for k in keys}
        td = self._td(norm, cal_idx)
        if fam == "td_rf":
            return H.rf(td)
        lag = {k: np.concatenate([v[np.maximum(np.arange(len(v)) - L, 0)] for L in (0, 2, 4, 6, 8)], 1) for k, v in td.items()}
        if fam == "tdlag":
            return {k: np.c_[np.ones(len(v)), v] for k, v in lag.items()}
        return H.rf(lag)


def fit_score(Fs, fam, trn, cal, base, y0, y1):
    norm, lam, rc, _ = LOCK[fam]
    assert rc[0] == "pool", (fam, rc)
    Z = Fs.get(fam, norm, cal)
    w1 = A.pool_w(rc[1], len(trn), [(0, {1, 2})], len(cal), (1, {1}))
    return Z, readout_dist(Z[0][trn], y0[trn], Z[1][cal], y1[cal], w1, lam, base)


def subject(p):
    t0 = time.time()
    out = {}
    # ---------------- held-out gestures
    S, _ = A.build(H.HYSER(), p)
    Fs = Feats(S)
    y0, y1 = S[0]["y"], S[1]["y"]
    tr0, cal_all, tst = Fs.tr0, A.sel(S, 1, {1}), A.sel(S, 1, {2})
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    for base, new in G.splits(p, avail):
        trb = tr0[np.isin(y0[tr0], base)]
        calb = cal_all[np.isin(y1[cal_all], base)]
        known, unk = tst[np.isin(y1[tst], base)], tst[np.isin(y1[tst], new)]
        for fam in FAMS:
            Z, dist = fit_score(Fs, fam, trb, calb, base, y0, y1)
            out.setdefault(("heldout", fam), []).append(auroc(-dist(Z[1][known]), -dist(Z[1][unk])))
        Fs.cache = {k: v for k, v in Fs.cache.items() if k[1] == "day1"}
    del Fs, S
    # ---------------- free movement
    S, _ = A.build(HYSERR(), p)
    Fs = Feats(S)
    y0, y1 = S[0]["y"], S[1]["y"]
    tr0, cal_all = Fs.tr0, A.sel(S, 1, {1})
    trA, calA = tr0[np.isin(y0[tr0], avail)], cal_all[np.isin(y1[cal_all], avail)]
    known = A.sel(S, 1, {2})
    known = known[np.isin(y1[known], avail)]
    rnd = np.flatnonzero(S[1]["valid"] & (S[1]["rep"] >= F.RTAG))
    for fam in FAMS:
        Z, dist = fit_score(Fs, fam, trA, calA, avail, y0, y1)
        out[("free", fam)] = [auroc(-dist(Z[1][known]), -dist(Z[1][rnd]))]
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    return p, {k: float(np.mean(v)) for k, v in out.items()}


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, subs))
    gr = json.load(open(os.path.join(H.ROOT, "results", "hyser", f"grow_ch{CH}", f"{mode}.json"))) if os.path.exists(os.path.join(H.ROOT, "results", "hyser", f"grow_ch{CH}", f"{mode}.json")) else None
    fr = json.load(open(os.path.join(H.ROOT, "results", "hyser", f"free_ch{CH}", f"{mode}.json"))) if os.path.exists(os.path.join(H.ROOT, "results", "hyser", f"free_ch{CH}", f"{mode}.json")) else None
    L = [f"rejection controls ({mode}), {CH} electrodes, subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s)"]
    summ = {"subjects": subs, "lock": {k: str(v) for k, v in LOCK.items()}}
    for task, ref, rkey, lkey in (("heldout", gr, "open|esn|dist|auroc", "open|lda_td|dist|auroc"), ("free", fr, "esn|auroc", "lda_td|auroc")):
        V = {fam: np.array([R[s][(task, fam)] for s in subs]) for fam in FAMS}
        for fam in FAMS:
            summ[f"{task}|{fam}"] = V[fam].tolist()
        L.append(f"  {task}: " + "  ".join(f"{fam} {V[fam].mean():.3f}" for fam in FAMS)
                 + (f"  (LDA-TD {np.mean(ref[lkey]):.3f})" if ref else ""))
        if ref:
            dref = np.mean(V["esn"] - np.array(ref[rkey]))
            L.append(f"    code check: recomputed reservoir - stored {dref:+.4f} -> {'OK' if abs(dref) <= 0.002 else 'MISMATCH, STOP'}")
        e = V["esn"]
        for fam in FAMS[1:]:
            d = e - V[fam]
            p_ = wilcoxon(e, V[fam]).pvalue
            n = len(d)
            need = 10 if n == 14 else n
            v = "DYNAMICS MATTER" if d.mean() >= 0.02 and (d > 0).sum() >= need and p_ < 0.05 else \
                "NO DYNAMICS NEEDED" if -d.mean() >= 0.02 and (d < 0).sum() >= need and p_ < 0.05 else "MATCH"
            L.append(f"    reservoir - {fam:9s} {d.mean():+.3f}, reservoir better {int((d > 0).sum())}/{n}, p = {p_:.2g} -> {v}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(OUT, f"{mode}.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(OUT, f"{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Grow a grip, and don't fire on the unknown (protocol: protocols/rejection.md, "Grow a grip").
Uses each layout's locked Hyser D2c settings unchanged; readouts are kept as running sums so gestures
are added without stored raw data.

    cd <repo root>
    CH=16 WORKERS=3 python hyser/grow.py dev|test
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
import run as H  # noqa: E402

A, E = H.A, H.E
CH = H.CH
LOCKDIR = os.path.join(H.ROOT, "results", "hyser", "out" if CH == "64" else f"out_ch{CH}")
OUT = os.path.join(H.ROOT, "results", "hyser", f"grow_ch{CH}")
LOCK = json.load(open(os.path.join(LOCKDIR, "locked.json")))
NG, NBASE, SPLITS = 34, 24, 3
TS = (1.0, 2.0, 4.0)
TRIAL = (8192 // 20) * 20
SCORES = ("max", "margin", "dist")


def tl(v):
    return tuple(tl(u) for u in v) if isinstance(v, list) else v


def splits(p, avail):
    """24 base gestures and the rest new, drawn from the gestures recorded in every needed repetition"""
    out = []
    for s in range(SPLITS):
        perm = np.random.default_rng(7000 + 31 * p + s).permutation(avail)
        out.append((np.sort(perm[:NBASE]), np.sort(perm[NBASE:])))
    return out


def onset_time(S, k):
    assert len(S[k]["x"]) % TRIAL == 0
    return ((S[k]["dec"] - 1) % TRIAL + 1) / 2048.0


def vote_acc(sc, cls, S, k, idx, K):
    """argmax over the given classes, causal vote, accuracy on idx"""
    pred = cls[sc[:, cls].argmax(1)]
    p = A.vote_seq(pred, K)
    return float(np.mean(p[idx] == S[k]["y"][idx]))


class Ridge:
    """readout from running sums G, B (rows weighted)"""
    def __init__(self, F, lam_unit):
        self.G, self.B, self.lam_unit = np.zeros((F, F)), np.zeros((F, NG)), lam_unit

    def add(self, Z, y, w):
        self.G += w * Z.T @ Z
        self.B += w * Z.T @ A.onehot(y, NG)

    def solve(self):
        return np.linalg.solve(self.G + self.lam_unit * np.eye(len(self.G)), self.B)


class IncLDA:
    """LDA from running per-class weighted sums and a running weighted second moment"""
    def __init__(self, d):
        self.s1, self.n, self.M, self.W = np.zeros((NG, d)), np.zeros(NG), np.zeros((d, d)), 0.0

    def add(self, X, y, w):
        for c in np.unique(y):
            k = y == c
            self.s1[c] += w * X[k].sum(0)
            self.n[c] += w * k.sum()
        self.M += w * X.T @ X
        self.W += w * len(y)

    def model(self, g):
        seen = self.n > 0
        mu = np.where(seen[:, None], self.s1 / np.maximum(self.n, 1e-12)[:, None], -1e3)
        S = (self.M - (self.s1[seen].T / self.n[seen]) @ self.s1[seen]) / self.W
        d = S.shape[0]
        Ss = (1 - g) * S + g * np.trace(S) / d * np.eye(d)
        m = E.LDA(mu, S, g)
        m.Si = np.linalg.inv(Ss)
        return m


def known_scores(sc, cls, kind, extra):
    s = sc[:, cls]
    if kind == "max":
        if extra.get("softmax"):
            e = np.exp(s - s.max(1, keepdims=True))
            return (e / e.sum(1, keepdims=True)).max(1)
        return s.max(1)
    if kind == "margin":
        q = np.sort(s, 1)
        return q[:, -1] - q[:, -2]
    return -extra["dist"](sc)


def auroc(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def open_metrics(s, known, unk, correct):
    thr = np.percentile(s[known], 10)
    acc = known & (s >= thr)
    return dict(auroc=auroc(s[known], s[unk]), fire=float(np.mean(s[unk] >= thr)),
                acc_acc=float(correct[acc].mean()))


def features(p):
    """per family: {sess: features}, plus everything needed to fit; per split for calib-normalized ones"""
    ds = H.HYSER()
    S, _ = A.build(ds, p)
    m0 = S[0]
    tr0 = A.sel(S, 0, {1, 2})
    rmsr = np.percentile(A.rms(m0["x"], m0["dec"][tr0], m0["WN"]), 10, axis=0) + 1e-12
    c_td = LOCK["D2c|lda_td"][0]
    TD = {k: A.td(v["x"].astype(np.float64), v["dec"], v["WN"], c_td * rmsr) for k, v in S.items()}
    U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
    return S, TD, U


def esn_Z(S, U, norm, cal_idx):
    m0 = S[0]
    tr0 = A.sel(S, 0, {1, 2})
    nin = U[0].shape[1]
    cfg = A.LOCK["cfg"]
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    Utr = U[0][(m0["dec"][tr0] // m0["FR"]) - 1]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    Un = {}
    for k, u in U.items():
        if norm == "calib" and k == 1:
            fr = (S[1]["dec"][cal_idx] // S[1]["FR"]) - 1
            Un[k] = ((u - u[fr].mean(0)) / (u[fr].std(0) + 1e-9)).astype(np.float32)
        else:
            Un[k] = ((u - mu) / sd).astype(np.float32)
    keys = sorted(Un)
    frs = [(S[k]["dec"] // S[k]["FR"]) - 1 for k in keys]
    X = dict(zip(keys, A.esn_run(esn, [Un[k] for k in keys], frs)))
    return {k: np.c_[np.ones(len(fr)), Un[k][fr], X[k]].astype(np.float64) for k, fr in zip(keys, frs)}


def subject(p):
    t0 = time.time()
    S, TD, U = features(p)
    y0, y1 = S[0]["y"], S[1]["y"]
    tr0 = A.sel(S, 0, {1, 2})
    cal_all = A.sel(S, 1, {1})
    tst = A.sel(S, 1, {2})
    ton = onset_time(S, 1)
    enorm, elam, erc, eK = tl(LOCK["D2c|esn"])
    c_td, (g, lnorm), lrc, lK = tl(LOCK["D2c|lda_td"])
    assert erc[0] == "pool" and lrc[0] == "pool"
    res = []
    Zcache = {}
    avail = np.array([c for c in range(NG) if all(np.any(S[k]["y"][A.sel(S, k, {r})] == c) for k, r in ((0, 1), (0, 2), (1, 1), (1, 2)))])
    for si, (base, new) in enumerate(splits(p, avail)):
        r = {}
        isb0 = np.isin(y0[tr0], base)
        trb = tr0[isb0]
        calb = cal_all[np.isin(y1[cal_all], base)]
        # ---- features for this split (calibration normalization uses base gestures only)
        if enorm == "calib":
            Z = esn_Z(S, U, "calib", calb)
        else:
            Z = Zcache.setdefault("day1", esn_Z(S, U, "day1", None))
        Xa = TD[0][trb]
        mu_, sd_ = Xa.mean(0), Xa.std(0) + 1e-9
        if lnorm == "calib":
            cmu, csd = TD[1][calb].mean(0), TD[1][calb].std(0) + 1e-9
            f1 = (TD[1] - cmu) / csd
        else:
            f1 = (TD[1] - mu_) / sd_
        f0 = (TD[0] - mu_) / sd_
        # per-row weights of day-2 rows: the locked pool weight computed from the base calibration
        trn = [(0, {1, 2})]
        we = A.pool_w(erc[1], len(trb), trn, len(calb), (1, {1}))
        wl = A.pool_w(lrc[1], len(trb), trn, len(calb), (1, {1}))
        # ---- base models
        Za = Z[0][trb]
        unit = np.trace(Za.T @ Za) / Za.shape[1]
        rd = Ridge(Za.shape[1], elam * unit)
        rd.add(Za, y0[trb], 1.0)
        rd.add(Z[1][calb], y1[calb], we)
        ld = IncLDA(f0.shape[1])
        ld.add(f0[trb], y0[trb], 1.0)
        ld.add(f1[calb], y1[calb], wl)
        # ---- part 2: open set with the base models (K = 1)
        known, unk = np.isin(y1[tst], base), np.isin(y1[tst], new)
        We = rd.solve()
        sce = Z[1] @ We
        # Mahalanobis in readout-output space, from weighted training outputs
        Otr = np.r_[Za @ We, Z[1][calb] @ We][:, base]
        ytr = np.r_[y0[trb], y1[calb]]
        wtr = np.r_[np.ones(len(trb)), np.full(len(calb), we)]
        bi = {c: i for i, c in enumerate(base)}
        yi = np.array([bi[c] for c in ytr])
        muO = np.stack([np.average(Otr[yi == i], 0, wtr[yi == i]) for i in range(NBASE)])
        R = Otr - muO[yi]
        SO = (R * wtr[:, None]).T @ R / wtr.sum()
        SO = 0.99 * SO + 0.01 * np.trace(SO) / NBASE * np.eye(NBASE)
        SOi = np.linalg.inv(SO)

        def edist(sc):
            D = sc[:, base][:, None, :] - muO[None]
            return np.einsum("nci,ij,ncj->nc", D, SOi, D).min(1)
        ml = ld.model(g)
        scl = ml.scores(f1)

        def ldist(sc):
            q = np.einsum("ni,ij,nj->n", f1, ml.Si, f1)
            return q - 2 * sc[:, base].max(1)
        for fam, sc, ext in (("esn", sce, {"dist": edist}), ("lda_td", scl, {"dist": ldist, "softmax": True})):
            pred = base[sc[:, base].argmax(1)]
            correct = (pred == y1)[tst]
            for kind in SCORES:
                s = known_scores(sc, base, kind, ext)[tst]
                r[("open", fam, kind)] = open_metrics(s, known, unk, correct)
            r[("open", fam, "known_acc")] = float(correct[known].mean())
        # ---- part 1: grow on day 2
        base_before = {"esn": vote_acc(sce, base, S, 1, tst[known], eK), "lda_td": vote_acc(scl, base, S, 1, tst[known], lK)}
        for t in TS:
            rdt = Ridge(1, 0)
            rdt.G, rdt.B, rdt.lam_unit = rd.G.copy(), rd.B.copy(), rd.lam_unit
            ldt = IncLDA(1)
            ldt.s1, ldt.n, ldt.M, ldt.W = ld.s1.copy(), ld.n.copy(), ld.M.copy(), ld.W
            seen = list(base)
            curve = {"esn": [], "lda_td": []}
            upd = {"esn": [], "lda_td": []}
            rows_all = []
            for c in new:
                rows = cal_all[(y1[cal_all] == c) & (ton[cal_all] <= t + 1e-9)]
                rows_all.append(rows)
                tt = time.perf_counter()
                rdt.add(Z[1][rows], y1[rows], we)
                W = rdt.solve()
                upd["esn"].append(time.perf_counter() - tt)
                tt = time.perf_counter()
                ldt.add(f1[rows], y1[rows], wl)
                m = ldt.model(g)
                upd["lda_td"].append(time.perf_counter() - tt)
                seen.append(c)
                if t == 4.0:
                    cl = np.array(sorted(seen))
                    ids = tst[np.isin(y1[tst], cl)]
                    curve["esn"].append(vote_acc(Z[1] @ W, cl, S, 1, ids, eK))
                    curve["lda_td"].append(vote_acc(m.scores(f1), cl, S, 1, ids, lK))
            alln = avail
            sE, sL = Z[1] @ W, m.scores(f1)
            for fam, sc, K in (("esn", sE, eK), ("lda_td", sL, lK)):
                r[("grow", fam, t)] = dict(new=vote_acc(sc, alln, S, 1, tst[unk], K),
                                           base=vote_acc(sc, alln, S, 1, tst[known], K),
                                           base_before=base_before[fam],
                                           all=vote_acc(sc, alln, S, 1, tst[known | unk], K),
                                           upd_ms=1000 * float(np.median(upd[fam])),
                                           rows_per_new=float(np.mean([len(x) for x in rows_all])))
                if t == 4.0:
                    r[("grow", fam, t)]["curve"] = curve[fam]
            if t == 4.0 and si == 0:
                # incremental == batch check (reservoir and LDA)
                ra = np.r_[trb]
                Zb = np.r_[Z[0][ra], Z[1][calb], Z[1][np.concatenate(rows_all)]]
                yb = np.r_[y0[ra], y1[calb], y1[np.concatenate(rows_all)]]
                wb = np.r_[np.ones(len(ra)), np.full(len(calb) + sum(len(x) for x in rows_all), we)]
                Gb = (Zb * wb[:, None]).T @ Zb
                Wb = np.linalg.solve(Gb + rd.lam_unit * np.eye(len(Gb)), (Zb * wb[:, None]).T @ A.onehot(yb, NG))
                Xb = np.r_[f0[ra], f1[calb], f1[np.concatenate(rows_all)]]
                wlb = np.r_[np.ones(len(ra)), np.full(len(Xb) - len(ra), wl)]
                mub, Sb = A.lda_stats(Xb, yb, NG, wlb)
                mb = E.LDA(mub, Sb, g)
                r["check"] = dict(esn=float(np.abs(Wb - W).max() / np.abs(Wb).max()),
                                  lda=float(np.abs(mb.scores(f1) - sL).max() / np.abs(sL).max()))
        res.append(r)
    print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    for r in res:
        r["n_avail"] = len(avail)
    return p, res


def avg(rs, key, field):
    return float(np.mean([r[key][field] for r in rs]))


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        R = dict(ex.map(subject, subs))
    choice_path = os.path.join(H.ROOT, "results", "hyser", "grow_ch16", "score_choice.json")
    if mode == "dev" and CH == "16":
        choice = {fam: max(SCORES, key=lambda k: np.mean([avg(R[s], ("open", fam, k), "auroc") for s in subs]))
                  for fam in ("esn", "lda_td")}
        json.dump(choice, open(choice_path, "w"), indent=1)
    choice = json.load(open(choice_path))
    summ = {"subjects": subs, "choice": choice, "check_max_rel_err": max(max(R[s][0]["check"].values()) for s in subs)}
    lines = [f"grow/open {mode}, {CH} electrodes, subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s); "
             f"incremental == batch, max relative error {summ['check_max_rel_err']:.1e}"]
    lines.append("  gestures available per subject: " + str({s: R[s][0]["n_avail"] for s in subs}))
    lines.append(f"  score choice (from dev, 16 electrodes): {choice}")
    # part 2
    for fam in ("esn", "lda_td"):
        for k in SCORES:
            v = [avg(R[s], ("open", fam, k), "auroc") for s in subs]
            summ[f"open|{fam}|{k}|auroc"] = v
            summ[f"open|{fam}|{k}|fire"] = [avg(R[s], ("open", fam, k), "fire") for s in subs]
            summ[f"open|{fam}|{k}|acc_acc"] = [avg(R[s], ("open", fam, k), "acc_acc") for s in subs]
        summ[f"open|{fam}|known_acc"] = [float(np.mean([r[("open", fam, "known_acc")] for r in R[s]])) for s in subs]
    lines.append("  part 2 (unknown gestures), AUROC / fire rate at 90% known accepted / accuracy of accepted known:")
    for fam in ("esn", "lda_td"):
        lines.append(f"    {fam:7s} known-only acc {np.mean(summ[f'open|{fam}|known_acc']) * 100:.1f}  " + "  ".join(
            f"{k}{'*' if choice[fam] == k else ''} {np.mean(summ[f'open|{fam}|{k}|auroc']):.3f}/"
            f"{np.mean(summ[f'open|{fam}|{k}|fire']) * 100:.0f}%/{np.mean(summ[f'open|{fam}|{k}|acc_acc']) * 100:.1f}" for k in SCORES))
    e = np.array(summ[f"open|esn|{choice['esn']}|auroc"])
    l = np.array(summ[f"open|lda_td|{choice['lda_td']}|auroc"])
    lines.append(f"    PRIMARY AUROC reservoir - LDA-TD: {np.mean(e - l):+.3f}, reservoir better for {int((e > l).sum())}/{len(e)}, "
                 f"Wilcoxon p = {wilcoxon(e, l).pvalue:.2g}")
    # part 1
    lines.append("  part 1 (grow on day 2), accuracy % new / base / base before / all, update ms:")
    for t in TS:
        for fam in ("esn", "lda_td"):
            for fld in ("new", "base", "base_before", "all", "upd_ms", "rows_per_new"):
                summ[f"grow|{fam}|{t}|{fld}"] = [avg(R[s], ("grow", fam, t), fld) for s in subs]
            g_ = lambda fld: np.mean(summ[f"grow|{fam}|{t}|{fld}"])
            lines.append(f"    t={t:.0f}s {fam:7s} new {g_('new') * 100:5.1f}  base {g_('base') * 100:5.1f}  before {g_('base_before') * 100:5.1f}  "
                         f"all {g_('all') * 100:5.1f}  upd {g_('upd_ms'):.1f} ms  ({g_('rows_per_new'):.0f} decisions per new gesture)")
        e = np.array(summ[f"grow|esn|{t}|new"])
        l = np.array(summ[f"grow|lda_td|{t}|new"])
        lines.append(f"    t={t:.0f}s new-gesture accuracy reservoir - LDA-TD: {np.mean(e - l) * 100:+.1f} pts, better for {int((e > l).sum())}/{len(e)}, "
                     f"Wilcoxon p = {wilcoxon(e, l).pvalue:.2g}" + ("   <- PRIMARY" if t == 4.0 else ""))
    for fam in ("esn", "lda_td"):
        L = min(len(r[("grow", fam, 4.0)]["curve"]) for s in subs for r in R[s])
        cv = np.mean([[np.mean([r[("grow", fam, 4.0)]["curve"][j] for r in R[s]]) for j in range(L)] for s in subs], 0)
        summ[f"curve|{fam}"] = cv.tolist()
        lines.append(f"    curve {fam:7s} (after each added gesture): " + " ".join(f"{v * 100:.1f}" for v in cv))
    ref = os.path.join(LOCKDIR, f"{mode}.json")
    if os.path.exists(ref):
        rj = json.load(open(ref))
        lines.append(f"    reference D2c, all 34 trained on day 1: reservoir {np.mean(rj['D2c|esn']) * 100:.1f}  LDA-TD {np.mean(rj['D2c|lda_td']) * 100:.1f}")
    json.dump(summ, open(os.path.join(OUT, f"{mode}.json"), "w"), indent=1)
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, f"{mode}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()

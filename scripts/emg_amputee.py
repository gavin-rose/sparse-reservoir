#!/usr/bin/env python3
"""
Amputee and long-term EMG replications (protocols in protocols/emg.md): Ninapro DB3, TMR, DELTA.

    uvx --with numpy --with scipy --with h5py python scripts/emg_amputee.py <db3|tmr|delta> <tune|test>

Reservoir structure is locked from GRABMyo (results/emg/stream-choice.json); readout / classifier
settings, recalibration, per-session rescaling and vote length are tuned on each dataset's tuning
split. Evaluation is continuous: one stream per session, no state reset, votes across boundaries.
"""
import glob
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import signal

sys.path.insert(0, os.path.dirname(__file__))
import emg_gestures as E  # noqa: E402

OUT = "results/emg-amp"
LOCK = json.load(open("results/emg/stream-choice.json"))["esn"]
VOTES = (1, 3, 5)
RIDGE = (1e-3, 1e-2, 1e-1, 1.0)
LDA_GAMMA = (0.001, 0.003, 0.01, 0.1, 0.3)
LDA_RECAL = [("calib",), *[("pool", a) for a in (1, 3, 10, 30, 100)], *[("adapt", b) for b in (0.3, 0.6, 0.9)]]
ESN_RECAL = [("calib",), ("bias",), *[("prior", r) for r in (0.01, 0.1, 1, 10)], *[("pool", a) for a in (1, 3, 10)]]


# ------------------------------------------------------------------ datasets
class DS:
    """per subject: sessions -> list of units (x (T, ch) raw, y (T,) int labels, rep int or (T,) per sample)"""
    name = fs = mains = None
    natural = False          # True: units are continuous recordings with their own transitions
    first_reps = {}          # session -> reps placed first in the stream (calibration / update)


class DB3(DS):
    name, fs, mains, natural = "db3", 2000, 50, True
    root = "data/db3"
    subjects = list(range(1, 12))

    def load(self, s):
        import scipy.io as sio
        units = []
        for e in (1, 2):                                   # E2 labels are already 18-40
            f = glob.glob(f"{self.root}/s{s}/DB3_s{s}/S{s}_E{e}_A1.mat")[0]
            m = sio.loadmat(f, variable_names=["emg", "restimulus", "rerepetition"])
            x = m["emg"].astype(np.float64)
            y = m["restimulus"].ravel().astype(int)
            r = m["rerepetition"].ravel().astype(int)
            y = np.where(y > 0, y, 0)
            # rest belongs to the repetition of the movement before it
            idx = np.where(r > 0, np.arange(len(r)), 0)
            np.maximum.accumulate(idx, out=idx)
            r = r[idx]
            units.append((x, y, r))
        keep = np.flatnonzero(np.r_[[np.any(u[0] != 0, 0) for u in units]].all(0))   # drop all-zero channels
        units = [(x[:, keep], y, r) for x, y, r in units]
        return {0: units}, 41


class TMR(DS):
    name, fs, mains = "tmr", 1000, 60
    root = "data/tmr/mat"
    subjects = [1, 2, 3, 4, 7, 10]
    first_reps = {1: {1}}

    def load(self, s):
        import scipy.io as sio
        sess = {}
        classes = None
        for k, tag in enumerate(("pre", "post")):
            f = f"{self.root}/TR{s}_{tag}TMR_32chanEMG.mat"
            names = [n for n, *_ in sio.whosmat(f) if n != "filename"]
            mv = sorted({n.rsplit("_", 1)[0] for n in names})
            classes = mv if classes is None else [c for c in classes if c in mv]
            m = sio.loadmat(f, variable_names=names, squeeze_me=True, struct_as_record=False)
            sess[k] = [(n.rsplit("_", 1)[0], int(n.rsplit("_", 1)[1]), m[n].DAQ_DATA.astype(np.float64)) for n in names]
        # classes: rest first (NoMotion -> 0)
        classes = ["NoMotion"] + [c for c in classes if c != "NoMotion"]
        cid = {c: i for i, c in enumerate(classes)}
        out = {k: [(x, np.full(len(x), cid[c]), r) for c, r, x in v if c in cid] for k, v in sess.items()}
        return out, len(classes)


class DELTA(DS):
    name, fs, mains = "delta", 2000, 50
    root = "data/delta/DELTA"
    subjects = list(range(1, 8))
    first_reps = {d: {1, 2} for d in range(6)}

    def load(self, s):
        import h5py
        sess = {}
        for d in range(6):
            k = f"P{s:02d}_{d:02d}"
            a = h5py.File(f"{self.root}/P{s:02d}/{d}/{k}.h5", "r")[k][:]
            x, y = a[:, :64].astype(np.float64), a[:, 64].astype(int)
            units = []
            starts = np.r_[0, np.flatnonzero(np.diff(y) != 0) + 1]
            for st in starts:                                   # each class block = 10 reps x 2 s
                for r in range(10):
                    a0 = st + r * 4000
                    units.append((x[a0:a0 + 4000], y[a0:a0 + 4000], r + 1))
            sess[d] = units
        return sess, 7


class DB3S(DB3):
    """DB3 diagnostic: segments (one movement repetition + the rest after it) joined in a fixed random
    order, so a repetition no longer follows a repetition of the same movement"""
    name, natural = "db3s", False

    def load(self, s):
        sess, ncls = DB3.load(self, s)
        segs = []
        for x, y, r in sess[0]:
            on = np.flatnonzero((y[1:] > 0) & (y[:-1] == 0)) + 1
            if y[0] > 0:
                on = np.r_[0, on]
            for a, b in zip(on, np.r_[on[1:], len(y)]):
                segs.append((x[a:b], y[a:b], int(r[a])))
        return {0: segs}, ncls


DATASETS = {"db3": DB3, "db3s": DB3S, "tmr": TMR, "delta": DELTA}


# ------------------------------------------------------------------ streams and features
def build(ds, p):
    """per session: x (T, ch) filtered stream, per-decision label / rep / valid, frame index of decisions"""
    sess, ncls = ds.load(p)
    fs = ds.fs
    FR, ST, WN = fs // 100, fs // 20, fs // 5                   # 10 ms frames, 50 ms decisions, 200 ms windows
    sos = signal.butter(4, [20, 450], btype="band", fs=fs, output="sos")
    nb, na = signal.iirnotch(ds.mains, 30, fs=fs)
    out = {}
    for k, units in sess.items():
        if not ds.natural:
            rng = np.random.default_rng(1000 * p + 17 * k + 3)
            first = ds.first_reps.get(k, set())
            a = [u for u in units if u[2] in first]
            b = [u for u in units if u[2] not in first]
            units = [a[i] for i in rng.permutation(len(a))] + [b[i] for i in rng.permutation(len(b))]
        xs, ys, rs, valid = [], [], [], []
        for x, y, r in units:
            x = signal.lfilter(nb, na, signal.sosfilt(sos, x, axis=0), axis=0)
            n = (len(x) // FR) * FR
            xs.append(x[:n]); ys.append(y[:n])
            rs.append(np.broadcast_to(r, (n,)) if np.ndim(r) == 0 else r[:n])
            v = np.ones(n, bool)
            v[:WN] = False                                       # first 200 ms of each unit
            valid.append(v)
        x = np.concatenate(xs).astype(np.float32)
        y, r, v = np.concatenate(ys), np.concatenate(rs), np.concatenate(valid)
        dec = np.arange(WN, len(x) + 1, ST)                     # decision at sample t uses [t - WN, t)
        out[k] = dict(x=x, dec=dec, y=y[dec - 1], rep=r[dec - 1], valid=v[dec - 1], FR=FR, WN=WN, ST=ST)
    return out, ncls


def win_sum(ind, dec, WN):
    c = np.concatenate([np.zeros((1, ind.shape[1])), np.cumsum(ind, 0)], 0)
    return c[dec] - c[dec - WN]


def td(x, dec, WN, thr):
    d = np.diff(x, axis=0, prepend=x[:1])
    zc = np.r_[((x[:-1] * x[1:] < 0) & (np.abs(x[:-1] - x[1:]) >= thr)).astype(np.float32), np.zeros((1, x.shape[1]), np.float32)]
    dl, dr = x[1:-1] - x[:-2], x[1:-1] - x[2:]
    ssc = np.r_[np.zeros((1, x.shape[1])), (dl * dr >= thr ** 2), np.zeros((1, x.shape[1]))]
    return np.concatenate([win_sum(np.abs(x), dec, WN) / WN, win_sum(np.abs(d), dec, WN), win_sum(zc, dec, WN), win_sum(ssc, dec, WN)], 1)


def ar(x, dec, WN, order=4):
    lags = []
    for k in range(order + 1):
        prod = np.r_[np.zeros((k, x.shape[1])), x[k:] * x[:len(x) - k]]
        lags.append(win_sum(prod, dec, WN))
    rr = np.stack(lags, -1)
    R = np.empty(rr.shape[:-1] + (order, order))
    for i in range(order):
        for j in range(order):
            R[..., i, j] = rr[..., abs(i - j)]
    R += 1e-9 * np.eye(order)
    return np.linalg.solve(R, rr[..., 1:, None])[..., 0].reshape(len(dec), -1)


def rms(x, dec, WN):
    return np.sqrt(win_sum(x.astype(np.float64) ** 2, dec, WN) / WN)


def frames(x, FR):
    n = len(x) // FR
    a = x[:n * FR].reshape(n, FR, -1)
    d = np.abs(np.diff(x[:n * FR], axis=0, prepend=x[:1])).reshape(n, FR, -1)
    return np.log(np.concatenate([np.abs(a).mean(1), d.sum(1)], -1) + 1e-6)


def esn_run(esn, U_list, F_list):
    """batched over sessions (padded); returns states at the given frames (sorted) of each session"""
    W, Win, b, a = esn
    T = max(len(u) for u in U_list)
    B = len(U_list)
    Ub = np.zeros((B, T, U_list[0].shape[1]), np.float32)
    for i, u in enumerate(U_list):
        Ub[i, :len(u)] = u
    UW = Ub @ Win.T
    want = [dict(zip(f.tolist(), range(len(f)))) for f in F_list]
    out = [np.zeros((len(f), W.shape[0]), np.float32) for f in F_list]
    x = np.zeros((B, W.shape[0]), np.float32)
    for t in range(T):
        x = (1 - a) * x + a * np.tanh(x @ W.T + UW[:, t] + b)
        for i in range(B):
            j = want[i].get(t)
            if j is not None:
                out[i][j] = x[i]
    return out


# ------------------------------------------------------------------ scenarios
def scenarios(ds, mode):
    """(name, train [(sess, reps)], calib (sess, reps) or None, test (sess, reps))"""
    if ds.name in ("db3", "db3s"):
        return [("W", [(0, {1, 4, 6})], None, (0, {3}))] if mode == "tune" else [("W", [(0, {1, 3, 4, 6})], None, (0, {2, 5}))]
    if ds.name == "tmr":
        if mode == "tune":
            return [("T0pre", [(0, set(range(1, 6)))], None, (0, {6})), ("T0post", [(1, set(range(1, 6)))], None, (1, {6})),
                    ("T2", [(0, set(range(1, 9)))], (1, {1}), (1, {2, 3}))]
        return [("T0pre", [(0, set(range(1, 7)))], None, (0, {7, 8})), ("T0post", [(1, set(range(1, 7)))], None, (1, {7, 8})),
                ("T2", [(0, set(range(1, 9)))], (1, {1}), (1, set(range(4, 9))))]
    if mode == "tune":
        return [("D2", [(0, {1, 2})], (1, {1, 2}), (1, set(range(3, 11))))]
    return [(f"D{d+1}", [(0, {1, 2})] + [(e, {1, 2}) for e in range(1, d)], (d, {1, 2}), (d, set(range(3, 11)))) for d in range(1, 6)]


def sel(S, sess, reps):
    m = S[sess]
    return np.flatnonzero(m["valid"] & np.isin(m["rep"], list(reps)))


def vote_seq(pred, K):
    """causal majority vote over the last K decisions; ties go to the latest decision"""
    if K == 1:
        return pred
    n = pred.max() + 1
    oh = np.zeros((len(pred), n), np.int32)
    oh[np.arange(len(pred)), pred] = 1
    c = np.r_[np.zeros((1, n), np.int32), np.cumsum(oh, 0)]
    lo = np.maximum(np.arange(len(pred)) - K + 1, 0)
    cnt = c[1:] - c[lo]
    cur = cnt[np.arange(len(pred)), pred]
    return np.where(cur == cnt.max(1), pred, cnt.argmax(1))


def acc_of(scores_all, S, sess, idx, K):
    """scores for every decision of the session (stream order); vote causally; score idx"""
    p = vote_seq(scores_all.argmax(1), K)
    return float(np.mean(p[idx] == S[sess]["y"][idx]))


def onehot(y, n):
    Y = np.zeros((len(y), n))
    Y[np.arange(len(y)), y] = 1
    return Y


def pool_w(alpha, n_train, trn, n_cal, cal):
    """per-sample weight of calibration rows: they count alpha x as much as the same number of training reps"""
    reps_tr = sum(len(r) for _, r in trn)
    return alpha * (n_train / reps_tr) * len(cal[1]) / n_cal


def lda_family(S, F, ncls, scens):
    """F: {sess: (ndec, f)} features. Returns {(scen, (gamma, norm), recal, K): acc}"""
    res = {}
    for name, trn, cal, tst in scens:
        Xa = np.concatenate([F[s][sel(S, s, r)] for s, r in trn])
        ya = np.concatenate([S[s]["y"][sel(S, s, r)] for s, r in trn])
        mu_, sd_ = Xa.mean(0), Xa.std(0) + 1e-9
        Xa = (Xa - mu_) / sd_
        ts, tr_ = tst
        idx = sel(S, ts, tr_)
        mu0, S0 = lda_stats(Xa, ya, ncls)
        norms = ("day1", "calib") if cal else ("day1",)
        for norm in norms:
            if cal:
                ci = sel(S, *cal)
                Fc = F[cal[0]][ci]
                if norm == "calib":
                    cmu, csd = Fc.mean(0), Fc.std(0) + 1e-9
                    f = lambda X: (X - cmu) / csd
                else:
                    f = lambda X: (X - mu_) / sd_
                Xc, yc = f(Fc), S[cal[0]]["y"][ci]
                muc, Sc = lda_stats(Xc, yc, ncls)
            else:
                f = lambda X: (X - mu_) / sd_
            Xt = f(F[ts])
            for g in LDA_GAMMA:
                for rc in (LDA_RECAL if cal else [("none",)]):
                    if rc[0] == "none":
                        m = E.LDA(mu0, S0, g)
                    elif rc[0] == "calib":
                        m = E.LDA(muc, Sc, g)
                    elif rc[0] == "pool":
                        w = np.r_[np.ones(len(ya)), np.full(len(yc), pool_w(rc[1], len(ya), trn, len(yc), cal))]
                        m = E.LDA(*lda_stats(np.r_[Xa, Xc], np.r_[ya, yc], ncls, w), g)
                    else:
                        bb = rc[1]
                        m = E.LDA((1 - bb) * mu0 + bb * muc, (1 - bb) * S0 + bb * Sc, g)
                    sc = m.scores(Xt)
                    for K in VOTES:
                        res[(name, (g, norm), rc, K)] = acc_of(sc, S, ts, idx, K)
    return res


def lda_stats(X, y, ncls, w=None):
    w = np.ones(len(y)) if w is None else w
    mu = np.zeros((ncls, X.shape[1]))
    for c in range(ncls):
        k = y == c
        if k.any():
            mu[c] = np.average(X[k], 0, w[k])
        else:
            mu[c] = -1e3                                   # class absent: never chosen
    R = X - mu[y]
    S = (R * w[:, None]).T @ R / w.sum()
    return mu, S


def ridge_family(S, Z, ncls, scens, recals, lam_grid):
    """Z: {sess: (ndec, F)} readout features. Returns {(scen, lam, recal, K): acc}"""
    res = {}
    for name, trn, cal, tst in scens:
        Za = np.concatenate([Z[s][sel(S, s, r)] for s, r in trn])
        ya = np.concatenate([S[s]["y"][sel(S, s, r)] for s, r in trn])
        Ya = onehot(ya, ncls)
        G = Za.T @ Za
        unit = np.trace(G) / G.shape[0]
        ts, tr_ = tst
        idx = sel(S, ts, tr_)
        Zt = Z[ts]
        if cal:
            ci = sel(S, *cal)
            Zc, Yc = Z[cal[0]][ci], onehot(S[cal[0]]["y"][ci], ncls)
        for lam in lam_grid:
            I = lam * unit * np.eye(G.shape[0])
            W0 = np.linalg.solve(G + I, Za.T @ Ya)
            for rc in (recals if cal else [("none",)]):
                if rc[0] == "none":
                    W = W0
                elif rc[0] == "calib":
                    Gc = Zc.T @ Zc
                    W = np.linalg.solve(Gc + lam * np.trace(Gc) / Gc.shape[0] * np.eye(Gc.shape[0]), Zc.T @ Yc)
                elif rc[0] == "pool":
                    wc = pool_w(rc[1], len(ya), trn, len(Zc), cal)
                    W = np.linalg.solve(G + wc * Zc.T @ Zc + I, Za.T @ Ya + wc * Zc.T @ Yc)
                elif rc[0] == "bias":
                    W = W0.copy()
                    W[0] += (Yc - Zc @ W0).mean(0)
                else:
                    W = W0 + np.linalg.solve(Zc.T @ Zc + rc[1] * len(Zc) * unit * np.eye(G.shape[0]), Zc.T @ (Yc - Zc @ W0))
                sc = Zt @ W
                for K in VOTES:
                    res[(name, lam, rc, K)] = acc_of(sc, S, ts, idx, K)
    return res


def subject(args):
    dsname, p, mode = args
    ds = DATASETS[dsname]()
    S, ncls = build(ds, p)
    scens = scenarios(ds, mode)
    sess0 = scens[0][1][0][0]
    out = {}
    # ---- LDA families; threshold from rest in the first training set
    tr0 = sel(S, *scens[-1][1][0])
    x0, m0 = S[sess0]["x"], S[sess0]
    rest_dec = tr0[m0["y"][tr0] == 0]
    rest_samples = np.concatenate([np.arange(t - m0["WN"], t) for t in m0["dec"][rest_dec]])
    rmsr = np.sqrt((x0[rest_samples].astype(np.float64) ** 2).mean(0)) + 1e-12
    ARf = {k: ar(v["x"].astype(np.float64), v["dec"], v["WN"]) for k, v in S.items()}
    for c in (0.25, 0.5, 1.0):
        TD = {k: td(v["x"].astype(np.float64), v["dec"], v["WN"], c * rmsr) for k, v in S.items()}
        out[("lda_td", c)] = lda_family(S, TD, ncls, scens)
        out[("lda_tdar", c)] = lda_family(S, {k: np.c_[TD[k], ARf[k]] for k in S}, ncls, scens)
    # ---- reservoir (locked structure)
    U = {k: frames(v["x"], v["FR"]) for k, v in S.items()}
    nin = next(iter(U.values())).shape[1]
    cfg = LOCK["cfg"]
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    first = scens[-1][1][0]
    Utr = U[first[0]][(S[first[0]]["dec"][sel(S, *first)] // S[first[0]]["FR"]) - 1]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    for norm in ("day1", "calib"):
        Un = {}
        for k, u in U.items():
            if norm == "calib" and ds.first_reps.get(k):
                ci = sel(S, k, ds.first_reps[k])
                fr = (S[k]["dec"][ci] // S[k]["FR"]) - 1
                cm, cs = u[fr].mean(0), u[fr].std(0) + 1e-9
                Un[k] = ((u - cm) / cs).astype(np.float32)
            else:
                Un[k] = ((u - mu) / sd).astype(np.float32)
        keys = sorted(Un)
        frs = [(S[k]["dec"] // S[k]["FR"]) - 1 for k in keys]
        X = dict(zip(keys, esn_run(esn, [Un[k] for k in keys], frs)))
        Z = {}
        for k, fr in zip(keys, frs):
            Z[k] = np.c_[np.ones(len(fr)), Un[k][fr], X[k]].astype(np.float64)
        out[("esn", norm)] = ridge_family(S, Z, ncls, scens, ESN_RECAL, RIDGE)
        Z0 = {k: z[:, :1 + nin] for k, z in Z.items()}
        out[("readout_u", norm)] = ridge_family(S, Z0, ncls, scens, ESN_RECAL, RIDGE)
    # ---- DELTA paper baselines: RMS, min-max per day (that day's update / training reps), (RF-)RLSC, cumulative
    if dsname == "delta":
        R = {}
        for k, v in S.items():
            f = rms(v["x"], v["dec"], v["WN"])
            ci = sel(S, k, {1, 2})
            lo, hi = f[ci].min(0), f[ci].max(0)
            R[k] = (f - lo) / (hi - lo + 1e-12)
        pool1 = [("pool", 1)]
        out[("irlsc", 0)] = ridge_family(S, {k: np.c_[np.ones(len(r)), r] for k, r in R.items()}, ncls, scens, pool1,
                                         (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0))
        rng = np.random.default_rng(7)
        for gam in (5e-4, 5e-3, 5e-2, 0.5, 5.0, 50.0):
            Wr = rng.normal(0, np.sqrt(2 * gam), (R[0].shape[1], 500))
            br = rng.uniform(0, 2 * np.pi, 500)
            Zr = {k: np.c_[np.ones(len(r)), np.sqrt(2 / 500) * np.cos(r @ Wr + br)] for k, r in R.items()}
            out[("irfrlsc", gam)] = ridge_family(S, Zr, ncls, scens, pool1, (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0))
    return p, out


# ------------------------------------------------------------------ selection and report
def main():
    dsname, mode = sys.argv[1], sys.argv[2]
    ds = DATASETS[dsname]()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "6"))) as ex:
        res = dict(ex.map(subject, [(dsname, p, mode) for p in ds.subjects]))
    print(f"{dsname} {mode}: {len(res)} subjects in {time.time()-t0:.0f}s", flush=True)
    subs = ds.subjects
    scen_names = [s[0] for s in scenarios(ds, mode)]
    groups = {"db3": {"W": ["W"]}, "db3s": {"W": ["W"]}, "tmr": {"T0": ["T0pre", "T0post"], "T2": ["T2"]},
              "delta": {"D": [n for n in scen_names if n != "D2"] if mode == "test" else scen_names}}[dsname]   # protocol: days 3-6 scored
    fams = sorted({k[0] for k in res[subs[0]]})
    path = f"{OUT}/{dsname}-choice.json"
    choice = json.load(open(path)) if mode == "test" else {}
    report = {}
    for g, names in groups.items():
        for fam in fams:
            # candidates: (variant, setting, recal, K); recal 'none' for scenarios without calibration
            per = {}
            for (f, var), r in res[subs[0]].items():
                if f != fam:
                    continue
                for key in r:
                    if key[0] == names[0]:
                        per[(var,) + key[1:]] = None
            def score(c, subj):
                var, a, rc, K = c
                return np.mean([res[subj][(fam, var)][(n, a, rc, K)] for n in names])
            if mode == "tune":
                best = max(per, key=lambda c: np.mean([score(c, s) for s in subs]))
                choice[f"{g}|{fam}"] = json.loads(json.dumps(best))
            else:
                b = choice[f"{g}|{fam}"]
                best = (b[0], tuple(b[1]) if isinstance(b[1], list) else b[1], tuple(b[2]), b[3])
            report[(g, fam)] = [score(best, s) for s in subs]
            if dsname == "delta" and mode == "test":
                for n in names:
                    var, a, rc, K = best
                    report[(n, fam)] = [res[s][(fam, var)][(n, a, rc, K)] for s in subs]
    if mode == "tune":
        json.dump(choice, open(path, "w"), indent=1)
    json.dump({f"{g}|{f}": v for (g, f), v in report.items()} | {"choice": choice}, open(f"{OUT}/{dsname}-{mode}-results.json", "w"), indent=1, default=str)
    print(f"\n{dsname} {mode} (accuracy %, mean over {len(subs)} subjects)")
    for g in groups:
        line = "  ".join(f"{f} {np.mean(report[(g, f)])*100:5.1f}" for f in fams)
        print(f"  {g}: {line}")
    if dsname == "delta" and mode == "test":
        for n in scen_names:
            print(f"  {n}: " + "  ".join(f"{f} {np.mean(report[(n, f)])*100:5.1f}" for f in fams))
    if mode == "test":
        from scipy.stats import wilcoxon
        prim = {"db3": "W", "db3s": "W", "tmr": "T2", "delta": "D"}[dsname]
        e = np.array(report[(prim, "esn")])
        for f in fams:
            if f == "esn":
                continue
            l = np.array(report[(prim, f)])
            try:
                pv = wilcoxon(e, l).pvalue
            except ValueError:
                pv = float("nan")
            print(f"  ESN - {f} ({prim}): {np.mean(e - l)*100:+.2f} pp, ESN better for {np.sum(e > l)}/{len(e)}, Wilcoxon p = {pv:.2g}")
        print("  per subject ESN:", np.round(e * 100, 1).tolist())
    print("choice:", json.dumps(choice, default=str))


if __name__ == "__main__":
    main()

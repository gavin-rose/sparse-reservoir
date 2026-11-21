#!/usr/bin/env python3
"""
Prosthetic hand gesture decoding across days (GRABMyo; protocol in protocols/emg.md).

    uvx --with numpy --with scipy python scripts/emg_gestures.py tune      # tuning subjects 1-10
    uvx --with numpy --with scipy python scripts/emg_gestures.py test      # test subjects 11-43, once

Per subject: 3 sessions (days) x 17 classes x 7 trials of 5 s at 2048 Hz; the 16 forearm channels.
Decisions every 100 samples (48.8 ms), scored from 200 ms into each trial. Models:
  LDA-TD   Hudgins features (MAV, WL, ZC, SSC) on a 400-sample (195 ms) window, shrinkage LDA
  LDA-TDAR TD + 4th-order AR coefficients per channel
  ESN      log mean-absolute-value per 20-sample frame (16 inputs at 102.4 Hz) into a leaky
           echo state network (batched NumPy implementation); ridge readout
           on [1, u, x] to one-hot classes
Scenarios: S0 within-day, S1 cross-day no recalibration, S2 cross-day with trial-1 recalibration (primary).
"""
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import signal

ROOT = os.environ.get("GRABMYO", "data/grabmyo")
OUT = "results/emg"
FS, NS, NCH = 2048, 10240, 16
NG, NT = 17, 7
FRAME, STEP, WIN = 20, 100, 400
DEC_T = np.arange(500, NS + 1, STEP)                    # decision times (samples); first at 244 ms >= 200 ms
NDEC = len(DEC_T)
TUNE, TEST = list(range(1, 11)), list(range(11, 44))


# ------------------------------------------------------------------ data
def read_trial(s, p, g, t):
    base = f"{ROOT}/Session{s}/session{s}_participant{p}/session{s}_participant{p}_gesture{g}_trial{t}"
    hdr = open(base + ".hea").read().split("\n")
    n_sig, n_samp = int(hdr[0].split()[1]), int(hdr[0].split()[3])
    gains, bases, names = [], [], []
    for line in hdr[1:1 + n_sig]:
        f = line.split()
        gs = f[2]                                       # gain(baseline)/units
        gain = float(gs.split("(")[0])
        b = int(gs.split("(")[1].split(")")[0]) if "(" in gs else 0
        gains.append(gain); bases.append(b); names.append(f[-1])
    raw = np.fromfile(base + ".dat", dtype="<i2").reshape(n_samp, n_sig)
    idx = [names.index(f"F{k}") for k in range(1, 17)]
    x = (raw[:, idx].astype(np.float64) - np.array(bases)[idx]) / np.array(gains)[idx]
    return x[:NS]                                       # mV


SOS = signal.butter(4, [20, 450], btype="band", fs=FS, output="sos")
NB, NA = signal.iirnotch(60, 30, fs=FS)


def load_subject(p):
    """filtered signals, shape (3, 17, 7, NS, 16) float32"""
    X = np.zeros((3, NG, NT, NS, NCH), np.float32)
    for s, g, t in itertools.product(range(3), range(NG), range(NT)):
        x = read_trial(s + 1, p, g + 1, t + 1)
        x = signal.sosfilt(SOS, x, axis=0)
        x = signal.lfilter(NB, NA, x, axis=0)
        X[s, g, t] = x
    return X


# ------------------------------------------------------------------ features
def win_sum(ind):
    """sum of a per-sample indicator over each decision window [t-WIN, t); ind (..., NS, ch)"""
    c = np.concatenate([np.zeros(ind.shape[:-2] + (1, ind.shape[-1])), np.cumsum(ind, -2)], -2)
    return c[..., DEC_T, :] - c[..., DEC_T - WIN, :]


def td_features(X, thr):
    """(…, NDEC, 64): MAV, WL, ZC, SSC per channel; thr (16,) amplitude threshold"""
    a = np.abs(X)
    d = np.diff(X, axis=-2, prepend=X[..., :1, :])
    mav = win_sum(a) / WIN
    wl = win_sum(np.abs(d))
    x0, x1 = X[..., :-1, :], X[..., 1:, :]
    zc = ((x0 * x1 < 0) & (np.abs(x0 - x1) >= thr)).astype(np.float32)
    zc = np.concatenate([zc, np.zeros_like(zc[..., :1, :])], -2)
    dl, dr = X[..., 1:-1, :] - X[..., :-2, :], X[..., 1:-1, :] - X[..., 2:, :]
    ssc = (dl * dr >= thr ** 2).astype(np.float32)
    pad = np.zeros_like(ssc[..., :1, :])
    ssc = np.concatenate([pad, ssc, pad], -2)
    return np.concatenate([mav, wl, win_sum(zc), win_sum(ssc)], -1)


def ar_features(X, order=4):
    """(…, NDEC, 64): Yule-Walker AR coefficients per channel on each decision window"""
    lags = []
    for k in range(order + 1):
        prod = X[..., k:, :] * X[..., :NS - k, :]
        prod = np.concatenate([np.zeros_like(prod[..., :k, :]), prod], -2)    # aligned at the later sample
        lags.append(win_sum(prod))
    r = np.stack(lags, -1)                                                    # (…, NDEC, ch, order+1)
    R = np.empty(r.shape[:-1] + (order, order))
    for i in range(order):
        for j in range(order):
            R[..., i, j] = r[..., abs(i - j)]
    R += 1e-9 * np.eye(order)
    a = np.linalg.solve(R, r[..., 1:, None])[..., 0]
    return a.reshape(a.shape[:-2] + (-1,))


def frame_logmav(X):
    """(…, NS/FRAME, 16) log mean absolute value per frame"""
    sh = X.shape[:-2] + (NS // FRAME, FRAME, NCH)
    return np.log(np.abs(X).reshape(sh).mean(-2) + 1e-4)


# ------------------------------------------------------------------ ESN (batched over streams)
def make_esn(N, nin, leak, leak_min, inp, sr, seed=42):
    rng = np.random.default_rng(seed)
    W = rng.uniform(-1, 1, (N, N)) * (rng.random((N, N)) < 0.1)
    ev = np.max(np.abs(np.linalg.eigvals(W)))
    W *= sr / ev
    Win = inp * rng.uniform(-1, 1, (N, nin))
    b = 0.2 * rng.uniform(-1, 1, N)
    a = np.exp(rng.uniform(np.log(leak_min), np.log(leak), N)) if leak_min < leak else np.full(N, leak)
    return W.astype(np.float32), Win.astype(np.float32), b.astype(np.float32), a.astype(np.float32)


def esn_states(esn, U):
    if esn is None:
        return np.zeros((U.shape[0], NDEC, 0), np.float32)
    return _esn_states(esn, U)


def _esn_states(esn, U):
    """U (B, T, nin) -> states at decision frames (B, NDEC, N); reset at trial start"""
    W, Win, b, a = esn
    B, T, _ = U.shape
    x = np.zeros((B, W.shape[0]), np.float32)
    want = set((DEC_T // FRAME - 1).tolist())
    out = np.zeros((B, NDEC, W.shape[0]), np.float32)
    j = 0
    UW = U @ Win.T
    for t in range(T):
        x = (1 - a) * x + a * np.tanh(x @ W.T + UW[:, t] + b)
        if t in want:
            out[:, j] = x
            j += 1
    return out


# ------------------------------------------------------------------ classifiers
def onehot(y):
    Y = np.zeros((len(y), NG), np.float32)
    Y[np.arange(len(y)), y] = 1
    return Y


class LDA:
    """shrinkage LDA from (weighted) class means and pooled covariance"""
    def __init__(self, mu, S, gamma):
        d = S.shape[0]
        Ss = (1 - gamma) * S + gamma * np.trace(S) / d * np.eye(d)
        Si = np.linalg.inv(Ss)
        self.W = mu @ Si
        self.b = -0.5 * np.sum(self.W * mu, 1)

    def scores(self, X):
        return X @ self.W.T + self.b


def lda_stats(X, y, w=None):
    w = np.ones(len(y)) if w is None else w
    mu = np.stack([np.average(X[y == c], 0, w[y == c]) for c in range(NG)])
    R = X - mu[y]
    S = (R * w[:, None]).T @ R / w.sum()
    return mu, S


def ridge_fit(Z, Y, lam, W0=None, lam_unit=None):
    G = Z.T @ Z
    unit = np.trace(G) / G.shape[0] if lam_unit is None else lam_unit
    if W0 is None:
        return np.linalg.solve(G + lam * unit * np.eye(G.shape[0]), Z.T @ Y)
    return W0 + np.linalg.solve(G + lam * unit * np.eye(G.shape[0]), Z.T @ (Y - Z @ W0))


def vote(pred, K):
    """causal majority vote over the last K decisions within each trial; pred (trials, NDEC); ties -> latest"""
    if K == 1:
        return pred
    oh = np.zeros(pred.shape + (NG,), np.int32)
    np.put_along_axis(oh, pred[..., None], 1, -1)
    c = np.concatenate([np.zeros_like(oh[:, :1]), np.cumsum(oh, 1)], 1)
    lo = np.maximum(np.arange(pred.shape[1]) - K + 1, 0)
    cnt = c[:, 1:] - c[:, lo]
    cur = np.take_along_axis(cnt, pred[..., None], -1)[..., 0]
    return np.where(cur == cnt.max(-1), pred, cnt.argmax(-1))


def acc(scores, y_trials, K):
    """scores (trials, NDEC, NG) -> accuracy over all decisions and over active classes"""
    p = vote(scores.argmax(-1), K)
    ok = p == y_trials[:, None]
    act = y_trials != NG - 1
    return float(ok.mean()), float(ok[act].mean())


# ------------------------------------------------------------------ scenarios
def splits():
    """(name, train [(day, trials)], calib (day, trials) or None, test (day, trials))"""
    out = [("S0", [(0, range(0, 5))], None, (0, range(5, 7)))]
    for d in (1, 2):
        out.append((f"S1d{d+1}", [(0, range(7))], None, (d, range(1, 7))))
        out.append((f"S2d{d+1}", [(0, range(7))], (d, range(0, 1)), (d, range(1, 7))))
    return out


def take(F, part):
    """F (3, 17, 7, NDEC, f) -> trials array (n, NDEC, f), labels (n,)"""
    d, trials = part
    trials = list(trials)
    A = F[d][:, trials].reshape(NG * len(trials), NDEC, -1)
    y = np.repeat(np.arange(NG), len(trials))
    return A, y


def flat(A, y):
    return A.reshape(-1, A.shape[-1]), np.repeat(y, A.shape[1])


LDA_GAMMA = (0.001, 0.003, 0.01, 0.1, 0.3)
LDA_RECAL = [("calib",), *[("pool", a) for a in (1, 3, 10, 30, 100)], *[("adapt", b) for b in (0.3, 0.6, 0.9)]]
RIDGE = (1e-3, 1e-2, 1e-1, 1.0)
ESN_RECAL = [("calib",), ("bias",), *[("prior", r) for r in (0.01, 0.1, 1, 10)], *[("pool", a) for a in (1, 3, 10)]]
VOTES = (1, 3, 5)


def run_lda(F):
    """{(scenario, gamma, recal, K): (acc, acc_active)}"""
    res = {}
    for name, train, calib, test in splits():
        Xtr = [take(F, p) for p in train]
        A, y = np.concatenate([a for a, _ in Xtr]), np.concatenate([b for _, b in Xtr])
        Xa, ya = flat(A, y)
        mu_, sd_ = Xa.mean(0), Xa.std(0) + 1e-9
        nz = lambda X: (X - mu_) / sd_
        Xa = nz(Xa)
        At, yt = take(F, test)
        At = nz(At)
        mu0, S0 = lda_stats(Xa, ya)
        recals = LDA_RECAL if calib else [("none",)]
        norms = ("day1", "calib") if calib else ("day1",)
        At_raw = take(F, test)[0]
        if calib:
            Ac_raw, yc = take(F, calib)
        for norm in norms:
          if calib:
            if norm == "calib":
                cf = Ac_raw.reshape(-1, Ac_raw.shape[-1])
                cmu, csd = cf.mean(0), cf.std(0) + 1e-9
                # map the new day into the training feature scale: z-score with calibration statistics
                nzc = lambda X: (X - cmu) / csd
                At = nzc(At_raw)
                Xc, ycf = flat(nzc(Ac_raw), yc)
            else:
                At = nz(At_raw)
                Xc, ycf = flat(nz(Ac_raw), yc)
            muc, Sc = lda_stats(Xc, ycf)
          for g in LDA_GAMMA:
            for rc in recals:
                if rc[0] == "none":
                    m = LDA(mu0, S0, g)
                elif rc[0] == "calib":
                    m = LDA(muc, Sc, g)
                elif rc[0] == "pool":
                    w = np.r_[np.ones(len(ya)), np.full(len(ycf), rc[1] * len(ya) / len(ycf) / 7)]
                    m = LDA(*lda_stats(np.r_[Xa, Xc], np.r_[ya, ycf], w), g)
                else:
                    b = rc[1]
                    m = LDA((1 - b) * mu0 + b * muc, (1 - b) * S0 + b * Sc, g)
                sc = m.scores(At.reshape(-1, At.shape[-1])).reshape(len(yt), NDEC, NG)
                for K in VOTES:
                    res[(name, (g, norm), rc, K)] = acc(sc, yt, K)
    return res


def run_esn(Z):
    """Z (3, 17, 7, NDEC, F) readout features -> {(scenario, ridge, recal, K): (acc, acc_active)}"""
    res = {}
    for name, train, calib, test in splits():
        Xtr = [take(Z, p) for p in train]
        A, y = np.concatenate([a for a, _ in Xtr]), np.concatenate([b for _, b in Xtr])
        Za, ya = flat(A, y)
        Ya = onehot(ya)
        At, yt = take(Z, test)
        Zt = At.reshape(-1, At.shape[-1])
        G = Za.T @ Za
        unit = np.trace(G) / G.shape[0]
        recals = ESN_RECAL if calib else [("none",)]
        if calib:
            Ac, yc = take(Z, calib)
            Zc, ycf = flat(Ac, yc)
            Yc = onehot(ycf)
        for lam in RIDGE:
            W0 = np.linalg.solve(G + lam * unit * np.eye(G.shape[0]), Za.T @ Ya)
            for rc in recals:
                if rc[0] == "none":
                    W = W0
                elif rc[0] == "calib":
                    W = ridge_fit(Zc, Yc, lam)
                elif rc[0] == "pool":
                    # same weighting as the LDA pool: calibration counts alpha x one day-1 trial set
                    wc = rc[1] * len(ya) / len(ycf) / 7
                    Gp = G + wc * Zc.T @ Zc
                    W = np.linalg.solve(Gp + lam * unit * np.eye(G.shape[0]), Za.T @ Ya + wc * Zc.T @ Yc)
                elif rc[0] == "bias":
                    W = W0.copy()
                    W[0] += (Yc - Zc @ W0).mean(0)
                else:
                    # prior strength in equivalent calibration samples, relative to the calibration size
                    W = W0 + np.linalg.solve(Zc.T @ Zc + rc[1] * len(Zc) * unit * np.eye(G.shape[0]), Zc.T @ (Yc - Zc @ W0))
                sc = (Zt @ W).reshape(len(yt), NDEC, NG)
                for K in VOTES:
                    res[(name, lam, rc, K)] = acc(sc, yt, K)
    return res


ABLATION = dict(N=0, leak=0, leak_min=0, inp=0, sr=0)       # readout on [1, u] only: no reservoir
ESN_GRID = [dict(N=1000, leak=lk, leak_min=lk / 30, inp=i, sr=0.5) for lk in (0.1, 0.3) for i in (1.0, 3.0)]


def frame_logwl(X):
    """(…, NS/FRAME, 16) log waveform length per frame"""
    d = np.abs(np.diff(X, axis=-2, prepend=X[..., :1, :]))
    sh = X.shape[:-2] + (NS // FRAME, FRAME, NCH)
    return np.log(d.reshape(sh).sum(-2) + 1e-4)


def esn_inputs(X, kind, norm):
    """(3, 17, 7, frames, nin); kind 'mav' or 'mavwl'; norm 'day1' (all days scaled with day-1 statistics)
    or 'calib' (day 2/3 scaled with that day's trial-1 statistics, a calibration step)"""
    U = frame_logmav(X)
    if kind == "mavwl":
        U = np.concatenate([U, frame_logwl(X)], -1)
    n = U.shape[-1]
    mu, sd = U[0].reshape(-1, n).mean(0), U[0].reshape(-1, n).std(0) + 1e-9
    V = (U - mu) / sd
    if norm == "calib":
        for d in (1, 2):
            c = U[d][:, :1].reshape(-1, n)
            V[d] = (U[d] - c.mean(0)) / (c.std(0) + 1e-9)
    return V.astype(np.float32)


ESN_VARIANTS = [(k, nm) for k in ("mav", "mavwl") for nm in ("day1", "calib")]


def subject_esn(args):
    """ESN part; S0/S1 always use day-1 normalisation, S2 may use calibration normalisation"""
    p, mode, choice = args
    X = load_subject(p)
    grid = ESN_GRID + [ABLATION] if mode == "tune" else [choice["esn"]["cfg"], ABLATION]
    if mode == "tune":
        variants = ESN_VARIANTS
    else:
        k, nm = choice["esn"]["variant"]
        variants = [(k, nm)] + ([(k, "day1")] if nm == "calib" else [])
    ins = {(k, nm): esn_inputs(X, k, nm) for k, nm in variants}
    del X
    out = {}
    for cfg in grid:
        for (k, nm), U in ins.items():
            nin = U.shape[-1]
            esn = make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"], cfg["sr"]) if cfg["N"] else None
            flatU = U.reshape(-1, U.shape[-2], nin)
            S = esn_states(esn, flatU)
            ud = flatU[:, DEC_T // FRAME - 1]
            Z = np.concatenate([np.ones(S.shape[:2] + (1,), np.float32), ud, S], -1)
            Z = Z.reshape(3, NG, NT, NDEC, -1).astype(np.float64)
            r = run_esn(Z)
            if nm == "calib":   # only S2 may use calibration statistics
                r = {key: v for key, v in r.items() if key[0].startswith("S2")}
            out[json.dumps(dict(cfg, inputs=k, norm=nm), sort_keys=True)] = r
    # merge: S0/S1 rows from the day-1-normalised run of the same config and inputs
    for key in list(out):
        c = json.loads(key)
        if c["norm"] == "calib":
            base = json.dumps(dict(c, norm="day1"), sort_keys=True)
            if base in out:
                out[key] = {**{kk: v for kk, v in out[base].items() if not kk[0].startswith("S2")}, **out[key]}
            elif mode != "tune":
                pass
    return p, out


def subject_lda(args):
    p, mode, choice = args
    X = load_subject(p)
    rest = X[0, NG - 1].reshape(-1, NCH)
    rms = np.sqrt((rest ** 2).mean(0))
    out = {}
    cs = (0.25, 0.5, 1.0) if mode == "tune" else sorted({choice["lda_td"]["c"], choice["lda_tdar"]["c"]})
    AR = ar_features(X)
    for c in cs:
        TD = td_features(X, (c * rms).astype(np.float32))
        out[("lda_td", c)] = run_lda(TD)
        out[("lda_tdar", c)] = run_lda(np.concatenate([TD, AR], -1))
    return p, out


def mean_over(subj_results, key_fn):
    return np.mean([key_fn(r) for r in subj_results], 0)


def s2(r, keyrest):
    """primary: mean of S2 day 2 and day 3"""
    return np.mean([r[("S2d2",) + keyrest][0], r[("S2d3",) + keyrest][0]])


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "tune"
    os.makedirs(OUT, exist_ok=True)
    subs = TUNE if mode == "tune" else TEST
    choice = json.load(open(f"{OUT}/choice.json")) if mode == "test" else None
    t0 = time.time()
    workers = int(os.environ.get("WORKERS", "6"))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        lda = dict(ex.map(subject_lda, [(p, mode, choice) for p in subs]))
        print(f"LDA done {time.time()-t0:.0f}s", flush=True)
        esn = dict(ex.map(subject_esn, [(p, mode, choice) for p in subs]))
        print(f"ESN done {time.time()-t0:.0f}s", flush=True)

    def rows(fam_res, fixed=None):
        """fam_res: list over subjects of {(scenario, a, rc, K): (acc, act)}; choose (a, rc, K) by mean S2
        on the tuning subjects; on the test subjects use the fixed tuning choice"""
        keys = {k[1:] for k in fam_res[0] if k[0] == "S2d2"}
        best = fixed if fixed is not None else max(keys, key=lambda k: np.mean([s2(r, k) for r in fam_res]))
        a, rc, K = best
        a0 = (a[0], "day1") if isinstance(a, tuple) else a
        none = (a0, ("none",), K)
        summary = {
            "S0": [r[("S0",) + none] for r in fam_res],
            "S1": [np.mean([r[("S1d2",) + none], r[("S1d3",) + none]], 0) for r in fam_res],
            "S2": [np.mean([r[("S2d2",) + best], r[("S2d3",) + best]], 0) for r in fam_res],
            "S2d2": [r[("S2d2",) + best] for r in fam_res],
            "S2d3": [r[("S2d3",) + best] for r in fam_res],
        }
        return best, summary

    report, choices = {}, {}
    for fam in ("lda_td", "lda_tdar"):
        cands = {}
        for c in sorted({k[1] for k in lda[subs[0]] if k[0] == fam}):
            res = [lda[p][(fam, c)] for p in subs]
            fx = None
            if mode == "test":
                if c != choice[fam]["c"]:
                    continue
                fx = (tuple(choice[fam]["gamma"]), tuple(choice[fam]["recal"]), choice[fam]["K"])
            best, summ = rows(res, fx)
            cands[c] = (np.mean(summ["S2"], 0)[0], best, summ)
        c = max(cands, key=lambda k: cands[k][0])
        _, best, summ = cands[c]
        choices[fam] = {"c": c, "gamma": list(best[0]), "recal": list(best[1]), "K": best[2]}
        report[fam] = summ
    for fam, keyname in (("esn", "esn"), ("readout_u", "readout_u")):
      cands = {}
      want = None
      if mode == "test":
          want = json.dumps(dict(choice[keyname]["cfg"], inputs=choice[keyname]["variant"][0], norm=choice[keyname]["variant"][1]), sort_keys=True)
      for cfg in esn[subs[0]]:
        if (json.loads(cfg)["N"] == 0) != (fam == "readout_u"):
            continue
        if want is not None and cfg != want:
            continue
        res = [esn[p][cfg] for p in subs]
        fx = (choice[keyname]["ridge"], tuple(choice[keyname]["recal"]), choice[keyname]["K"]) if mode == "test" else None
        best, summ = rows(res, fx)
        cands[cfg] = (np.mean(summ["S2"], 0)[0], best, summ)
      cfg = max(cands, key=lambda k: cands[k][0])
      _, best, summ = cands[cfg]
      cj = json.loads(cfg)
      choices[keyname] = {"cfg": {k: cj[k] for k in ("N", "leak", "leak_min", "inp", "sr")}, "variant": [cj["inputs"], cj["norm"]],
                          "ridge": best[0], "recal": list(best[1]), "K": best[2]}
      report[keyname] = summ
      if fam == "esn":
          esn_cands = cands
    if mode == "tune":
        json.dump(choices, open(f"{OUT}/choice.json", "w"), indent=1)
        top = sorted(esn_cands.items(), key=lambda kv: -kv[1][0])[:8]
        print("top ESN configs (tuning S2):")
        for k, v in top:
            print(f"  {v[0]*100:5.1f}%  {k}  {v[1]}")
    else:
        # test: settings fixed from tuning (selection above only sees the single chosen setting per family)
        pass
    json.dump({f: {k: np.array(v).tolist() for k, v in s.items()} for f, s in report.items()} | {"choices": choices},
              open(f"{OUT}/{mode}-results.json", "w"), indent=1)
    print(f"\n{mode} subjects {subs[0]}-{subs[-1]}  (accuracy %, mean over subjects; active-only in brackets)")
    print(f"{'model':<10}{'S0 within':>16}{'S1 no recal':>16}{'S2 recal':>16}{'S2 day2':>10}{'S2 day3':>10}")
    for f in ("lda_td", "lda_tdar", "readout_u", "esn"):
        s = report[f]
        m = {k: np.mean(v, 0) * 100 for k, v in s.items()}
        print(f"{f:<10}" + "".join(f"{m[k][0]:8.1f} ({m[k][1]:4.1f})" for k in ("S0", "S1", "S2")) +
              f"{m['S2d2'][0]:10.1f}{m['S2d3'][0]:10.1f}")
    print("choices:", json.dumps(choices))
    if mode == "test":
        from scipy.stats import wilcoxon
        e = np.array(report["esn"]["S2"])[:, 0]
        for f in ("lda_td", "lda_tdar"):
            l = np.array(report[f]["S2"])[:, 0]
            print(f"ESN - {f}: {np.mean(e - l)*100:+.2f} pp, wins {np.sum(e > l)}/{len(e)}, Wilcoxon p = {wilcoxon(e, l).pvalue:.2g}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Hyser 1DOF finger force, cross-day. Protocol: protocols/hyser.md ("Hyser finger force").
Envelope regression and Wiener filter (lagged envelopes) vs the locked GRABMyo reservoir; ridge readouts.

    cd <repo root>
    CH=16 WORKERS=4 uvx --with numpy --with scipy python -I hyser/force.py dev
    CH=16 WORKERS=4 uvx --with numpy --with scipy python -I hyser/force.py test
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as H  # noqa: E402  (reads CH; loader helpers, layouts, emg_amputee as H.A)

A, E = H.A, H.E
DATA = os.path.join(H.ROOT, "data", "hyser", "1dof_dataset")
CTRL = os.environ.get("CTRL") == "1"              # fairness control: adds the reservoir without recurrence
OUT = os.path.join(H.ROOT, "results", "hyser", f"force_ch{H.CH}" + ("_ctrl" if CTRL else ""))
FS, FR = 2048, 20                     # 10 ms frames (20 samples)
STEP, WIN = 5, 20                     # decision every 5 frames (~49 ms), 200 ms envelope window
NTR = 51200 // FR                     # frames per 25 s trial
SCENS = [("D2c", [(0, {1, 2, 3})], (1, {1}), (1, {2, 3})),
         ("D2n", [(0, {1, 2, 3})], None, (1, {2, 3})),
         ("W", [(0, {1, 2})], None, (0, {3}))]
PRIMARY = "D2c"
LAMS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # extended down after run 2 (baselines at grid edge)
RECALS = [("calib",), *[("pool", a) for a in (1, 3, 10, 30)]]
TAUS = (0, 100, 250)                  # output smoother time constants, ms


def read_force(base):
    lines = open(base + ".hea").read().splitlines()
    nsig, n = int(lines[0].split()[1]), int(lines[0].split()[3])
    g = [ln.split()[2].split("/")[0] for ln in lines[1:1 + nsig]]
    gain = np.array([float(v.split("(")[0]) for v in g])
    zero = np.array([float(v.split("(")[1].rstrip(")")) if "(" in v else 0.0 for v in g])
    return (np.fromfile(base + ".dat", "<i2").reshape(n, nsig) - zero) / gain


def day(s, k):
    """stream for one day: x (T, ch) filtered, per-frame trial id; trials [(finger, rep, force at decision frames)]"""
    d = os.path.join(DATA, f"subject{s:02d}_session{k + 1}")
    sos = signal.butter(4, [20, 450], btype="band", fs=FS, output="sos")
    nb, na = signal.iirnotch(50, 30, fs=FS)
    trials = [(f, r) for f in range(1, 6) for r in (1, 2, 3)]
    rng = np.random.default_rng(1000 * s + 17 * k + 3)
    first = [t for t in trials if k == 1 and t[1] == 1]
    rest = [t for t in trials if t not in first]
    order = [first[i] for i in rng.permutation(len(first))] + [rest[i] for i in rng.permutation(len(rest))]
    xs, info = [], []
    for f, r in order:
        x, _ = H.read_record(os.path.join(d, f"1dof_preprocess_finger{f}_sample{r}"))
        x = signal.lfilter(nb, na, signal.sosfilt(sos, x, axis=0), axis=0)[:NTR * FR]
        F = read_force(os.path.join(d, f"1dof_force_finger{f}_sample{r}"))
        t = (np.arange(NTR) + 1) * FR / FS                      # end time of each frame, s
        Ff = np.stack([np.interp(t, np.arange(len(F)) / 100.0, F[:, j]) for j in range(5)], 1)
        xs.append(x.astype(np.float32))
        info.append((f, r, Ff))
    return np.concatenate(xs), info


def build(s):
    S = {}
    for k in (0, 1):
        x, info = day(s, k)
        n = len(info)
        dec = np.concatenate([i * NTR + np.arange(WIN - 1, NTR, STEP) for i in range(n)])     # frame index
        trial = dec // NTR
        F = np.concatenate([info[i][2][np.arange(WIN - 1, NTR, STEP)] for i in range(n)])
        S[k] = dict(x=x, dec=dec, trial=trial, finger=np.array([info[i][0] for i in trial]),
                    rep=np.array([info[i][1] for i in trial]), F=F)
    return S


def sel(S, k, reps):
    return np.flatnonzero(np.isin(S[k]["rep"], list(reps)))


def smooth(P, trial, tau):
    """causal exponential smoother per trial; frames are 10 ms, decisions every STEP frames"""
    if tau == 0:
        return P
    a = 1 - np.exp(-STEP * 10.0 / tau)
    out = np.empty_like(P)
    for i in range(len(P)):
        out[i] = P[i] if i == 0 or trial[i] != trial[i - 1] else (1 - a) * out[i - 1] + a * P[i]
    return out


def r2_task(P, S, k, idx):
    """mean over test trials of R^2 of the task finger's force"""
    m = S[k]
    vals = []
    for tr in np.unique(m["trial"][idx]):
        ii = idx[m["trial"][idx] == tr]
        j = m["finger"][ii[0]] - 1
        y, p = m["Y"][ii, j], P[ii, j]                       # z-scored target, the space P is in
        vals.append(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    return float(np.mean(vals))


def ridge_family(S, Z, Y, scens, has_calnorm):
    """Z[k] (ndec, f) features (already normalized); Y[k] targets. Returns {(scen, lam, recal, tau): R2}"""
    res = {}
    for name, trn, cal, (ts, treps) in scens:
        if has_calnorm and not cal:
            continue
        Za = np.concatenate([Z[k][sel(S, k, r)] for k, r in trn])
        Ya = np.concatenate([Y[k][sel(S, k, r)] for k, r in trn])
        G, B = Za.T @ Za, Za.T @ Ya
        unit = np.trace(G) / len(G)
        idx = sel(S, ts, treps)
        if cal:
            ci = sel(S, *cal)
            Zc, Yc = Z[cal[0]][ci], Y[cal[0]][ci]
            per_trial = len(Za) / sum(15 if len(r) == 3 else 5 * len(r) for _, r in trn)
        for lam in LAMS:
            I = lam * unit * np.eye(len(G))
            Ws = {("none",): np.linalg.solve(G + I, B)} if not cal else {}
            if cal:
                for rc in RECALS:
                    if rc[0] == "calib":
                        Gc = Zc.T @ Zc
                        Ws[rc] = np.linalg.solve(Gc + lam * np.trace(Gc) / len(Gc) * np.eye(len(Gc)), Zc.T @ Yc)
                    else:
                        w = rc[1] * per_trial * 5 / len(Zc)             # calibration counts alpha x its 5 trials
                        Ws[rc] = np.linalg.solve(G + w * Zc.T @ Zc + I, B + w * Zc.T @ Yc)
            for rc, W in Ws.items():
                P = Z[ts] @ W
                for tau in TAUS:
                    res[(name, lam, rc, tau)] = r2_task(smooth(P, S[ts]["trial"], tau), S, ts, idx)
    return res


def envelope(S, k):
    """causal 200 ms MAV per channel at every frame"""
    x = S[k]["x"]
    mav = np.abs(x[:len(x) // FR * FR]).reshape(-1, FR, x.shape[1]).mean(1)
    c = np.concatenate([np.zeros((1, mav.shape[1])), np.cumsum(mav, 0)])
    lo = np.maximum(np.arange(len(mav)) + 1 - WIN, 0)
    return (c[np.arange(len(mav)) + 1] - c[lo]) / WIN


def normed(feat, S, k, norm, ref):
    if norm == "calib" and k == 1:
        ci = S[1]["dec"][sel(S, 1, {1})]
        return (feat - feat[ci].mean(0)) / (feat[ci].std(0) + 1e-9)
    return (feat - ref[0]) / ref[1]


def subject(s):
    S = build(s)
    tr0 = S[0]["dec"][sel(S, 0, {1, 2, 3})]
    fmu, fsd = S[0]["F"][sel(S, 0, {1, 2, 3})].mean(0), S[0]["F"][sel(S, 0, {1, 2, 3})].std(0) + 1e-9
    Y = {k: (S[k]["F"] - fmu) / fsd for k in S}
    for k in S:
        S[k]["Y"] = Y[k]
    out = {}
    env = {k: envelope(S, k) for k in S}
    for lg in (False, True):
        e = {k: np.log(v + 1e-6) if lg else v for k, v in env.items()}
        ref = (e[0][tr0].mean(0), e[0][tr0].std(0) + 1e-9)
        for norm in ("day1", "calib"):
            en = {k: normed(e[k], S, k, norm, ref) for k in S}
            Z = {k: np.c_[np.ones(len(S[k]["dec"])), en[k][S[k]["dec"]]] for k in S}
            out[("env", (lg, norm))] = ridge_family(S, Z, Y, SCENS, norm == "calib")
            for nl in (5, 9):
                lags = np.round(np.linspace(0, 40, nl)).astype(int)              # 0-400 ms
                Z = {k: np.c_[np.ones(len(S[k]["dec"])), *[en[k][np.maximum(S[k]["dec"] - L, 0)] for L in lags]] for k in S}
                out[("wiener", (lg, nl, norm))] = ridge_family(S, Z, Y, SCENS, norm == "calib")
                if CTRL:               # the Wiener filter's lagged inputs + 1000 random tanh features of them (no dynamics)
                    cfg = A.LOCK["cfg"]
                    nin_w = Z[0].shape[1] - 1
                    _, Win, b, _ = E.make_esn(cfg["N"], nin_w, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin_w), cfg["sr"])
                    Zr = {k: np.c_[z, np.tanh(z[:, 1:] @ Win.T + b)] for k, z in Z.items()}
                    out[("wiener_rf", (lg, nl, norm))] = ridge_family(S, Zr, Y, SCENS, norm == "calib")
    del env
    U = {k: A.frames(S[k]["x"], FR) for k in S}
    nin = U[0].shape[1]
    cfg = A.LOCK["cfg"]
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    ref = (U[0][tr0].mean(0), U[0][tr0].std(0) + 1e-9)
    for norm in ("day1", "calib"):
        Un = {k: normed(U[k], S, k, norm, ref).astype(np.float32) for k in S}
        X = dict(zip((0, 1), A.esn_run(esn, [Un[0], Un[1]], [S[0]["dec"], S[1]["dec"]])))
        Z = {k: np.c_[np.ones(len(S[k]["dec"])), Un[k][S[k]["dec"]], X[k]].astype(np.float64) for k in S}
        out[("esn", norm)] = ridge_family(S, Z, Y, SCENS, norm == "calib")
        out[("readout_u", norm)] = ridge_family(S, {k: z[:, :1 + nin] for k, z in Z.items()}, Y, SCENS, norm == "calib")
        if CTRL:                       # same input weights and biases, no recurrence, no leak: a static random expansion
            W0, Win, b, a = esn
            X = dict(zip((0, 1), A.esn_run((np.zeros_like(W0), Win, b, np.ones_like(a)), [Un[0], Un[1]], [S[0]["dec"], S[1]["dec"]])))
            Z = {k: np.c_[np.ones(len(S[k]["dec"])), Un[k][S[k]["dec"]], X[k]].astype(np.float64) for k in S}
            out[("static", norm)] = ridge_family(S, Z, Y, SCENS, norm == "calib")
    return s, out


def main():
    mode = sys.argv[1]
    subs = H.DEV if mode == "dev" else H.TEST
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = {}
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "4"))) as ex:
        for s, r in ex.map(subject, subs):
            res[s] = r
            print(f"  subject {s} done ({time.time() - t0:.0f} s)", flush=True)
    fams = ["env", "wiener", "esn", "readout_u"] + (["static", "wiener_rf"] if CTRL else [])
    path = os.path.join(OUT, "locked.json")
    choice = json.load(open(path)) if mode == "test" else {}
    rep = {}
    tl = lambda v: tuple(tl(u) for u in v) if isinstance(v, list) else v
    for sc in [x[0] for x in SCENS]:
        for fam in fams:
            cands = {(var,) + key[1:] for (f, var), r in res[subs[0]].items() if f == fam for key in r if key[0] == sc}
            score = lambda c, s: res[s][(fam, c[0])][(sc, *c[1:])]
            if mode == "dev":
                best = max(cands, key=lambda c: np.mean([score(c, s) for s in subs]))
                choice[f"{sc}|{fam}"] = json.loads(json.dumps(best))
            else:
                best = tl(choice[f"{sc}|{fam}"])
            rep[(sc, fam)] = np.array([score(best, s) for s in subs])
    if mode == "dev":
        devm = {f: float(rep[(PRIMARY, f)].mean()) for f in ("env", "wiener")}
        choice["comparator"] = max(devm, key=devm.get)
        json.dump(choice, open(path, "w"), indent=1)
    json.dump({f"{a}|{f}": v.tolist() for (a, f), v in rep.items()} | {"subjects": subs, "choice": choice},
              open(os.path.join(OUT, f"{mode}.json"), "w"), indent=1, default=str)
    from scipy.stats import wilcoxon
    print(f"\nforce {mode}, {H.CH} electrodes: task-finger R2, mean over subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s)")
    for sc in [x[0] for x in SCENS]:
        print(f"  {sc:4s} " + "  ".join(f"{f} {rep[(sc, f)].mean():.3f}" for f in fams))
    for sc in [x[0] for x in SCENS]:
        e = rep[(sc, "esn")]
        for f in [x for x in fams if x != "esn"]:
            d = e - rep[(sc, f)]
            try:
                pv = wilcoxon(d).pvalue
            except ValueError:
                pv = float("nan")
            print(f"  {sc:4s} ESN - {f}: {d.mean():+.3f}, ESN better for {int((d > 0).sum())}/{len(d)}, Wilcoxon p = {pv:.2g}")
    print("  comparator (from dev):", choice["comparator"])
    print("choice:", json.dumps(choice, default=str))


if __name__ == "__main__":
    main()

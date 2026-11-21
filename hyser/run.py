#!/usr/bin/env python3
"""
Hyser HD-EMG (PhysioNet hd-semg 2.0.0), cross-day gestures. Protocol: protocols/hyser.md.
Reuses scripts/emg_amputee.py unchanged (filters, streams, features, LDA / ridge families,
locked GRABMyo reservoir); only the loader, the scenarios and the TD threshold source are new.

    cd <repo root>
    WORKERS=3 uvx --with numpy --with scipy python -I hyser/run.py dev     (subjects 1-6: tune, lock)
    WORKERS=3 uvx --with numpy --with scipy python -I hyser/run.py test    (subjects 7-20, once)
    CH=8|16|32|16a|16b|8a|8b ...                                                                 (exploratory sweep, own dev lock)
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)                                    # emg_amputee reads results/emg/stream-choice.json
import emg_amputee as A  # noqa: E402

E = A.E
DATA = os.path.join(ROOT, "data", "hyser", "pr_dataset")
CH = os.environ.get("CH", "64")                 # electrode layout; 64 is the registered study
CTRLV = os.environ.get("CTRL", "")              # "1": static / td_rf / lag_rf;  "2": tdlag / tdlag_rf
CTRL = CTRLV == "1"
OUT = os.path.join(ROOT, "results", "hyser", ("out" if CH == "64" else f"out_ch{CH}") + {"1": "_ctrl", "2": "_ctrl2"}.get(CTRLV, ""))
DEV, TEST = list(range(1, 7)), list(range(7, 21))
# (rows, columns) kept on each of the four 8x8 arrays
LAYOUT = {"64": ({1, 3, 5, 7}, {1, 3, 5, 7}), "32": ({2, 6}, {1, 3, 5, 7}), "16": ({2, 6}, {2, 6}), "8": ({4}, {2, 6}),
          # confirmation layouts (registered 2026-11-21), no electrode shared with the sweep's layout of the same count
          "16a": ({4, 8}, {4, 8}), "16b": ({1, 5}, {3, 7}), "8a": ({7}, {3, 7}), "8b": ({2}, {4, 8})}
ROWS, COLS = LAYOUT[CH]
SCENS = [("D2c", [(0, {1, 2})], (1, {1}), (1, {2})),
         ("D2n", [(0, {1, 2})], None, (1, {2})),
         ("W", [(0, {1})], None, (0, {2}))]
PRIMARY = "D2c"


def read_record(base):
    lines = open(base + ".hea").read().splitlines()
    nsig, n = int(lines[0].split()[1]), int(lines[0].split()[3])
    gain, zero, names = [], [], []
    for ln in lines[1:1 + nsig]:
        p = ln.split()
        g = p[2].split("/")[0]
        gain.append(float(g.split("(")[0]))
        zero.append(float(g.split("(")[1].rstrip(")")) if "(" in g else 0.0)
        names.append(p[-1])
    d = np.fromfile(base + ".dat", "<i2").reshape(n, nsig)
    keep = [i for i, nm in enumerate(names)
            if int(nm.split("-")[1]) in ROWS and int(nm.split("-")[2]) in COLS]
    x = (d[:, keep] - np.array(zero)[keep]) / np.array(gain)[keep]
    return x, [names[i] for i in keep]


class HYSER(A.DS):
    name, fs, mains, natural = "hyser", 2048, 50, False
    first_reps = {1: {1}}                         # day 2: the calibration repetition opens the stream

    def load(self, s):
        sess, ref = {}, None
        for k in (0, 1):
            d = os.path.join(DATA, f"subject{s:02d}_session{k + 1}")
            lab = [int(v) for v in open(os.path.join(d, "label_maintenance.txt")).read().strip().split(",")]
            seen, units = {}, []
            for i, g in enumerate(lab, 1):
                x, names = read_record(os.path.join(d, f"maintenance_preprocess_sample{i}"))
                ref = ref or names
                assert names == ref, (s, k, i)
                seen[g] = seen.get(g, 0) + 1
                units.append((x, np.full(len(x), g - 1), seen[g]))
            sess[k] = units
        return sess, 34


A.DATASETS["hyser"] = HYSER


def subject(p):
    ds = HYSER()
    S, ncls = A.build(ds, p)
    out = {}
    m0 = S[0]
    tr0 = A.sel(S, 0, {1, 2})
    # TD threshold: no rest class, so the quietest 10% of day-1 training windows, per channel
    rmsr = np.percentile(A.rms(m0["x"], m0["dec"][tr0], m0["WN"]), 10, axis=0) + 1e-12
    ARf = {k: A.ar(v["x"].astype(np.float64), v["dec"], v["WN"]) for k, v in S.items()}
    for c in (0.25, 0.5, 1.0):
        TD = {k: A.td(v["x"].astype(np.float64), v["dec"], v["WN"], c * rmsr) for k, v in S.items()}
        out[("lda_td", c)] = A.lda_family(S, TD, ncls, SCENS)
        out[("lda_tdar", c)] = A.lda_family(S, {k: np.c_[TD[k], ARf[k]] for k in S}, ncls, SCENS)
        del TD
    del ARf
    U = {k: A.frames(v["x"], v["FR"]) for k, v in S.items()}
    nin = U[0].shape[1]
    cfg = A.LOCK["cfg"]
    esn = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    Utr = U[0][(m0["dec"][tr0] // m0["FR"]) - 1]
    mu, sd = Utr.mean(0), Utr.std(0) + 1e-9
    for norm in ("day1", "calib"):
        Un = {}
        for k, u in U.items():
            if norm == "calib" and ds.first_reps.get(k):
                ci = A.sel(S, k, ds.first_reps[k])
                fr = (S[k]["dec"][ci] // S[k]["FR"]) - 1
                Un[k] = ((u - u[fr].mean(0)) / (u[fr].std(0) + 1e-9)).astype(np.float32)
            else:
                Un[k] = ((u - mu) / sd).astype(np.float32)
        keys = sorted(Un)
        frs = [(S[k]["dec"] // S[k]["FR"]) - 1 for k in keys]
        X = dict(zip(keys, A.esn_run(esn, [Un[k] for k in keys], frs)))
        Z = {k: np.c_[np.ones(len(fr)), Un[k][fr], X[k]].astype(np.float64) for k, fr in zip(keys, frs)}
        # calibration-period normalisation only where calibration exists (as for LDA)
        scens = SCENS if norm == "day1" else [s for s in SCENS if s[2]]
        out[("esn", norm)] = A.ridge_family(S, Z, ncls, scens, A.ESN_RECAL, A.RIDGE)
        out[("readout_u", norm)] = A.ridge_family(S, {k: z[:, :1 + nin] for k, z in Z.items()}, ncls, scens, A.ESN_RECAL, A.RIDGE)
        if CTRL:
            W0, Win, b, a = esn
            # static: the reservoir's input weights, no recurrence, no leak (current 10 ms frame only)
            Xs = dict(zip(keys, A.esn_run((np.zeros_like(W0), Win, b, np.ones_like(a)), [Un[k] for k in keys], frs)))
            out[("static", norm)] = A.ridge_family(S, {k: np.c_[np.ones(len(fr)), Un[k][fr], Xs[k]].astype(np.float64)
                                                         for k, fr in zip(keys, frs)}, ncls, scens, A.ESN_RECAL, A.RIDGE)
            # lag_rf: the reservoir's frame inputs at lags 0-400 ms (9 lags) + 1000 random tanh features of them
            lagged = {k: np.concatenate([Un[k][np.maximum(fr - L, 0)] for L in range(0, 41, 5)], 1) for k, fr in zip(keys, frs)}
            out[("lag_rf", norm)] = A.ridge_family(S, rf(lagged), ncls, scens, A.ESN_RECAL, A.RIDGE)
            # td_rf: LDA's Hudgins TD window features (c = 0.25) + 1000 random tanh features of them
            td = {k: A.td(v["x"].astype(np.float64), v["dec"], v["WN"], 0.25 * rmsr) for k, v in S.items()}
            if norm == "calib":
                ci = A.sel(S, 1, {1})
                td = {0: (td[0] - td[0][tr0].mean(0)) / (td[0][tr0].std(0) + 1e-9), 1: (td[1] - td[1][ci].mean(0)) / (td[1][ci].std(0) + 1e-9)}
            else:
                tm, ts_ = td[0][tr0].mean(0), td[0][tr0].std(0) + 1e-9
                td = {k: (v - tm) / ts_ for k, v in td.items()}
            out[("td_rf", norm)] = A.ridge_family(S, rf(td), ncls, scens, A.ESN_RECAL, A.RIDGE)
        if CTRLV == "2":
            # TD window features (200 ms, c = 0.25) at lags of 0, 100, 200, 300, 400 ms (every 2nd decision):
            # tdlag = linear ridge on them (a Wiener-style classifier); tdlag_rf = + 1000 random tanh features
            td = {k: A.td(v["x"].astype(np.float64), v["dec"], v["WN"], 0.25 * rmsr) for k, v in S.items()}
            if norm == "calib":
                ci = A.sel(S, 1, {1})
                td = {0: (td[0] - td[0][tr0].mean(0)) / (td[0][tr0].std(0) + 1e-9), 1: (td[1] - td[1][ci].mean(0)) / (td[1][ci].std(0) + 1e-9)}
            else:
                tm, ts_ = td[0][tr0].mean(0), td[0][tr0].std(0) + 1e-9
                td = {k: (v - tm) / ts_ for k, v in td.items()}
            lag = {k: np.concatenate([v[np.maximum(np.arange(len(v)) - L, 0)] for L in (0, 2, 4, 6, 8)], 1) for k, v in td.items()}
            out[("tdlag", norm)] = A.ridge_family(S, {k: np.c_[np.ones(len(v)), v] for k, v in lag.items()}, ncls, scens, A.ESN_RECAL, A.RIDGE)
            out[("tdlag_rf", norm)] = A.ridge_family(S, rf(lag), ncls, scens, A.ESN_RECAL, A.RIDGE)
    return p, out


def rf(F):
    """[1, f, tanh(f Win' + b)] with the reservoir's input scaling rule (locked GRABMyo structure)"""
    cfg = A.LOCK["cfg"]
    nin = next(iter(F.values())).shape[1]
    _, Win, b, _ = E.make_esn(cfg["N"], nin, cfg["leak"], cfg["leak_min"], cfg["inp"] * np.sqrt(32 / nin), cfg["sr"])
    return {k: np.c_[np.ones(len(f)), f, np.tanh(f.astype(np.float32) @ Win.T + b)].astype(np.float64) for k, f in F.items()}


def main():
    mode = sys.argv[1]
    subs = DEV if mode == "dev" else TEST
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "3"))) as ex:
        res = {}
        for p, r in ex.map(subject, subs):
            res[p] = r
            print(f"  subject {p} done ({time.time() - t0:.0f} s)", flush=True)
    fams = sorted({k[0] for k in res[subs[0]]})
    path = os.path.join(OUT, "locked.json")
    choice = json.load(open(path)) if mode == "test" else {}
    report = {}
    for sc in [s[0] for s in SCENS]:
        for fam in fams:
            cands = {(var,) + key[1:] for (f, var), r in res[subs[0]].items() if f == fam for key in r if key[0] == sc}
            score = lambda c, s: res[s][(fam, c[0])][(sc, *c[1:])]
            if mode == "dev":
                best = max(cands, key=lambda c: np.mean([score(c, s) for s in subs]))
                choice[f"{sc}|{fam}"] = json.loads(json.dumps(best))
            else:
                b = choice[f"{sc}|{fam}"]
                best = tuple(tuple(v) if isinstance(v, list) else v for v in b)
            report[(sc, fam)] = [score(best, s) for s in subs]
    if mode == "dev":
        json.dump(choice, open(path, "w"), indent=1)
    json.dump({f"{a}|{f}": v for (a, f), v in report.items()} | {"subjects": subs, "choice": choice},
              open(os.path.join(OUT, f"{mode}.json"), "w"), indent=1, default=str)
    print(f"\nhyser {mode}: accuracy %, mean over subjects {subs[0]}-{subs[-1]} ({time.time() - t0:.0f} s)")
    for sc in [s[0] for s in SCENS]:
        print(f"  {sc:4s} " + "  ".join(f"{f} {np.mean(report[(sc, f)]) * 100:5.1f}" for f in fams))
    from scipy.stats import wilcoxon
    for sc in [s[0] for s in SCENS]:
        e = np.array(report[(sc, "esn")])
        for f in fams:
            if f == "esn":
                continue
            l = np.array(report[(sc, f)])
            try:
                pv = wilcoxon(e, l).pvalue
            except ValueError:
                pv = float("nan")
            print(f"  {sc:4s} ESN - {f}: {np.mean(e - l) * 100:+.2f} pts, ESN better for {int(np.sum(e > l))}/{len(e)}, Wilcoxon p = {pv:.2g}")
    print("  per subject (D2c) ESN:", np.round(np.array(report[(PRIMARY, "esn")]) * 100, 1).tolist())
    print("choice:", json.dumps(choice, default=str))


if __name__ == "__main__":
    main()

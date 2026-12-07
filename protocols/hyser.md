# Hyser protocols and results log: gestures, electrode sweep, confirmation, controls, force, onset timing

Verbatim extract (spelling normalized to US English) from the working log kept during the study. Each protocol section was written
before the run it describes, and results were appended afterward. The log was not registered
externally, so its timing cannot be independently verified.

Path names in the log refer to the original working tree:

| In the log | In this repository |
|---|---|
| `hyser/run.py`, `hyser/force.py`, `hyser/onset.py` | `hyser/` |
| `hyser/out*/`, `hyser/force_ch*/`, `hyser/*.log` | `results/hyser/` |
| `research/scripts/emg_amputee.py` | `scripts/emg_amputee.py` |
| `build/emg/stream-choice.json` | `results/emg/stream-choice.json` |
| `data/hyser` | `data/hyser` |

---

## Hyser HD-EMG, cross-day gestures (PhysioNet hd-semg 2.0.0, ODC-By 1.0): protocol (2026-11-20), written before any data was read

**Why:** the direct test of the explanation the BCI loss suggested: *the reservoir helps when the
incumbent compresses each window into summary features* (LDA on TD/TD+AR). This is the EMG
setting that already won (GRABMyo, DB3, TMR, DELTA), on a new dataset with a real day-2 session.

**Data:** 20 subjects, 2 sessions on different days, pattern-recognition subset, **hold-phase
("maintenance") trials only**: 34 gestures × 2 repetitions per session, 4 s each, starting
relaxed. Preprocessed signals (10–500 Hz, 50 Hz notches), 2048 Hz. **Channels:** every other row
and column of each of the four 8×8 arrays (rows/columns 1, 3, 5, 7), giving **64 channels**. That's
closer to a socket's electrode count, and LDA's covariance stays well conditioned. Classes:
34 gestures, no rest class (chance 2.9%).

**Pipeline: unchanged from `research/scripts/emg_amputee.py`.** The same filters, 10 ms frames,
50 ms decisions, 200 ms windows, and first 200 ms of each trial unscored. Trials of a session are
joined into one continuous stream in a fixed random order (the DELTA setup); on day 2 the
calibration repetition comes first. The reservoir structure is **locked from GRABMyo**
(`build/emg/stream-choice.json`: N 1000, leak 0.3, leak_min 0.01, inp 1.0, sr 0.5, inputs scaled
by sqrt(32/nin)). Incumbents: shrinkage LDA on Hudgins TD and on TD+AR4, plus a ridge readout
on the inputs alone (`readout_u`). Every family has the same recalibration menu as before (calib
only, pooled at α, adaptive / bias / prior), normalization (day 1 or calibration), ridge or γ, and
vote length (1, 3, 5).
*One forced change:* the TD zero-crossing threshold was set from the rest class, which Hyser
doesn't have. It's now set from the **quietest 10% of 200 ms windows per channel** in the
day-1 training data, times c (the same c grid).

**Scenarios:**

- **D2c (primary):** train on day 1 (both repetitions), calibrate on day 2 repetition 1 (34
  trials, about 2.3 min), test on day 2 repetition 2.
- D2n: the same without calibration.
- W: within day 1, train on repetition 1 and test on repetition 2.

**Split:** subjects 1–6 are dev (every choice tuned per scenario and family), and subjects 7–20
are test (14), scored once with the locked choices.

**Bar (D2c):** against the stronger of the two LDA families on dev, with both reported. Mean
gain ≥ +3 pts, reservoir better for ≥ 10/14 subjects, and Wilcoxon p < 0.05.
**Dev (subjects 1–6, before test), locked:** D2c: reservoir 93.5% vs LDA-TD 93.6% (the stronger LDA
family on dev, so it's the bar's comparator) vs TD+AR 93.4%. That's parity, near ceiling: 64 HD
channels give LDA a lot of spatial information. D2n: 28.2 vs 24.7 (all models collapse across days without
calibration). W: 91.4 vs 91.9. The test is still run once, as registered.

**Hyser result (2026-11-20), confirmatory: bar not met, though the direction is consistent.** Test subjects 7–20,
locked choices. **D2c: reservoir 90.8% vs LDA-TD 89.3% (+1.5 pts, better for 11/14, Wilcoxon
p = 0.13)**, the registered comparator. Against LDA-TD+AR, 88.0%: +2.9 pts, 11/14, p = 0.0023 (just
under the +3 bar, and not the registered comparator). D2n: 45.7 vs 42.6 (+3.1, 9/14, p = 0.54).
W (same day): 88.7 vs 88.6, parity. The ridge readout on the inputs alone gets 78.7%, so the
reservoir's state is worth +12 pts over its own inputs. Reading: the cross-day edge seen on
low-density EMG shows up in the same direction but shrinks with 64 HD channels, where LDA's
spatial features are already near ceiling. Not a confirmed win.

**Hyser electrode-count sweep (2026-11-21), exploratory, not registered; test subjects re-used.**
Question: does the cross-day edge grow as electrodes get sparser (a socket has 8–16)? The same
pipeline and scenarios, with fewer electrodes per 8×8 array: 32 = rows {2, 6} × columns {1, 3, 5, 7};
16 = {2, 6} × {2, 6}; 8 = row 4 × columns {2, 6}. Layouts were fixed before running. For each count,
choices are tuned on subjects 1–6 and scored on 7–20, as in the main study.
**Sweep result (exploratory).** D2c, test subjects 7–20, reservoir vs LDA-TD, each count tuned on 1–6:

| Electrodes | Reservoir | LDA-TD | Edge | Better | Wilcoxon p |
|---|---|---|---|---|---|
| 64 | 90.8 | 89.3 | +1.5 | 11/14 | 0.13 |
| 32 | 89.0 | 87.3 | +1.7 | 12/14 | 0.042 |
| 16 | 87.7 | 82.7 | **+5.1** | **14/14** | 0.00012 |
| 8 | 82.9 | 76.3 | **+6.6** | **14/14** | 0.00012 |

The edge grows as electrodes get sparser: the reservoir with 16 electrodes nearly matches LDA with
32. Same-day (W) edges are smaller (+0.3, +1.2, +2.2 at 32/16/8); no-calibration (D2n) is mixed
(−2.7, +1.3, +2.7). Dev already showed the same ordering (+0.4, +3.0, +4.4). Plot: `hyser/sweep.png`.
Caveat: test subjects re-used and layouts are one choice per count. A confirmatory version would
pre-register 8 and 16 electrodes on a fresh dataset, or use other fixed layouts here.

## Hyser sparse-electrode confirmation: pre-registration (2026-11-21), before running

**Claim under test (from the exploratory sweep):** with socket-like electrode counts, the
reservoir beats LDA on day 2 after calibration. **Honest limit:** the same dataset and the same
test subjects (7–20) as the sweep. What's new: **4 new electrode layouts**, none sharing an
electrode with the sweep's layout of the same count, fixed now:

- 16a = rows {4, 8} × columns {4, 8}; 16b = rows {1, 5} × columns {3, 7} (16 electrodes, 4 per array)
- 8a = row 7 × columns {3, 7}; 8b = row 2 × columns {4, 8} (8 electrodes, 2 per array)

**Protocol:** unchanged (`hyser/run.py`, scenario D2c, each layout tuned on subjects 1–6, scored
once on 7–20). **Comparator:** the stronger LDA family on dev for that layout.
**Bar, per layout:** mean edge ≥ +3 pts, reservoir better for ≥ 10/14, Wilcoxon p < 0.05.
**Confirmed only if all 4 layouts pass.** Each layout is reported whether or not it passes.

**Confirmation result (2026-11-21): all 4 layouts pass; confirmed, within the limit stated above.**
D2c, test subjects 7–20, against the stronger LDA family on dev:

| Layout | Comparator | Reservoir | LDA | Edge | Better | Wilcoxon p |
|---|---|---|---|---|---|---|
| 16a | TD+AR | 86.0 | 80.9 | +5.1 | 14/14 | 0.00012 |
| 16b | TD+AR | 86.4 | 82.0 | +4.5 | 13/14 | 0.00037 |
| 8a | TD+AR | 79.8 | 74.8 | +5.0 | 13/14 | 0.00024 |
| 8b | TD | 81.7 | 75.2 | +6.5 | 13/14 | 0.00037 |

With the sweep's layouts (16: +5.1, 8: +6.6), six layouts at 8–16 electrodes all give the reservoir
+4.5 to +6.6 pts on day 2 after about 2 min of calibration. At 32–64 electrodes the edge is about +1.5.

## Hyser finger force (1DOF subset): protocol (2026-11-21), written before any force data was read

**Question:** does the sparse-electrode, cross-day edge carry over from picking a gesture to
*proportional control* (continuous finger force), the next thing a prosthesis needs? It's also a
direct test of the explanation: the standard method summarizes windows (amplitude envelope →
linear regression), but a **Wiener filter on lagged envelopes is included too**, since that baseline
beat the reservoir in the BCI study.

**Data:** 20 subjects × 2 days, 1DOF subset: per day, 5 fingers × 3 trials of 25 s, each tracking
a force target with one finger. EMG preprocessed, 2048 Hz. Forces for all 5 fingers at 100 Hz.
**Electrodes: 16 (primary; the sweep's layout rows {2, 6} × columns {2, 6})**, and 64 (secondary;
rows/columns {1, 3, 5, 7}).

**Stream:** per day, the 15 trials are joined in a fixed random order (on day 2 the calibration trials
come first), with the same filters, 10 ms frames and 50 ms decisions as the gesture pipeline. The
target at each decision is the 5 finger forces at that instant, z-scored per finger by day-1 statistics
(or by calibration statistics, a tuned option for every model). The first 200 ms of each trial is
unscored.

**Models (each predicts all 5 forces; ridge, the same pooled recalibration menu: calib only,
pooled at α ∈ {1, 3, 10, 30}):**

- **Envelope regression (incumbent 1):** per-channel MAV over 200 ms (with log as an option) → ridge.
- **Wiener filter (incumbent 2):** the same envelopes at lags 0–400 ms (5 or 9 lags) → ridge.
- **Reservoir:** the locked GRABMyo structure on the same 10 ms frame inputs → ridge on [1, u, x].

The comparator is the better incumbent on dev.

**Scenarios:**

- **D2c (primary):** train on day 1 (all 15 trials), calibrate on day 2 trial 1 of each finger
  (5 × 25 s ≈ 2 min), test on day 2 trials 2–3.
- D2n: no calibration.
- W: day 1, trials 1–2 → trial 3.

**Metric:** R² of the *task* finger's force within each test trial, averaged over trials. **Split:**
dev subjects 1–6, test subjects 7–20 (14).

**Bar (D2c, 16 electrodes):** mean R² edge ≥ +0.03, reservoir better for ≥ 10/14, Wilcoxon p < 0.05.
**Amendment (same day, before any data was read):**

- Every model gets the same causal output smoother (exponential, τ ∈ {0, 100, 250 ms}, tuned),
  the regression counterpart of the gesture pipeline's vote length.
- Normalization by day 1 or by calibration statistics is tuned for the *inputs* only. Targets
  stay z-scored by day 1. Force is in physical units, and per-trial R² doesn't depend on the
  target's scale.
**Force log: run 1 discarded (scorer bug).** Dev R² came out at −12 to −430 for every model. The scorer
compared z-scored predictions with the force in raw units. A direct check on subject 1 gave R² 0.43–0.82
for envelope regression. Fixed (the scorer uses the z-scored target) and dev re-run. No test subject
had been touched.
**Force log: run 2 (dev only), superseded.** D2c: reservoir 0.906, Wiener 0.858, envelope 0.809. Both
baselines picked the smallest ridge in the grid (1e-3), so the grid was extended to 1e-5 and 1e-4 for
**all** models and dev was re-run, to be sure the baselines weren't held back by the grid. Test untouched.
**Force dev (run 3), locked.** D2c: reservoir 0.906, Wiener 0.859 (the comparator), envelope 0.814. The
baselines again pick the smallest ridge, but going from 1e-3 to 1e-5 changed them by ≤ 0.005, so they're
effectively unregularized and the grid edge doesn't hold them back.

**Force result (2026-11-21), confirmatory: passes at 16 electrodes (primary) and at 64 (secondary).**
Test subjects 7–20, locked from dev run 3. Task-finger R²:

| Electrodes | Scenario | Reservoir | Wiener (comparator) | Envelope | Edge vs Wiener | Better | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| **16** | **D2c** | **0.808** | 0.726 | 0.689 | **+0.082** | **13/14** | **0.00024** |
| 16 | D2n | 0.531 | 0.278 | 0.382 | +0.253 | 12/14 | 0.0012 |
| 16 | W | 0.862 | 0.785 | 0.739 | +0.077 | 12/14 | 0.00061 |
| 64 | D2c | 0.838 | 0.797 | 0.802 | +0.041 | 11/14 | 0.049 |

Unlike gestures, the reservoir also wins within a day (W), so for continuous force the advantage
isn't only about adapting to a new day. As with gestures, the edge is about twice as big at 16 electrodes
as at 64. **Still to do before claiming it:** a no-memory control (the same random features without
recurrence) to separate the dynamics from the nonlinear expansion.
**Force fairness controls (exploratory, 16 electrodes, tuned on dev like the rest, then scored on 7–20):**

- `static`: the reservoir's own input weights and biases with no recurrence and no leak. It sees only
  the current 10 ms frame, so it tests whether the memory matters.
- `wiener_rf`: the Wiener filter's lagged envelopes plus 1000 random tanh features of them. It tests
  whether nonlinear capacity on top of a 400 ms history is enough without dynamics.
**Control result.** Test subjects 7–20, task-finger R²:

| Scenario | Reservoir | wiener_rf | Wiener | static |
|---|---|---|---|---|
| D2c | 0.808 | 0.776 | 0.726 | 0.511 |
| W | 0.862 | 0.858 | 0.785 | 0.537 |

- **Within a day:** nonlinear features on the Wiener filter's history do everything the
  reservoir does (+0.004, 7/14).
- **On day 2 after calibration:** the reservoir keeps a small edge over that control (+0.031, 11/14,
  p = 0.03; on dev +0.002, a tie).
- **Without memory** (`static`), the random features are poor (0.51), so history is essential. The reservoir
  supplies it on its own, and lagged inputs supply it equally well within a day.

**Reading:** most of the force win over the standard baselines (+0.08) is *nonlinearity on top of
signal history*, which any random-feature model has. What's specific to the reservoir is a small
extra edge on a new day. That's the same place it won for gestures, but here it's exploratory and small.

## Gesture fairness controls (2026-11-21), exploratory, written before running

**Question:** is the confirmed sparse-electrode gesture win the reservoir's dynamics, or just
nonlinear capacity (as most of the force win turned out to be)? The same pipeline (`hyser/run.py`,
CTRL=1), layouts 16 and 8 (sweep layouts), each family tuned on 1–6 and scored on 7–20. All controls
use ridge readouts with the reservoir's recalibration menu and 1000 random tanh units built with the
reservoir's input-scaling rule:

- `static`: the reservoir's input weights with no recurrence or leak (only the current 10 ms frame).
- `lag_rf`: the reservoir's own frame inputs at 9 lags over 0–400 ms, plus random features (explicit history
  instead of dynamics, like `wiener_rf` for force).
- `td_rf`: LDA's TD window features (c = 0.25), plus random features (a nonlinear readout on the
  incumbent's own features).

**Reading rule:**

- If `lag_rf` or `td_rf` comes within 1 pt of the reservoir on D2c, the gesture win is about capacity
  and history, not dynamics.
- If the reservoir stays ≥ 3 pts ahead of both, better for ≥ 10/14, the dynamics claim stands.
**Gesture control result: the dynamics claim stands (by the reading rule above).** D2c, test 7–20:

| Electrodes | Reservoir | LDA-TD | td_rf | lag_rf | static |
|---|---|---|---|---|---|
| 16 | 87.7 | 82.7 | 81.2 (−6.5, 14/14) | 74.0 (−13.7, 14/14) | 64.7 |
| 8 | 82.9 | 76.3 | 75.5 (−7.4, 14/14) | 65.3 (−17.6, 14/14) | 54.4 |

Random nonlinear features on the incumbent's window features don't beat LDA, and explicit lags of the
raw 10 ms frames are far worse. For gestures, unlike force, the gain needs the reservoir's dynamics.
**Untested gap:** random features on *lagged 200 ms window features* (the exact counterpart of
`wiener_rf`), which a reviewer could ask for.

**Last gesture control (2026-11-21), written before running:** `tdlag_rf` = TD window features
(200 ms) at lags 0, 100, 200, 300, 400 ms, plus 1000 random tanh features (the exact counterpart of the force
`wiener_rf`), and `tdlag` = the same lagged features with a linear ridge readout. Layouts 16 and 8,
tuned on 1–6, scored on 7–20. Same reading rule: within 1 pt of the reservoir on D2c means it's
capacity and history, not dynamics; ≥ 3 pts behind, for ≥ 10/14, means the dynamics claim stands.
**Last control result: the dynamics claim stands.** D2c, test 7–20: at 16 electrodes, reservoir 87.7 vs
tdlag 80.9 (−6.8, 14/14) and tdlag_rf 80.8 (−7.0, 14/14). At 8: 82.9 vs 72.8 (−10.1, 14/14) and
75.3 (−7.6, 14/14). Lagged window features, linear or with random features, do slightly *worse* than plain
LDA. For gestures, no combination of history and nonlinear capacity tried here recovers the reservoir's gain.

## Onset-timing test (2026-11-21), written before any per-decision data was examined

**Prediction (stated in the preprint draft before running):** if the reservoir's sparse-electrode gain
comes from the order and timing of muscle recruitment, it should be largest shortly after gesture onset
and smaller during the steady hold.

**Data and models:** Hyser D2c, test subjects 7–20, using the *locked* reservoir and LDA-TD choices of
each layout (no retuning), recomputed to keep per-decision correctness. Each 4 s trial starts relaxed.
The time of each scored decision is measured from trial onset (decisions before 0.2 s are unscored, as
always). Bins: 0.2–0.5, 0.5–1.0, 1.0–2.0 and 2.0–4.0 s.

**Primary:** per subject, early gain (reservoir − LDA-TD accuracy over 0.2–1.0 s) minus late gain
(over 2.0–4.0 s), at 16 and at 8 electrodes. **Supported** if the difference is positive for ≥ 10/14
subjects with Wilcoxon p < 0.05 at *both* counts. **Contradicted** if the late gain is larger at both.
Anything else is **inconclusive**. 64 electrodes is reported for contrast.

**Known risk:** the reservoir carries state over from the previous (different) gesture in the stream,
which could hurt it just after onset and work against the prediction.
**Onset-timing result: inconclusive by the registered rule (supported at 16 electrodes, not at 8).**
Gain of reservoir over LDA-TD (pts) by time since onset, D2c, test 7–20:

| Electrodes | 0.2–0.5 s | 0.5–1 s | 1–2 s | 2–4 s | Early − late | Positive | p |
|---|---|---|---|---|---|---|---|
| 16 | +13.1 | +7.6 | +1.9 | +4.8 | +4.9 | 12/14 | 0.011 |
| 8 | +7.8 | +7.7 | +4.3 | +7.3 | +0.5 | 6/14 | 1.0 |
| 64 | +2.1 | −0.9 | +1.1 | +2.3 | −2.1 | 5/14 | 0.14 |

All three reproduce the locked test accuracies exactly. At 16 electrodes the gain peaks right after
onset. At 8 it's about the same throughout. **In both, a large gain persists through the steady
hold** (+4.8 and +7.3), so the onset-order account explains at most part of it.

# EMG protocols and results log: GRABMyo, Ninapro DB3, TMR, DELTA

Verbatim extract (spelling normalized to US English) from the working log kept during the study. Each protocol section was written
before the run it describes, and results were appended afterward. The log was not registered
externally, so its timing cannot be independently verified. Three sentences about separate
software work in the same project (a real-time implementation) were removed; nothing else was edited.

Path names in the log refer to the original working tree:

| In the log | In this repository |
|---|---|
| `scripts/emg_*.py`, `scripts/delta_*.py`, `scripts/tmr_calib.py` | `scripts/` |
| `build/emg/`, `build/emg-amp/` | `results/emg/`, `results/emg-amp/` |
| `docs/img/*.png` | not included |
| `datasets/.grabmyo`, `.db3`, `.tmr`, `.delta` | `data/grabmyo`, `data/db3`, `data/tmr`, `data/delta` |

---

### Prosthetic hand gesture decoding across days (GRABMyo EMG): protocol, fixed before any data values were read

**Why this domain.** No physics model maps forearm muscle signals to the
intended gesture. In clinical pattern-recognition control, the standard is
linear discriminant analysis (LDA) on Hudgins time-domain features. Electrodes
shift every time the prosthesis is put on, so users recalibrate briefly. This
is a closed-form per-user refit, and decoding has a hard latency limit.

**Data.** GRABMyo, PhysioNet v1.1.0. The page lists CC BY 4.0, and the readme
lists Open Data Commons Attribution v1.0: either way, attribution is required.

- 43 people, each recorded in 3 sessions on different days.
- 17 classes: 16 hand and wrist gestures plus rest.
- 7 trials per class, each a 5 s contraction recorded at 2048 Hz.
- Only the 16 forearm channels are used (a transradial socket position). The
  12 wrist channels are not.

**Subjects.**

- Participants 1–10 are the tuning subjects. Every setting is chosen on them.
- Participants 11–43 (33 people) are the test subjects. They are scored once,
  at the end.
- Models are user-specific (the clinical norm). Every subject is trained and
  tested separately.

**Signal processing.** Identical for all models and causal throughout.

- Band-pass 20–450 Hz (4th-order Butterworth, filtered forward only), then a
  60 Hz notch.
- One decision every 50 ms. Only data up to the decision time is used.
- Decisions in each trial's first 200 ms are not scored, for every model.
- Each trial is processed on its own. The reservoir state is reset at trial
  start, because the inter-trial rest was not recorded.

**Models.**

- **LDA-TD (production reference).** Per channel over a 200 ms window: mean
  absolute value, waveform length, zero crossings and slope sign changes, with
  a fixed amplitude threshold.
  - That gives 64 features into LDA with a shrinkage covariance. Shrinkage is
    tuned.
- **LDA-TDAR.** The same features plus 4th-order autoregressive coefficients
  per channel (128 features). This is a stronger classical baseline.
- **Reservoir.** Per channel, the log mean absolute value over 10 ms frames
  (16 inputs at 100 Hz) drives a leaky ESN.
  - The readout is a ridge regression onto one-hot classes, using the state
    and the inputs, with argmax for the decision.
  - The following are tuned: size (300 or 1000), leak and leak_min, input
    scaling, spectral radius and ridge.
- **Smoothing.** Every model may take a majority vote over its last K
  decisions, K ∈ {1, 3, 5}, tuned. K = 5 means 250 ms of extra smoothing,
  which is still a usable delay.

**Scenarios** (for each subject):

- **S0 within-day.** Train on day-1 trials 1–5, test on trials 6–7. A
  reference.
- **S1 cross-day, no recalibration.** Train on all of day 1, test on trials
  2–7 of day 2 and day 3.
- **S2 cross-day with recalibration (primary).** Train on all of day 1. On
  day 2 and on day 3, trial 1 of every class is the calibration set, about
  85 s of contractions, a realistic daily recalibration. Test on trials 2–7
  of that day.
  - Recalibration options are chosen on the tuning subjects. Both families get
    an equivalent set:
    - **LDA:** retrain on the calibration set alone; pool day 1 with the
      calibration set at weight α; or adapt the class means while shrinking
      the covariance toward the old one.
    - **Reservoir:** retrain the readout on the calibration set alone; a
      prior-centered readout refit (ρ grid); or a bias-only correction.

**Metric.** Accuracy per decision over the 17 classes. It is averaged within
each subject, then across the 33 test subjects.

**Win condition (S2).** The recalibrated reservoir's mean accuracy is at least
2 percentage points above both recalibrated LDA-TD and recalibrated LDA-TDAR,
and a paired Wilcoxon test across the 33 test subjects gives p < 0.01 against
each.

**Secondary results.**

- S0 and S1.
- Accuracy on the 16 active gestures only.
- Accuracy per day.

#### Amendments made during tuning (tuning subjects only; no test subject has been loaded)

1. **Tuning round 1, as declared.** On the tuning subjects, S2 accuracy was:
   - LDA-TD 75.8%
   - LDA-TDAR 71.2%
   - reservoir 69.0%

   The reservoir lacked two recalibration tools that LDA effectively had:
   pooling with day 1, and rescaling each day's inputs.
2. **Changes for parity:**
   - A pooling recalibration for the reservoir, with the same weighting as
     LDA's.
   - A per-day rescaling option for both families: z-scoring with the day's
     calibration trials. It is used in S2 only.
   - A waveform-length input per channel for the reservoir. Its inputs are
     now log MAV plus log WL over 20-sample frames, 32 inputs.
   - Wider grids:
     - LDA shrinkage down to 0.001;
     - pool weight up to 100;
     - ZC/SSC threshold c ∈ {0.25, 0.5, 1}, multiplied by the RMS of day-1
       rest;
     - reservoir ridge up to 1.
   - An ablation: the same readout on the inputs alone, with no reservoir.

   Round 2 results, S2 on the tuning subjects:
   - reservoir 81.4%
   - LDA-TD 77.2%
   - LDA-TDAR 77.2%
   - readout without a reservoir 52.5%
3. **A loophole in the original protocol.** Every trial is one steady 5 s
   gesture, and the reservoir state was reset at each trial start. That lets a
   slow reservoir average over the whole trial without paying for lag after a
   gesture switch, and the chosen setting had the longest time constants
   (leak_min 0.0033, about 3 s).
   - **New primary evaluation: continuous streams.** Each evaluation set
     (training day, calibration trials, test trials) is joined in a fixed
     random trial order, with no reset.
     - Majority votes run causally across trial boundaries.
     - Decision positions within trials are unchanged.
     - The win condition is unchanged, applied to stream-mode S2.
     - Settings are re-chosen on the tuning subjects in stream mode.
   - The reservoir grid now includes fast time constants. Leak is
     {0.1, 0.3, 1}, with leak_min either equal to the leak or leak/30. N is
     1000, with MAV+WL inputs.
   - Tool: `scripts/emg_stream.py`. The reset-mode numbers above stay
     exploratory.

**Stream-mode tuning.** S2 on the tuning subjects:

- reservoir 79.6%
- LDA-TD 76.2%
- LDA-TDAR 76.2%
- readout without a reservoir 52.1%

Settings locked in `build/emg/stream-choice.json`:

- **Reservoir:** N = 1000, leak 0.3, leak_min 0.01 (time constants of about
  30 ms to 1 s), input scaling 1, spectral radius 0.5, ridge 0.01; per-day
  rescaling from calibration; pool weight 3; no vote.
- **LDA-TD:** c = 0.5, shrinkage 0.001, per-day rescaling from calibration,
  pool weight 3, 5-decision vote.

#### Result (test subjects 11–43, one look, 2026-11-14): WIN

Continuous streams. Accuracy over 17 classes, averaged per subject, then over
the 33 subjects (active gestures only in brackets):

| Model | S2 recalibrated | Day 2 | Day 3 |
|---|---|---|---|
| **Reservoir 1000** | **81.3 (80.9)** | 81.3 | 81.2 |
| LDA-TD (production reference) | 78.3 (77.8) | 78.8 | 77.8 |
| LDA-TDAR | 78.3 (77.8) | 78.8 | 77.8 |
| Readout without a reservoir | 53.5 (51.2) | 54.0 | 53.1 |

- **The win condition is met.**
  - Against LDA-TD: +2.93 points; the reservoir is better for 25 of 33
    people; Wilcoxon p = 6.8 × 10⁻⁵.
  - Against LDA-TDAR: +2.98 points; better for 25 of 33; p = 2.5 × 10⁻⁵.
  - The bar was +2 points with p < 0.01.
- **The reservoir does not degrade from day 2 to day 3** (81.3 → 81.2). LDA
  loses a point (78.8 → 77.8).
- **It responds faster.** Validation chose no vote for the reservoir and a
  5-decision vote (about 200 ms of extra smoothing) for LDA. The reservoir's
  accuracy comes with less added delay.
- **The reservoir does the work.** The same inputs and readout without it
  reach 53.5%.
- **The AR coefficients add nothing** after recalibration: LDA-TDAR equals
  LDA-TD.
- **Secondary results** (same locked settings, test subjects, streams):

  | Model | S0 within-day | S1 no recalibration |
  |---|---|---|
  | Reservoir | **85.5%** | **63.5%** |
  | LDA-TD | 82.2% | 61.7% |
  | LDA-TDAR | 82.1% | 61.9% |

  - Within-day accuracy is 3.3 points higher.
  - Without recalibration, every model loses about 20 points across days.
  - Recalibration is required for every model.

**Caveats.**

- The protocol was amended twice during tuning, before any test subject was
  loaded. Both amendments are listed above, and the second made the test
  harder for the reservoir.
- The participants are able-bodied, not amputees.
- Each trial is a separately recorded steady 5 s contraction. The streams
  create abrupt gesture switches by joining trials. There are no dynamic
  movements, no changes in limb position and no real transitions.
- LDA-TD stands in for commercial controllers, whose exact algorithms are
  proprietary.
- The reservoir here is a batched NumPy implementation.

### Amputee and long-term replications (Ninapro DB3, TMR, DELTA): protocols, fixed before any data values were read

**Common to all three.**

- **Models carried over from GRABMyo** (`build/emg/stream-choice.json`).
  - **Reservoir.** The structure is locked and not retuned: N = 1000, leak
    0.3, leak_min 0.01, spectral radius 0.5, seed 42.
    - Input scaling is 1 × √(32 / n_inputs), so each unit gets the same drive
      with more channels.
    - Inputs are log MAV and log WL per channel over 10 ms frames.
  - **LDA-TD and LDA-TDAR.** Shrinkage LDA on 200 ms windows.
- **Decisions.** One every 50 ms. Signals are band-pass filtered 20–450 Hz
  with a mains notch, both causal.
- **Tuned on each dataset's tuning split, for every family alike:**
  - the readout or classifier settings: reservoir ridge; LDA shrinkage and
    threshold c;
  - the recalibration option: calibration only, pool weight, adapt, bias or
    prior-centered;
  - per-day rescaling;
  - the vote length K.
  The grids are the same as for GRABMyo.
- **Scoring.** Accuracy per decision, averaged within each subject, then
  across subjects.
- **Evaluation is always continuous.** There is no state reset between
  repetitions, and votes run across boundaries.
- **Small samples.** The win condition is a mean gain of at least 2 points
  plus a consistency rule chosen for each dataset's size.

**1. Ninapro DB3: 11 transradial amputees, one session.**

- **License.** None stated (cite Atzori et al., 2014). The data stays local,
  and only results are published.
- **Data.**
  - Exercises E1 and E2: 40 movements plus rest, 41 classes, using the
    `restimulus` labels.
  - E3 (force patterns) is not used.
  - Channels that are entirely zero are dropped.
  - Mains notch at 50 Hz.
- **Continuous recording.** The recording is used as it is, including the
  natural transitions. Each rest segment belongs to the repetition of the
  movement before it.
- **Split** (the standard Ninapro split):
  - train on repetitions 1, 3, 4, 6; test on 2 and 5;
  - for tuning: train on 1, 4, 6 and validate on 3, averaged over all 11
    subjects. Test repetitions are not used for tuning.
- **Win condition.** Reservoir ≥ both LDA baselines + 2 points, with Wilcoxon
  p < 0.05 across the 11 subjects.

**2. TMR (openICPSR 184165): 6 transradial amputees, before and after
targeted muscle reinnervation surgery.**

- **License.** openICPSR's terms (to be confirmed from the download page).
  The data stays local.
- **Data.** 25 classes (NoMotion = rest), 8 repetitions × 2 s per class,
  32 bipolar channels at 1 kHz. Mains notch at 60 Hz.
- **Streams.** Each repetition is a separate file, so streams are joined in a
  fixed random order, as for GRABMyo.
- **Scenarios** (for each subject):
  - **T0, within each session:** train on repetitions 1–6, test on 7–8.
  - **T2, pre-TMR model, recalibrated on post-TMR (primary):**
    - calibrate on post-TMR repetition 1 of each class;
    - tune on post-TMR repetitions 2–3;
    - test on post-TMR repetitions 4–8.
  - For T0 tuning, train on repetitions 1–5 and validate on 6.
- **Win condition (T2).** Mean ≥ both LDA baselines + 2 points, with the
  reservoir better for at least 5 of the 6 subjects.

**3. DELTA (Zenodo 10801000, CC BY 4.0): 7 subjects (one with a congenital
limb difference), 6 days over about 4 months.**

- **Data.** 64 dry electrodes at 2 kHz, 7 classes, 10 repetitions × 2 s.
  Mains notch at 50 Hz.
- **Incremental setting, as in the paper.**
  - Day 1: train on repetitions 1–2.
  - Each later day: update with repetitions 1–2 of that day, using all
    earlier data (cumulative), then test on repetitions 3–10.
- **Tuning on days 1–2 only.** Train on day 1 and update with day 2
  repetitions 1–2. Validate on day 2 repetitions 3–10.
- **Scoring.** Days 3–6, repetitions 3–10. Day 2 is reported separately.
- **Baselines.**
  - LDA-TD and LDA-TDAR, both incremental by pooling.
  - **The paper's methods, reimplemented:** incremental RLSC and incremental
    RF-RLSC.
    - Features: RMS per channel over 200 ms windows, min-max normalized per
      day (using that day's update repetitions).
    - RF-RLSC uses Gaussian random Fourier features with M = 500. λ and γ are
      tuned on the same split.
- **Win condition.** Mean over days 3–6 ≥ the best baseline (LDA-TD,
  LDA-TDAR, iRLSC or iRF-RLSC) + 2 points, with the reservoir better for at
  least 6 of the 7 subjects. The limb-difference subject is also reported on
  its own.

#### TMR result (2026-11-14, one look): primary win condition NOT met; within-session secondary favors the reservoir

Tuning (test repetitions unseen): within-session T0 reservoir 87.2% vs LDA-TD
81.5% / LDA-TDAR 82.1%. Post-surgery recalibration T2: 84.1% vs 83.4% / 83.8%.

Test (6 amputees):

| | Reservoir | LDA-TD | LDA-TDAR | No reservoir |
|---|---|---|---|---|
| **T2: pre-surgery model recalibrated on post-surgery data (primary)** | 71.3 | 70.1 | 71.1 | 56.0 |
| T0: within session (secondary) | **87.1** | 82.0 | 82.6 | 61.8 |

- **The primary condition is not met.** The reservoir is +1.2 points over
  LDA-TD (better for 4 of 6) and +0.2 over LDA-TDAR (3 of 6). The bar was
  +2 points and at least 5 of 6. This is effectively a tie.
  - Per subject, reservoir vs LDA-TD:
    - TR1: 77.2 vs 71.2
    - TR2: 58.6 vs 61.7
    - TR3: 65.1 vs 59.5
    - TR4: 75.7 vs 82.2
    - TR7: 74.9 vs 72.2
    - TR10: 76.4 vs 73.8
- **Within a session the reservoir wins for every amputee.** It is +5.1 points
  over LDA-TD and +4.4 over LDA-TDAR, better for 6 of 6 against both, across
  25 classes. This is a secondary result, so it is not confirmatory on its own,
  but it is the first amputee evidence and it matches GRABMyo's same-day gap
  (+3.3).
- **Every model drops a lot from tuning to test in T2** (about 84% to 71%).
  The test repetitions (4–8) are further from the calibration repetition than
  the tuning ones (2–3). Recalibrating across surgery is mostly relearning,
  and one repetition per class is not enough for any model.
- **The no-reservoir ablation is far behind** in both settings. The gain
  comes from the reservoir.

#### DB3 result (2026-11-14, one look): win condition formally met, but likely confounded by repetition order

Tuning (repetition 3): reservoir 57.9% vs LDA-TD 40.9% / LDA-TDAR 43.4%.

Test (repetitions 2 and 5, 11 amputees, 41 classes):

| Model | Accuracy | Per subject |
|---|---|---|
| Reservoir | **59.3** | 69.8, 70.7, 82.1, 55.0, 55.5, 39.5, 24.9, 67.0, 76.9, 39.5, 71.7 |
| LDA-TD | 42.0 | 50.5, 46.8, 70.4, 29.2, 39.5, 39.5, 7.7, 43.1, 62.0, 24.5, 48.4 |
| LDA-TDAR | 44.1 | 50.7, 54.5, 71.0, 31.4, 41.6, 41.9, 8.8, 44.3, 63.5, 26.9, 50.5 |
| No reservoir | 41.3 | 49.1, 45.5, 60.7, 28.8, 37.3, 27.3, 26.5, 45.5, 52.0, 31.2, 49.9 |

- **Formally a win.** Against LDA-TD: +17.4 points, better for 10 of 11,
  Wilcoxon p = 0.002. Against LDA-TDAR: +15.2 points, 10 of 11, p = 0.002.
  The bar was +2 points with p < 0.05.
- **It probably overstates the real gain.** Ninapro records the 6
  repetitions of each movement back to back, with 3 s of rest between them.
  - So each test repetition (2 or 5) follows a repetition of the same movement
    by about 3 s.
  - The reservoir's slowest units (time constant of about 1 s) still carry
    some trace of that earlier repetition. LDA's 200 ms window cannot.
  - Real use has no such ordering, and in GRABMyo and TMR, where the order was
    randomized, the gap was 3–5 points, not 17.
- **Diagnostic, declared before it ran** (`emg_amputee.py db3s`): segments are
  shuffled as described below. Both families are retuned on repetition 3 under
  that order, because the original settings were chosen on the confounded
  order. Test repetitions are still 2 and 5, and the first 200 ms of each
  segment are not scored. The win condition is unchanged.
- **Planned diagnostic.** Rebuild each DB3 stream from whole
  segments (one movement repetition plus the rest after it) in a fixed random
  order, and keep everything else the same.
  - The DB3 claim stands only if the gain survives that change.
  - Until then, DB3 is not counted as confirmation.

#### DB3 shuffled-segment diagnostic (2026-11-14): the gain survives, so DB3 counts as a win

- **The shuffle worked.** In the original order, 84% of consecutive segments
  are the same movement. After shuffling, 5% are (checked on subject 2,
  240 segments).
- **Tuning** (repetition 3): reservoir 58.1% vs LDA-TD 42.9% / LDA-TDAR 44.5%.
- **Test** (repetitions 2 and 5): reservoir **59.8%** vs LDA-TD 43.1% /
  LDA-TDAR 45.5%; no reservoir 42.8%.
  - Against LDA-TD: +16.7 points, better for 11 of 11, Wilcoxon p = 0.00098.
  - Against LDA-TDAR: +14.3 points, better for 10 of 11, p = 0.002.
  - Per subject, reservoir vs LDA-TD:
    70.8/52.1, 70.2/48.6, 80.9/72.4, 55.0/29.6, 55.5/43.0, 40.7/39.4,
    28.9/7.4, 66.3/43.5, 76.2/63.2, 41.6/25.1, 71.5/50.1.
- **My confound hypothesis was wrong.** Breaking the back-to-back order
  changed almost nothing (+17.4 → +16.7). The large gain is real for this
  data.
  - It is much larger than on GRABMyo (+3) or TMR within a session (+5).
  - Possible reasons, not tested:
    - 41 classes;
    - only 12 electrodes at lower amplitude on residual limbs;
    - natural onsets and offsets, which are scored here.
  - The reservoir integrates over time where a 200 ms window cannot.
- **Still to check:** accuracy on active movements only (rest is about 40% of
  decisions), and a per-class view. Neither has been run.

#### DB3 breakdown (2026-11-14): the gain is mostly how rest is handled, not better gesture discrimination

The breakdown uses the locked db3s settings (`scripts/emg_breakdown.py db3s`).
The predictions reproduce the test run exactly. Rest is 40% of decisions.

| Measure (mean %, 11 amputees) | Reservoir | LDA-TD | LDA-TDAR | Reservoir vs LDA-TD |
|---|---|---|---|---|
| Overall accuracy | 59.8 | 43.1 | 45.5 | +16.7, 11/11, p = 0.001 |
| **Accuracy on movements only** | 38.7 | 35.4 | 39.8 | +3.4, 7/11, p = 0.28 |
| **Balanced accuracy** (mean per class) | 41.8 | 37.1 | 41.0 | +4.7, 8/11, p = 0.12 |
| Rest decoded as a movement | **5.9** | 50.7 | 51.4 | better 11/11 |
| Movement decoded as rest | 44.0 | **11.8** | **9.9** | worse 11/11 |
| Movement decoded as the wrong movement | **17.3** | 52.8 | 50.3 | better 11/11 |

Per-class recall: the reservoir is better on 28 of the 40 movements, and on
rest it scores 94.1 against 49.3.

- **The models sit at different operating points.** The reservoir is
  conservative: it almost never moves the hand during rest, but it calls 44%
  of movement decisions rest. LDA does the opposite. With 40% rest, overall
  accuracy rewards the reservoir's choice.
- **On telling movements apart, the result is a modest, non-significant
  edge.** It is +3.4 points over LDA-TD on movements only and +4.7 balanced,
  and about level with LDA-TDAR (−1.1 on movements, +0.8 balanced).
- **DB3 is therefore downgraded.** It is not a clean discrimination win. The
  clinically interesting part is the reservoir's much lower false activation
  at rest, a real safety property. But commercial controllers gate rest with
  an amplitude threshold, which our LDA lacks, so it is not a fair claim either.
- **A fair follow-up, not yet run:** give every model a rest-bias offset
  (one scalar added to the rest score), tuned on repetition 3 to maximize
  balanced accuracy, then compare at those matched operating points. Future
  protocols report balanced accuracy alongside overall accuracy.
- **GRABMyo is unaffected.** Rest is 1 of 17 balanced classes there, and the
  active-only figure was already reported: 80.9% vs 77.8%.

#### DB3 matched operating points: protocol, fixed before it ran

- **The threshold.** Each model predicts rest when its rest margin (rest score
  minus the best movement score) exceeds a threshold, otherwise the best
  movement.
  - The threshold is the q-th percentile of that margin over the model's own
    training decisions, with q ∈ {1, 2, …, 99}.
  - It is chosen per subject on the validation split (train repetitions
    1, 4, 6; validate on 3) to maximize balanced accuracy, then applied with
    the same q after retraining on 1, 3, 4, 6.
- **Everything else is locked** to the db3s choices (features, ridge or
  shrinkage, vote K).
- **Primary metric.** Balanced accuracy on test repetitions 2 and 5.
- **Win condition.** Reservoir ≥ both LDA baselines + 2 points, Wilcoxon
  p < 0.05 across the 11 subjects.
- **Tool.** `scripts/emg_matched.py`.

#### DB3 matched-operating-point result (2026-11-14): WIN on balanced accuracy

The argmax predictions reproduce the test run exactly.

Mean % over 11 amputees, each model's rest threshold tuned on repetition 3:

| Measure | Reservoir | LDA-TD | LDA-TDAR |
|---|---|---|---|
| **Balanced accuracy** | **54.2** | 37.4 | 41.4 |
| Movements only | **54.2** | 36.4 | 40.7 |
| Rest decoded as a movement | 63.1 | 65.4 | 66.5 |
| Movement decoded as rest | 2.8 | 6.7 | 5.5 |
| Movement decoded as the wrong movement | **43.0** | 56.9 | 53.8 |

- **The win condition is met.**
  - Against LDA-TD: +16.8 points, better for 11 of 11, Wilcoxon p = 0.001.
  - Against LDA-TDAR: +12.9 points, better for 9 of 11, p = 0.005.
- **At matched operating points the reservoir discriminates movements much
  better.**
  - With the rest threshold calibrated, all three models end up with similar
    rest false-activation (63–67%).
  - The reservoir's argmax rule had been too conservative (44% of movements
    decoded as rest), and that hid its discrimination in the active-only
    figure from the breakdown.
- **Caveat: the operating point is not clinically usable.** Balanced accuracy
  over 41 classes counts rest as 1/41, so tuning for it pushes every model to
  decode about two thirds of rest as some movement. That is unusable in a real
  hand.
  - The comparison is fair, because the models were matched.
  - A clinical check would cap rest false-activation (for example at 10% on
    validation) and compare movement accuracy under that cap. Not run.

#### DB3 clinical operating point: protocol, fixed before it ran

- **Same threshold mechanism as the matched test**, but q is chosen per subject
  on repetition 3 differently:
  - among thresholds with rest false-activation ≤ 10% on validation, pick the
    one with the highest accuracy on movements;
  - if none qualifies, pick the one with the lowest rest false-activation.
- **Everything else is locked.**
- **Primary metric.** Accuracy on movements in test repetitions 2 and 5. Test
  rest false-activation is reported for each model.
- **Win condition.** Reservoir ≥ both LDA baselines + 2 points on movements,
  Wilcoxon p < 0.05.
- **Tool.** `scripts/emg_matched.py db3s clinical`.

#### DB3 clinical result (2026-11-14): WIN

Mean % over 11 amputees, rest false-activation capped at 10% on validation:

| Measure | Reservoir | LDA-TD | LDA-TDAR |
|---|---|---|---|
| **Movements decoded correctly** | **42.4** | 25.6 | 28.5 |
| Rest decoded as a movement (test) | 9.3 | 8.0 | 8.5 |
| Movement decoded as rest | **36.9** | 48.1 | 45.9 |
| Movement decoded as the wrong movement | **20.7** | 26.2 | 25.6 |
| Balanced accuracy | **44.9** | 29.2 | 31.7 |

- **The win condition is met.**
  - Against LDA-TD: +16.8 points on movements, better for 11 of 11,
    Wilcoxon p = 0.001.
  - Against LDA-TDAR: +14.0 points, better for 10 of 11, p = 0.002.
  - Per subject, reservoir vs LDA-TD (movement accuracy):
    56.7/30.7, 57.4/37.3, 61.4/41.0, 47.4/20.6, 30.5/17.1, 18.4/12.5,
    6.7/5.4, 50.7/27.7, 65.5/45.0, 14.9/10.7, 57.4/34.2.
- **The operating points are matched within about a point.** The
  reservoir's test false-activation is 1.3 points higher than LDA-TD's (one
  subject reaches 17.7%). That is small next to a 17-point gap in movements.
- **At a usable "hand stays still at rest" setting, the reservoir gets about
  1.65× as many movement decisions right.** It also misses fewer movements and
  confuses fewer grips.
- **Absolute accuracy on 41 classes is still low for every model.** Some
  subjects are near floor (6.7% vs 5.4%). This is a relative result.

#### DELTA result (2026-11-14, one look): win condition NOT met; ties the clinical standard near ceiling

Tuning (day 2): reservoir 93.9% vs LDA-TD 93.8% / LDA-TDAR 92.4% /
iRF-RLSC 92.0% / iRLSC 89.5%.

**A scoring fix.** The script's summary first averaged days 2–6. The
protocol scores days 3–6, so those were recomputed from the per-day results.
The script now uses days 3–6. Nothing was re-selected.

Test, mean over days 3–6 (7 subjects):

| Model | Accuracy % | Per subject (P01–P07; P07 has the limb difference) |
|---|---|---|
| Reservoir | 95.8 | 94.4, 98.3, 97.9, 97.9, 95.0, 99.0, 88.0 |
| LDA-TD | **96.0** | 97.0, 97.5, 99.0, 94.2, 92.3, 98.1, 93.6 |
| LDA-TDAR | 94.9 | 95.8, 96.2, 99.5, 93.1, 90.5, 97.2, 91.8 |
| iRF-RLSC (paper method, our reimplementation) | 94.2 | 90.6, 97.3, 99.1, 96.3, 90.1, 98.2, 87.6 |
| iRLSC (paper method) | 91.5 | 84.0, 94.0, 98.5, 94.0, 88.1, 97.4, 84.4 |
| No reservoir | 93.8 | |

- **The win condition is not met.**
  - Against LDA-TD: −0.2 points, better for 4 of 7. A tie.
  - Against LDA-TDAR: +0.9, 4 of 7.
  - Against the paper's iRF-RLSC: +1.6, 6 of 7 (p = 0.11).
  - Against iRLSC: +4.3, 6 of 7.
- **The limb-difference participant (P07) is worse with the reservoir** than
  with LDA-TD (88.0 vs 93.6). It ties the paper's iRF-RLSC there.
- **All models are near ceiling.** It is 7 classes with 64 dense electrodes,
  incremental daily updates and balanced classes, so there is little room
  to separate them.
- Per-day: day 3 95.4 vs 95.4, day 4 96.3 vs 95.6, day 5 96.5 vs 96.7,
  day 6 94.9 vs 96.1 (reservoir vs LDA-TD).

#### DELTA follow-up (exploratory; the test days have already been seen once)

**Every choice is made on day 2 (the tuning split).** Days 3–6 are reported
once, labeled exploratory. Any gain needs confirmation on another dataset.

**Candidates, declared before running:**

- (a) **Retune the reservoir structure for DELTA:**
  - leak {0.3, 1}
  - leak_min equal to the leak or leak/30
  - input scaling × {0.5, 1, 2}
  - N {1000, 2000}

  LDA's settings were already tuned on DELTA.
- (b) **Fusion:** the reservoir readout also gets the LDA-TD window features.
- (c) **Common-average referencing (CAR)** before all features, applied to
  every family including LDA and the paper baselines.

**Tool.** `scripts/delta_explore.py`.

#### DELTA follow-up result (2026-11-14)

All choices made on day 2. Days 3–6, mean over 7 subjects:

| Model | Day 2 | Days 3–6 | P07 (limb difference) |
|---|---|---|---|
| LDA-TD (as before) | 93.8 | 96.0 | 93.6 |
| Reservoir, retuned | 95.5 | 96.6 | 90.4 |
| Fusion | 95.4 | 97.2 | 92.6 |
| **CAR + LDA-TD** | 96.2 | 97.4 | 92.9 |
| **CAR + reservoir, retuned** | 97.9 | **98.7** | **96.6** |
| CAR + fusion | 97.9 | 98.6 | 96.1 |

The retuned reservoir is N = 2000, leak 1.0, leak_min 0.033, input × 0.5.

- **Common-average referencing helps every model,** and the reservoir most.
- **The fair comparison is both models with CAR.** The reservoir is
  +1.35 points, better for 7 of 7, p = 0.016.
  - It roughly halves the error rate (1.3% vs 2.6%).
  - It still misses the +2 point bar.
- **P07 flips:** 96.6 vs 92.9.
- **Fusion adds nothing over the reservoir alone.**
- **Disclosed gaps:**
  - The reservoir got a structure search on day 2 (24 settings) that LDA did
    not get. LDA kept its grid with c fixed at 0.25.
  - CAR was not yet applied to LDA-TDAR or to the paper baselines, although
    the plan declared it.

#### DELTA with common-average referencing for every model: protocol, fixed before it ran

- **CAR is applied to every family:** LDA-TD, LDA-TDAR, iRLSC, iRF-RLSC and
  the reservoir.
- **LDA gets the widest search, on day 2:**
  - its full previous grid (shrinkage, per-day rescaling, recalibration,
    vote K);
  - plus the threshold c ∈ {0.25, 0.5, 1};
  - plus the window length ∈ {100, 200, 300} ms (the counterpart of the
    reservoir's memory search).
- **The paper baselines:** their λ and γ grids, with CAR.
- **The reservoir:** fixed at its CAR structure chosen on day 2 (N 2000,
  leak 1, leak_min 0.033, input × 0.5), with the readout grid.
- **Primary metric.** Accuracy over days 3–6, reported with error rates.
- **Win condition.** Reservoir ≥ the best other model + 2 points, at least
  6 of 7 better. Also reported: the error ratio.
- **Tool.** `scripts/delta_car.py`.

#### DELTA with CAR for every model: result (2026-11-14)

Days 3–6, 7 subjects:

| Model (CAR, chosen on day 2) | Accuracy | Error | P07 | Reservoir vs it |
|---|---|---|---|---|
| **Reservoir** (N 2000) | **98.71** | **1.29%** | **96.6** | n/a |
| LDA-TD (window 100 ms, c 0.5) | 97.72 | 2.28% | 93.7 | +0.98, 7/7, p = 0.016, error ratio 0.57 |
| LDA-TDAR | 97.03 | 2.97% | 92.9 | +1.67, 7/7, p = 0.016, error ratio 0.44 |
| iRF-RLSC (paper) | 95.27 | 4.73% | 88.6 | +3.44, 7/7, p = 0.016 |
| iRLSC (paper) | 93.85 | 6.15% | 87.3 | +4.85, 7/7, p = 0.016 |

- **The +2 point bar is not met** against the best other model (LDA-TD,
  +0.98). Near 98% accuracy a 2-point gap would mean removing almost all
  remaining errors, so that bar was poorly chosen for this dataset.
- **The reservoir is better for all 7 participants against every model,** with
  43% fewer errors than the best LDA (1.29% vs 2.28%).
- **The limb-difference participant (P07):** 96.6 vs 93.7.
- **Takeaways:**
  - **CAR is required.** This dataset has monopolar dry electrodes.
  - **The reservoir structure needs retuning per electrode setup.** The
    GRABMyo structure was not optimal for 64 channels.

**Plots.** `docs/img/emg-delta.png` now shows this comparison. The first
comparison, without CAR, is kept as `docs/img/emg-delta-original.png`.

#### TMR across surgery with more recalibration data: protocol, fixed before it ran

**Scenario.** Train on all pre-TMR repetitions. Recalibrate on post-TMR
repetitions 1..k, with k ∈ {1, 2, 3} (k = 2 is primary). Tune on post-TMR
repetitions 4–5. Test on post-TMR repetitions 6–8, the same set for every k.
In the post-TMR stream, repetitions 1–3 come first.

**Search, all on the tuning repetitions, separately for each k:**

- **LDA-TD and LDA-TDAR:**
  - window {100, 200, 300} ms
  - c {0.25, 0.5, 1}
  - their full grid (shrinkage, per-day rescaling from the k calibration
    repetitions, recalibration, vote K)
- **Reservoir, structure retuned for 32 channels:**
  - N {1000, 2000}
  - leak {0.3, 1}
  - leak_min = leak/30
  - input × {0.5, 1, 2}
  - its input normalization (day 1, or the k calibration repetitions)
  - its full readout and recalibration grid

**Win condition at k = 2.** Reservoir ≥ both LDA baselines + 2 points, better
for at least 5 of 6. k = 1 and k = 3 are reported.

**Tool.** `scripts/tmr_calib.py`.

#### TMR with more recalibration data: result (2026-11-14), win condition at k = 2 NOT met

Test repetitions 6–8, 6 amputees:

| Calibration repetitions k | Reservoir | LDA-TD | LDA-TDAR | Reservoir vs LDA-TD |
|---|---|---|---|---|
| 1 | 68.3 | 69.5 | 69.2 | −1.2, 1/6 |
| **2 (primary)** | **71.5** | 70.1 | 70.1 | +1.3, 4/6 (p = 0.62) |
| 3 | **75.2** | 73.3 | 71.9 | +1.9, 4/6 (vs TDAR +3.3, 5/6, p = 0.06) |

- **Not met at k = 2.** The bar was +2 points and at least 5 of 6.
- **The gap grows as recalibration data grows** (−1.2 → +1.3 → +1.9). This
  is consistent with the reservoir's larger readout needing more data, but
  with 6 people none of it is significant.
- **Settings chosen.** The reservoir picked N = 2000 with rescaling from the
  calibration repetitions. LDA picked a 300 ms window and adapt 0.9 every
  time.
- **Verdict.** Across surgery the result stays a tie, trending toward the
  reservoir with more calibration.
- **Plot.** `docs/img/emg-tmr-calib.png`.

**Tools.** `scripts/emg_amputee.py` for all three datasets: `db3`, `tmr` or
`delta`, each with a `tune` or `test` mode.


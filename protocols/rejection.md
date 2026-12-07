# Adding gestures and rejecting untrained movement: protocols and results log (Hyser, GRABMyo, DB3, TMR)

Verbatim extract (spelling normalized to US English) from the working log kept during the study. Each protocol section was written
before the run it describes, and results were appended afterward. The log was not registered
externally, so its timing cannot be independently verified.

Path names in the log refer to the original working tree:

| In the log | In this repository |
|---|---|
| `explore/hyser/grow.py`, `grow2.py`, `free.py` | `hyser/` |
| `explore/hyser/grow_ch*/`, `free_ch*/`, `explore/hyser/out*/locked.json` | `results/hyser/` |
| `explore/grabmyo/open.py`, `explore/grabmyo/open/` | `grabmyo/open.py`, `results/grabmyo/open/` |
| `explore/threshold/` (scripts; `result*.json`) | `threshold/`, `results/threshold/` |
| `build/emg/stream-choice.json` | `results/emg/stream-choice.json` |
| `explore/data/hyser/random_dataset` | `data/hyser/random_dataset` |

---

## Grow a grip, and don't fire on the unknown (Hyser): protocol (2026-11-23), written before running

**Questions.** (1) Can the reservoir add new gestures one at a time on a new day, from one short trial
each, without retraining on old recordings, and how do the new gestures compare with LDA-TD's?
(2) When the user makes a gesture the decoder was never taught, does the reservoir recognize it as
unknown (and not fire a grip) better than LDA-TD does?

**Fixed for both.** Hyser, subjects 1–6 for the one choice made here (the rejection score, part 2),
7–20 test. **16 electrodes primary**, 8 and 64 secondary. Each layout uses its **locked D2c settings**
from the Hyser study unchanged (`explore/hyser/out_ch16/locked.json` etc.: reservoir normalization,
ridge, pooled-recalibration weight, vote; LDA-TD c, γ, normalization, pool weight, vote). Same
filters, streams, features and scoring as `explore/hyser/run.py`. Per subject, 3 seeded splits of
the 34 gestures into 24 **base** and 10 **new** gestures, the same splits for every method; results
are averaged over splits, then subjects.

**Mechanism (no stored raw data).** The reservoir readout is solved from running sums G = Σ zzᵀ and
B = Σ zyᵀ; LDA from running class sums and pooled scatter. Adding a gesture adds its rows' contribution
(with the locked calibration weight) and re-solves. Check: the incremental result equals a batch fit
on the same rows to 1e-6. Update time per added gesture is reported.

### Part 1: grow a grip on day 2

Day 1: the 24 base gestures (both repetitions). Day 2: pooled recalibration with repetition 1 of the
base gestures (as in D2c; LDA's calibration normalization uses the base gestures only), then the 10
new gestures added one at a time, each from the **first t seconds of its day-2 repetition-1 trial**,
t ∈ {1, 2, 4}. They have no day-1 data at all. Test: day-2 repetition 2, all 34 gestures.

- **Primary:** accuracy on the new gestures at t = 4 s, 16 electrodes. **Reservoir wins** if better than
  LDA-TD for ≥ 10/14 subjects with Wilcoxon p < 0.05; **loses** by the same rule reversed; else tie.
- Secondary: accuracy on base gestures before and after the additions (the crowding cost), overall
  34-gesture accuracy compared with the full D2c result (all 34 on day 1), the curve over the
  10 additions, t = 1 and 2 s.

### Part 2: don't fire on the unknown

Train on the 24 base gestures only (day 1 both repetitions, pooled recalibration with day-2 repetition 1
of the base gestures, as D2c). Test stream: day-2 repetition 2 of **all 34** gestures; the 10 new ones
are unknown. Votes off for this part (K = 1, both families). Each decision gets a "known" score:

- reservoir: max readout output, top-1 minus top-2 margin, or minus the Mahalanobis distance of the
  readout output to the nearest base-gesture mean (pooled covariance of training outputs);
- LDA-TD: max posterior, margin of discriminant scores, or minus the Mahalanobis distance to the
  nearest class mean (its own shrunk covariance).

The score type of each family is chosen on subjects 1–6 (highest mean AUROC at 16 electrodes), then fixed.

- **Primary:** AUROC separating known from unknown decisions, 16 electrodes. **Reservoir wins** if
  higher than LDA-TD for ≥ 10/14 subjects with Wilcoxon p < 0.05; **loses** reversed; else tie.
- Secondary: unknown-gesture fire rate when the threshold accepts 90% of known decisions (set on the
  test stream's known decisions, identically for both: a comparison of separability, not a
  deployable threshold), and accuracy on accepted known decisions.

**Known limits.** Hyser's unknown gestures are other deliberate hand gestures, often close to known
ones; everyday motions (scratching, lifting a cup) are not in the data, so this is a hard proxy. One
test set again (the same 14 subjects as every Hyser check).

**Files:** `explore/hyser/grow.py`; results in `explore/hyser/grow_ch{CH}/`.

**Amendment (before any test subject was loaded):** some subjects lack a gesture in one session or
repetition (subject 1 has no day-2 recording of gesture 25; subject 6 has 31 complete gestures).
Splits are drawn from the gestures present in all four repetitions; base stays 24, new is the rest
(7–10), and "all" accuracy is over those gestures. The 9- or 10-step curve is truncated to the
shortest subject.

**Tuning subjects 1–6 (16 electrodes; only the score choice is taken from here):** both families
chose the Mahalanobis distance. Part 2 AUROC: reservoir 0.923, LDA-TD 0.776 (6/6); unknown fire
rate at 90% known accepted 23% vs 68%. Part 1 at t = 4 s: new gestures 89.0 vs 87.8; at t = 1 s the
reservoir collapses (27.6 vs 52.1). Incremental equals batch (max relative error 4e-12).

**Grow-a-grip / unknown-gesture result (test subjects 7–20): both primaries met at 16 electrodes.**

*Part 2, don't fire on the unknown (primary met):* AUROC, Mahalanobis score for both families.

| Electrodes | Reservoir | LDA-TD | Better | p | Unknown fire rate at 90% known accepted |
|---|---|---|---|---|---|
| **16** | **0.896** | 0.768 | **14/14** | 0.0001 | 35% vs 63% |
| 8 | 0.849 | 0.752 | 13/14 | 0.0002 | 48% vs 65% |
| 64 | 0.930 | 0.749 | 14/14 | 0.0001 | 24% vs 65% |

The reservoir's edge is mostly the distance score: with max or margin scores it is ahead by less
(16 electrodes: 0.787 / 0.819 vs LDA 0.702 / 0.700). LDA gains little from any score.

*Part 1, grow a grip on day 2 (primary met at t = 4 s):* new gestures learned from one day-2 trial,
with no day-1 data.

| Electrodes | t | New: reservoir | New: LDA-TD | Better | p | Base before → after (res / LDA) |
|---|---|---|---|---|---|---|
| **16** | **4 s** | **84.6** | 80.2 | **12/14** | 0.001 | 89.3→88.0 / 85.1→83.3 |
| 16 | 2 s | 65.1 | 68.8 | 3/14 | 0.04 | |
| 16 | 1 s | 20.3 | 48.6 | 0/14 | 0.0001 | |
| 8 | 4 s | 78.4 | 76.0 | 12/14 | 0.03 | 84.7→83.3 / 79.7→76.7 |
| 64 | 4 s | 87.9 | 86.9 | 10/14 | 0.04 | 92.5→91.5 / 91.1→89.6 |

Overall accuracy after the additions (16 electrodes, 4 s) is 87.1 vs 82.5, close to training every
gesture on day 1 (87.7 vs 82.7). Adding a gesture costs about 20 ms (reservoir, laptop) vs 0.4 ms (LDA);
incremental equals batch (relative error ≤ 2e-11). **With only 1–2 s of a new gesture the reservoir
fails badly** (all three layouts, 0/14 at 1 s). Likely cause, not tested: the ridge readout is
count-weighted, so a gesture with 16 rows is swamped by the base gestures; LDA uses class means and
does not care. Next (exploratory): class-balanced row weights for added gestures.

## Grow-a-grip follow-ups (2026-11-23), exploratory, written before running

Same data, splits, locked settings and test subjects as above. **Exploratory: the test subjects have
already been seen; a headline claim from here needs fresh data.**

1. **Balanced weights for added gestures.** Each new gesture's rows are reweighted so its total weight
   equals a base gesture's: *cal-matched* (equal to a base gesture's day-2 calibration weight) or
   *full-matched* (equal to its day-1 plus calibration weight). Applied to both families. t ∈ {1, 2, 4} s.
   The variant is chosen on subjects 1–6 (mean new-gesture accuracy over t), both are reported.
2. **Deployable rejection threshold.** No test data used: each day-2 calibration trial (base gestures)
   is split at 2.1 s after onset; the model is refitted on one half and scores the other (2 folds).
   Threshold = 10th percentile of these out-of-fold known scores (target: 90% of known decisions
   accepted). It is applied to the full model's test scores. Reported: known accepted, unknown fire
   rate, accuracy of accepted known, next to the test-set-threshold numbers above.

Files: `explore/hyser/grow2.py`, results in `explore/hyser/grow_ch{CH}/followup_*.txt`.

**Follow-up, tuning subjects 1–6 (16 electrodes).** Weighting: *full-matched* chosen (1 s: reservoir
27.6 → 43.8, LDA-TD 52.1 → 55.7; helps but the gap stays). Threshold: the 10th percentile accepted
99% of known decisions and fired on 74% of unknown ones (too lenient: the out-of-fold halves score
lower than the test repetition does). **Amendment before the test run:** the percentile q is chosen on
subjects 1–6 from {10, …, 60} as the one whose known acceptance is closest to 90%, separately per
family, then fixed: q = 20 for both (dev: known accepted 92.7 vs 90.5, unknown fire 31.8% vs 70.2%).

**Follow-up result (test subjects 7–20, exploratory).**

*1. Balanced weights (full-matched)* raise the reservoir's short-trial accuracy but don't fix it:

| Electrodes | t | New: reservoir, count → balanced | New: LDA-TD balanced | Better | p |
|---|---|---|---|---|---|
| 16 | 1 s | 20.3 → 33.1 | 49.0 | 0/14 | 0.0001 |
| 16 | 2 s | 65.1 → 71.2 | 70.3 | 9/14 | 0.54 |
| 16 | 4 s | 84.6 → 85.3 | 80.4 | 12/14 | 0.0006 |
| 8 | 1 / 2 / 4 s | 19.2 / 58.1 / 78.8 | 45.3 / 64.8 / 76.0 | 0, 2, 12 /14 | |
| 64 | 1 / 2 / 4 s | 45.7 / 80.9 / 90.0 | 50.3 / 76.0 / 87.1 | 4, 13, 13 /14 | |

With balancing the reservoir ties or wins from 2 s at 16 and 64 electrodes, but still loses at 1 s
everywhere and at 2 s with 8 electrodes. Remaining hypothesis (untested): in the first second of a
trial the reservoir state still carries the previous gesture (memory up to ~1 s).

*2. Threshold from calibration data only (q = 20, fixed on dev):*

| Electrodes | Known accepted (res / LDA) | Unknown fire (res / LDA) | Lower for | p | Accepted-known accuracy (res / LDA) |
|---|---|---|---|---|---|
| 16 | 93.0 / 92.8 | **48.4 / 71.9** | 14/14 | 0.0001 | 92.7 / 85.9 |
| 8 | 95.4 / 95.4 | 69.5 / 82.4 | 11/14 | 0.005 | 86.8 / 79.7 |
| 64 | 88.2 / 93.6 | 22.6 / 75.2 | 14/14 | 0.0001 | 96.9 / 91.1 |

The advantage holds with a threshold a device could set itself, but the absolute fire rates are
higher than with the test-set threshold (16 electrodes: 48% vs 35%). A stricter setting trades
acceptance for safety: reservoir q = 30 at 16 electrodes accepts 83% of known decisions and fires on
22% of unknown ones; LDA-TD at a similar acceptance (q = 30, 86%) fires on 54%.

## Unknown-gesture rejection, confirmation on GRABMyo: pre-registration (2026-11-23), before running

**Claim under test** (found on Hyser, above): the reservoir separates gestures it was never taught from
known ones better than LDA-TD, using the Mahalanobis distance of its readout output to the nearest
known class. GRABMyo is a different dataset (43 people, 16 forearm electrodes, 3 days, 16 gestures
plus rest, 7 trials of 5 s), and its **test subjects 11–43 were never used for rejection.**

**Everything is fixed before running; nothing is tuned.**

- Models: the locked GRABMyo stream settings (`build/emg/stream-choice.json`): reservoir N 1000, leak
  0.3, leak_min 0.01, MAV+WL inputs, calibration normalization, ridge 0.01, pooled recalibration
  α = 3; LDA-TD c 0.5, γ 0.001, calibration normalization, pool α = 3. Votes off (K = 1). Continuous
  streams in the same fixed orders as `emg_stream.py`.
- Score: Mahalanobis distance to the nearest known class (reservoir: on readout outputs with the
  pooled covariance of weighted training outputs, 1% shrinkage; LDA-TD: with its own shrunk
  covariance), as locked on Hyser. Max and margin scores are reported too.
- Splits: per subject, 3 seeded splits of the 16 gestures into **11 known and 5 unknown**; rest is
  always known. Normalization statistics use known classes only.
- Scenario S2, on day 2 and day 3 separately, then averaged: train on day-1 trials of the known
  classes, pooled recalibration on that day's trial 1 (known classes), test on trials 2–7 of all 17
  classes (the unknown gestures appear in the stream).

**Primary:** AUROC separating known *active* gesture decisions from unknown-gesture decisions (rest
decisions excluded). **Confirmed** if the reservoir is higher than LDA-TD for ≥ 24/33 test subjects with
Wilcoxon p < 0.05. **Refuted** if LDA-TD is higher by the same rule. Otherwise **not confirmed**.

**Secondary:** (a) unknown fire rate when the threshold accepts 90% of known active decisions (set
on test known decisions, the same for both: separability); (b) the deployable threshold locked on
Hyser: each calibration trial split at 2.5 s, refit on one half, score the other, threshold = 20th
percentile of out-of-fold known-active scores; report known accepted, unknown fire, unknown *grip*
fire (accepted and decoded as a gesture, not rest), and accuracy of accepted known decisions.
Subjects 1–10 are run first as a code check only (no choice is made from them).

**Files:** `explore/grabmyo/open.py`, results in `explore/grabmyo/open/`.

**Code check, subjects 1–10 (no choices made):** AUROC (distance) reservoir 0.791 vs LDA-TD 0.631,
10/10; deployable threshold accepts fewer known decisions here than on Hyser (64% vs 69%), with
unknown grip fire 27% vs 48%.

**GRABMyo rejection result (test subjects 11–43): CONFIRMED.** AUROC (distance score), known active
gestures vs unknown gestures, S2 days 2–3: **reservoir 0.789 vs LDA-TD 0.652, higher for 33/33,
Wilcoxon p = 2e-10.** With the max or margin score it is 0.718 / 0.732 vs 0.616 / 0.614.
At a threshold accepting 90% of known active decisions (test-set threshold, the same for both),
unknown gestures fire 57% vs 74%.

*Deployable threshold (secondary): not at a matched operating point.* With the Hyser-locked q = 20,
the reservoir accepts only 50.5% of known active decisions (LDA-TD 65.6%), so its lower unknown grip
fire (13.5% vs 44.6%, 33/33) is partly just strictness. Accepted decisions are more accurate
(94.4% vs 83.3%). The calibration-only threshold does not transfer well across datasets: on GRABMyo
the calibration trial scores higher than the later trials of the same day, more so for the reservoir.
Calibrating the threshold remains an open problem; the separability result does not depend on it.

### To do (noted 2026-11-23, user)

- **Everyday motions as unknowns.** Test rejection against free, non-gesture movement (scratching,
  reaching, lifting) instead of other deliberate gestures; needs a dataset with free movement.
- **Write up** the unknown-gesture result (second paper or an added section of the preprint).

## Rejection threshold from data the device has: protocol (2026-11-23), exploratory, written before running

**Problem.** A threshold from the out-of-fold calibration trial (q = 20, chosen on Hyser dev) gave
~93% known acceptance on Hyser but only ~50% (reservoir) / 66% (LDA-TD) on GRABMyo. A usable rule must
land near its target on both datasets without seeing test data.

**Setup.** Per decision distance scores (Mahalanobis, as above) are saved for: test known-active and
unknown decisions; out-of-fold calibration decisions (as before); and **held-out day-1 trials** (refit
without that day-1 trial, with the day's calibration, score it; Hyser: 2 folds over repetitions, GRABMyo:
7 folds over trials). Hyser 16 electrodes (dev 1–6, test 7–20) and GRABMyo (dev 1–10, test 11–43), same
models, splits and scenarios as the rejection studies. Target: 90% of known active decisions accepted.

**Rules** (distance d; accept if d ≤ threshold):
- R0: percentile of out-of-fold calibration distances (90th, and the q = 20 rule's 80th);
- R1: 90th percentile of held-out day-1 distances (no fitted constant);
- R2: k × median out-of-fold calibration distance; R3: k × median held-out day-1 distance;
- R4: percentile p of out-of-fold calibration distances with p fitted.
k and p are fitted on the dev subjects of **both datasets pooled** (one value per family) to hit 90%.

**Judged on test subjects:** mean known acceptance per dataset (target 85–95% on both) and mean
absolute deviation from 90% per subject; at the chosen rule, unknown fire rate. The rule with the
lowest pooled dev deviation is the pick; all are reported. Both test sets have been seen before
(exploratory).

**Files:** `explore/threshold/` (dump scripts and `analyze.py`).

**Threshold result (exploratory): no rule meets the target on both datasets.** Known-active
acceptance on test (target 90%, acceptable 85–95%), and unknown fire rate:

| Rule | Reservoir Hyser | Reservoir GRABMyo | LDA-TD Hyser | LDA-TD GRABMyo |
|---|---|---|---|---|
| R0a, 90th pct out-of-fold calibration | 99.4 / 88% | 66.2 / 26% | 97.3 / 88% | 77.9 / 61% |
| R0b, 80th pct (the q = 20 rule) | 93.0 / 48% | 50.5 / 14% | 92.8 / 72% | 65.6 / 46% |
| R1, 90th pct held-out day-1 trials | 98.4 / 79% | 77.1 / 37% | 97.3 / 88% | 67.8 / 51% |
| **R2, k × median calibration** (dev pick, both) | 97.4 / 73% | 72.3 / 32% | 96.7 / 86% | 85.0 / 70% |
| R3–R5 (fitted variants) | 98–100 | 70–77 | 98–99 | 78–80 |
| Test-set threshold (reference) | 90 / 35% | 90 / 57% | 90 / 63% | 90 / 74% |

Every rule is too lenient on Hyser and too strict on GRABMyo, by similar amounts for both families: the
data a device has before use (calibration trial, day-1 trials) doesn't predict how far the later
decisions of the day drift, and that drift differs by dataset (GRABMyo's later trials move further
from the calibration trial than Hyser's second repetition does). A fitted constant can't fix a
dataset-dependent shift. At each family's own picked rule the reservoir still fires less (Hyser 73%
vs 86%, 11/14; GRABMyo 32% vs 70%, 32/33), but the operating points are not matched.

### Threshold follow-up: drift-proof score and self-adjusting threshold (2026-11-23), exploratory, written before running

Same data, models, splits and subjects. Saved per decision: the two smallest class distances (d₁ ≤ d₂),
in stream order, for test, out-of-fold calibration and held-out day-1 decisions.

1. **Ratio score** ρ = d₁ / d₂ (scale-free: if drift inflates all distances alike it cancels).
   Reported: its AUROC next to d₁'s; rules R0a, R2, R4 on ρ, and a fixed cut-off c fitted on pooled dev.
2. **Self-adjusting threshold**: accept decision t if score ≤ k × median of the scores of the previous
   W = 200 decisions of the stream (~10 s; all decisions, unlabeled; the window starts filled with
   out-of-fold calibration scores). k fitted on pooled dev, for d₁ and for ρ.

Judged as before: test acceptance of known active decisions on both datasets (target 90%, acceptable
85–95%), deviation from 90%, and unknown fire rate. **Caveat known in advance:** in both datasets about
30% of test decisions are unknown gestures by construction; the self-adjusting rule depends on that
fraction (it assumes most movement is known), so a match between datasets here doesn't prove it
holds for a different mix.

**Threshold follow-up result (exploratory): calibration is solved, at a cost in rejection.**
Two rules land within 85–95% known acceptance on both datasets (k / c fitted on pooled dev):

| Reservoir rule | Hyser accepted / unknown fire | GRABMyo accepted / unknown fire |
|---|---|---|
| Self-adjusting, d₁ ≤ 1.96 × running median (200 decisions) | 89.3 / 58% | 89.2 / 70% |
| Fixed ratio cut-off, d₁/d₂ ≤ 0.746 | 88.4 / 49% | 88.0 / 64% |
| *Reference: test-set threshold on d₁* | *90 / 35%* | *90 / 57%* |

- The ratio score separates a little less well than d₁ (AUROC 0.852 vs 0.896 Hyser, 0.768 vs 0.789
  GRABMyo), but a single fixed cut-off transfers across datasets (best fixed-cut-off result here).
- The self-adjusting rule tracks drift (dev MAD 1.5 pts) but costs rejection: unknown fire rises
  from 35% to 58% (Hyser) because the window includes the unknown decisions themselves and lags.
- At matched acceptance (self-adjusting d₁, both families): reservoir fires less, Hyser 58% vs 78%
  (14/14, p = 0.0001), GRABMyo 70% vs 79% (25/33, p = 6e-5). LDA-TD with the fixed ratio: 93.0 / 77%
  and 86.2 / 70%.
- Both datasets have ~30% unknown decisions by construction; the self-adjusting rule depends on that.

**Bottom line so far:** the reservoir's better rejection survives a deployable threshold on both
datasets, but the absolute fire rate for deliberate unknown gestures is still 50–70%: a large
improvement over LDA-TD's separability, not yet a clinically safe reject option on its own.

## Rejecting free finger movement (Hyser random task): protocol (2026-11-23), written before the data was read

**Question.** When a person moves their fingers freely (not one of the taught gestures), does the
reservoir decline to fire better than LDA-TD? Closer to everyday hand use than the held-out
deliberate gestures above.

**Data.** Hyser random-task subset, day 2 (session 2) only: 5 recordings × 25 s per subject of free
contractions of finger combinations with no prescribed trajectory (preprocessed EMG, 2048 Hz, plus
finger forces at 100 Hz). Same people, electrode arrays and day as the gesture data. Only the
day-2 files were downloaded.

**Models: unchanged and untuned.** The locked D2c models per layout (16 primary; 8 and 64 secondary),
trained on **all available gestures** (day 1 both repetitions, pooled recalibration on day-2
repetition 1): no gesture is held out here. The 5 random recordings join the day-2 stream as extra
units, shuffled in among the repetition-2 trials (the stream builder's fixed seed), so the
reservoir passes through them as it would in use. First 200 ms of each unit unscored, as always.

**Scores and thresholds (all locked):** d₁ (Mahalanobis to the nearest gesture), ratio d₁/d₂, and the
fixed ratio cut-offs fitted earlier on pooled dev (reservoir 0.746, LDA-TD 0.962).

**Primary:** AUROC (d₁) separating day-2 repetition-2 gesture decisions (known) from random-task
decisions (unknown), 16 electrodes, test subjects 7–20. **Reservoir wins** if higher for ≥ 10/14
with Wilcoxon p < 0.05; **loses** reversed; else tie.

**Secondary:** the same on *active* random-task decisions only (summed finger force above 20% of that
recording's 95th percentile, from the force channels); ratio-score AUROC; at the fixed ratio
cut-off, known gestures accepted, random-task decisions that fire a grip, and accuracy of accepted
gesture decisions; 8 and 64 electrodes. Subjects 1–6 run first as a code check only.

**Caveat.** Hyser has no rest class, so quiet stretches inside the random recordings are also
"unknown" to the decoder; the active-only analysis addresses this.

**Files:** `explore/hyser/free.py`, results in `explore/hyser/free_ch{CH}/`.

**Code check, subjects 1–6 (16 electrodes; no choices):** ~2,490 random-task decisions per subject,
77% active. AUROC reservoir 0.973 vs LDA-TD 0.908 (6/6); at the fixed ratio cut-offs, random-task
decisions fire 27% vs 64% with known accepted 89.5% vs 94.0%.

**Free-movement result (test subjects 7–20): primary met.** Taught gestures vs free finger movement
(day 2, ~2,490 random-task decisions per subject, 79% with active finger force):

| Electrodes | AUROC reservoir / LDA-TD | Better | p | Active only | Fixed ratio cut: known accepted, free movement fires (res / LDA) |
|---|---|---|---|---|---|
| **16** | **0.946 / 0.858** | **14/14** | 0.0001 | 0.949 / 0.874 | 86.3 / 92.2%; 31% / 69% |
| 8 | 0.915 / 0.808 | 14/14 | 0.0001 | 0.914 / 0.821 | 81.6 / 92.3%; 30% / 77% |
| 64 | 0.973 / 0.874 | 13/14 | 0.0002 | 0.978 / 0.902 | 89.0 / 91.2%; 28% / 44% |

Free movement is easier to reject than held-out deliberate gestures (AUROC 0.946 vs 0.896 at 16
electrodes), and the reservoir's lead holds on active decisions only (14/14 at every count). At the
fixed ratio cut-offs the reservoir accepts fewer known decisions (86% vs 92% at 16; 82% vs 92% at 8),
so the fire-rate gap is partly a different operating point; the AUROC is the matched comparison.
Accepted gesture decisions are more accurate (95.1% vs 86.7% at 16).

## Rejection controls (2026-11-24): protocol, written before any control was scored for rejection

**Question.** The reservoir rejects unknown movement better than LDA-TD and the trained network. Is that
due to its recurrent dynamics, or would any wide random feature set do as well with the same readout and
distance score?

**Models.** These are the five accuracy controls (`run.py` CTRL=1 and CTRL=2), plus `readout_u` and the
reservoir itself, recomputed as a code check:

- `static`: the reservoir's input weights, with no recurrence.
- `lag_rf`: 9 frame lags (0–400 ms) plus 1000 random tanh features.
- `td_rf`: TD features plus 1000 random tanh features.
- `tdlag`: TD features at 5 lags, linear.
- `tdlag_rf`: `tdlag` plus 1000 random tanh features.
- `readout_u`: the frames alone.

Each uses its own locked D2c settings from `out_ch{CH}_ctrl{,2}/locked.json`: normalization, ridge, and
the pooled recalibration weight. Nothing is tuned. The same readout and score are used as for the
reservoir: ridge on the features, then the Mahalanobis distance to the nearest class in output space,
with covariance shrinkage 0.01.

**Tasks.** Both tasks are run at 16 and 8 electrodes, on test subjects 7–20:

- Held-out gestures: the same 3 splits per subject, 24 known and the rest unknown. Calibration
  normalization uses the known gestures only.
- Free movement: models trained on all available gestures, with the random task interleaved, as in
  `free.py`.

Day-1 normalization uses all day-1 training windows, the same as the reservoir's `esn_Z` in `grow.py`.
Subjects 1–6 are run first as a code check only.

**Code check.** The recomputed reservoir must match `grow_ch*/test.json` (dist AUROC) and
`free_ch*/test.json` to within 0.002 AUROC on average. If it doesn't, stop and fix before reading
anything.

**Reading rule, per control.**

- Reservoir − control ≥ 0.02 AUROC, with at least 10/14 subjects and p < 0.05: **dynamics matter** for
  rejection.
- Control ≥ reservoir by the same rule: **no dynamics needed**. The paper's rejection claim would then be
  reframed as a property of wide random features plus the distance score, not of the reservoir.
- Anything else: MATCH.

The decisive controls are `td_rf` and `tdlag_rf`, which are wide, nonlinear, and have a lagged window but
no recurrence.

**Rejection controls, code check (subjects 1–6, 16 electrodes):** recomputed reservoir matches stored to
0.0000 on both tasks. Held-out AUROC: reservoir 0.923, tdlag_rf 0.906, td_rf 0.865, tdlag 0.864, lag_rf
0.797, static 0.586, readout_u 0.576 (LDA-TD 0.776). Free movement: reservoir 0.973, tdlag_rf 0.967, tdlag
0.955, td_rf 0.941, lag_rf 0.872, static 0.635, readout_u 0.672 (LDA-TD 0.908). Not read; test next.

**Rejection controls result (test subjects 7–20): DYNAMICS MATTER, every control, both tasks, both layouts.**
Code check OK (recomputed reservoir = stored, 0.0000).

| Electrodes | Task | Reservoir | tdlag_rf | tdlag | td_rf | lag_rf | static | readout_u | LDA-TD |
|---|---|---|---|---|---|---|---|---|---|
| 16 | Held-out gestures | **0.896** | 0.860 | 0.843 | 0.816 | 0.778 | 0.583 | 0.586 | 0.768 |
| 16 | Free movement | **0.946** | 0.922 | 0.916 | 0.880 | 0.842 | 0.630 | 0.664 | 0.858 |
| 8 | Held-out gestures | **0.849** | 0.825 | 0.810 | 0.776 | 0.737 | 0.553 | 0.565 | 0.752 |
| 8 | Free movement | **0.915** | 0.876 | 0.873 | 0.819 | 0.794 | 0.589 | 0.629 | 0.808 |

The reservoir was better for 14/14 subjects against every control except tdlag and tdlag_rf, where it
was better for 11–14/14 (all p ≤ 0.017). The closest control, tdlag_rf, is wide and nonlinear and has a
lagged window, but no recurrence. It trails by 0.023–0.040. Lagged context accounts for much of the gap
to LDA-TD, but the recurrent state still adds a consistent margin on top. Files:
`explore/hyser/ctrlrej.py`, `ctrlrej_ch{16,8}/test.*`.

## Short-demonstration fix (2026-11-24): protocol, exploratory, written before running

**Exploratory: the test subjects have been seen.** A headline claim from this needs fresh data.

**Hypothesis.** With a 1 s hold, the reservoir loses to LDA-TD (balanced weights: 33.1 vs 49.0 at 16
electrodes). The suspected cause: during the first part of a trial, the reservoir state still carries
the previous gesture, since the slowest units have a time constant of about 1 s. Those early rows then
teach the new class from contaminated states.

**Variants.** The total hold stays t ∈ {1, 2, 4} s. Every variant uses full-matched balanced weights, the
best weighting so far. Base models, splits and locked settings are as in `grow2.py`.

- *Reservoir:*
  - start ∈ {stream, zero}. `stream` is the current behavior. `zero` runs a fresh copy of the reservoir
    from a zero state over the demonstration only, which a device can do by starting a second state
    vector when "teach" is pressed. Test decisions always use the live stream.
  - skip ∈ {0, 0.25, 0.5} s: drop the demonstration rows in the first `skip` seconds after trial onset.
  - That makes 6 variants.
- *LDA-TD:* skip ∈ {0, 0.25, 0.5} s, so its 200 ms windows can also avoid the previous trial.

**Choice.** Chosen per family on subjects 1–6 at 16 electrodes, by mean new-gesture accuracy over t = 1
and 2 s, then fixed for all layouts.

**Report.** Test subjects 7–20 at 16, 8 and 64 electrodes. Reported: new / base / all accuracy at
t = 1, 2, 4 s, reservoir vs LDA-TD, Wilcoxon. The diagnostic (zero start, skip 0, vs stream, skip 0) is
reported regardless of the choice.

**Reading (exploratory).** The fix *works* if the reservoir's 1 s new-gesture accuracy comes within 2
points of LDA-TD's, or beats it. It *helps* if it closes at least half of the current gap. Otherwise:
no fix.

**Short-demo fix, tuning subjects 1–6 (16 electrodes).** Code check: stream / skip 0 reproduces the
earlier balanced-weights number, 43.8 at 1 s. Chosen variants: reservoir zero start, skip 0 (1 / 2 / 4 s:
51.7 / 82.3 / 90.4); LDA-TD skip 0 (55.7 / 80.7 / 88.0). Skipping didn't help either family.

## Smaller reservoirs for on-device learning (2026-11-24): protocol, written before running

**Question.** Do new-day accuracy and rejection hold when the reservoir is small enough for a
microcontroller to learn on its own? N=1000 runs on a Cortex-M7, but its running sum G (1033 × 1033)
needs about 2.1 MB stored as a half matrix in float32, which doesn't fit on-chip.

**Sizes.** N ∈ {100, 200, 300, 500, 1000}. Everything else is locked: leak range, spectral radius,
input scaling, 10% connectivity, the readout [1, u, x], pooled recalibration weight, normalization,
vote K, and the Mahalanobis score.

- *Ridge:* the only thing re-chosen per N, from {0.001, 0.01, 0.1, 1}, per layout on subjects 1–6, by D2c accuracy,
  the same way the locked settings were chosen.
- *Seeds:* small reservoirs depend more on the random draw, so each N uses 3 reservoir seeds (42, 43, 44).
  Each subject's result is the mean over seeds.

**Metrics.** Test subjects 7–20, 16 and 8 electrodes:

- D2c accuracy (new day, one calibration repetition)
- Held-out gesture AUROC (same 3 splits)
- Free-movement AUROC
- Per N: G memory (half matrix, float32), recurrent and input multiply-adds per second, and the
  float64 solve time on the laptop

**Code check.** N=1000 with seed 42 and the locked ridge must reproduce the stored D2c accuracy and both
rejection AUROCs to within 0.2 points / 0.002.

**Reading, per N.** Compared with N=1000 and with LDA-TD, using the same rule as before (2 points or
0.02 AUROC, at least 10/14 subjects, p < 0.05). The headline is the smallest N whose G fits in 512 KB
(N ≤ 350) that still beats LDA-TD on all three metrics, and its loss relative to N=1000.

**Short-demo fix result (test subjects 7–20, exploratory).** Zero start helps at every layout and hold
length. Skipping the start doesn't help either family.

New-gesture accuracy; reservoir is stream → zero start:

| Electrodes | t | Reservoir | LDA-TD | Reservoir better | p | Reading |
|---|---|---|---|---|---|---|
| 16 | 1 s | 33.1 → **42.9** | 49.0 | 2/14 | 0.005 | **helps** (closes 62% of the gap) |
| 16 | 2 s | 71.2 → **74.8** | 70.3 | 10/14 | 0.025 | reservoir now wins |
| 16 | 4 s | 85.3 → **86.4** | 80.4 | 13/14 | 0.0002 | |
| 8 | 1 s | 19.2 → **29.2** | 45.3 | 0/14 | 0.0001 | no fix (closes 38%) |
| 8 | 2 s | 58.1 → **64.2** | 64.8 | 7/14 | 0.81 | tie |
| 8 | 4 s | 78.8 → **80.9** | 76.0 | 12/14 | 0.001 | |
| 64 | 1 s | 45.7 → **55.8** | 50.3 | 10/14 | 0.011 | **works** (now ahead) |
| 64 | 2 s | 80.9 → **83.5** | 76.0 | 13/14 | 0.0002 | |
| 64 | 4 s | 90.0 → **90.7** | 87.1 | 13/14 | 0.0004 | |

Diagnosis confirmed in part. Carry-over from the previous gesture explains about 10 points at 1 s. The
remaining 1 s deficit at 8–16 electrodes is consistent with the slow units not yet having settled even
from a clean start. Practical rule: start a fresh reservoir copy when "teach" is pressed, and ask for a
2 s hold (it ties or wins everywhere) or, better, 4 s. Base-gesture accuracy is unchanged. Files:
`explore/hyser/grow3.py`, `grow_ch{16,8,64}/shortdemo_test.*`.

## Rejection in amputees (DB3, TMR): protocol (2026-11-24), written before any rejection score was computed on these data

**Question.** Does the reservoir's rejection advantage over LDA-TD hold in amputees? The test is held-out
movements, within a session.

**Data and scenarios.** These are the paper's amputee datasets, with the paper's locked settings
(`build/emg-amp/{db3,tmr}-choice.json`). Nothing is tuned.

- **DB3** (11 transradial amputees, 12 electrodes, 40 movements plus rest, used as recorded): scenario W,
  train reps 1, 3, 4, 6, test reps 2, 5. Reservoir: day-1 normalization, ridge 0.001. LDA-TD: c 1.0,
  gamma 0.001.
- **TMR** (6 amputees, 32 bipolar channels, 24 movements plus rest): within session, scenario T0
  (train reps 1–6, test 7–8), pre- and post-surgery separately. Each subject's value is the mean of the
  two. Reservoir: ridge 0.01. LDA-TD: c 1.0, gamma 0.003.
- The cross-surgery scenario T2 is left out: LDA-TD's locked recalibration there is "adapt", which has
  no running-sum form in the rejection code.

**Splits.** Per subject, 3 random splits of the movements: 2/3 known (DB3 27 of 40, TMR 16 of 24),
the rest unknown. Rest is always known. Models are trained on rest plus the known movements.

**Score.** The same score as before: Mahalanobis distance to the nearest class in output space (LDA-TD:
its own). AUROC is computed over **movement decisions only**: known-movement test decisions vs
held-out-movement test decisions. Rest decisions are excluded from both sides, because rest is handled by
gating in the paper.

**Reading.** Reservoir − LDA-TD AUROC ≥ 0.02 with p < 0.05 (Wilcoxon; DB3 n = 11, TMR n = 6), and the
reservoir better for ≥ 9/11 (DB3) or 6/6 (TMR). Otherwise MATCH, or LDA better by the mirror rule.

**Code check.** With all classes known, the code's ungated accuracy (all test decisions, locked vote K)
must reproduce the stored per-subject values in `build/emg-amp/{db3,tmr}-test-results.json` (W, and T0 as
the mean of pre and post) for both families, to within 0.1 point on average. If it doesn't, stop.

**Amendment (small reservoirs), before any result was read.** The first test run failed the code check at
8 electrodes (accuracy +0.47 points; 16 electrodes passed). Cause: `small.py` used the stream with the
random task for every metric. The stream builder shuffles those recordings into day 2, which changes the
day-2 states. Fix: accuracy and held-out gestures use the plain stream, and free movement uses the
interleaved one, as in the original studies. The ridge choice and the test runs are redone; the first run's
numbers are discarded (kept in `small_test*.log` history only as this note).

**Small reservoirs result (test subjects 7–20, after the amendment).** Code check OK: 0.0000 on all three
metrics at both layouts. Values are means over 3 reservoir seeds.

| N | G (half, float32) | Recurrent + input MAC/s | 16 el.: acc / held-out / free | 8 el.: acc / held-out / free |
|---|---|---|---|---|
| 100 | 27–35 KB | 0.3–0.4 M | 80.9 / 0.874 / 0.938 | 75.3 / 0.837 / 0.894 |
| 200 | 92–106 KB | 0.7–1.0 M | 84.3 / 0.888 / 0.946 | 78.9 / 0.848 / 0.913 |
| **300** | **197–217 KB** | **1.4–1.9 M** | **84.8 / 0.893 / 0.949** | **80.1 / 0.844 / 0.914** |
| 500 | 523–556 KB | 3.3–4.1 M | 86.5 / 0.896 / 0.949 | 81.8 / 0.846 / 0.916 |
| 1000 | 2.0 MB | 11.6–13.2 M | 87.6 / 0.895 / 0.946 | 83.1 / 0.848 / 0.914 |
| LDA-TD | | | 82.7 / 0.768 / 0.858 | 76.3 / 0.752 / 0.808 |

**Headline: N = 300 is the smallest size whose G fits in 512 KB and that beats LDA-TD on all three
metrics at both layouts.**

- Accuracy: +2.1 at 16 electrodes (10/14, p = 0.035) and +3.9 at 8 electrodes (13/14, p = 0.0006).
- Rejection: +0.09 to +0.12 AUROC (13–14/14 subjects).
- Against N = 1000: it costs 2.9 accuracy points (0/14 better, at both layouts), but rejection is unchanged
  (MATCH on both tasks at both layouts).
- Rejection holds even at N = 100, where accuracy drops to LDA-TD's level.
- The full refit (solve) at N = 300 takes 0.5 ms on the laptop. On an M7 it would be roughly 30–60 ms
  (estimate, not measured).

N = 200 at 8 electrodes also passes (acc +2.6, 11/14, p = 0.017), but at 16 electrodes its accuracy is only
a MATCH. Files: `explore/hyser/small.py`, `small_ch{16,8}/test.*`.

**Amputee rejection result.** Code check OK: 0.00 points for both families on both datasets.

| Dataset | Reservoir AUROC | LDA-TD AUROC | Diff | Reservoir better | p | Reading |
|---|---|---|---|---|---|---|
| TMR, within session (6 amputees, 16 of 24 movements known) | **0.842** | 0.748 | +0.093 | 6/6 | 0.031 | **RESERVOIR BETTER** |
| DB3, single session (11 amputees, 2/3 of movements known) | 0.562 | 0.515 | +0.047 | 7/11 | 0.042 | MATCH (7/11 < 9/11) |

- *TMR:* the advantage carries over to amputees (TMR subjects, pre and post surgery averaged), at about
  the size seen in able-bodied subjects (Hyser +0.09 to +0.13).
- *DB3:* both models are close to chance (0.5). DB3's ungated within-session accuracy is low (reservoir
  25–82%), so the known movements aren't separated well enough for a distance score to mean much. The
  reservoir leads slightly, but not reliably.
- *Note:* the number of movements varies by DB3 subject (some amputees did fewer). Subject 1 has 29, of
  which 19 are known. The 2/3 rule was applied per subject.

Files: `explore/amp/open.py`, `explore/amp/{db3,tmr}.*`.

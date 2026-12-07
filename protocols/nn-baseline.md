# Small neural-network baseline: scoping, protocol and results log (Hyser)

Verbatim extract (spelling normalized to US English) from the working log. Each protocol section was written before the run it describes,
and results were appended afterward. The log was not registered externally, so its timing cannot be
independently verified.

Path names in the log refer to the original working tree:

| In the log | In this repository |
|---|---|
| `explore/hyser/nn.py`, `nn2.py` | `hyser/` |
| `explore/hyser/nn_ch*/`, `out*/`, `grow_ch*/`, `free_ch*/` | `results/hyser/` |

---

## Small neural-network baseline: SCOPING DRAFT (2026-11-24), not a protocol yet, nothing run

**Question.** Does a small backprop-trained network, deployed the practical way, match the reservoir at
8–16 electrodes on a new day, for accuracy, adding a gesture and rejecting untrained movement? The fair
version gives it the reservoir's own recalibration: a frozen network with a closed-form readout.

**Candidate models** (same frame inputs as the reservoir: log MAV + log WL per channel per 10 ms frame;
causal; one decision every 50 ms; same continuous streams):
- **NN-frozen (main):** a compact 1-D CNN/TCN trained per subject on day-1 data (cross-entropy), then
  frozen; its penultimate features replace the reservoir state in exactly the same ridge readout,
  pooled recalibration menu, add-a-gesture sums and Mahalanobis rejection. Isolates "learned vs random
  features" with everything else identical.
- **NN-finetune:** the same network, recalibrated on day 2 by fine-tuning all weights for a few epochs
  (the usual deep-learning practice; reported with its compute cost).
- **NN-pretrained (optional):** features trained across the tuning subjects' day-1 data, then a per-user
  ridge readout; the "data from many users" approach. Hyser has only 6 tuning subjects (GRABMyo 10).
- Receptive fields of 200 ms (like LDA's window) and ~1 s (like the reservoir's longest time constant),
  so memory length is not the difference.

**Fairness.** Tuning subjects only, with a fixed search budget comparable to the reservoir's (e.g. ≤ 20
configurations: width, depth, receptive field, learning rate, epochs, weight decay, dropout). Three
random initializations per subject, averaged (the reservoir has one fixed seed; seed spread reported).
Training data augmented by using every 10 ms frame as a sample, the same for all networks.

**Data and metrics.** Hyser D2c at 16 (primary) and 8 electrodes, test subjects 7–20; GRABMyo S2 as a
second dataset if Hyser is informative. Metrics: new-day accuracy; add-a-gesture accuracy (4 s);
rejection AUROC for held-out gestures and free movement; parameters, multiply-adds per decision,
training and recalibration time.

**Reading rule (to fix before running).** Proposal: per metric, NN-frozen better by ≥ 2 points (or 0.02
AUROC) for ≥ 10/14 with p < 0.05 means a trained network beats the reservoir and the paper must say
so; within that margin means "matches without backpropagation"; the reservoir ahead by the same rule
strengthens the claim.

**Decisions (2026-11-24, user accepted the recommendations; still not run):**
- NN-pretrained is **left out of the first round**: 6 Hyser tuning subjects are too few to pretrain on, so it
  would be a weak strawman. It is run on GRABMyo (10 tuning subjects) only if NN-frozen comes within the
  margin of the reservoir or beats it.
- **Hyser first** (16 primary, 8 secondary). GRABMyo S2 follows only if Hyser is close or the network wins.
- **Search budget: 20 configurations** per network type, chosen on Hyser tuning subjects 1–6, at 16
  electrodes; the chosen configuration is reused at 8.
- The reading rule above is adopted as written. Before running, this draft becomes the protocol, with the
  configuration grid listed.
**Tooling:** PyTorch on CPU (or Apple MPS) via uvx; per-subject training is small (~5k decisions on day 1).

## Small neural-network baseline: protocol (2026-11-24), written before any network was trained

Supersedes the scoping draft above where they differ. **Not run until the user says go.**

**Question.** With everything else held equal, do features *learned by backpropagation* beat the
reservoir's *fixed random* features at 8–16 electrodes on a new day?

**What is held identical to the reservoir (comparability).**
- *Inputs:* the same 10 ms frames (log MAV + log WL per channel, 2 × channels), normalized the same way
  (day-1 or calibration statistics, a tuned option as for the reservoir).
- *Causality and streams:* the network runs causally over the same continuous streams, never reset at
  trial boundaries, and is read at the same decision frames (every 50 ms; first 200 ms of each trial
  unscored). Its receptive field sees only past frames.
- *Readout:* the network's last hidden layer is **1000 tanh units**, the size and nonlinearity of the
  reservoir state, and the readout input is $[1, u_t, h_t]$, as for the reservoir $[1, u_t, x_t]$. The readout,
  ridge grid, pooled recalibration menu, per-day rescaling, votes, add-a-gesture running sums and
  Mahalanobis rejection score are the **same code** as the reservoir's, with $h_t$ in place of $x_t$.
- *Memory:* receptive field 200 ms or 1 s (the reservoir's slowest time constant is ~1 s); both are in the grid.
- *Compute cap:* ≤ 675k multiply-adds per decision at 16 electrodes, the reservoir's own cost (~135k per
  10 ms frame: 10% of a 1000 × 1000 recurrent matrix plus 1000 × 32 input weights). Configurations over the
  cap are not in the grid (largest in the grid, 64 channels and 1 s: ~80k per frame for the convolutions,
  computed every frame, plus 64k for the 1000-unit layer at each decision, ≈ 0.46M per decision).
  Trainable parameters are reported.
- *Data:* the network is trained only on the same day-1 training data the reservoir readout sees (both
  repetitions; for add-a-gesture and rejection, only the known gestures). Every 10 ms frame is a training
  sample (the readout still uses only the decision rows).

**NN-frozen (primary).** Causal dilated 1-D convolutional network (TCN) over frames → 1000-unit tanh layer →
softmax over the training gestures, trained with cross-entropy (Adam). After training the softmax head is
discarded and the 1000 tanh units become $h_t$. Grid, 20 configurations chosen on Hyser tuning subjects 1–6
at 16 electrodes by D2c accuracy (jointly with the readout menu, as the reservoir's settings were):

| Factor | Values |
|---|---|
| Channels per conv layer | 32, 64 |
| Receptive field (kernel 3) | 210 ms: dilations 1, 2, 3, 4 (21 frames); 1.01 s: dilations 1, 2, 4, 8, 16, 19 (101 frames) |
| Dropout before the 1000-unit layer | 0, 0.3 |
| Epochs (lr 1e-3, weight decay 1e-4, batch 256) | 20, 60 |
| + 4 extra | 64 channels, 1 s, dropout 0.3, 60 epochs, with weight decay 1e-3 / lr 3e-4 / dropout 0.5 / 120 epochs |

The chosen configuration is reused unchanged at 8 electrodes (its compute is lower there). Three
initializations per subject; metrics are averaged over them per subject (spread reported).

**NN-finetune (secondary).** The chosen network with its softmax head, recalibrated on day 2 by
fine-tuning all weights on the calibration repetition, with or without day-1 data replayed
(the pooling analog): lr ∈ {1e-4, 1e-3} × epochs ∈ {5, 20} × replay ∈ {no, yes} = 8 settings, chosen on
tuning subjects. Its cost (time per recalibration) is reported next to the closed-form solves.

**Primary comparison:** Hyser D2c accuracy at 16 electrodes, NN-frozen vs reservoir, test subjects 7–20.
- **Network wins** if better by ≥ 2 points for ≥ 10/14 with Wilcoxon p < 0.05: the paper must then state
  that a trained network beats the reservoir.
- **Reservoir wins** by the same rule reversed.
- Otherwise **match**: "the reservoir matches a trained network without backpropagation."

**Secondary** (same rule, AUROC margin 0.02): 8 electrodes; NN-finetune; add-a-gesture accuracy at 4 s
(splits as in the grow study); rejection AUROC for held-out gestures and for free movement; each also
against LDA-TD. Compute, parameters and training/recalibration time for all.

**Then:** GRABMyo S2 (same rules, 33 test subjects) and the NN-pretrained variant only if a Hyser primary
or rejection result is a match or a network win.

**Known risks.** The network gets per-subject training on ~2.5 min of day-1 data per class set, which may
be too little for it; that is the realistic per-user budget, and NN-pretrained exists for the other case.
Seeds make the network nondeterministic, hence three initializations.

**Files:** `explore/hyser/nn.py` (PyTorch on CPU via uvx), results in `explore/hyser/nn_ch{CH}/`.

**Implementation details fixed before the dev run (no results seen):** ReLU convolutions with residual
connections from the second layer on; causal "valid" convolutions over the zero-padded stream; one
optimization step = 8 random stream windows of 256 target frames (2,048 frames; replaces "batch 256");
steps per epoch = training frames / 2,048. Parameters: 79k (32 ch, 210 ms) to 167k (64 ch, 1 s);
multiply-adds per decision at 16 electrodes 93k to 402k (cap 675k). Stage 1 runs the dev selection and
the primary test (16 and 8 electrodes); fine-tuning, add-a-gesture and rejection follow as stage 2.
A one-subject, one-epoch smoke test (subject 1, a tuning subject) checked the pipeline only.

**NN dev (subjects 1–6, 16 electrodes, 20 configurations × 3 seeds, 21 min):** best D2c 86.2%
(64 channels, 210 ms, dropout 0.3, 60 epochs; calibration normalization, ridge 0.001, calibration-only
readout, vote 5), against the locked reservoir 91.3% and LDA-TD 88.3% on the same subjects. All 20
configurations scored 83.2–86.2%; the 210 ms networks did better than the 1 s ones. Training took
2–24 s per network on a laptop CPU.

**NN stage 1 result (test subjects 7–20): RESERVOIR WINS at both electrode counts.**

| Electrodes | NN-frozen | Reservoir | LDA-TD | NN − reservoir | NN better | p |
|---|---|---|---|---|---|---|
| **16** | 83.1 | **87.7** | 82.7 | −4.6 | 0/14 | 0.0001 |
| 8 | 78.7 | **82.9** | 76.3 | −4.2 | 1/14 | 0.0009 |

The trained network (64 channels, 210 ms; 142k parameters, 279k multiply-adds per decision, 41% of the
reservoir's) used the same readout and recalibration code. It roughly matched LDA-TD at 16 electrodes
(+0.5, 9/14) and beat it at 8 (+2.4, 10/14, p = 0.049); seed spread 0.9 points. Per the protocol, GRABMyo
and NN-pretrained are not triggered (they run only on a match or a network win). Caveat: the networks were
trained per subject on day-1 data only (~2.3 min per gesture set), the realistic per-user budget; a
network pretrained on many users was not tested.

## NN stage 2 (2026-11-24), written before running: fine-tuning and rejection

Same network configuration (chosen in stage 1), same seeds, 16 electrodes primary, 8 secondary.

1. **NN-finetune:** the stage-1 network with its softmax head, fine-tuned on day-2 repetition 1 (all weights).
   Settings chosen on subjects 1–6 from lr {1e-4, 1e-3} × epochs {5, 20} × day-1 replay {no, yes}
   (replay: half of each step's windows from the day-1 stream) × input normalization {day 1, calibration}
   × vote {1, 3, 5}. Decisions from the softmax head. Fine-tuning time reported. Compared with the reservoir's
   locked D2c result.
2. **Rejection, held-out gestures:** the same splits as the grow study (24 known); the network is trained
   on the known gestures' day-1 data only, per split and seed. Its features go through the same readout
   (its stage-1 locked readout choice) and the locked Mahalanobis distance score. AUROC vs the reservoir's
   (`grow_ch*/test.json`).
3. **Rejection, free movement:** the stage-1 network (trained on all gestures), same readout and score,
   day-2 random-task recordings interleaved as in the free-movement study. AUROC vs the reservoir's
   (`free_ch*/test.json`).

Reading rule as in the protocol: 2 points (accuracy) or 0.02 AUROC, ≥ 10/14, p < 0.05. Items 2–3 need no
choices; they are run on subjects 1–6 first as a code check only.

**NN stage 2, tuning subjects 1–6 (16 electrodes):** fine-tuning chose lr 1e-3, 20 epochs, no replay,
day-1 normalization, vote 5 (85.0%; the largest lr and epoch count in the grid, an edge noted, not
extended). Code check: held-out AUROC NN 0.845 vs reservoir 0.923 (LDA-TD 0.776); free movement 0.877 vs
0.973 (LDA-TD 0.908). Fine-tuning took 1.4 s per recalibration.

**NN stage 2 result (test subjects 7–20): RESERVOIR WINS on every secondary.**

| Electrodes | Metric | Network | Reservoir | LDA-TD | Network better | p |
|---|---|---|---|---|---|---|
| 16 | Fine-tuned, new-day accuracy | 81.5 | **87.7** | 82.7 | 0/14 | 0.0001 |
| 16 | Held-out gesture AUROC | 0.804 | **0.896** | 0.768 | 0/14 | 0.0001 |
| 16 | Free-movement AUROC | 0.826 | **0.946** | 0.858 | 0/14 | 0.0001 |
| 8 | Fine-tuned, new-day accuracy | 74.3 | **82.9** | 76.3 | 1/14 | 0.0002 |
| 8 | Held-out gesture AUROC | 0.772 | **0.849** | 0.752 | 1/14 | 0.0002 |
| 8 | Free-movement AUROC | 0.793 | **0.915** | 0.808 | 0/14 | 0.0001 |

Fine-tuning all weights (1.4–1.6 s per recalibration) was worse than the frozen network with a closed-form
readout (81.5 vs 83.1 at 16), and below LDA-TD. The network's rejection sat between LDA-TD and the reservoir
for held-out gestures, and at or below LDA-TD for free movement. The rejection advantage is therefore a
property of the reservoir's features, not of the shared readout and distance score.

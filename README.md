# Reservoir computing for sparse-electrode, cross-day myoelectric control and rejection of untrained movement

Code, locked settings, per-subject results and protocol logs for the preprint
*When does reservoir computing help myoelectric control? Sparse-electrode, cross-day gesture decoding
and rejection of untrained movement* (G. Rose, Zenodo, [doi:10.5281/zenodo.24958043](https://doi.org/10.5281/zenodo.24958043)).

A fixed echo state network (1000 leaky tanh units, ridge readout, closed-form pooled recalibration)
is compared with linear discriminant analysis on Hudgins time-domain features, the clinical
standard, on five public EMG datasets. With 8 to 16 electrodes on a new day, the reservoir is about 5 to 7
points more accurate than LDA (Hyser, 6 electrode layouts, 13 to 14 of 14 test subjects each), and
five control models indicate the gain depends on its recurrent dynamics. The same model adds a gesture from one
4 s hold without stored data, and separates movement it was never trained on from trained gestures much better
than LDA (Hyser, and GRABMyo in a test fixed in advance: 33 of 33 subjects).

## Layout

| Folder | Contents |
|---|---|
| `scripts/` | EMG pipeline: data loaders, causal filtering, continuous streams, LDA-TD / LDA-TDAR, the reservoir, recalibration, tuning and test modes (GRABMyo, DB3, TMR, DELTA), and rejection in amputees (`amp_open.py`) |
| `hyser/` | Hyser gestures (`run.py`), finger force (`force.py`), the onset-timing test (`onset.py`), adding gestures and rejection (`grow.py`, `grow2.py`, `grow3.py`), free movement (`free.py`), rejection controls (`ctrlrej.py`), reservoir size (`small.py`) and the trained-network baseline (`nn.py`, `nn2.py`, PyTorch); they reuse `scripts/emg_amputee.py` |
| `grabmyo/` | Rejection of held-out gestures on GRABMyo (`open.py`) |
| `threshold/` | Rejection thresholds a device can set itself: distance dumps and analyses |
| `results/` | Locked settings (`*choice*.json`, `locked.json`), per-subject test results (`*test*.json`) and run logs, exactly as produced |
| `protocols/` | The working log: each protocol was written before its run and results were appended after (verbatim extract) |
| `paper/` | LaTeX source, bibliography and the figure script |
| `fetch/`, `data/` | Download scripts and expected layouts; datasets are not redistributed |

## Setup

Python 3.10+ with `numpy`, `scipy`, `h5py` and `matplotlib` (`requirements.txt`; `torch` only for the trained-network baseline). With
[uv](https://docs.astral.sh/uv/), no install is needed; prefix commands with
`uvx --with numpy --with scipy --with h5py --with matplotlib`. Run everything from the repository root.

Download the data as described in [`data/README.md`](data/README.md) (`fetch/grabmyo.sh`,
`fetch/hyser.sh`; DB3, TMR and DELTA are downloaded manually).

Every script has a tuning mode (settings chosen on tuning subjects, repetitions or days and
saved to `results/`) and a test mode (scored once with the saved settings). Running a test mode
recomputes the test results from the locked settings already in `results/`. Running a tuning mode
overwrites them.

## Reproducing the paper

| Paper | Command | Output |
|---|---|---|
| Table 2, GRABMyo | `python scripts/emg_stream.py tune`, then `test` | `results/emg/stream-*-results*.json` |
| Table 2, DB3 (shuffled segments) | `python scripts/emg_amputee.py db3s tune`, then `test`; `python scripts/emg_breakdown.py db3s` | `results/emg-amp/db3s-*.json` |
| Table 2, DB3 rest-gated | `python scripts/emg_matched.py db3s clinical` | `results/emg-amp/db3s-clinical.json` |
| Table 2, TMR | `python scripts/emg_amputee.py tmr tune`, then `test`; `python scripts/tmr_calib.py` | `results/emg-amp/tmr-*.json` |
| Table 2, DELTA | `python scripts/emg_amputee.py delta tune`, then `test`; `python scripts/delta_explore.py`; `python scripts/delta_car.py` | `results/emg-amp/delta-*.json` |
| Table 2 and Fig. 1, Hyser 64 electrodes | `python hyser/run.py dev`, then `test` | `results/hyser/out/` |
| Fig. 1, electrode sweep | `CH=32 python hyser/run.py dev`, then `test`; the same for `CH=16` and `CH=8` | `results/hyser/out_ch{32,16,8}/` |
| Table 3, alternative layouts | `CH=16a` (and `16b`, `8a`, `8b`) `python hyser/run.py dev`, then `test` | `results/hyser/out_ch{16a,16b,8a,8b}/` |
| Fig. 2, controls | `CTRL=1 CH=16 python hyser/run.py dev`, then `test` (and `CH=8`); `CTRL=2` for the lagged-TD controls | `results/hyser/out_ch{16,8}_ctrl{,2}/` |
| Fig. 3, finger force | `CH=16 python hyser/force.py dev`, then `test`; `CH=64` likewise; `CTRL=1 CH=16` for the controls | `results/hyser/force_ch*/` |
| Onset-timing test (Discussion) | `CH=16 python hyser/onset.py` (and `CH=8`, `CH=64`) | `results/hyser/out*/onset.json` |
| Table 6 and rejection on Hyser (held-out gestures) | `CH=16 python hyser/grow.py dev` (chooses the score), then `test`; `CH=8`, `CH=64` `test` | `results/hyser/grow_ch{16,8,64}/` |
| Added-gesture reweighting (exploratory) | `CH=16 python hyser/grow2.py dev`, then `test` (and `CH=8`, `CH=64`) | `results/hyser/grow_ch*/followup_*` |
| Fig. 4, rejection on GRABMyo (fixed in advance) | `python grabmyo/open.py test` (`dev` = code check) | `results/grabmyo/open/` |
| Table 8, thresholds (exploratory) | `CH=16 python threshold/hyser_dump.py dev` and `test`; `python threshold/grabmyo_dump.py dev` and `test`; then `python threshold/analyze.py` and `python threshold/analyze2.py` | `results/threshold/result*.{txt,json}` |
| Table 4, trained-network baseline | `CH=16 python hyser/nn.py dev` (chooses the network), then `CH=16` and `CH=8` `python hyser/nn.py test`; `CH=16 python hyser/nn2.py dev` (chooses fine-tuning), then `test` at 16 and 8 | `results/hyser/nn_ch{16,8}/` |
| Free finger movement | `CH=16 python hyser/free.py test` (and `CH=8`, `CH=64`; `dev` = code check); needs `results/threshold/result2.json` | `results/hyser/free_ch{16,8,64}/` |
| Short-hold fix: zero-state teaching (exploratory) | `CH=16 python hyser/grow3.py dev` (chooses the variants), then `test` (and `CH=8`, `CH=64`) | `results/hyser/grow_ch*/shortdemo_*` |
| Table 7, rejection controls | `CH=16 python hyser/ctrlrej.py test` (and `CH=8`; `dev` = code check) | `results/hyser/ctrlrej_ch{16,8}/` |
| Rejection in amputees | `python scripts/amp_open.py db3` and `tmr` | `results/emg-amp/open/` |
| Table 5, reservoir size | `CH=16 python hyser/small.py dev` (chooses the ridge per size), then `test` (and `CH=8`) | `results/hyser/small_ch{16,8}/` |
| Figures | `python paper/make_figs.py` | `paper/figs/*.pdf` |
| PDF | `cd paper && tectonic main.tex` (or `latexmk -pdf main.tex`) | `paper/main.pdf` |

`WORKERS=N` sets the number of parallel processes (default 3 to 6). Hyser runs take a few
minutes per layout on a laptop. The GRABMyo reservoir test takes about 10 minutes.

## Notes

- Results are deterministic: the reservoir uses a fixed seed (42), and stream orders use fixed seeds.
- The protocol logs are verbatim. They refer to paths in the original working tree (a mapping
  is at the top of each file), and a few entries mention related work done in the same project.
- The logs were not registered externally, so the claim that each protocol preceded its test run
  rests on the author's record.

## Data licenses and citations

GRABMyo (Pradhan, He & Jiang 2022, PhysioNet), Ninapro DB3 (Atzori et al. 2014), TMR (Simon et al.
2023; Kuiken & Hargrove, openICPSR 184165), DELTA (Di Domenico et al. 2024; Zenodo 10801000,
CC BY 4.0), Hyser (Jiang et al. 2021, PhysioNet, ODC-By 1.0). Full references are in
`paper/refs.bib`. Each dataset's own terms apply.

## License

Code and documentation: Apache License 2.0 (`LICENSE`), copyright 2026 Gavin Rose. The datasets are not
redistributed and keep their own licenses (above).

## AI assistance
Claude (Anthropic) helped write the documentation for this project.

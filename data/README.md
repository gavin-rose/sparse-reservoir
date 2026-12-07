# Data

Datasets are not redistributed here. Download each from its source into this folder:

| Dataset | Source | Expected layout |
|---|---|---|
| GRABMyo v1.1.0 | PhysioNet, `fetch/grabmyo.sh` | `data/grabmyo/Session{1,2,3}/session{s}_participant{p}/session{s}_participant{p}_gesture{g}_trial{t}.{hea,dat}` |
| Ninapro DB3 | [ninapro.hevs.ch](https://ninapro.hevs.ch) (registration required; cite Atzori et al. 2014) | `data/db3/s{N}/DB3_s{N}/S{N}_E{1,2}_A1.mat` |
| TMR (openICPSR 184165, V1.1) | [openICPSR](https://www.openicpsr.org/openicpsr/project/184165) (login required; cite Simon et al. 2023) | `data/tmr/mat/TR{N}_{pre,post}TMR_32chanEMG.mat` |
| DELTA | [Zenodo 10.5281/zenodo.10801000](https://doi.org/10.5281/zenodo.10801000), CC BY 4.0 | `data/delta/DELTA/P{NN}/{day}/P{NN}_{0day}.h5` (for example `P01/0/P01_00.h5`) |
| Hyser v2.0.0 | PhysioNet, `fetch/hyser.sh` | `data/hyser/pr_dataset/...`, `data/hyser/1dof_dataset/...`, `data/hyser/random_dataset/subject*_session2/...` (day-2 random task only) |

Everything in this folder except this README is ignored by git.

#!/usr/bin/env bash
# Hyser v2.0.0 (Jiang et al., IEEE TNSRE 2021), PhysioNet, ODC-By 1.0. Only the files this study uses:
#   pattern recognition, hold ("maintenance") trials, preprocessed EMG + labels   (about 11 GB)
#   1DOF finger force, preprocessed EMG + force                                     (about 16 GB)
#   random task, day 2 only, preprocessed EMG + force                              (about 2.5 GB)
# The full dataset is about 143 GB; this script skips everything else.
#   fetch/hyser.sh              -> data/hyser/pr_dataset/..., 1dof_dataset/..., random_dataset/...
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://physionet.org/files/hd-semg/2.0.0
DEST=data/hyser
mkdir -p "$DEST"
curl -sfL "$BASE/RECORDS" -o "$DEST/RECORDS"
{
  grep -E '^pr_dataset/.*/maintenance_preprocess_sample' "$DEST/RECORDS" | sed 's/$/.hea/;p;s/\.hea$/.dat/'
  grep -E '^1dof_dataset/.*/1dof_(preprocess|force)_' "$DEST/RECORDS" | sed 's/$/.hea/;p;s/\.hea$/.dat/'
  grep -E '^random_dataset/.*_session2/random_(preprocess|force)_' "$DEST/RECORDS" | sed 's/$/.hea/;p;s/\.hea$/.dat/'
  for s in $(seq -w 1 20); do for k in 1 2; do echo "pr_dataset/subject${s}_session$k/label_maintenance.txt"; done; done
} > "$DEST/files.txt"
echo "$(wc -l < "$DEST/files.txt") files to fetch"
cd "$DEST"
xargs -n 1 -P 8 sh -c 'test -s "$1" || curl -sfL --retry 3 --create-dirs -o "$1" "'"$BASE"'/$1" || echo "FAIL $1"' _ < files.txt
echo done

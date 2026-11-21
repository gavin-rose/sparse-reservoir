#!/usr/bin/env bash
# GRABMyo v1.1.0 (Pradhan, He & Jiang, Sci Data 2022), PhysioNet, all 43 participants (about 9.4 GB).
# https://physionet.org/content/grabmyo/1.1.0/   Licence: see the PhysioNet page (attribution required).
#   fetch/grabmyo.sh            -> data/grabmyo/Session{1,2,3}/session{s}_participant{p}/...
set -euo pipefail
cd "$(dirname "$0")/.."
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P data/grabmyo https://physionet.org/files/grabmyo/1.1.0/

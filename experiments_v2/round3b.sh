#!/usr/bin/env bash
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio
python -m experiments_v2.run B1 B2 B3
echo "### combos trained"
python -m experiments_v2.evaluate_shift B1 B2 B3
echo "### ROUND3B DONE"

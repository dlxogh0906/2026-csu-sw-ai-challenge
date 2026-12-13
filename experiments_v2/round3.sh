#!/usr/bin/env bash
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio
python -m experiments_v2.run A0 A1 A2 A3
echo "### ROUND3 DONE"

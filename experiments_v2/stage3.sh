#!/usr/bin/env bash
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio
echo "### C1 multiseed"
python -m experiments_v2.followup seeds C1
echo "### pseudo-OOD"
python -m experiments_v2.followup ood C1 E10a E11 E12
echo "### STAGE3 DONE"

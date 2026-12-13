#!/usr/bin/env bash
# E14 배치가 끝나면 teacher를 다시 학습하고 E13, 그리고 후속 검증까지 이어서 돌린다.
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio

while pgrep -f "experiments_v2.run E14" > /dev/null; do sleep 15; done
echo "### teacher retry"
python -m experiments_v2.prepare teacher
echo "### E13 retry"
python -m experiments_v2.run E13
echo "### multiseed"
python -m experiments_v2.followup seeds E10a E8a
echo "### pseudo-OOD"
python -m experiments_v2.followup ood BASE E10a E11 E12
echo "### ALL DONE v2"

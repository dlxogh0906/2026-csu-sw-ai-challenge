#!/usr/bin/env bash
# E8b가 끝난 뒤 나머지 실험을 순서대로 실행한다.
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio

while pgrep -f "experiments_v2.run BASE" > /dev/null; do sleep 15; done
echo "### E9 / E10"
python -m experiments_v2.run E9a E9b E10a E10b
echo "### pseudo-domain groups"
python -m experiments_v2.prepare groups
echo "### E11 / E12"
python -m experiments_v2.run E11 E11b E12
echo "### teacher for E13"
python -m experiments_v2.prepare teacher
echo "### E13"
python -m experiments_v2.run E13
echo "### E14"
python -m experiments_v2.run E14_convnext E14_mbconv E14_eca
echo "### ALL DONE"

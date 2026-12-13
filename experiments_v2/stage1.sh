#!/usr/bin/env bash
# 대기 루프 없음. 순서대로 바로 실행한다.
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio
echo "### ConvNeXt scale-up"
python -m experiments_v2.run E14_convnext_w32 E14_convnext_w36
echo "### teacher"
python -m experiments_v2.prepare teacher
echo "### E13 distillation"
python -m experiments_v2.run E13
echo "### STAGE1 DONE"

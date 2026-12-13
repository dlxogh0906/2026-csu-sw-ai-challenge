#!/usr/bin/env bash
# 앞선 큐가 모두 끝난 뒤 더 큰 ConvNeXt 두 개를 돌린다.
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio
while pgrep -f "experiments_v2\.(run|followup|prepare)" > /dev/null; do sleep 20; done
echo "### ConvNeXt scale-up"
python -m experiments_v2.run E14_convnext_w32 E14_convnext_w36
echo "### ALL DONE scale"

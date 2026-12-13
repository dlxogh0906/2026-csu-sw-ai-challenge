#!/usr/bin/env bash
set -u
cd /mnt/2/dacon_lee/2026-csu-sw-ai-challenge
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio
echo "### ConvNeXt teacher"
python -m experiments_v2.prepare teacher_convnext
echo "### combinations"
python -m experiments_v2.run C1 C2
echo "### multiseed final candidates"
python -m experiments_v2.followup seeds E14_convnext_w32 E14_convnext_w36 E8a
echo "### pseudo-OOD"
python -m experiments_v2.followup ood E14_convnext_w32 E10a E11 E12
echo "### STAGE2 DONE"

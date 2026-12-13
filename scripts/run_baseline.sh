#!/usr/bin/env bash
# baseline 노트북을 실행합니다. 먼저 conda activate spatial-audio 를 하세요.
#   scripts/run_baseline.sh                  전체 학습(16 epoch)과 submission.csv 생성
#   FAST_DEV_RUN=1 scripts/run_baseline.sh   빠른 동작 확인
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export KAGGLE_DATA_DIR="$PWD"
export KAGGLE_WORK_DIR="$PWD/artifacts"
export NOTEBOOK_NUM_WORKERS="${NOTEBOOK_NUM_WORKERS:-8}"
mkdir -p "$KAGGLE_WORK_DIR"

jupyter nbconvert --to notebook --execute notebooks/spatial-audio-baseline.ipynb \
  --output-dir artifacts --output baseline-executed.ipynb \
  --ExecutePreprocessor.timeout=-1

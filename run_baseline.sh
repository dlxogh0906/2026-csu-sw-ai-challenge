#!/usr/bin/env bash
# 로컬에서 spatial-audio-baseline.ipynb 를 실행합니다.
#   ./run_baseline.sh            전체 학습(16 epoch) + submission.csv 생성
#   FAST_DEV_RUN=1 ./run_baseline.sh   빠른 동작 확인용
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /home/kwy00/anaconda3/etc/profile.d/conda.sh
conda activate spatial-audio

export KAGGLE_DATA_DIR="$PROJECT_DIR"
export KAGGLE_WORK_DIR="$PROJECT_DIR/artifacts"
export NOTEBOOK_NUM_WORKERS="${NOTEBOOK_NUM_WORKERS:-8}"
mkdir -p "$KAGGLE_WORK_DIR"

cd "$PROJECT_DIR"
jupyter nbconvert --to notebook --execute spatial-audio-baseline.ipynb \
  --output "artifacts/baseline-executed.ipynb" \
  --ExecutePreprocessor.timeout=-1

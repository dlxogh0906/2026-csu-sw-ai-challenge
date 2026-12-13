#!/usr/bin/env bash
# 라운드 2~3 실험을 순서대로 실행합니다. 먼저 conda activate spatial-audio 를 하세요.
#   scripts/run_experiments.sh round2   teacher 학습, E8~E14, C1~C2
#   scripts/run_experiments.sh checks   여러 시드와 pseudo-OOD 검증 (round2 이후)
#   scripts/run_experiments.sh round3   A0~A3, B1~B3와 손상 검증셋 평가 (round2 이후)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

case "${1:-}" in
  round2)
    python -m experiments.round2.prepare groups teacher teacher_convnext
    python -m experiments.round2.run BASE E8_0 E8a E8b E9a E9b E10a E10b E11 E11b E12 E13
    python -m experiments.round2.run E14_convnext E14_mbconv E14_eca E14_convnext_w32 E14_convnext_w36
    python -m experiments.round2.run C1 C2
    ;;
  checks)
    python -m experiments.round2.followup seeds E10a E8a E14_convnext_w32 E14_convnext_w36 C1
    python -m experiments.round2.followup ood BASE E10a E11 E12 E14_convnext_w32 C1
    ;;
  round3)
    python -m experiments.round2.run A0 A1 A2 A3 B1 B2 B3
    python -m experiments.round2.evaluate_shift C1 A0 A1 A2 A3 B1 B2 B3
    ;;
  *)
    echo "사용법: $0 {round2|checks|round3}" >&2
    exit 1
    ;;
esac

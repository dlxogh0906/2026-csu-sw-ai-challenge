<div align="center">

# 🎧 2026 조선대학교 SW중심대학 AI Challenge

### 스테레오 오디오에서 소리의 종류와 방향을 동시에 예측하기

![Public](https://img.shields.io/badge/Public-0.72191-1F6FEB)
![MMAC](https://img.shields.io/badge/89.65_MMAC-limit_100-2DA44E)
![Params](https://img.shields.io/badge/params-132K-8250DF)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/task-dark.svg">
  <img src="assets/task-light.svg" width="100%" alt="청자를 중심으로 -80도부터 80도까지 25개 방위각이 펼쳐진 그림">
</picture>

## 📌 결과

| | 공식 baseline | 라운드 1 | **라운드 2 (Public 최고)** |
|---|---:|---:|---:|
| Public 점수 | 0.62183 | 0.71274 | **0.72191** |
| 파라미터 | 73,697 | 73,697 | 132,157 |
| 추론 연산량 (Mirror TTA 포함) | 62.74 MMAC | 62.74 MMAC | 89.65 MMAC |

사전학습 가중치와 외부 데이터 없이 대회 학습 데이터만 썼습니다. 점수는 2026-09-10 기록 기준입니다.

## 🎯 과제

| 항목 | 내용 |
|---|---|
| 입력 | 약 2초, 16 kHz, 스테레오 PCM WAV |
| 출력 | `sound_class` 8종, `azimuth` 25종 |
| 소리 종류 | speech, dog_bark, alarm, knock, footsteps, running_water, engine, typing |
| 데이터 | 학습 12,000개, 평가 5,000개 (Public 1,000 / Private 4,000) |
| 지표 | Joint Macro-F1. 종류가 맞고 각도 오차가 5°, 10°, 20° 이내일 때의 점수를 평균 |
| 제약 | 오디오 1개당 추론 연산량 100 MMAC 이하 |

Private 데이터는 학습에 없던 HRTF, 배경 녹음, 실내 음향으로 구성됩니다. 그래서 처음 듣는 환경에서도 버티는 것이 중요합니다.

## 🧠 모델

방향은 좌우 귀의 차이에 있고, 소리 종류는 좌우를 합친 소리에 있습니다. 그래서 인코더를 둘로 나눴습니다.

```mermaid
flowchart LR
    A["🎧 스테레오 오디오<br/>2초"] --> B["공간 특징 5채널<br/>L/R log-mel · ILD<br/>cos IPD · sin IPD"]
    A --> C["의미 특징 1채널<br/>좌우 평균 파워 log-mel"]
    B --> D["DS-CNN<br/>31.37 MMAC × 2회"]
    C --> E["ConvNeXt<br/>26.91 MMAC × 1회"]
    D --> F["기대 효용 디코더"] --> G["🧭 azimuth"]
    E --> H["🔊 sound_class"]
    T["ConvNeXt teacher<br/>학습할 때만 사용"] -. 지식 증류 .-> E
```

- **Mirror TTA**: 좌우를 바꾼 입력도 추론해 평균합니다. 의미 특징은 좌우를 바꿔도 같으므로 한 번만 계산합니다.
- **기대 효용 디코더**: 확률이 가장 높은 각도 대신, 지표의 허용 오차에서 기대 점수가 가장 높은 각도를 고릅니다.
- **지식 증류**: 더 넓은 ConvNeXt의 예측을 작은 모델이 따라 배웁니다.

## 📈 점수를 올린 과정

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/progress-dark.svg">
  <img src="assets/progress-light.svg" width="100%" alt="검증 점수가 0.6929에서 0.8422로 오른 과정">
</picture>

마지막 B1은 잔향과 배경 잡음 증강을 더한 모델입니다. 일부러 손상시킨 검증셋에서 0.7450 → **0.7837**로 올랐지만, 기록 시점에는 아직 제출하지 않아 Public 점수가 없습니다.

<details>
<summary><b>시도했지만 채택하지 않은 방법</b></summary>

<br>

| 방법 | 결과 |
|---|---|
| GCC-PHAT | 이미 쓰는 IPD 특징과 정보가 겹침 |
| 각도 지표를 반영한 loss | 각도는 좋아졌지만 소리 종류 점수가 떨어짐 |
| Tiny Conformer | 같은 epoch에서 0.016~0.023 하락 |
| PCGrad, GradNorm | 두 과제의 gradient가 거의 직교해 풀 충돌이 없었음 |
| 2단계 학습 | 각도 오차가 3.3°에서 4.3°로 커짐 |
| SupCon (ConvNeXt) | 0.8187 → 0.8051 |

전체 비교는 [라운드 1](results/round1/SUMMARY.md)과 [라운드 2~3](results/round2/SUMMARY.md) 문서에 있습니다.

</details>

## 💡 배운 점: 검증 점수를 그대로 믿지 말 것

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gap-dark.svg">
  <img src="assets/gap-light.svg" width="100%" alt="네 모델의 검증 점수와 Public 점수 비교">
</picture>

검증 점수 2위였던 E14d가 Public에서는 네 모델 중 가장 낮았습니다. 모델을 키우기만 하면 Public 점수가 떨어졌고, 지식 증류를 함께 썼을 때만 올랐습니다. 이후에는 잔향과 잡음을 넣은 손상 검증셋을 기준으로 모델을 골랐습니다.

## 🚀 실행 방법

**1. 환경 설치**

```bash
conda env create -f environment.yml
conda activate spatial-audio
```

**2. 학습된 모델로 바로 예측**

Public 최고점(0.72191) 모델의 가중치가 [`weights/round2_c1.pt`](weights/round2_c1.pt)에 있습니다(0.6 MB). 대회 데이터나 재학습 없이 2초, 16 kHz, 스테레오 16-bit WAV에 바로 쓸 수 있고 CPU에서도 돌아갑니다.

```bash
python -m experiments.round2.predict clip.wav
```

```text
              file   sound_class  azimuth
test_260909001.wav running_water       15
```

`test.csv`와 `test_audio/`가 있으면 `--submission out.csv`로 제출 파일을 만듭니다. CPU로 만든 결과는 실제 제출본과 5,000개 중 4,999개가 같았습니다.

**3. 데이터 배치 (학습할 때)**

대회 데이터는 저장소에 없습니다. 내려받아 압축을 풀고 루트에 두세요.

```text
├── train.csv  test.csv  sample_submission.csv  class_map.csv
├── train_audio/   # train_*.wav
└── test_audio/    # test_*.wav
```

**4. 학습과 제출 파일 생성**

```bash
# 지식 증류용 teacher 학습 (처음 한 번 필수)
python -m experiments.round2.prepare teacher_convnext

# Public 최고 모델 → submission_round2.csv
python -m experiments.round2.final_model C1 34 round2

# 잔향·잡음 증강 모델 → submission_b1.csv
python -m experiments.round2.final_model B1 34 b1
```

시드는 17로 고정했지만, GPU와 라이브러리 버전에 따라 다시 학습한 결과가 조금 다를 수 있습니다.

<details>
<summary><b>개별 실험과 테스트</b></summary>

<br>

```bash
python -m experiments.round2.run C1 B1              # 9,600개 학습, 2,400개 검증
python -m experiments.round2.evaluate_shift C1 B1   # 손상 검증셋 평가 (위 실험을 먼저 실행)
python -m pytest -q                                   # 단위 테스트 26개

scripts/run_experiments.sh round2               # 라운드 2 실험 전체
scripts/run_experiments.sh round3               # 라운드 3 실험 전체 (round2 이후)
```

실험 설정은 [`experiments/round2/run.py`](experiments/round2/run.py)의 `CONFIGS`에 있습니다.

</details>

## 📁 저장소 구조

```text
├── spatial_audio/          # 공통 코드
│   ├── features.py         #   공간 특징 추출 (log-mel, ILD, IPD)
│   ├── acoustic_aug.py     #   잔향·잡음 증강
│   ├── dual_branch.py      #   2갈래 모델
│   ├── losses.py           #   지식 증류, SupCon
│   ├── round2_trainer.py   #   라운드 2~3 학습
│   └── metrics.py          #   대회 지표와 기대 효용 디코더
├── experiments/            # 실행 스크립트
│   ├── round1/             #   E0~E7
│   └── round2/             #   E8~E14, A, B, C와 최종 모델
├── weights/                # Public 최고 모델 가중치
├── results/                # 실험별 설정, 점수, 리포트
├── notebooks/              # baseline, 라운드 1 최종 모델
├── scripts/                # 실험 일괄 실행
├── tests/                  # 단위 테스트
└── docs/                   # 인수인계 문서, 사전 조사와 전략
```

`results/`의 각 실험 폴더에는 설정(`config.json`), 점수(`metrics.json`), 분석(`report.md`)이 있습니다. 일부 폴더에는 리포트가 없습니다.

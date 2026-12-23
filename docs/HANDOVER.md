# 인수인계 — 2026 CSU SW AI Challenge, 공간 오디오

작성 2026-09-10 01:10. 대상 독자는 이 대회를 이어받는 사람.

---

## 1. 지금 상태 한 줄

Public 최고 **0.72191** (`submission_round2.csv`). 공식 baseline 0.62183에서 시작해
두 라운드로 올렸다. 아직 제출하지 않은 더 나은 후보(B1)가 준비돼 있다.

| 시점 | Public |
|---|---|
| 공식 baseline | 0.62183 |
| 라운드 1 최종 | 0.71274 |
| **라운드 2 최종 (현재 최고)** | **0.72191** |
| 라운드 3 B1 (미제출) | 검증 0.8422 / corrupted 0.7837 |

---

## 2. 과제 요약

입력은 2초, 16 kHz, stereo PCM WAV. 출력은 sound_class 8종과 azimuth 25종이다.
Azimuth는 `-80 -65 -55 -45 -40 -35 -30 -25 -20 -15 -10 -5 0 5 10 15 20 25 30 35 40 45 55 65 80`이고
**circular wrap-around가 없다.** `|-80 - (+80)| = 160`이다.

지표는 Joint Macro-F1이다. tolerance 5도, 10도, 20도 각각에서 class가 맞고 각도 오차가
허용치 이내인 것만 TP로 세어 8개 class F1을 macro 평균하고, 세 tolerance를 다시 평균한다.

제약은 추론 100 MMAC/clip. TTA를 쓰면 모든 forward를 합산한다.

외부 데이터, 외부 HRTF/RIR, pretrained weight 일체 금지. 모든 가중치는 대회 train으로만
학습했다.

데이터는 완전 균형이다. train 12,000개가 class당 1,500개, (class × azimuth) 200개 조합마다
정확히 60개다. test는 5,000개이고 8로도 200으로도 나누어떨어지므로 균형일 가능성이 높다.

---

## 3. 실행 방법

```bash
conda env create -f environment.yml     # 또는 conda create -n spatial-audio python=3.11
conda activate spatial-audio
python -m pytest tests/test_all.py -q      # 단위 테스트 26개
```

원본 오디오(`train_audio/`, `test_audio/`)를 프로젝트 루트에 두면 첫 실행 때
`artifacts/cache/`에 파형 캐시가 5초 만에 생성된다. 저장소에는 오디오와 캐시가 빠져 있다.

```bash
python -m experiments.round2.predict clip.wav       # 공개 가중치(weights/round2_c1.pt)로 바로 예측
python -m experiments.round2.run C1 B1              # 실험 실행 (9,600 학습 / 2,400 채점)
python -m experiments.round2.evaluate_shift C1 B1   # corrupted validation + test 편중
python -m experiments.round2.final_model B1 34 b1   # 12,000 전체 재학습 → submission_b1.csv
python -m experiments.round2.submit_checkpoint C1 x # 저장된 9,600 체크포인트로 즉시 추론
```

실험 설정은 전부 `experiments/round2/run.py`의 `CONFIGS` 딕셔너리에 있다. 각 실험은
`V2Config` dataclass의 필드 하나(조합 실험은 명시된 조합)만 다르다.

**속도**: 34 epoch 학습이 3분 30초다. 파형 12,000개를 int16으로 GPU에 상주시키고
STFT부터 특징 추출까지 배치로 처리하기 때문이다. 원래 baseline 방식이면 20분 넘는다.
이 GPU 경로가 baseline의 CPU 경로와 수치적으로 동일함은
`test_gpu_features_match_baseline_cpu_path`가 보장한다 (최대 오차 1e-3, 평균 2e-7).

---

## 4. 제출본 각각이 어떻게 만들어졌는가

모든 제출본은 **train 12,000개 전부**로 34 epoch 재학습한 모델의 출력이다. 검증 점수는
9,600 학습 / 2,400 채점 실험에서 나온 것이라 제출 모델 자체의 점수가 아니다.
epoch 34는 라운드 1에서 40 epoch 실험으로 정했다.

| 파일 | md5 | 모델 | 검증 Joint | Public |
|---|---|---|---|---|
| `0909_1.csv` | 3d8d0368 | `results/round1/FINAL/final_model.pt` | 0.7745 | 0.71274 |
| `submission_round2.csv` | 427134d7 | `results/round2/FINAL_round2/final_model.pt` | 0.8337 | **0.72191** |
| `submission_e14d.csv` | a11c3123 | `results/round2/FINAL_e14d/final_model.pt` | 0.8187 | 0.69508 |
| `submission_e13.csv` | efe784e1 | `results/round2/FINAL_e13/final_model.pt` | 0.8023 | 0.70266 |
| `submission_c1_valbest.csv` | 1b0f7662 | `results/round2/C1_convnext_kd/best_model.pt` | 0.8327 | 미제출 |
| `submission_E3.csv` | 98611095 | `results/round1/FINAL_E3/final_model.pt` | 0.7531 | 미제출 |
| `submission_round2_prior.csv` | 475df151 | round2 posterior에 prior 보정 | — | 미제출 |

`0909_1.csv`는 라운드 1에서 만든 `submission.csv`를 사용자가 이름만 바꾼 것이다.
`submission_E5.csv`도 같은 내용이다.

### 4.1 `0909_1.csv` — 라운드 1 최종 (Public 0.71274)

official baseline CNN(73,697 파라미터)을 그대로 쓰고 네 가지를 얹었다.

| 변경 | 검증 기여 |
|---|---|
| metric-aware azimuth decoder (기대 효용 최대화) | +0.0058 |
| L/R swap 학습 증강 p=0.5, 각도 부호 반전 | +0.0296 |
| Mirror TTA (2 forward, 각도 재매핑 후 평균) | +0.0237 |
| common-mode FilterAugment (좌우 동일 EQ, 4밴드 ±6 dB) | in-dist 중립, OOD +0.0114 |

특징은 baseline 그대로 5채널이다. L/R log-mel, ILD, cos(IPD), sin(IPD). STFT는
n_fft 512, hop 160, win 400, mel 64밴드 50~7800 Hz. 62.74 MMAC.

기각: GCC-PHAT(2형태), metric-aware azimuth loss(λ 0.1/0.3), tiny Conformer(3형태).

### 4.2 `submission_round2.csv` — 라운드 2 최종 (Public 0.72191, 현재 최고)

라운드 1 레시피를 **전부 유지**하고 구조를 바꿨다.

```
스테레오 2초
 ├─ spatial : L/R log-mel, ILD, cos IPD, sin IPD → official DS-CNN → azimuth head
 └─ semantic: (|L|²+|R|²)/2 의 log-mel          → ConvNeXt w0.32   → class head
증류: ConvNeXt w0.60 teacher (학습 전용), λ=1.0, T=3.0
디코딩: expected-utility decoder + Mirror TTA
```

semantic 입력은 좌우를 합쳐 방향 정보를 지운 것이라 L/R swap에 불변이다. 그래서
Mirror TTA에서 **semantic branch는 1회, spatial branch만 2회** 계산한다.
132,157 파라미터, 89.65 MMAC (semantic 26.91 + spatial 31.37×2).

config는 `experiments/round2/run.py`의 `C1`. 명령은
`python -m experiments.round2.final_model C1 34 round2`.

### 4.3 `submission_e14d.csv` — C1에서 KD만 뺀 것 (Public 0.69508)

### 4.4 `submission_e13.csv` — C1에서 semantic backbone을 DS-CNN으로 낮춘 것 (Public 0.70266)

이 둘은 C1의 성분을 분리하려고 제출했다. 결과는 5절 참조.

---

## 5. 가장 중요한 발견: 검증 지표를 믿을 수 없다

제출 4회로 검증 지표의 신뢰도를 측정했다.

| 모델 | 파라미터 | 검증 Joint | Public |
|---|---|---|---|
| 라운드1 단일 CNN | 73,697 | 0.7745 | 0.71274 |
| E13 dual + DS-CNN + KD | 101,209 | 0.8023 | 0.70266 |
| E14d dual + ConvNeXt, KD 없음 | 132,157 | 0.8187 | 0.69508 |
| C1 dual + ConvNeXt + KD | 132,157 | 0.8337 | **0.72191** |

검증 순위는 C1 > E14d > E13 > 라운드1, Public 순위는 C1 > 라운드1 > E13 > E14d다.
**1위는 맞혔지만 중간 순위가 뒤집혔고 격차를 6배 과대평가했다.**

내가 만든 pseudo-OOD(오디오 특징으로 클러스터링 후 홀드아웃)는 더 나빴다. C1과 라운드1의
차이를 +0.077로 예측했고 실제는 +0.009였다.

**성분은 가법적이지 않다.** C1에서 KD를 빼거나 backbone을 줄이면 둘 다 훨씬 작은
라운드1 모델보다 낮아진다. ConvNeXt는 KD 없이는 과적합하고, DS-CNN은 KD를 줘도
쓸 표현력이 없다. 둘이 함께여야 한다. 한 성분을 뺀 결과를 보고 "그 성분의 기여"라고
분해하면 틀린다.

성격별 전이율은 이렇다.

| 성분 | 성격 | 검증 Δ | Public Δ |
|---|---|---|---|
| L/R swap + Mirror TTA + metric decoder | 과제 구조 | +0.082 | +0.091 |
| Dual branch + ConvNeXt | 용량 | +0.044 | **-0.018** |
| Knowledge Distillation | 정규화 | +0.014 | **+0.027** |

과제 구조를 쓴 것은 1:1로 전이됐고, 용량은 음수, 정규화는 2배로 전이됐다.
(단, 위의 비가법성 경고를 함께 읽을 것.)

---

## 6. test에서 관측되는 편향

모든 모델이 test에서 같은 방향으로 틀린다.

| class | 시간축 변동성 | test 예측 편차 (C1, 기대 625) |
|---|---|---|
| engine | 0.118 (최저권) | **+227** |
| footsteps | 0.160 | +199 |
| running_water | 0.113 | +27 |
| knock | 0.199 | -80 |
| speech | 0.205 (최고) | **-119** |
| dog_bark | 0.191 | -130 |

시간축 변동성이 낮은 class가 과대예측되고 높은 class가 과소예측된다.
평균 스펙트럼만으로는 class가 거의 구분되지 않는다(engine과 footsteps의 코사인 유사도
0.993). 실제 판별은 시간 구조가 한다.

**validation에는 이 편향이 없다.** E14d는 validation에서 engine을 정확히 300개(편차 0)
예측하는데 test에서는 876개(+40%)를 예측한다. test의 confidence가 0.88, entropy가
0.35로 validation(0.92, 0.22)보다 나쁘다. 잔향이나 배경 잡음이 클립을 시간축으로
평탄하게 만들면 정확히 이 방향으로 밀린다는 것이 가설이고, 라운드 3은 이를 겨냥했다.

**주의**: 예측 편중 자체는 Public을 예측하지 못한다. 카이제곱이 가장 작은 라운드1(125)이
1위가 아니고 두 번째로 큰 C1(220)이 1위다. 편중을 판정 기준으로 쓰지 말 것.

---

## 7. 실험 전체 결과

`results/round2/SUMMARY_TABLE.md`에 26개 전체 표가 있다. 각 실험 폴더에
`config.json`, `metrics.json`, `val_predictions.npz`, `best_model.pt`, `report.md`가 있다.

### 채택

| 실험 | 내용 | 근거 |
|---|---|---|
| E1 | metric-aware decoder | +0.0058, 비용 0 |
| E2 | L/R swap 증강 | +0.0296, 최대 기여. mirror consistency 0.546→0.718 |
| E3 | Mirror TTA | +0.0237, class F1도 함께 상승 |
| E5 | common FilterAugment | in-dist 중립, OOD +0.0114 |
| E10a | dual branch | +0.0121, 처음으로 class와 azimuth 동시 개선 |
| E13 | knowledge distillation | +0.0157, student가 teacher를 넘음 |
| E14 | ConvNeXt semantic backbone | +0.0251, 단일 최대 |
| B1 | 잔향 + 배경 잡음 | corrupted 0.7450→0.7837 |

### 기각 (근거 있는 것만 발췌)

| 실험 | 내용 | 이유 |
|---|---|---|
| E4 | GCC-PHAT (2형태) | mel 대역 cos/sin IPD와 중복. @5 개선 없음 |
| E6 | metric-aware azimuth loss | decoder가 이미 하는 일. azimuth 얻고 class 잃음 |
| E7 | tiny Conformer (3형태) | 같은 epoch 예산에서 -0.016~-0.023 |
| E8a/E8b | PCGrad / GradNorm | **gradient 충돌이 없다.** cosine +0.0145, 음수 비율 0.4752로 거의 직교. dual branch에서는 cosine이 정확히 0이라 PCGrad가 항등 연산 |
| E9a/E9b | two-stage 학습 | class F1은 0.8188까지 오르나 azimuth MAE가 4.3으로 붕괴 |
| E10b | late fusion | azimuth head의 gradient가 semantic encoder로 역류해 간섭 재발 |
| E11/C2 | SupCon | DS-CNN·ConvNeXt 양쪽에서 중립~손해 |
| E12 | GroupDRO | -0.0099. OOD 판정 미완 |
| E14b/E14c | MBConv-SE / ECA | ConvNeXt에 패배. 세 backbone이 단조 순서 |
| B2 | 잔향+잡음+신축 | clean 최고(0.8478)지만 corrupted가 B1보다 낮음 |

---

## 8. 다음 제출 1순위: B1

```bash
python -m experiments.round2.final_model B1 34 b1   # → submission_b1.csv, 약 4분
```

B1 = C1 + 합성 잔향(p=0.5, RT60 0.10~0.40s) + 배경 잡음(p=0.5, SNR 10~30 dB).
89.65 MMAC로 변동 없다(증강은 학습 전용).

| | clean val | corrupted val | 하락폭 |
|---|---|---|---|
| C1 (현재 제출본) | 0.8327 | 0.7450 | 0.0877 |
| **B1** | **0.8422** | **0.7837** | **0.0585** |

corrupted validation은 같은 2,400개 검증 클립에 고정 잔향(RT60 0.25~0.40s)과 배경
잡음(SNR 8~18 dB)을 적용해 잰 Joint다. clean validation이 Public 순위를 잘못 매긴다는
것을 확인한 뒤 라운드 3에서 도입했다. **판정은 이 지표로 하라.**

---

## 9. 함정과 주의사항

1. **증강 헬퍼는 [-1,1] 범위에서 동작하고 파형 저장소는 int16이다.** 변환 순서를 틀리면
   피크 정규화가 진폭을 32768분의 1로 줄여 클립이 사실상 무음이 된다. 이 버그로 A1의
   첫 결과가 0.8103으로 나왔고, 고친 뒤 0.8350이었다. 회귀 테스트
   `test_acoustic_augment_preserves_loudness`가 막는다.

2. **잔향과 EQ는 반드시 좌우 공통으로 걸어라.** 채널별로 다르게 걸면 ILD와 IPD가
   망가져 정위가 무너진다. 잔향은 공통 IR을 써도 꼬리가 좌우 상관을 낮춰 azimuth MAE가
   3.054에서 3.158로 나빠진다. 배경 잡음과 조합하면 상쇄된다.

3. **전체 재학습 시 checkpoint 선택이 in-sample이다.** `final_model.py`가 validation
   2,400개로 최고 epoch을 고르는데 그 2,400개가 이미 학습에 들어가 있다. 실제로는
   마지막 epoch이 선택되므로 의도(마지막 epoch 사용)와 결과는 같지만 코드로는 부정확하다.

4. **KD 실험을 cluster holdout으로 평가할 때 teacher를 fold마다 새로 학습해야 한다.**
   전체로 학습한 teacher는 홀드아웃 클러스터를 이미 봤다. `report.ood_folds`가 처리한다.

5. **shell 스크립트에서 `pgrep -f`로 대기 루프를 만들지 말 것.** 스크립트 전문이 자기
   셸의 커맨드라인에 들어가 자기 자신에게 매칭되어 교착에 빠진다. `pkill -f`도 같은
   이유로 자기 셸을 죽인다. 이 문제로 두 번 시간을 날렸다.

6. **단일 분할이다. K-fold를 쓰지 않았다.** 2,400개로 잰 macro-F1의 오차가 0.01~0.02인데
   판정 임계값이 +0.005였다. 시드 3개로 보완했지만(C1 표준편차 0.0014) fold를 나눈 것과는
   다르다. 5-fold OOF는 아직 안 했다.

---

## 10. 남은 일

- B1 12,000 재학습 제출 (명령은 8절)
- B1 3-seed 안정성 확인
- 5-fold OOF로 라운드 2의 근소한 판정들 재검토
- E11(SupCon), E12(GroupDRO)의 OOD 판정. 지표 신뢰도가 낮아 중단했다

다음 라운드 방향은 두 갈래다. **용량을 키우는 방향은 수익이 음수로 확인됐으므로 접는다.**

- **과제 구조**: azimuth를 순서형으로 다루기, tolerance band를 반영한 soft label,
  각도 인접성을 이용한 label smoothing. E6의 utility loss는 decoder와 중복이라 실패했으니
  label 쪽 접근이 필요하다.
- **정규화**: teacher 앙상블에서 증류, mixup, 증강 하이퍼파라미터 조정. KD가 유일하게
  Public 효과가 검증 효과를 넘은 항목이다.

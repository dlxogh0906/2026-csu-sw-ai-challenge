# 공간 오디오 분류·방위각 추정 대회: 문헌조사 및 실전 전략

> **작성 기준:** 2026-09-09 웹 자료 재검증  
> **문제 유형:** Single-source stereo SELD / acoustic event recognition + horizontal localization  
> **핵심 제약:** 외부 데이터·외부 pretrained weight 금지, 추론량 100 MMAC 이하

## 핵심 결론

- 가장 가까운 공개 벤치마크는 **DCASE 2025 Task 3 Stereo SELD**이다.
- 최근 실전 상위권 backbone은 **ResNet + Conformer** 계열이 반복적으로 나타난다.
- 이번 대회에서는 대형 backbone 자체보다 **ILD/IPD/GCC-PHAT**, **L/R channel swapping**, **Mirror TTA**, **FilterAugment**, **metric-aware azimuth loss/decoder**, **OOD validation**의 ROI가 높을 가능성이 크다.
- 첫 경쟁 모델은 **40~45 MMAC single-pass**를 목표로 하고, Mirror TTA까지 포함해 **80~90 MMAC** 안에 두는 전략이 안전하다.
- Private가 unseen HRTF/background/room 조건이므로 **Public LB 최적화보다 domain-shift validation 설계가 중요**하다.

---

## 1. 이 대회의 Task를 정확히 정의하면

입력은

```math
x \in \mathbb{R}^{2\times32000}
```

정도의 2초 stereo waveform이고 출력은

```math
(\hat c,\hat\theta)
```

입니다.

여기서

- `c`: 8개 sound class 
- `\theta`: 25개의 discrete azimuth 
-  하나의 clip에는 정답 foreground source가 정확히 하나 
-  elevation = 0 
-  azimuth는 선형 공간이며 `-80 ↔ +80` wrap-around 없음 

입니다.

따라서 DCASE의 원래 SELD가 해결하는

> 여러 이벤트의 onset/offset + 여러 source + 동일 class 중첩 + trajectory tracking

까지는 필요 없습니다.

오히려 이 문제는

> **clip-level acoustic event recognition + binaural horizontal localization**

이라고 보는 편이 정확합니다.

이 차이가 중요합니다. DCASE에서 사용하는 multi-ACCDOA, ADPIT 같은 복잡한 multi-source 표현을 그대로 가져올 이유가 거의 없습니다.

---

## 2. 현재 baseline에서 이미 잘한 것과 약한 것

첨부하신 baseline은 이미 상당히 올바른 spatial representation을 씁니다. L/R log-mel뿐 아니라 **ILD, cos(IPD), sin(IPD)**를 합친 5채널 입력입니다. 

네트워크는 depthwise-separable CNN 기반이고 single forward가 약 **31 MMAC**가 되도록 설계되어 있습니다. 

반면 학습 objective는 기본적으로

```math
CE(\text{class}) + CE(\text{25-way azimuth})
```

로 매우 단순합니다. 즉 `-5°`와 `0°`의 관계나 `-80°`와 `80°`의 관계를 loss가 전혀 알지 못합니다. 

또한 validation도 `class × azimuth`만 유지하는 random stratified split입니다. 

여기가 가장 큰 문제입니다.

현재 Private가 **unseen HRTF + unseen background + unseen room acoustics**라면, random split Joint 0.68이 실제 Private 성능을 과대평가할 가능성이 높습니다. baseline validation 최고치는 실제로 0.6798입니다. 

---

## 3. 가장 유사한 대회: DCASE 2025 Stereo SELD

이 문제와 가장 가까운 공개 benchmark가 거의 정확히 **DCASE 2025 Task 3**입니다. DCASE도 기존 FOA 4채널에서 벗어나 **stereo audio SELD**를 새로 도입했습니다. 

Audio-only 최종 순위는 다음과 같았습니다.

| 시스템 | F-score | DOA error | 핵심 |
| --- | ---: | ---: | --- |
| NERC-SLIP 1위          | **50.4%** | **12.2°** | ResNet + Conformer + ensemble       |
| HIT 2위                | 47.0%     | 13.3°     | ResNet-Conformer                    |
| NTU/Panasonic 3위      | 43.9%     | 14.0°     | ResNet-Conformer + spatial features |
| HUST                  | 41.8%     | 15.3°     | CNN-Conformer + feature fusion      |
| NTU SNTL              | 41.3%     | 14.5°     | Lightweight CRNN + stereo features  |
| baseline              | 26.1%     | 23.0°     | CRNN                                |

더 중요한 것은 모델 구성입니다. DCASE 2025 제출 시스템을 보면 최상위권에 **ResNet + Conformer가 압도적으로 반복**됩니다. 1위 NERC-SLIP, 2위 HIT, NTU/Panasonic, KAIST 등이 거의 같은 계열입니다. 

즉 최근 SELD에서 사실상 가장 검증된 backbone family는 **ResNet-Conformer**라고 봐도 무리가 없습니다.

---

## 4. SOTA 계열 모델을 정리하면

| 계열 | 문헌상 위치 | 이번 대회 적합도 |
| --- | --- | ---: |
| **ResNet-Conformer**         | DCASE 2023\~2025 최상위권에서 반복                  | **★★★★★** |
| **CRNN / SELDnet**           | SELD 원조 구조, 계산 효율적                          | ★★★★☆     |
| **CST-former**               | Channel/Spectral/Temporal attention SOTA 계열 | ★★★☆☆     |
| **RD3Net + ACCDOA**          | DCASE 2020 강력한 구조                           | ★★★☆☆     |
| **EINV2**                    | polyphonic SELD에 강함                         | ★★☆☆☆     |
| **Mamba-based SELD**         | 2025 등장                                     | ★★☆☆☆     |
| Audio pretrained Transformer | semantic classification에 강력                 | **사용 금지** |

원조 SELDnet은 CNN으로 spectrogram local pattern을 뽑은 뒤 RNN으로 시간 구조를 모델링하고 SED와 DOA를 동시에 출력하는 CRNN입니다. 

ACCDOA는 detection confidence와 Cartesian DOA를 하나의 vector로 결합해 multi-task loss balancing 문제를 줄였고, 기존 two-head SELD보다 좋은 결과를 냈습니다. 

그 뒤 multi-source 문제에는 Multi-ACCDOA가 등장했습니다. 

하지만 **이번 대회에서는 foreground가 하나뿐이기 때문에 Multi-ACCDOA/ADPIT은 과합니다.**

최근 연구 쪽에서는 CST-former가 spatial/channel, spectral, temporal attention을 분리해 학습하고 DCASE 2022/2023에서 좋은 성능을 보고했습니다. 

다만 100 MMAC 환경에서는 full CST-former보다 Tiny Conformer 또는 temporal attention 일부만 가져오는 편이 낫습니다.

---

## 5. DCASE 상위 솔루션에서 가장 중요한 공통점

## ResNet-Conformer

DCASE 2023에서도 1위 시스템이

> ResNet-Conformer + log-mel/intensity + audio channel swapping + simulation

이었습니다. DCASE 2023 상위권 상당수가 CNN/ResNet + Conformer 조합이었습니다. 

DCASE 2025 1위도 동일한 흐름입니다. NERC-SLIP은 stereo log-Mel을 입력으로 사용하고 ResNet-Conformer를 backbone으로 사용했습니다. 

HIT 시스템은 좀 더 구체적으로

> ResNet18 → 8 × Conformer

구조였습니다. 

그래서 architecture를 고른다면 첫 후보는 **경량 ResNet-Conformer**가 맞습니다.

---

## 6. 그런데 architecture보다 더 중요한 것이 Stereo Spatial Feature

여기서 매우 중요한 DCASE 2025 결과가 있습니다.

NTU/Panasonic 시스템은

-  L/R log-mel 
-  ILD 
-  sin(IPD) 
-  cos(IPD) 
- **GCC-PHAT** 

를 사용했습니다. 

이건 현재 baseline과 거의 같은데 **GCC-PHAT 하나가 추가**되어 있습니다.

GCC-PHAT는

```math
R_{LR}(\tau)
=
\mathcal F^{-1}
\left[
\frac
{X_L(f)X_R^*(f)}
{|X_L(f)X_R^*(f)|+\epsilon}
\right]
```

형태로 두 귀의 **time difference / TDOA**를 직접 표현합니다.

즉 현재 baseline이

-  ILD → 양 귀 크기 차 
-  IPD → 양 귀 위상 차 

를 쓰고 있고,

여기에

- **GCC-PHAT → 시간 지연** 

을 추가하는 것입니다.

16 kHz의 binaural localization에서는 이 feature가 특히 가치가 높습니다.

---

## 7. 또 하나의 매우 흥미로운 2025 솔루션: Mid-Side

NTU SNTL은 stereo용으로 Mid-Side 변환을 사용했습니다.

```math
M=\frac{L+R}{2}
```

```math
S=\frac{L-R}{2}
```

그리고 M/S cross-spectrum에서 stereo intensity feature를 만들었습니다. 

또 magnitude-squared coherence도 사용했습니다.

```math
MSC =
\frac{|\Phi_{LR}|^2}
{\Phi_{LL}\Phi_{RR}+\epsilon}
```

특히 이 팀은

-  Channel swap 
-  FilterAugment 
-  frequency shift 
-  Inter-Channel-Aware TF masking 

을 적용했습니다. 

이는 이번 대회에 상당히 잘 맞습니다.

---

## 8. 가장 강하게 추천하는 augmentation: L/R Swap

Stereo에서 거의 공짜로 정답 데이터를 2배 만드는 정확한 symmetry가 있습니다.

원본이

```math
(L,R,\theta)
```

이면

```math
(R,L,-\theta)
```

도 완전히 유효한 sample입니다.

DCASE 2025 상위권 거의 모든 시스템에서 Audio Channel Swapping이 반복됩니다. 

NTU 논문도 stereo channel swap과 동시에 azimuth 부호를 뒤집으면 directional training examples를 사실상 2배 만들 수 있다고 명시합니다. 

이건 이번 대회에서 **제일 먼저 넣어야 할 augmentation**입니다.

외부 데이터도 아니고,

새 HRTF도 아니고,

label noise도 없습니다.

---

## 9. FilterAugment도 상당히 추천

FilterAugment는 주파수 band별 gain을 랜덤하게 변화시켜 다양한 acoustic coloration을 생성하는 augmentation입니다. 원 논문에서는 SED 성능 향상을 보고했습니다. 

이번 Private가 unseen room/background/HRTF인 점 때문에 특히 유용합니다.

다만 stereo에서는 주의할 점이 있습니다.

L/R에 서로 다른 랜덤 EQ를 무작정 적용하면 **ILD 자체가 망가집니다.**

따라서 우선은

```math
H_L(f)=H_R(f)
```

인 **common-mode FilterAugment**를 권합니다.

이렇게 하면 source/room coloration은 변하지만 원래 ILD/IPD 관계는 크게 보존됩니다.

---

## 10. SpecAugment도 spatial-aware하게

SpecAugment 자체는 time/frequency block을 mask하는 표준적인 audio augmentation입니다. 

다만 stereo에서는 모든 feature channel에 같은 mask를 적용해야 합니다.

첨부 baseline도 이미 이 원칙을 사용하고 있습니다. 즉 spatial channels에 공통 mask를 걸어 stereo 관계를 보존합니다. 

NTU의 DCASE 2025 시스템은 여기서 더 나아가 **Inter-Channel-Aware Time-Frequency Masking**까지 제안했습니다. 일반 masking이 inter-channel differences를 파괴할 수 있어서, 이를 보존하도록 설계했습니다. 

---

## 11. 이번 대회에서 제가 가장 추천하는 모델

저라면 full ResNet18-Conformer를 쓰지 않습니다.

100 MMAC 때문에 다음과 같이 설계합니다.

## Dual-stream Tiny Spatial Network

```
```

```
Stereo WAV
   │
   ├──────────── Semantic features
   │              L/R averaged power log-mel
   │                     │
   │                Tiny DS-CNN
   │                     │
   │                semantic embedding
   │                     └─────────────┐
   │                                   │
   └──────────── Spatial features      │
                  ILD                  │
                  sin(IPD)             │
                  cos(IPD)             │
                  GCC-PHAT             │
                  optional MSC         │
                      │                │
                 Tiny DS-ResNet        │
                      │                │
               2 × Tiny Conformer      │
                      │                │
                      └──── fusion ────┘
                              │
                       ┌──────┴──────┐
                       │             │
                    8-class       25-azimuth
                     head             head
```

핵심은 **semantic branch와 spatial branch를 초기에 분리하는 것**입니다.

소리 종류는

> "무슨 소리인가?"

이고,

방향은

> "두 채널 관계가 어떠한가?"

이기 때문입니다.

불필요하게 같은 representation에 묶으면 unseen HRTF에서 semantic representation까지 흔들릴 수 있습니다.

---

## 12. Semantic input도 L+R waveform보다 power average가 좋습니다

단순히

```math
M=(L+R)/2
```

를 waveform에서 만들면 특정 phase 관계에서 cancellation이 발생할 수 있습니다.

따라서 classification branch는

```math
P_{sem}(f,t)=
\frac{|X_L|^2+|X_R|^2}{2}
```

를 mel로 projection한 후 log를 취하는 것을 권합니다.

이 representation은

```math
L\leftrightarrow R
```

swap에 정확히 invariant입니다.

즉 sound class 추론을 Mirror TTA로 두 번 돌릴 이유도 없어집니다.

---

## 13. MMAC를 이렇게 배분할 수 있습니다

제가 목표로 할 budget은 대략 다음입니다.

| 모듈 | 목표 MAC |
| --- | ---: |
| Semantic DS-CNN      | 10\~15 M       |
| Spatial DS-ResNet    | 18\~22 M       |
| Tiny Conformer ×2    | 8\~12 M        |
| fusion + heads       | <2 M           |
| **single inference** | **약 40\~50 M** |

그리고 Mirror inference에서 semantic branch는 재사용하고 spatial branch만 한 번 더 계산하면,

```math
15 + 2(25\sim30)
```

정도로 **65\~75 MMAC 수준**도 가능합니다.

100 MMAC까지 꽉 채우지 말고 **80\~90 MMAC 이하**를 목표로 하는 것이 안전합니다.

공식 MMAC 계산이 preprocessing까지 포함하는지는 반드시 규정/산출 코드로 확인해야 합니다.

---

## 14. 이 대회에서 일반 CE보다 더 중요한 것: Metric-aware azimuth

이건 꽤 큰 개선 가능성이 있습니다.

현재 25-way CE는

-  true = 0° 
-  pred = 5° 

와

-  true = 0° 
-  pred = 80° 

을 둘 다 그냥 "오분류"로 봅니다.

하지만 leaderboard는 전혀 다릅니다.

0 → 5는

-  δ=5 성공 
-  δ=10 성공 
-  δ=20 성공 

이므로 완전 성공입니다.

반면 0 → 15라면

-  5 실패 
-  10 실패 
-  20 성공 

입니다.

따라서 angle error `d`에 대한 실제 reward를

```math
U(d)=
\frac{
\mathbf 1[d\le5]
+
\mathbf 1[d\le10]
+
\mathbf 1[d\le20]
}{3}
```

라고 볼 수 있습니다.

즉

```math
U(d)=
\begin{cases}
1 & d\le5\\
2/3 & 5<d\le10\\
1/3 & 10<d\le20\\
0 & d>20
\end{cases}
```

입니다.

이걸 학습과 inference에 넣는 것이 매우 합리적입니다.

---

## 15. 추천 azimuth loss

25-way CE 하나 대신 저는

```math
L_{az}
=
L_{CE}
+
\lambda_uL_{utility}
+
\lambda_rL_{reg}
```

를 쓰겠습니다.

여기서

```math
L_{utility}
=
-\sum_j p_j
U(|a_j-y|)
```

이고,

연속 angle auxiliary prediction 또는 posterior expectation

```math
\bar\theta
=
\sum_jp_ja_j
```

에 대해 SmoothL1도 추가합니다.

예:

```math
L=
L_{class}
+1.0L_{az,CE}
+0.3L_{utility}
+0.1L_{Huber}
```

정도부터 ablation 하면 됩니다.

이러면

> "정답 azimuth와 가까운 class들도 어느 정도 유사하다"

는 geometry를 모델이 배우게 됩니다.

---

## 16. 더 중요한 것은 inference decoder

일반적인

```
```

```
pred_az = logits.argmax()
```

도 최적이 아닙니다.

posterior가

```
```

```
0°  : 0.30
5°  : 0.25
10° : 0.20
15° : 0.15
...
```

라면 어느 한 class의 mode를 고르는 것보다 leaderboard expected reward가 가장 큰 angle을 골라야 합니다.

즉 candidate `b`마다

```math
S(b)
=
\sum_a p(a|x)
U(|a-b|)
```

를 계산하고

```math
\hat b=\arg\max_b S(b)
```

로 선택합니다.

25×25 matrix multiplication 하나면 됩니다.

추가 MAC은 사실상 0입니다.

이건 **metric-specific post-processing**이므로 굉장히 가성비가 좋습니다.

더 나아가 joint posterior `p(c,a)`를 만든다면

```math
S(c,b)
=
\sum_a p(c,a|x)U(|a-b|)
```

를 최대화하도록 `(sound_class, azimuth)`를 동시에 고를 수도 있습니다.

macro-F1이 완전히 sample-wise utility는 아니므로 수학적으로 정확히 같은 objective는 아니지만, 클래스가 균형이고 각 sample마다 한 class만 제출하는 현재 구조에서는 매우 좋은 surrogate입니다.

---

## 17. 200-way joint auxiliary head도 실험 가치가 있음

조합은 총

```math
8\times25=200
```

개뿐입니다.

따라서

```
```

```
main:
  class head: 8
  azimuth head: 25

aux:
  joint head: 200
```

을 추가할 수 있습니다.

loss는

```math
L=L_c+L_a+\lambda L_{joint}
```

형태입니다.

head 계산량은 거의 없습니다.

장점은 모델이

> 어떤 sound spectrum에서 어떤 spatial cues가 신뢰할 만한가

를 학습하는 데 도움을 줄 가능성이 있다는 것입니다.

다만 200-way만 단독으로 사용하는 것은 권하지 않습니다. 12,000개면 pair당 sample 수가 많지 않아 statistical efficiency가 떨어집니다.

---

## 18. Mirror TTA는 반드시 유지

원본에서

```math
p(\theta)
```

를 얻고, channel-swapped signal에서

```math
p_{swap}(\theta)
```

를 얻었다면 swapped prediction을 다시

```math
\theta\rightarrow-\theta
```

로 뒤집어서

```math
p_{final}(\theta)=
\frac{
p(\theta)
+
p_{swap}(-\theta)
}{2}
```

하면 됩니다.

이것은 임의 TTA가 아니라 **문제의 정확한 left-right symmetry**를 이용합니다.

그래서 augmentation과 TTA 둘 다 매우 강력할 가능성이 높습니다.

---

## 19. Private Leaderboard 때문에 validation 전략이 모델만큼 중요합니다

여기서 가장 조심해야 합니다.

Public 1,000개는 train과 acoustic environment family를 공유하지만,

Private 4,000개는 unseen

-  HRTF 
-  background 
-  room 

조건입니다.

따라서 public LB를 최적화하면 오히려 위험합니다.

현재 baseline의 random split은 이 domain shift를 검증하지 못합니다.

제가 실제 실험에서는 **두 개 validation score를 동시에 관리**하겠습니다.

| Validation | 목적 |
| --- | --- |
| Random stratified 5-fold | 일반 모델 성능       |
| Pseudo-domain Group CV   | Private OOD 추정 |

실제 environment ID가 없으므로 train에서 nuisance descriptor를 추출합니다.

예를 들어

-  long-term spectral tilt 
-  stereo coherence 
-  mean/variance ILD 
-  GCC peak statistics 
-  low-energy noise spectrum 
-  reverb/coherence statistics 

를 clip별로 뽑아 clustering한 다음 일부 cluster를 통째로 validation으로 보내는 식입니다.

완벽한 HRTF split은 아니지만 random CV보다 훨씬 Private와 유사한 stress test가 됩니다.

---

## 20. HRTF mismatch 문헌도 이 전략을 지지합니다

Binaural localization에서 **training HRTF와 test HRTF가 다르면 localization 성능이 크게 하락**한다는 연구들이 있습니다. 

ICASSP 2024에는 아예 *Auditory Cortex-Inspired Spectral Attention Modulation for Binaural Sound Localization in HRTF Mismatch*가 발표됐고, frequency-dependent attention을 통해 unseen HRTF에서 generalization을 개선하려고 했습니다. 

따라서 이번 대회에서도 localization branch가 특정 좁은 frequency/HRTF spectral notch에 과도하게 의존하지 않도록

-  FilterAugment 
-  frequency dropout 
-  frequency attention 
-  GCC/ITD 같이 더 물리적인 cue 

를 병행하는 것이 중요합니다.

---

## 21. 최근 Binaural SELD 연구도 ITD/ILD를 직접 강조

2025 BiSELD 연구는 binaural input에서

-  ITD 
-  ILD 
-  high-frequency spectral cue 

를 명시적으로 feature화한 BTFF를 제안했고, 특히 **ITD/ILD maps가 horizontal localization에 기여**한다고 보고했습니다. 

즉 현재 baseline 방향이 틀린 것이 아닙니다.

오히려

> `L/R Mel + ILD + IPD`

라는 좋은 출발점에

> **GCC/ITD + better architecture + augmentation + metric loss**

를 추가해야 하는 상황입니다.

---

## 22. 외부 pretrained SOTA는 보지 않는 것이 좋음

DCASE 2025에는

-  ONE-PEACE 
-  CLAP 
-  Dasheng 

등 pretrained audio models를 쓴 제출도 있습니다. 실제로 ONE-PEACE + ResNet-Conformer 시스템은 높은 성능을 냈습니다. 

하지만 이번 대회 규정상 모두 사용할 수 없습니다.

따라서

-  AST pretrained 
-  BEATs 
-  PANNs 
-  AudioMAE pretrained 
-  CLAP 
-  ONE-PEACE 
-  Dasheng 

등은 **weight 사용 금지**로 보는 것이 맞습니다.

구조만 from scratch로 구현하는 것은 규정상 가능하지만 12,000개 정도에서는 대형 Transformer를 처음부터 학습할 이유도 거의 없습니다.

---

## 23. 외부 데이터가 없을 때 Self-distillation은 검토 가치가 있음

여기에는 재미있는 전략이 하나 있습니다.

훈련 시에는 대형 model을 competition train만으로 학습하고,

그 teacher의 soft prediction을 작은 <100 MMAC student에게 distillation하는 방법입니다.

예를 들어

```
```

```
Teacher
ResNet18 + 6~8 Conformer
from scratch
train data only
        │
        ↓
soft class / azimuth distribution
        │
        ↓
40 MMAC student
```

입니다.

최종 제출 inference에는 student만 사용합니다.

외부 pretrained도 아니고 외부 데이터도 아닙니다.

다만 **“모든 제출 모델”의 정의에 teacher까지 포함되는지 대회 운영진의 MMAC 규정 해석을 확인한 뒤** 사용하는 것이 안전합니다.

---

## 24. 제가 실제로 14일 동안 진행한다면

우선순위는 아래 순서입니다.

1. **Baseline 재현 + 5-fold OOF**
    Joint Score, class accuracy/F1, angle MAE, δ=5/10/20 각각 기록. Public LB보다 OOF를 기준으로 실험합니다. 
2. **L/R swap augmentation + Mirror TTA**
    가장 먼저 ablation합니다. 비용 대비 가장 높은 확률로 이득입니다. 
3. **GCC-PHAT 추가**
    현재 5ch를 `Lmel, Rmel, ILD, cosIPD, sinIPD, GCC` 계열로 확장하고, 가능하면 low-frequency phase/TDOA feature도 실험합니다. 
4. **Metric-aware azimuth loss + expected-utility decoder**
    architecture 변경 전에 해볼 가치가 큽니다. 계산량 증가가 사실상 없습니다. 
5. **Tiny dual-stream ResNet/Conformer**
    semantic power-mel branch와 stereo spatial branch를 분리하고 single-pass 40\~45 MMAC를 목표로 합니다. 
6. **OOD robustness**
    common FilterAugment → spatial-aware masking → pseudo-domain Group CV → 마지막에 2\~3 seed / fold ensemble 가능 여부를 MMAC 내에서 검토합니다. 

---

## 25. 실험 우선순위를 더 구체적으로 정하면

제가 예상하는 ROI 순서는 이렇습니다.

| 실험 | 예상 가치 | 구현 난이도 | MMAC 증가 |
| --- | --- | --- | ---: |
| L/R swap train augmentation       | **매우 높음** | 낮음    | 0            |
| Metric-aware decoder              | **매우 높음** | 매우 낮음 | 0            |
| Mirror TTA                        | **높음**    | 낮음    | +1 inference |
| GCC-PHAT                          | **높음**    | 중간    | 거의 0         |
| FilterAugment common-mode         | 높음        | 낮음    | 0            |
| Metric-aware azimuth loss         | 높음        | 낮음    | 0            |
| Tiny temporal attention/Conformer | 높음        | 중간    | +5\~15M      |
| Mid-Side / intensity              | 중간\~높음    | 중간    | 작음           |
| MSC/coherence                     | 중간        | 중간    | 작음           |
| 200-way auxiliary joint head      | 중간        | 낮음    | 거의 0         |
| Full ResNet18-Conformer           | 성능 가능성 높음 | 높음    | **예산 초과 위험** |
| Mamba                             | 불확실       | 높음    | 구조 의존        |
| 대형 Transformer from scratch       | 낮음        | 높음    | 높음           |

---

## 26. 읽어볼 핵심 논문

문헌을 전부 볼 시간이 없다면 다음 순서가 좋습니다.

**1. Stereo Sound Event Localization and Detection with Onscreen/Offscreen Classification — DCASE 2025 task paper**

현재 문제와 가장 가까운 stereo SELD task 자체입니다. 

**2. ResNet-Conformer 계열 DCASE 2025 solutions**

실전 competition SOTA가 어디에 수렴했는지 확인하기 좋습니다. 특히 NERC-SLIP, HIT, KAIST 보고서를 보는 것이 좋습니다. 

**3. Improving Stereo 3D SELD: Perceptual Features, Stereo-specific Data Augmentation...**

이번 대회에 직접 전이할 아이디어가 가장 많습니다. Mid-Side, coherence, channel swap, FilterAugment, spatial-aware masking이 핵심입니다. 

**4. CST-former — ICASSP 2024**

Spatial/spectral/temporal information을 attention에서 어떻게 분리할지 참고하기 좋습니다. 

**5. ACCDOA / Multi-ACCDOA**

출력 representation을 어떻게 spatial geometry에 맞추는지 이해하기 좋은 논문입니다. 이번 문제에는 simplified version만 쓰면 됩니다. 

**6. SELDnet**

전체 분야의 출발점입니다. 

**7. HRTF mismatch binaural localization — ICASSP 2024**

Private unseen-HRTF 대응 때문에 특히 관련성이 높습니다. 

---

## 최종 전략

한 문장으로 압축하면 제가 노릴 솔루션은 다음입니다.

> **Stereo DSP features(ILD/IPD/GCC) + swap-invariant semantic branch + lightweight spatial ResNet/Conformer + L/R symmetry augmentation/TTA + metric-aware azimuth loss/decoder + OOD-oriented validation**

입니다.

특히 이 대회에서는 무거운 SOTA backbone을 억지로 100 MMAC에 집어넣는 것보다 \*\*`GCC-PHAT + L/R swap + metric-aware decoding + Private-like validation`\*\*의 조합이 더 중요할 가능성이 큽니다. DCASE의 최근 SOTA 흐름도 spatial representation, channel swapping, ResNet-Conformer를 반복해서 지지하고 있습니다. 

첫 구현 버전은 **40\~45 MMAC single-pass 모델**로 잡고, Mirror까지 포함해 **80\~90 MMAC** 안에 넣는 것이 가장 안전하고 경쟁력 있는 출발점입니다.

---

## 참고 문헌 및 웹 자료

아래 자료들은 본 문서 작성 시 웹에서 다시 확인한 핵심 출처이다.

1. **DCASE 2025 Task 3 — Stereo Sound Event Localization and Detection in Regular Video Content**  
   공식 Task 페이지:  
   <https://dcase.community/challenge2025/task-stereo-sound-event-localization-and-detection-in-regular-video-content>

2. **DCASE 2025 Task 3 Results**  
   Audio-only 순위, 모델 구조, acoustic feature, augmentation, pretrained/external data 사용 여부를 확인할 수 있다.  
   <https://dcase.community/challenge2025/task-stereo-sound-event-localization-and-detection-in-regular-video-content-results>

3. **DCASE 2025 Proceedings — Stereo SELD task paper / ReCoOP 등**  
   <https://dcase.community/workshop2025/proceedings>

4. **Park, Nam, Park — ResNet-Conformer for Stereo Sound Event Localization and Distance Estimation in DCASE 2025 Task 3**  
   ResNet encoder + 8-layer Conformer, Audio Channel Swapping, FilterAugment를 사용한다.  
   <https://dcase.community/documents/challenge2025/technical_reports/DCASE2025_Park_69_t3.pdf>

5. **Yeow et al. — Improving Stereo 3D Sound Event Localization and Detection: Perceptual Features, Stereo-specific Data Augmentation, and Distance Normalization**  
   Mid-Side feature, stereo-aware augmentation, FilterAugment, inter-channel-aware TF masking 관련 자료.  
   arXiv: <https://arxiv.org/abs/2507.00874>  
   DCASE technical report: <https://dcase.community/documents/challenge2025/technical_reports/DCASE2025_Yeow_10_t3.pdf>

6. **Banerjee, Nagisetty, Teo — Exploiting Stereo Spatial Properties with ReCoOP Framework for Joint Sound Event Detection and Localization**  
   Mel, ILD, IPD, GCC-PHAT와 ResNet-Conformer를 결합한 DCASE 2025 3위 계열 시스템.  
   DCASE proceedings에서 확인 가능: <https://dcase.community/workshop2025/proceedings>

7. **Adavanne et al. — Sound Event Localization and Detection of Overlapping Sources Using Convolutional Recurrent Neural Networks (SELDnet)**  
   <https://arxiv.org/abs/1807.00129>

8. **Shimada et al. — ACCDOA: Activity-Coupled Cartesian Direction of Arrival Representation for SELD**  
   <https://arxiv.org/abs/2010.15306>

9. **Shimada et al. — Multi-ACCDOA / ADPIT**  
   <https://arxiv.org/abs/2110.07124>

10. **Shul & Choi — CST-former: Transformer with Channel-Spectro-Temporal Attention for SELD**  
    <https://arxiv.org/abs/2312.12821>  
    DOI: 10.1109/ICASSP48485.2024.10447181

11. **Nam, Kim, Park — FilterAugment: An Acoustic Environmental Data Augmentation Method**  
    <https://arxiv.org/abs/2110.03282>

12. **Phokhinanan, Obin, Argentieri — Auditory Cortex-Inspired Spectral Attention Modulation for Binaural Sound Localization in HRTF Mismatch**  
    ICASSP 2024, DOI: 10.1109/ICASSP48485.2024.10446210

13. **Lee, Nam, Park — Binaural Sound Event Localization and Detection based on HRTF Cues for Humanoid Robots (BiSELD)**  
    ITD, ILD, high-frequency spectral cues를 명시적으로 사용하는 BTFF를 제안한다.  
    <https://arxiv.org/abs/2507.20530>

---

## 대회 적용 시 주의사항

DCASE 상위 솔루션 중 일부는 AudioSet, FSD50K, synthetic spatial audio, pretrained ONE-PEACE/기타 encoder 등을 사용했다.  
본 대회 규칙에서는 **외부 데이터와 외부 데이터로 학습된 pretrained weight/embedding이 금지**되어 있으므로, 해당 시스템에서 가져올 수 있는 것은 주로 다음과 같다.

- 공개된 **architecture/algorithm**
- stereo spatial feature 설계
- augmentation 아이디어
- loss / decoder / validation 설계
- competition train data만 사용한 from-scratch 학습법

외부 데이터, pretrained checkpoint, 외부 embedding, 외부 HRTF/RIR 기반 합성 데이터는 사용하지 않는 전제로 실험해야 한다.

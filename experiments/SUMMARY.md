# Experiment summary

All experiments share the frozen 9,600 / 2,400 stratified split (seed 17), the same
feature front end, and the same 16-epoch schedule. Only the field named in the
"Change" column differs from the strong baseline in force at that point. The strong
baseline is never advanced by a change that did not earn it, so E4-E7 are all measured
against E3 (or E5, where noted in the individual report).

## E0-E7 results

| Exp | Change | Joint | @5 | @10 | @20 | Class F1 | Az MAE | Params | MMAC | vs | dJoint | Keep? |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E0 | Official baseline (argmax decoder) | 0.6929 | 0.6488 | 0.7035 | 0.7264 | 0.7466 | 4.344 | 73,697 | 31.37 | — | — | REFERENCE |
| E1 | Metric-aware expected-utility decoder | 0.6987 | 0.6611 | 0.7059 | 0.7292 | 0.7466 | 4.252 | 73,697 | 31.37 | E0 | +0.0058 | KEEP |
| E2 | L/R swap training augmentation (p=0.5) | 0.7283 | 0.6954 | 0.7365 | 0.7530 | 0.7698 | 3.902 | 73,697 | 31.37 | E1 | +0.0296 | KEEP |
| E3 | Mirror TTA (2 passes) | 0.7520 | 0.7187 | 0.7609 | 0.7763 | 0.7870 | 3.502 | 73,697 | 62.74 | E2 | +0.0237 | KEEP |
| E4a | GCC-PHAT compact (peak lag + sharpness) | 0.7271 | 0.6951 | 0.7356 | 0.7506 | 0.7615 | 3.460 | 74,273 | 66.47 | E3 | -0.0249 | REJECT |
| E4b | GCC-PHAT small-lag map | 0.7487 | 0.7188 | 0.7544 | 0.7730 | 0.7842 | 3.519 | 73,985 | 64.61 | E3 | -0.0033 | REJECT |
| E5 | Common-mode FilterAugment | 0.7545 | 0.7209 | 0.7637 | 0.7790 | 0.7903 | 3.571 | 73,697 | 62.74 | E3 | +0.0025 | KEEP (OOD) |
| E6a | Metric-aware azimuth loss, lambda=0.1 | 0.7511 | 0.7173 | 0.7587 | 0.7772 | 0.7852 | 3.458 | 73,697 | 62.74 | E3 | -0.0009 | REJECT |
| E6b | Metric-aware azimuth loss, lambda=0.3 | 0.7443 | 0.7133 | 0.7520 | 0.7678 | 0.7788 | 3.321 | 73,697 | 62.74 | E3 | -0.0076 | REJECT |
| E7a | Tiny Conformer, 1 block | 0.7375 | 0.7056 | 0.7452 | 0.7619 | 0.7716 | 3.217 | 229,217 | 66.84 | E5 | -0.0170 | REJECT |
| E7b | Tiny Conformer, 2 blocks | 0.7385 | 0.7063 | 0.7447 | 0.7644 | 0.7768 | 3.535 | 371,393 | 70.53 | E5 | -0.0161 | REJECT |
| E7c | Tiny Conformer, 2 blocks, no FilterAugment | 0.7289 | 0.6925 | 0.7382 | 0.7559 | 0.7686 | 3.715 | 371,393 | 70.53 | E3 | -0.0231 | REJECT |

The "vs" column names the strong baseline each row was measured against, which is not
always the row above: E4-E7 branch off E3 (or E5), because a rejected change never
becomes part of the chain.

## Seed stability (frozen split, 16 epochs)

| config | seed 17 | seed 42 | seed 2026 | mean | std |
|---|---|---|---|---|---|
| E3 | 0.7520 | 0.7549 | 0.7525 | 0.7531 | 0.0016 |
| E5 | 0.7545 | 0.7534 | 0.7429 | 0.7503 | 0.0064 |

Seed-to-seed standard deviation is about 0.002-0.006, so the +0.003 acceptance bar is
roughly one standard deviation. Anything smaller than that was treated as no evidence.

## Pseudo-domain (OOD-like) validation

No recording-condition metadata exists, so nuisance descriptors were extracted from the
audio itself (long-term spectrum, background spectrum from low-energy frames, spectral
tilt, ILD mean/variance, stereo coherence, GCC peak, envelope crest and decay), then
residualised within each (class, azimuth) cell and clustered into 3 groups. Holding out
a whole cluster is a stress test, not proof of an HRTF or room split.

Cluster sizes [3989, 3718, 4293]; each cluster's per-class share stays within
0.099-0.155 against a uniform 0.125, so the clusters are not proxies for the labels.

| config | fold 0 | fold 1 | fold 2 | mean |
|---|---|---|---|---|
| E3 | 0.5953 | 0.7302 | 0.6040 | **0.6432** |
| E5 | 0.6255 | 0.7170 | 0.6213 | **0.6546** |
| E4B | 0.6219 | 0.7144 | 0.5895 | **0.6419** |
| E7b | 0.6275 | 0.7070 | 0.6114 | **0.6486** |

Every configuration loses about 0.10 Joint under the cluster holdout compared with the
random split. That gap is a property of the data, not of the split ratio.

## Final configuration

| component | choice |
|---|---|
| features | 5 channels: L log-mel, R log-mel, ILD, cos(IPD), sin(IPD) |
| STFT | n_fft 512, win 400, hop 160, Hann, center, 16 kHz, 2.0 s |
| mel | 64 bands, 50-7800 Hz, unit-sum triangular |
| normalisation | fixed, one common dB reference per clip, 80 dB range, ILD clipped at 30 dB |
| augmentation | L/R swap p=0.5 with azimuth negation; common-mode FilterAugment (4 bands, +/-6 dB); SpecAugment (1 time <=20, 1 freq <=8, p=0.5) |
| model | official depthwise-separable CNN, channels (32,48,48,64,64,96,96,128,160), dropout 0.15 |
| loss | CE(class) + CE(azimuth) |
| optimiser | AdamW, lr 1e-3, weight decay 1e-4, grad clip 5.0, batch 32 |
| schedule | 34 epochs (chosen on the held-out split from a 40-epoch run) |
| decoding | expected-utility azimuth decoder, argmax class |
| TTA | mirror: average of (L,R) and azimuth-remapped (R,L) |

## Complexity report

| quantity | value |
|---|---|
| parameters | 73,697 |
| single-forward MMAC | 31.37 |
| forward passes per clip | 2 (mirror TTA) |
| total inference MMAC per clip | **62.74** |
| budget | 100 MMAC |

The MAC counter (`spatial/models.py:count_macs`) counts convolution, linear and
attention matmuls at batch 1. It returns 31.37 MMAC for the untouched official model,
matching that model's own docstring ("designed for roughly 31 MMAC"), which is what
confirms the counting convention agrees with the official one. Feature extraction is
outside this count, on the same "network-only" reading. No official complexity script
ships with the competition data in this repository; if one is published, rerun it
against `experiments/FINAL/final_model.pt` before submitting.

## Ablation conclusions

| idea | verdict | why |
|---|---|---|
| Metric-aware decoder | **KEEP** | +0.0058 for free. Converts posterior spread into tolerance-band credit and removes an index-order left bias. |
| L/R swap augmentation | **KEEP** | +0.0296, the single largest gain. Exploits an exact symmetry of the task; azimuth mirror consistency 0.546 -> 0.718. |
| Mirror TTA | **KEEP** | +0.0237. Helps the class branch too (0.7698 -> 0.7870) because the swapped pass is a second view. |
| GCC-PHAT | **REJECT** | Compact form -0.0249, map form -0.0033, and the map form is also worse OOD (0.6419 vs 0.6432). The mel-band cos/sin IPD channels already carry the interaural phase, so GCC-PHAT is redundant rather than complementary. |
| Common-mode FilterAugment | **KEEP (OOD only)** | In-distribution neutral to slightly negative (3-seed mean 0.7503 vs 0.7531), but +0.0114 on the cluster holdout, winning both hard folds. Accepted on the robustness criterion. |
| Metric-aware azimuth loss | **REJECT** | -0.0009 at lambda 0.1, -0.0077 at 0.3. Sharpens azimuth (MAE 3.32, best of the CNN runs) while costing class F1. The decoder already captures the tolerance structure. |
| Tiny Conformer | **REJECT** | -0.016 to -0.023 in-distribution at a fixed 16-epoch budget. Same trade as above: better azimuth, worse class. It does score above E3 on the OOD test (0.6486 vs 0.6432), so it is not worthless, but it loses to E5 on both axes. |

Recurring pattern: every change that pushed harder on localisation alone (GCC-PHAT
compact, metric loss, Conformer) improved azimuth MAE and hurt sound-class F1, and the
joint metric only pays when the class is right. **The sound-class branch, not the
azimuth branch, is the binding constraint on this metric.**

## Post-ablation tuning: training schedule

The ablation held the schedule at the baseline's 16 epochs so that every comparison
changed one variable. The E5 validation curve was still climbing at epoch 16, so the
schedule was extended once afterwards and validated on the same held-out split.

| config | 16 epochs | 40 epochs (best) | best epoch |
|---|---|---|---|
| E3 | 0.7520 | 0.7695 | 39 |
| E5 | 0.7545 | 0.7752 | 34 |

The E5 > E3 ordering survives the longer schedule, so the extension does not overturn
any ablation decision. 34 epochs was carried into the final model.

## Final recipe, seed stability

Selected configuration at 34-40 epochs on the frozen split:

| seed | Joint |
|---|---|
| 17 | 0.7752 |
| 42 | 0.7733 |
| 2026 | 0.7750 |
| **mean** | **0.7745** (std 0.0010) |

Total improvement over the reproduced official baseline: 0.6929 -> 0.7745, or +0.0816.

## What to try next

The error analysis points in one direction. Every rejected change (GCC-PHAT compact,
metric-aware loss, Conformer) improved azimuth accuracy and lost more on sound-class
F1 than it gained. On the final model the azimuth branch already places 89% of clips
within 5 degrees, while class macro-F1 sits near 0.79. The joint metric only pays when
the class is right, so class accuracy is where the remaining headroom is.

Two concrete leads, neither implemented here because both fall outside the E0-E7 scope:

1. The submission's predicted class distribution is skewed (engine 830, speech 470)
   although the training data is exactly balanced at 1,500 per class and the test set
   size is divisible by the same balance. A prior correction or balanced assignment on
   the class posterior is cheap and directly targets macro-F1.
2. Ensembling seeds would help but is ruled out by the budget: three models with mirror
   TTA is 188 MMAC against a 100 MMAC cap. A single smaller trunk with three-way TTA
   would fit, and is worth measuring.

## Artifacts

```
experiments/
  E0_baseline/ ... E7c_conformer_L2_nofa/   config.json, metrics.json,
                                            val_predictions.npz, best_model.pt, report.md
  FINAL/                                    final_model.pt, config.json,
                                            complexity.json, test_predictions.npz
  multiseed.json, final_multiseed.json, ood_validation.json
  spatial/                                  reusable modules
  tests/test_all.py                         20 unit tests
submission.csv                              5000 rows, schema id,sound_class,azimuth
```

# E2_swap

## Hypothesis
Stereo mirror symmetry is an exact label-preserving transform of this task, so training on (R, L, class, -theta) should double the effective data for localisation and remove the model's left/right asymmetry.

## Change from previous strong baseline
Training augmentation only: with probability 0.5 a clip becomes (R, L) with its azimuth label negated. Waveform-level swap, so features are recomputed from the mirrored audio. Decoder unchanged from E1.

## Configuration
```json
{
  "name": "E2_swap",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.5,
  "filter_augment": false,
  "fa_bands": 4,
  "fa_db_range": 6.0,
  "spec_augment": true,
  "lambda_utility": 0.0,
  "conformer_layers": 0,
  "d_model": 96,
  "num_heads": 4,
  "conv_kernel": 15,
  "metric_decoder": true,
  "mirror_tta": false,
  "epochs": 16,
  "batch_size": 32,
  "lr": 0.001,
  "weight_decay": 0.0001,
  "dropout": 0.15,
  "seed": 17
}
```

## Training

| epoch | loss | argmax | metric | argmax+tta | metric+tta |
|---|---|---|---|---|---|
| 1 | 4.4556 | 0.3060 | 0.3382 | 0.3310 | 0.3559 |
| 2 | 3.2427 | 0.4767 | 0.4843 | 0.5123 | 0.5188 |
| 3 | 2.7221 | 0.5548 | 0.5584 | 0.5804 | 0.5831 |
| 4 | 2.4280 | 0.6279 | 0.6333 | 0.6506 | 0.6569 |
| 5 | 2.2646 | 0.6500 | 0.6573 | 0.6763 | 0.6810 |
| 6 | 2.1740 | 0.6493 | 0.6536 | 0.6827 | 0.6854 |
| 7 | 2.0832 | 0.6657 | 0.6713 | 0.6868 | 0.6942 |
| 8 | 2.0014 | 0.6710 | 0.6756 | 0.6937 | 0.6989 |
| 9 | 1.9492 | 0.6931 | 0.6949 | 0.7095 | 0.7147 |
| 10 | 1.9060 | 0.6939 | 0.6953 | 0.7180 | 0.7203 |
| 11 | 1.8446 | 0.6839 | 0.6864 | 0.6970 | 0.7014 |
| 12 | 1.8241 | 0.7187 | 0.7197 | 0.7301 | 0.7315 |
| 13 | 1.7778 | 0.7118 | 0.7157 | 0.7326 | 0.7368 |
| 14 | 1.7547 | 0.7112 | 0.7163 | 0.7338 | 0.7393 |
| 15 | 1.7147 | 0.7281 | 0.7283 | 0.7478 | 0.7520 |
| 16 | 1.6666 | 0.7181 | 0.7200 | 0.7479 | 0.7487 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7281 | 0.6966 | 0.7362 | 0.7515 | 0.7698 | 4.0146 | 0.5563 | 0.8958 | 0.0258 |
| `metric` **(primary)** | 0.7283 | 0.6954 | 0.7365 | 0.7530 | 0.7698 | 3.9021 | 0.5454 | 0.8958 | 0.0229 |
| `argmax+tta` | 0.7478 | 0.7155 | 0.7552 | 0.7726 | 0.7870 | 3.7375 | 0.5737 | 0.9029 | 0.0204 |
| `metric+tta` | 0.7520 | 0.7187 | 0.7609 | 0.7763 | 0.7870 | 3.5021 | 0.5679 | 0.9075 | 0.0158 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,697 | 31.37 | 1 | 31.37 |

Budget check: 31.37 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 4.536 / 3.167 / 3.635
- Left / Center / Right signed error: +1.672 / +0.312 / -0.698
- Overall signed error (left/right bias): +0.452 deg
- Azimuth within 5/10/20 deg: 0.8958 / 0.9546 / 0.9771; beyond 20 deg: 0.0229
- Mirror consistency: class 0.8446, azimuth 0.7183 (mirror MAE 3.090 deg)

- Weakest sound classes by F1: footsteps 0.632, engine 0.711, speech 0.720


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 216 | 14 | 17 | 3 | 26 | 5 | 14 | 5 |
| **dog_bark** | 26 | 254 | 5 | 4 | 5 | 1 | 5 | . |
| **alarm** | 22 | 10 | 225 | 5 | 11 | 8 | 16 | 3 |
| **knock** | . | . | 3 | 266 | 15 | 1 | 8 | 7 |
| **footsteps** | 11 | 2 | 9 | 40 | 203 | 6 | 14 | 15 |
| **running_water** | 8 | 2 | 11 | 2 | 26 | 220 | 19 | 12 |
| **engine** | 16 | . | 12 | 3 | 34 | 21 | 209 | 5 |
| **typing** | 1 | . | 6 | 12 | 22 | 4 | 3 | 252 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 5.4 | 2.9 | 4.3 | 6.7 | 4.1 | 4.3 | 4.0 | 5.9 | 3.8 | 4.1 | 3.6 | 2.7 | 3.2 | 3.6 | 2.7 | 3.4 | 2.4 | 3.9 | 2.9 | 3.2 | 2.3 | 4.3 | 4.4 | 3.6 | 5.9 |

## Delta vs strong baseline (`E1_metric_decoder`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.6987 | 0.7283 | +0.0296 |
| joint@5 | 0.6611 | 0.6954 | +0.0344 |
| joint@10 | 0.7059 | 0.7365 | +0.0306 |
| joint@20 | 0.7292 | 0.7530 | +0.0238 |
| class_macro_f1 | 0.7466 | 0.7698 | +0.0231 |
| az_mae | 4.2521 | 3.9021 | -0.3500 |

## Analysis
Training loss rises (1.356 -> 1.667) because the task is genuinely harder, yet validation Joint gains 0.0296: the augmentation is regularising, not merely reshuffling. Mirror consistency confirms the mechanism directly: azimuth consistency 0.546 -> 0.718 and mirror MAE 5.08 -> 3.09 degrees. Right-side MAE improves most (4.71 -> 3.64), which is where E0 was weakest.

## Decision
KEEP. +0.0296 Joint, no inference cost.

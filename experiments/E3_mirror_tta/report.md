# E3_mirror_tta

## Hypothesis
Averaging the posterior of (L,R) with the azimuth-remapped posterior of (R,L) should cancel the residual left/right asymmetry that E2 could not remove.

## Change from previous strong baseline
Inference only: two forward passes, the second on the L/R-swapped input with its azimuth posterior remapped through theta -> -theta, then averaged. Same weights as E2.

## Configuration
```json
{
  "name": "E3_mirror_tta",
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
  "mirror_tta": true,
  "epochs": 16,
  "batch_size": 32,
  "lr": 0.001,
  "weight_decay": 0.0001,
  "dropout": 0.15,
  "seed": 17
}
```

## Training
No retraining. Reuses the logits of `E2_swap`.

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7281 | 0.6966 | 0.7362 | 0.7515 | 0.7698 | 4.0146 | 0.5563 | 0.8958 | 0.0258 |
| `metric` | 0.7283 | 0.6954 | 0.7365 | 0.7530 | 0.7698 | 3.9021 | 0.5454 | 0.8958 | 0.0229 |
| `argmax+tta` | 0.7478 | 0.7155 | 0.7552 | 0.7726 | 0.7870 | 3.7375 | 0.5737 | 0.9029 | 0.0204 |
| `metric+tta` **(primary)** | 0.7520 | 0.7187 | 0.7609 | 0.7763 | 0.7870 | 3.5021 | 0.5679 | 0.9075 | 0.0158 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,697 | 31.37 | 2 | 62.74 |

Budget check: 62.74 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 4.240 / 2.812 / 3.109
- Left / Center / Right signed error: +1.312 / +0.208 / -0.693
- Overall signed error (left/right bias): +0.290 deg
- Azimuth within 5/10/20 deg: 0.9075 / 0.9658 / 0.9842; beyond 20 deg: 0.0158
- Mirror consistency: class 0.8446, azimuth 0.7183 (mirror MAE 3.090 deg)

- Weakest sound classes by F1: footsteps 0.670, engine 0.735, speech 0.754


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
| MAE | 5.4 | 3.3 | 5.1 | 6.0 | 3.0 | 3.9 | 3.4 | 4.5 | 3.5 | 4.4 | 3.9 | 2.7 | 2.6 | 2.3 | 2.7 | 3.3 | 2.6 | 3.6 | 2.7 | 3.1 | 1.7 | 3.6 | 4.8 | 2.8 | 2.8 |

## Delta vs strong baseline (`E2_swap`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7283 | 0.7520 | +0.0237 |
| joint@5 | 0.6954 | 0.7187 | +0.0233 |
| joint@10 | 0.7365 | 0.7609 | +0.0244 |
| joint@20 | 0.7530 | 0.7763 | +0.0233 |
| class_macro_f1 | 0.7698 | 0.7870 | +0.0172 |
| az_mae | 3.9021 | 3.5021 | -0.4000 |

## Analysis
Class macro-F1 also rises (0.7698 -> 0.7870) because the swapped pass is an independent view of the same event. Azimuth MAE falls 3.90 -> 3.50 and the left/right MAE spread narrows from 4.54/3.64 to 4.24/3.11. Cost is one extra forward pass.

## Decision
KEEP. +0.0237 Joint for 2x inference, still only 62.7 of the 100 MMAC budget.

# E1_metric_decoder

## Hypothesis
Expected-utility decoding matches the decision rule to the tolerance-band metric, so probability mass spread over neighbouring angles should be cashed in rather than thrown away by argmax.

## Change from previous strong baseline
Decision rule only: argmax -> argmax of expected metric utility. Same weights, same logits, no retraining.

## Configuration
```json
{
  "name": "E1_metric_decoder",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.0,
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
No retraining. Reuses the logits of `E0_baseline`.

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.6929 | 0.6488 | 0.7035 | 0.7264 | 0.7466 | 4.3438 | 0.5925 | 0.8658 | 0.0312 |
| `metric` **(primary)** | 0.6987 | 0.6611 | 0.7059 | 0.7292 | 0.7466 | 4.2521 | 0.5475 | 0.8838 | 0.0292 |
| `argmax+tta` | 0.7136 | 0.6736 | 0.7233 | 0.7438 | 0.7600 | 4.0187 | 0.5763 | 0.8788 | 0.0238 |
| `metric+tta` | 0.7180 | 0.6803 | 0.7275 | 0.7463 | 0.7600 | 4.0271 | 0.5454 | 0.8908 | 0.0217 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,697 | 31.37 | 1 | 31.37 |

Budget check: 31.37 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 4.625 / 3.250 / 4.380
- Left / Center / Right signed error: +1.385 / -0.312 / -2.328
- Overall signed error (left/right bias): -0.440 deg
- Azimuth within 5/10/20 deg: 0.8838 / 0.9429 / 0.9708; beyond 20 deg: 0.0292
- Mirror consistency: class 0.8054, azimuth 0.5463 (mirror MAE 5.077 deg)

- Weakest sound classes by F1: footsteps 0.618, speech 0.690, engine 0.692


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 195 | 21 | 34 | 4 | 19 | 4 | 20 | 3 |
| **dog_bark** | 11 | 267 | 7 | 2 | 2 | . | 7 | 4 |
| **alarm** | 28 | 7 | 220 | 2 | 6 | 7 | 25 | 5 |
| **knock** | 1 | 2 | 6 | 234 | 33 | 2 | 9 | 13 |
| **footsteps** | 10 | 3 | 12 | 34 | 183 | 13 | 31 | 14 |
| **running_water** | 7 | 4 | 10 | 1 | 13 | 227 | 19 | 19 |
| **engine** | 11 | 1 | 19 | 5 | 17 | 23 | 221 | 3 |
| **typing** | 2 | 1 | 13 | 9 | 19 | 4 | 7 | 245 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 6.8 | 2.8 | 4.4 | 7.3 | 5.1 | 4.3 | 4.0 | 3.5 | 4.5 | 3.8 | 4.1 | 3.4 | 3.0 | 2.2 | 3.6 | 1.8 | 1.9 | 3.4 | 3.9 | 4.6 | 3.6 | 5.6 | 5.2 | 4.8 | 9.0 |

## Delta vs strong baseline (`E0_baseline`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.6929 | 0.6987 | +0.0058 |
| joint@5 | 0.6488 | 0.6611 | +0.0123 |
| joint@10 | 0.7035 | 0.7059 | +0.0025 |
| joint@20 | 0.7264 | 0.7292 | +0.0028 |
| class_macro_f1 | 0.7466 | 0.7466 | +0.0000 |
| az_mae | 4.3438 | 4.2521 | -0.0917 |

## Analysis
The decoder trades exact hits for tolerance-band credit: exact azimuth accuracy falls 0.5925 -> 0.5475 while within-5-degree accuracy rises 0.8658 -> 0.8838 and MAE improves. It also halves the systematic left bias (-0.96 -> -0.44 degrees), because ties in the step-shaped utility are now broken by posterior mass instead of by index order.

## Decision
KEEP. +0.0058 Joint at zero training and zero inference cost.

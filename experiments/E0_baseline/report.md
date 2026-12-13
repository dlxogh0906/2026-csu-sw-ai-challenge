# E0_baseline

## Hypothesis
Reproduce the official baseline unchanged as the reference point.

## Change from previous strong baseline
None. Official baseline reproduced verbatim.

## Configuration
```json
{
  "name": "E0_baseline",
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
  "metric_decoder": false,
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
| 1 | 4.4619 | 0.3064 | 0.3464 | 0.3441 | 0.3611 |
| 2 | 3.2744 | 0.4897 | 0.4969 | 0.5219 | 0.5217 |
| 3 | 2.6948 | 0.5686 | 0.5794 | 0.5830 | 0.5944 |
| 4 | 2.3717 | 0.6205 | 0.6199 | 0.6551 | 0.6540 |
| 5 | 2.1854 | 0.6390 | 0.6485 | 0.6620 | 0.6680 |
| 6 | 2.0349 | 0.6603 | 0.6637 | 0.6800 | 0.6847 |
| 7 | 1.9420 | 0.6686 | 0.6739 | 0.6832 | 0.6851 |
| 8 | 1.8466 | 0.6655 | 0.6723 | 0.6902 | 0.6952 |
| 9 | 1.7738 | 0.6908 | 0.6946 | 0.7040 | 0.7060 |
| 10 | 1.6862 | 0.6693 | 0.6749 | 0.7037 | 0.7094 |
| 11 | 1.6289 | 0.6745 | 0.6839 | 0.6942 | 0.7045 |
| 12 | 1.5820 | 0.6770 | 0.6826 | 0.7079 | 0.7103 |
| 13 | 1.5053 | 0.6859 | 0.6933 | 0.7127 | 0.7208 |
| 14 | 1.4405 | 0.6929 | 0.6987 | 0.7136 | 0.7180 |
| 15 | 1.3931 | 0.6712 | 0.6768 | 0.7074 | 0.7150 |
| 16 | 1.3563 | 0.6919 | 0.6989 | 0.7103 | 0.7144 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` **(primary)** | 0.6929 | 0.6488 | 0.7035 | 0.7264 | 0.7466 | 4.3438 | 0.5925 | 0.8658 | 0.0312 |
| `metric` | 0.6987 | 0.6611 | 0.7059 | 0.7292 | 0.7466 | 4.2521 | 0.5475 | 0.8838 | 0.0292 |
| `argmax+tta` | 0.7136 | 0.6736 | 0.7233 | 0.7438 | 0.7600 | 4.0187 | 0.5763 | 0.8788 | 0.0238 |
| `metric+tta` | 0.7180 | 0.6803 | 0.7275 | 0.7463 | 0.7600 | 4.0271 | 0.5454 | 0.8908 | 0.0217 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,697 | 31.37 | 1 | 31.37 |

Budget check: 31.37 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 4.432 / 3.427 / 4.714
- Left / Center / Right signed error: +0.557 / -1.010 / -2.453
- Overall signed error (left/right bias): -0.960 deg
- Azimuth within 5/10/20 deg: 0.8658 / 0.9392 / 0.9688; beyond 20 deg: 0.0312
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
| MAE | 6.3 | 2.6 | 4.2 | 5.8 | 4.8 | 4.3 | 4.5 | 3.8 | 4.2 | 3.7 | 5.3 | 3.5 | 2.4 | 2.3 | 3.6 | 2.1 | 1.9 | 2.9 | 5.2 | 5.2 | 5.8 | 5.9 | 5.1 | 5.1 | 8.0 |

## Decision
REFERENCE. Strong baseline = E0.

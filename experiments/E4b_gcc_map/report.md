# E4b_gcc_map

## Hypothesis
A full small-lag GCC-PHAT correlation map keeps the whole lag profile instead of collapsing it to a peak, at the cost of one extra channel.

## Change from previous strong baseline
Features only: one extra channel holding the small-lag GCC-PHAT correlation map, resampled from 65 symmetric lags (+/- 2 ms) onto the 64-row mel axis (5 -> 6 channels).

## Configuration
```json
{
  "name": "E4b_gcc_map",
  "gcc_mode": "map",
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

| epoch | loss | argmax | metric | argmax+tta | metric+tta |
|---|---|---|---|---|---|
| 1 | 4.4693 | 0.2632 | 0.2860 | 0.3088 | 0.3174 |
| 2 | 3.2617 | 0.4835 | 0.4863 | 0.5084 | 0.5113 |
| 3 | 2.7020 | 0.5637 | 0.5687 | 0.5977 | 0.5979 |
| 4 | 2.4140 | 0.6337 | 0.6389 | 0.6569 | 0.6605 |
| 5 | 2.2510 | 0.6534 | 0.6613 | 0.6791 | 0.6819 |
| 6 | 2.1602 | 0.6597 | 0.6619 | 0.6833 | 0.6846 |
| 7 | 2.0592 | 0.6785 | 0.6816 | 0.6949 | 0.6978 |
| 8 | 1.9930 | 0.6857 | 0.6887 | 0.7087 | 0.7103 |
| 9 | 1.9386 | 0.6972 | 0.7020 | 0.7171 | 0.7209 |
| 10 | 1.8879 | 0.6837 | 0.6848 | 0.7102 | 0.7123 |
| 11 | 1.8277 | 0.6885 | 0.6924 | 0.7119 | 0.7139 |
| 12 | 1.7947 | 0.7172 | 0.7182 | 0.7359 | 0.7367 |
| 13 | 1.7609 | 0.7139 | 0.7171 | 0.7349 | 0.7384 |
| 14 | 1.7156 | 0.7013 | 0.7042 | 0.7147 | 0.7156 |
| 15 | 1.6894 | 0.7267 | 0.7279 | 0.7472 | 0.7487 |
| 16 | 1.6505 | 0.7258 | 0.7275 | 0.7374 | 0.7422 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7267 | 0.6921 | 0.7357 | 0.7523 | 0.7685 | 3.7979 | 0.5646 | 0.8946 | 0.0221 |
| `metric` | 0.7279 | 0.6942 | 0.7356 | 0.7539 | 0.7685 | 3.8625 | 0.5504 | 0.8962 | 0.0225 |
| `argmax+tta` | 0.7472 | 0.7159 | 0.7549 | 0.7709 | 0.7842 | 3.5562 | 0.5804 | 0.9046 | 0.0196 |
| `metric+tta` **(primary)** | 0.7487 | 0.7188 | 0.7544 | 0.7730 | 0.7842 | 3.5187 | 0.5654 | 0.9079 | 0.0175 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,985 | 32.30 | 2 | 64.61 |

Budget check: 64.61 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 3.927 / 3.115 / 3.312
- Left / Center / Right signed error: +1.469 / +0.281 / -1.208
- Overall signed error (left/right bias): +0.160 deg
- Azimuth within 5/10/20 deg: 0.9079 / 0.9583 / 0.9825; beyond 20 deg: 0.0175
- Mirror consistency: class 0.8488, azimuth 0.6800 (mirror MAE 3.210 deg)

- Weakest sound classes by F1: footsteps 0.668, engine 0.743, alarm 0.749


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 213 | 15 | 30 | 4 | 20 | 4 | 10 | 4 |
| **dog_bark** | 9 | 266 | 9 | 3 | 7 | . | 5 | 1 |
| **alarm** | 17 | 7 | 234 | 6 | 9 | 5 | 12 | 10 |
| **knock** | . | 1 | 3 | 266 | 14 | 2 | 7 | 7 |
| **footsteps** | 7 | 2 | 11 | 39 | 205 | 11 | 14 | 11 |
| **running_water** | 4 | 4 | 13 | 5 | 16 | 232 | 9 | 17 |
| **engine** | 12 | 4 | 17 | 4 | 26 | 23 | 212 | 2 |
| **typing** | 1 | . | 8 | 13 | 17 | 4 | 2 | 255 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 6.7 | 3.9 | 3.7 | 5.7 | 2.2 | 3.3 | 3.7 | 3.2 | 3.1 | 3.6 | 4.9 | 2.9 | 2.9 | 2.1 | 2.7 | 3.1 | 2.3 | 3.0 | 2.3 | 4.0 | 2.1 | 5.5 | 4.4 | 3.5 | 2.9 |

## Delta vs strong baseline (`E3_mirror_tta`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7520 | 0.7487 | -0.0033 |
| joint@5 | 0.7187 | 0.7188 | +0.0001 |
| joint@10 | 0.7609 | 0.7544 | -0.0066 |
| joint@20 | 0.7763 | 0.7730 | -0.0034 |
| class_macro_f1 | 0.7870 | 0.7842 | -0.0027 |
| az_mae | 3.5021 | 3.5187 | +0.0167 |

## Analysis
Essentially a wash: Joint@5 is identical to E3 (0.7188 vs 0.7187) and overall Joint is 0.0033 lower, which is about twice the seed-to-seed standard deviation measured for this configuration (0.0016). The hypothesis was that explicit TDOA would sharpen fine-grained localisation, and it did not: the mel-band cos/sin IPD channels already carry the same interaural phase information, so GCC-PHAT is largely redundant here rather than complementary.

## Decision
REJECT. -0.0033 Joint, no gain at the strict tolerance. Strong baseline stays E3.

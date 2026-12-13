# E6a_metric_loss_0.1

## Hypothesis
Rewarding expected metric utility during training should shape the azimuth posterior toward the tolerance bands the metric actually pays for.

## Change from previous strong baseline
Loss only: added -0.1 * expected metric utility of the azimuth posterior to the two cross-entropy terms.

## Configuration
```json
{
  "name": "E6a_metric_loss_0.1",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.5,
  "filter_augment": false,
  "fa_bands": 4,
  "fa_db_range": 6.0,
  "spec_augment": true,
  "lambda_utility": 0.1,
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
| 1 | 4.4116 | 0.3199 | 0.3419 | 0.3338 | 0.3558 |
| 2 | 3.1680 | 0.4755 | 0.4854 | 0.5144 | 0.5210 |
| 3 | 2.6374 | 0.5669 | 0.5738 | 0.5886 | 0.5933 |
| 4 | 2.3422 | 0.6283 | 0.6349 | 0.6497 | 0.6556 |
| 5 | 2.1755 | 0.6550 | 0.6592 | 0.6779 | 0.6814 |
| 6 | 2.0832 | 0.6597 | 0.6619 | 0.6831 | 0.6853 |
| 7 | 1.9987 | 0.6644 | 0.6710 | 0.6915 | 0.6965 |
| 8 | 1.9206 | 0.6730 | 0.6798 | 0.6947 | 0.6986 |
| 9 | 1.8606 | 0.6955 | 0.6965 | 0.7115 | 0.7142 |
| 10 | 1.8191 | 0.6920 | 0.6927 | 0.7117 | 0.7147 |
| 11 | 1.7564 | 0.6895 | 0.6885 | 0.7008 | 0.7046 |
| 12 | 1.7398 | 0.7155 | 0.7180 | 0.7322 | 0.7373 |
| 13 | 1.6873 | 0.7053 | 0.7092 | 0.7238 | 0.7291 |
| 14 | 1.6629 | 0.7085 | 0.7142 | 0.7333 | 0.7366 |
| 15 | 1.6295 | 0.7296 | 0.7311 | 0.7503 | 0.7511 |
| 16 | 1.5789 | 0.7203 | 0.7239 | 0.7478 | 0.7490 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7296 | 0.6943 | 0.7375 | 0.7569 | 0.7699 | 3.9750 | 0.5479 | 0.8958 | 0.0217 |
| `metric` | 0.7311 | 0.6978 | 0.7386 | 0.7568 | 0.7699 | 3.8833 | 0.5371 | 0.8992 | 0.0192 |
| `argmax+tta` | 0.7503 | 0.7182 | 0.7559 | 0.7768 | 0.7852 | 3.4937 | 0.5842 | 0.9087 | 0.0158 |
| `metric+tta` **(primary)** | 0.7511 | 0.7173 | 0.7587 | 0.7772 | 0.7852 | 3.4583 | 0.5621 | 0.9087 | 0.0138 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,697 | 31.37 | 2 | 62.74 |

Budget check: 62.74 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 3.948 / 3.198 / 3.099
- Left / Center / Right signed error: +1.083 / +0.156 / -0.651
- Overall signed error (left/right bias): +0.204 deg
- Azimuth within 5/10/20 deg: 0.9087 / 0.9642 / 0.9862; beyond 20 deg: 0.0138
- Mirror consistency: class 0.8512, azimuth 0.7192 (mirror MAE 3.156 deg)

- Weakest sound classes by F1: footsteps 0.653, speech 0.748, engine 0.752


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 234 | 9 | 16 | 4 | 17 | 5 | 10 | 5 |
| **dog_bark** | 18 | 265 | 3 | 4 | 5 | . | 4 | 1 |
| **alarm** | 32 | 5 | 224 | 7 | 8 | 7 | 12 | 5 |
| **knock** | . | . | 2 | 272 | 12 | 1 | 7 | 6 |
| **footsteps** | 14 | 1 | 9 | 36 | 196 | 13 | 11 | 20 |
| **running_water** | 11 | 3 | 13 | 3 | 18 | 228 | 13 | 11 |
| **engine** | 14 | 3 | 14 | 4 | 23 | 22 | 217 | 3 |
| **typing** | 3 | . | 8 | 13 | 21 | 3 | 3 | 249 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 5.4 | 3.1 | 3.4 | 5.3 | 2.9 | 3.2 | 3.9 | 5.3 | 3.6 | 3.4 | 4.5 | 3.1 | 2.7 | 2.6 | 3.1 | 3.1 | 2.2 | 3.3 | 2.6 | 3.4 | 1.6 | 3.4 | 4.3 | 3.2 | 3.9 |

## Delta vs strong baseline (`E3_mirror_tta`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7520 | 0.7511 | -0.0009 |
| joint@5 | 0.7187 | 0.7173 | -0.0014 |
| joint@10 | 0.7609 | 0.7587 | -0.0022 |
| joint@20 | 0.7763 | 0.7772 | +0.0008 |
| class_macro_f1 | 0.7870 | 0.7852 | -0.0018 |
| az_mae | 3.5021 | 3.4583 | -0.0437 |

## Analysis
No effect worth keeping (-0.0009, well inside seed noise). The expected-utility decoder already extracts the tolerance-band structure at inference time, so shaping the posterior for it during training is largely redundant.

## Decision
REJECT.

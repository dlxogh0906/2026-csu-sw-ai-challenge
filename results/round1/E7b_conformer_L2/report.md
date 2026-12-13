# E7b_conformer_L2

## Hypothesis
Same as E7a with two blocks, still far inside the MMAC budget.

## Change from previous strong baseline
Architecture only: frequency-pooling the CNN trunk output to a 13-step time sequence, projecting 160 -> 96 channels, then 2 tiny Conformer block(s) (d_model 96, 4 heads, FFN expansion 2, depthwise kernel 15) before mean pooling.

## Configuration
```json
{
  "name": "E7b_conformer_L2",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.5,
  "filter_augment": true,
  "fa_bands": 4,
  "fa_db_range": 6.0,
  "spec_augment": true,
  "lambda_utility": 0.0,
  "conformer_layers": 2,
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
| 1 | 4.8229 | 0.1315 | 0.1813 | 0.1782 | 0.2227 |
| 2 | 3.8943 | 0.3306 | 0.3798 | 0.3470 | 0.4147 |
| 3 | 3.1517 | 0.4906 | 0.5026 | 0.5357 | 0.5446 |
| 4 | 2.7743 | 0.5579 | 0.5676 | 0.5775 | 0.5984 |
| 5 | 2.5391 | 0.5796 | 0.5843 | 0.6162 | 0.6216 |
| 6 | 2.4092 | 0.6050 | 0.6114 | 0.6429 | 0.6462 |
| 7 | 2.2805 | 0.6598 | 0.6644 | 0.6855 | 0.6869 |
| 8 | 2.1826 | 0.6468 | 0.6526 | 0.6740 | 0.6791 |
| 9 | 2.1020 | 0.6604 | 0.6659 | 0.6760 | 0.6803 |
| 10 | 2.0193 | 0.6734 | 0.6749 | 0.6937 | 0.6963 |
| 11 | 1.9849 | 0.6651 | 0.6683 | 0.6923 | 0.6960 |
| 12 | 1.9354 | 0.6784 | 0.6819 | 0.7014 | 0.7052 |
| 13 | 1.8997 | 0.6832 | 0.6865 | 0.7198 | 0.7228 |
| 14 | 1.8500 | 0.6867 | 0.6890 | 0.7178 | 0.7211 |
| 15 | 1.8101 | 0.6832 | 0.6875 | 0.7116 | 0.7138 |
| 16 | 1.7821 | 0.7153 | 0.7195 | 0.7363 | 0.7385 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7153 | 0.6740 | 0.7278 | 0.7442 | 0.7634 | 4.1312 | 0.5433 | 0.8842 | 0.0225 |
| `metric` | 0.7195 | 0.6838 | 0.7285 | 0.7463 | 0.7634 | 3.9292 | 0.5321 | 0.8954 | 0.0204 |
| `argmax+tta` | 0.7363 | 0.7048 | 0.7421 | 0.7619 | 0.7768 | 3.6208 | 0.5758 | 0.9058 | 0.0183 |
| `metric+tta` **(primary)** | 0.7385 | 0.7063 | 0.7447 | 0.7644 | 0.7768 | 3.5354 | 0.5629 | 0.9083 | 0.0163 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 371,393 | 35.27 | 2 | 70.53 |

Budget check: 70.53 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 3.844 / 3.083 / 3.453
- Left / Center / Right signed error: +1.344 / +0.042 / -1.526
- Overall signed error (left/right bias): -0.065 deg
- Azimuth within 5/10/20 deg: 0.9083 / 0.9596 / 0.9838; beyond 20 deg: 0.0163
- Mirror consistency: class 0.8450, azimuth 0.6121 (mirror MAE 3.548 deg)

- Weakest sound classes by F1: footsteps 0.692, engine 0.716, alarm 0.732


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 223 | 10 | 24 | 1 | 10 | 7 | 17 | 8 |
| **dog_bark** | 14 | 265 | 7 | 1 | 4 | 1 | 5 | 3 |
| **alarm** | 24 | 4 | 223 | 2 | 8 | 15 | 14 | 10 |
| **knock** | 3 | . | 3 | 247 | 23 | 6 | 6 | 12 |
| **footsteps** | 12 | . | 15 | 18 | 197 | 16 | 17 | 25 |
| **running_water** | 9 | . | 19 | 1 | 7 | 237 | 6 | 21 |
| **engine** | 14 | 2 | 13 | 3 | 13 | 45 | 205 | 5 |
| **typing** | . | . | 5 | 9 | 7 | 8 | 3 | 268 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 5.5 | 2.6 | 3.3 | 6.5 | 3.3 | 2.7 | 4.4 | 3.3 | 2.8 | 4.1 | 3.3 | 3.3 | 2.7 | 2.6 | 3.5 | 2.8 | 2.3 | 2.9 | 3.3 | 3.3 | 3.2 | 4.3 | 4.9 | 2.1 | 5.4 |

## Delta vs strong baseline (`E5_filteraugment`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7545 | 0.7385 | -0.0161 |
| joint@5 | 0.7209 | 0.7063 | -0.0146 |
| joint@10 | 0.7637 | 0.7447 | -0.0190 |
| joint@20 | 0.7790 | 0.7644 | -0.0146 |
| class_macro_f1 | 0.7903 | 0.7768 | -0.0135 |
| az_mae | 3.5708 | 3.5354 | -0.0354 |

## Analysis
The Conformer sharpens localisation and damages classification, the same trade seen in E4a and E6b. Parameters grow from 73,697 to 229k-371k while the training set stays at 9,600 clips and the schedule stays at 16 epochs, so the extra capacity is not paid for. The added cost is modest (2.0-3.9 MMAC per forward, 66.8-70.5 MMAC with mirror TTA), so the budget is not what rules it out; the validation score is. Caveat: the comparison holds the epoch budget fixed, and a larger model may simply need a longer schedule. Testing that would change two variables at once, so it is left out of the ablation chain.

## Decision
REJECT.

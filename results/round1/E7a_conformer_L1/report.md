# E7a_conformer_L1

## Hypothesis
Global average pooling discards when in the clip the event happened. One tiny Conformer block over the 13-step time axis should let the model weight the frames where the source is actually active.

## Change from previous strong baseline
Architecture only: frequency-pooling the CNN trunk output to a 13-step time sequence, projecting 160 -> 96 channels, then 1 tiny Conformer block(s) (d_model 96, 4 heads, FFN expansion 2, depthwise kernel 15) before mean pooling.

## Configuration
```json
{
  "name": "E7a_conformer_L1",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.5,
  "filter_augment": true,
  "fa_bands": 4,
  "fa_db_range": 6.0,
  "spec_augment": true,
  "lambda_utility": 0.0,
  "conformer_layers": 1,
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
| 1 | 4.5925 | 0.1576 | 0.1756 | 0.1806 | 0.1847 |
| 2 | 3.5815 | 0.4251 | 0.4343 | 0.4689 | 0.4749 |
| 3 | 2.9031 | 0.5030 | 0.5156 | 0.5495 | 0.5582 |
| 4 | 2.5656 | 0.5758 | 0.5814 | 0.6125 | 0.6176 |
| 5 | 2.3760 | 0.6065 | 0.6138 | 0.6411 | 0.6411 |
| 6 | 2.2544 | 0.6297 | 0.6332 | 0.6626 | 0.6665 |
| 7 | 2.1523 | 0.6559 | 0.6619 | 0.6727 | 0.6789 |
| 8 | 2.0740 | 0.6601 | 0.6637 | 0.6887 | 0.6921 |
| 9 | 2.0073 | 0.6934 | 0.6945 | 0.7082 | 0.7082 |
| 10 | 1.9449 | 0.6817 | 0.6853 | 0.7033 | 0.7067 |
| 11 | 1.9015 | 0.6899 | 0.6960 | 0.7095 | 0.7155 |
| 12 | 1.8595 | 0.6798 | 0.6842 | 0.6992 | 0.7039 |
| 13 | 1.8308 | 0.7053 | 0.7105 | 0.7345 | 0.7375 |
| 14 | 1.7792 | 0.7034 | 0.7080 | 0.7277 | 0.7327 |
| 15 | 1.7492 | 0.7106 | 0.7109 | 0.7328 | 0.7337 |
| 16 | 1.7081 | 0.7105 | 0.7153 | 0.7242 | 0.7290 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7053 | 0.6688 | 0.7132 | 0.7339 | 0.7494 | 3.8375 | 0.5387 | 0.8883 | 0.0213 |
| `metric` | 0.7105 | 0.6784 | 0.7168 | 0.7364 | 0.7494 | 3.7146 | 0.5417 | 0.9017 | 0.0192 |
| `argmax+tta` | 0.7345 | 0.6990 | 0.7444 | 0.7602 | 0.7716 | 3.4188 | 0.5821 | 0.9021 | 0.0171 |
| `metric+tta` **(primary)** | 0.7375 | 0.7056 | 0.7452 | 0.7619 | 0.7716 | 3.2167 | 0.5808 | 0.9113 | 0.0146 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 229,217 | 33.42 | 2 | 66.84 |

Budget check: 66.84 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 3.516 / 2.802 / 3.125
- Left / Center / Right signed error: +1.130 / +0.365 / -1.198
- Overall signed error (left/right bias): +0.046 deg
- Azimuth within 5/10/20 deg: 0.9113 / 0.9625 / 0.9854; beyond 20 deg: 0.0146
- Mirror consistency: class 0.8146, azimuth 0.6412 (mirror MAE 3.565 deg)

- Weakest sound classes by F1: alarm 0.702, footsteps 0.705, engine 0.717


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 206 | 10 | 31 | 7 | 19 | 6 | 20 | 1 |
| **dog_bark** | 18 | 257 | 5 | 5 | 8 | . | 7 | . |
| **alarm** | 26 | 4 | 216 | 6 | 8 | 18 | 18 | 4 |
| **knock** | . | . | 2 | 257 | 24 | 2 | 8 | 7 |
| **footsteps** | 6 | . | 16 | 23 | 222 | 12 | 11 | 10 |
| **running_water** | 4 | 2 | 15 | 4 | 13 | 224 | 20 | 18 |
| **engine** | 10 | 4 | 20 | 6 | 17 | 24 | 217 | 2 |
| **typing** | . | 1 | 10 | 11 | 19 | 4 | 4 | 251 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 5.7 | 2.2 | 2.0 | 4.5 | 2.4 | 3.2 | 3.3 | 4.1 | 3.9 | 3.9 | 4.0 | 2.5 | 2.4 | 2.0 | 3.1 | 2.2 | 2.3 | 3.5 | 2.7 | 4.3 | 2.1 | 3.0 | 3.4 | 1.8 | 5.8 |

## Delta vs strong baseline (`E5_filteraugment`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7545 | 0.7375 | -0.0170 |
| joint@5 | 0.7209 | 0.7056 | -0.0153 |
| joint@10 | 0.7637 | 0.7452 | -0.0185 |
| joint@20 | 0.7790 | 0.7619 | -0.0171 |
| class_macro_f1 | 0.7903 | 0.7716 | -0.0187 |
| az_mae | 3.5708 | 3.2167 | -0.3542 |

## Analysis
The Conformer sharpens localisation and damages classification, the same trade seen in E4a and E6b. Parameters grow from 73,697 to 229k-371k while the training set stays at 9,600 clips and the schedule stays at 16 epochs, so the extra capacity is not paid for. The added cost is modest (2.0-3.9 MMAC per forward, 66.8-70.5 MMAC with mirror TTA), so the budget is not what rules it out; the validation score is. Caveat: the comparison holds the epoch budget fixed, and a larger model may simply need a longer schedule. Testing that would change two variables at once, so it is left out of the ablation chain.

## Decision
REJECT.

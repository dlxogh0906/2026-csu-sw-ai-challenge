# E7c_conformer_L2_nofa

## Hypothesis
Two Conformer blocks on the E3 base, to separate the Conformer effect from the FilterAugment effect.

## Change from previous strong baseline
Architecture only: frequency-pooling the CNN trunk output to a 13-step time sequence, projecting 160 -> 96 channels, then 2 tiny Conformer block(s) (d_model 96, 4 heads, FFN expansion 2, depthwise kernel 15) before mean pooling on the E3 base (no FilterAugment).

## Configuration
```json
{
  "name": "E7c_conformer_L2_nofa",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.5,
  "filter_augment": false,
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
| 1 | 4.7526 | 0.1341 | 0.1712 | 0.1639 | 0.2056 |
| 2 | 3.7056 | 0.3170 | 0.3400 | 0.3439 | 0.3694 |
| 3 | 3.0377 | 0.4902 | 0.4977 | 0.5169 | 0.5170 |
| 4 | 2.6691 | 0.5629 | 0.5701 | 0.5984 | 0.6102 |
| 5 | 2.4568 | 0.5746 | 0.5796 | 0.6061 | 0.6089 |
| 6 | 2.3053 | 0.6305 | 0.6314 | 0.6483 | 0.6500 |
| 7 | 2.1940 | 0.6426 | 0.6444 | 0.6680 | 0.6700 |
| 8 | 2.0996 | 0.6622 | 0.6660 | 0.6845 | 0.6876 |
| 9 | 2.0259 | 0.6778 | 0.6806 | 0.6936 | 0.6966 |
| 10 | 1.9559 | 0.6689 | 0.6713 | 0.6963 | 0.6971 |
| 11 | 1.9035 | 0.6816 | 0.6840 | 0.6924 | 0.6939 |
| 12 | 1.8609 | 0.6933 | 0.6964 | 0.7046 | 0.7063 |
| 13 | 1.8274 | 0.6928 | 0.6969 | 0.7143 | 0.7173 |
| 14 | 1.7838 | 0.6847 | 0.6876 | 0.7084 | 0.7122 |
| 15 | 1.7457 | 0.6991 | 0.6992 | 0.7117 | 0.7124 |
| 16 | 1.7134 | 0.6989 | 0.7010 | 0.7247 | 0.7289 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.6989 | 0.6503 | 0.7117 | 0.7348 | 0.7507 | 4.1854 | 0.5613 | 0.8683 | 0.0221 |
| `metric` | 0.7010 | 0.6531 | 0.7139 | 0.7361 | 0.7507 | 4.0958 | 0.5479 | 0.8721 | 0.0204 |
| `argmax+tta` | 0.7247 | 0.6871 | 0.7352 | 0.7519 | 0.7686 | 3.8208 | 0.5683 | 0.8954 | 0.0225 |
| `metric+tta` **(primary)** | 0.7289 | 0.6925 | 0.7382 | 0.7559 | 0.7686 | 3.7146 | 0.5533 | 0.9008 | 0.0171 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 371,393 | 35.27 | 2 | 70.53 |

Budget check: 70.53 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 4.115 / 3.219 / 3.562
- Left / Center / Right signed error: +1.552 / +0.677 / -1.417
- Overall signed error (left/right bias): +0.190 deg
- Azimuth within 5/10/20 deg: 0.9008 / 0.9600 / 0.9829; beyond 20 deg: 0.0171
- Mirror consistency: class 0.8462, azimuth 0.5387 (mirror MAE 4.327 deg)

- Weakest sound classes by F1: footsteps 0.673, alarm 0.709, engine 0.710


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 228 | 12 | 17 | 3 | 16 | 3 | 19 | 2 |
| **dog_bark** | 16 | 270 | 2 | 2 | 4 | . | 5 | 1 |
| **alarm** | 38 | 4 | 197 | 7 | 5 | 14 | 25 | 10 |
| **knock** | 1 | . | . | 269 | 14 | 1 | 9 | 6 |
| **footsteps** | 11 | 1 | 7 | 37 | 200 | 9 | 23 | 12 |
| **running_water** | 5 | 1 | 18 | 3 | 13 | 207 | 40 | 13 |
| **engine** | 15 | 2 | 11 | 9 | 13 | 10 | 236 | 4 |
| **typing** | 2 | . | 4 | 14 | 29 | 5 | 8 | 238 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 5.2 | 3.9 | 4.3 | 5.1 | 2.6 | 4.0 | 5.1 | 3.0 | 3.8 | 4.2 | 5.3 | 2.5 | 2.0 | 3.3 | 3.0 | 2.4 | 2.9 | 2.8 | 3.4 | 4.5 | 3.0 | 4.1 | 6.1 | 3.1 | 3.3 |

## Delta vs strong baseline (`E3_mirror_tta`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7520 | 0.7289 | -0.0231 |
| joint@5 | 0.7187 | 0.6925 | -0.0262 |
| joint@10 | 0.7609 | 0.7382 | -0.0227 |
| joint@20 | 0.7763 | 0.7559 | -0.0205 |
| class_macro_f1 | 0.7870 | 0.7686 | -0.0183 |
| az_mae | 3.5021 | 3.7146 | +0.2125 |

## Analysis
The Conformer sharpens localisation and damages classification, the same trade seen in E4a and E6b. Parameters grow from 73,697 to 229k-371k while the training set stays at 9,600 clips and the schedule stays at 16 epochs, so the extra capacity is not paid for. The added cost is modest (2.0-3.9 MMAC per forward, 66.8-70.5 MMAC with mirror TTA), so the budget is not what rules it out; the validation score is. Caveat: the comparison holds the epoch budget fixed, and a larger model may simply need a longer schedule. Testing that would change two variables at once, so it is left out of the ablation chain.

## Decision
REJECT.

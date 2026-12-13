# E4a_gcc_compact

## Hypothesis
Two compact GCC-PHAT channels (peak lag, peak sharpness) inject an explicit TDOA estimate that mel-band IPD only encodes implicitly, which should help most at the strict 5-degree tolerance.

## Change from previous strong baseline
Features only: two extra input channels carrying the GCC-PHAT peak lag and peak sharpness, broadcast along the mel axis (5 -> 7 channels). Training, decoder and TTA identical to E3.

## Configuration
```json
{
  "name": "E4a_gcc_compact",
  "gcc_mode": "compact",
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
| 1 | 4.4809 | 0.1989 | 0.2200 | 0.1922 | 0.2095 |
| 2 | 3.3636 | 0.4201 | 0.4334 | 0.4490 | 0.4629 |
| 3 | 2.7768 | 0.5439 | 0.5458 | 0.5624 | 0.5658 |
| 4 | 2.4926 | 0.5893 | 0.5936 | 0.6063 | 0.6074 |
| 5 | 2.3344 | 0.6258 | 0.6295 | 0.6451 | 0.6488 |
| 6 | 2.2404 | 0.6433 | 0.6487 | 0.6597 | 0.6641 |
| 7 | 2.1227 | 0.6483 | 0.6506 | 0.6802 | 0.6855 |
| 8 | 2.0564 | 0.6707 | 0.6741 | 0.6929 | 0.6982 |
| 9 | 1.9928 | 0.6704 | 0.6744 | 0.6965 | 0.7002 |
| 10 | 1.9573 | 0.6823 | 0.6853 | 0.6999 | 0.7009 |
| 11 | 1.8811 | 0.6759 | 0.6786 | 0.6883 | 0.6896 |
| 12 | 1.8510 | 0.7020 | 0.7044 | 0.7162 | 0.7185 |
| 13 | 1.8150 | 0.6974 | 0.7000 | 0.7135 | 0.7162 |
| 14 | 1.7853 | 0.6901 | 0.6945 | 0.7127 | 0.7151 |
| 15 | 1.7629 | 0.7009 | 0.7034 | 0.7253 | 0.7271 |
| 16 | 1.7139 | 0.6989 | 0.7007 | 0.7173 | 0.7203 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7009 | 0.6641 | 0.7083 | 0.7304 | 0.7441 | 3.9792 | 0.5367 | 0.8892 | 0.0204 |
| `metric` | 0.7034 | 0.6659 | 0.7123 | 0.7319 | 0.7441 | 3.8833 | 0.5262 | 0.8921 | 0.0179 |
| `argmax+tta` | 0.7253 | 0.6948 | 0.7325 | 0.7486 | 0.7615 | 3.5646 | 0.5750 | 0.9092 | 0.0175 |
| `metric+tta` **(primary)** | 0.7271 | 0.6951 | 0.7356 | 0.7506 | 0.7615 | 3.4604 | 0.5608 | 0.9100 | 0.0150 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 74,273 | 33.23 | 2 | 66.47 |

Budget check: 66.47 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 3.854 / 2.833 / 3.380
- Left / Center / Right signed error: +1.656 / +0.438 / -1.266
- Overall signed error (left/right bias): +0.244 deg
- Azimuth within 5/10/20 deg: 0.9100 / 0.9663 / 0.9850; beyond 20 deg: 0.0150
- Mirror consistency: class 0.8450, azimuth 0.6929 (mirror MAE 3.356 deg)

- Weakest sound classes by F1: footsteps 0.630, engine 0.710, alarm 0.729


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 213 | 9 | 26 | 3 | 25 | 3 | 17 | 4 |
| **dog_bark** | 24 | 253 | 7 | 5 | 5 | . | 5 | 1 |
| **alarm** | 20 | 7 | 225 | 2 | 9 | 11 | 19 | 7 |
| **knock** | . | . | 3 | 269 | 14 | . | 7 | 7 |
| **footsteps** | 9 | 1 | 11 | 48 | 191 | 6 | 14 | 20 |
| **running_water** | 4 | 2 | 23 | 2 | 16 | 219 | 14 | 20 |
| **engine** | 9 | 2 | 15 | 6 | 26 | 27 | 208 | 7 |
| **typing** | . | . | 7 | 17 | 20 | 4 | 2 | 250 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 7.0 | 3.0 | 3.4 | 5.1 | 2.9 | 3.1 | 3.5 | 3.0 | 3.7 | 3.8 | 4.2 | 2.7 | 2.5 | 2.1 | 2.7 | 2.7 | 3.0 | 3.5 | 2.9 | 2.8 | 1.6 | 4.1 | 3.5 | 3.3 | 6.4 |

## Delta vs strong baseline (`E3_mirror_tta`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7520 | 0.7271 | -0.0249 |
| joint@5 | 0.7187 | 0.6951 | -0.0236 |
| joint@10 | 0.7609 | 0.7356 | -0.0253 |
| joint@20 | 0.7763 | 0.7506 | -0.0258 |
| class_macro_f1 | 0.7870 | 0.7615 | -0.0255 |
| az_mae | 3.5021 | 3.4604 | -0.0417 |

## Analysis
Azimuth MAE does improve (3.502 -> 3.460) and exact azimuth accuracy rises, so the TDOA cue is real. But sound-class macro-F1 falls 0.7870 -> 0.7615, and because a joint true positive requires the class to be right, the metric moves against us. Broadcasting two nearly constant channels across all 64 mel bins also dilutes the stem convolution, which is the likely cause of the class-branch damage.

## Decision
REJECT. -0.0249 Joint. Strong baseline stays E3.

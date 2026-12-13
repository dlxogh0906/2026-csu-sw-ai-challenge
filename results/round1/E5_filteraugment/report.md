# E5_filteraugment

## Hypothesis
A random EQ curve applied identically to both ears perturbs timbre without touching the interaural cues, so it should regularise the sound class branch and add robustness to unseen recording chains.

## Change from previous strong baseline
Training augmentation only: a random piecewise-linear EQ curve (4 bands, +/- 6 dB) applied identically to left and right in the STFT domain, on top of E3. A single shared curve keeps ILD and IPD intact.

## Configuration
```json
{
  "name": "E5_filteraugment",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.5,
  "filter_augment": true,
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
| 1 | 4.4926 | 0.2970 | 0.3236 | 0.3610 | 0.3567 |
| 2 | 3.3243 | 0.4499 | 0.4699 | 0.5116 | 0.5084 |
| 3 | 2.7841 | 0.5723 | 0.5838 | 0.6194 | 0.6217 |
| 4 | 2.4542 | 0.6166 | 0.6230 | 0.6425 | 0.6455 |
| 5 | 2.2908 | 0.6573 | 0.6582 | 0.6841 | 0.6853 |
| 6 | 2.1701 | 0.6712 | 0.6720 | 0.6925 | 0.6950 |
| 7 | 2.0886 | 0.6977 | 0.7071 | 0.7222 | 0.7265 |
| 8 | 2.0225 | 0.6895 | 0.6940 | 0.7119 | 0.7175 |
| 9 | 1.9779 | 0.7012 | 0.7065 | 0.7324 | 0.7365 |
| 10 | 1.9084 | 0.7059 | 0.7099 | 0.7264 | 0.7285 |
| 11 | 1.8637 | 0.6992 | 0.7039 | 0.7185 | 0.7242 |
| 12 | 1.8269 | 0.6992 | 0.7043 | 0.7265 | 0.7289 |
| 13 | 1.7960 | 0.7191 | 0.7252 | 0.7427 | 0.7486 |
| 14 | 1.7495 | 0.7124 | 0.7176 | 0.7439 | 0.7457 |
| 15 | 1.7301 | 0.7176 | 0.7209 | 0.7379 | 0.7435 |
| 16 | 1.6970 | 0.7351 | 0.7384 | 0.7541 | 0.7545 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7351 | 0.6975 | 0.7451 | 0.7627 | 0.7784 | 4.1250 | 0.5437 | 0.8917 | 0.0233 |
| `metric` | 0.7384 | 0.7005 | 0.7487 | 0.7659 | 0.7784 | 3.9833 | 0.5379 | 0.8950 | 0.0204 |
| `argmax+tta` | 0.7541 | 0.7212 | 0.7638 | 0.7774 | 0.7903 | 3.5521 | 0.5758 | 0.9083 | 0.0175 |
| `metric+tta` **(primary)** | 0.7545 | 0.7209 | 0.7637 | 0.7790 | 0.7903 | 3.5708 | 0.5517 | 0.9079 | 0.0154 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,697 | 31.37 | 2 | 62.74 |

Budget check: 62.74 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 4.047 / 3.292 / 3.234
- Left / Center / Right signed error: +1.932 / +0.708 / -1.328
- Overall signed error (left/right bias): +0.383 deg
- Azimuth within 5/10/20 deg: 0.9079 / 0.9663 / 0.9846; beyond 20 deg: 0.0154
- Mirror consistency: class 0.8462, azimuth 0.6396 (mirror MAE 3.769 deg)

- Weakest sound classes by F1: footsteps 0.668, engine 0.740, alarm 0.770


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 216 | 20 | 20 | 5 | 14 | 6 | 15 | 4 |
| **dog_bark** | 2 | 278 | 8 | 2 | 3 | . | 4 | 3 |
| **alarm** | 14 | 9 | 240 | 6 | 3 | 7 | 16 | 5 |
| **knock** | . | . | 2 | 267 | 16 | 2 | 6 | 7 |
| **footsteps** | 7 | 3 | 12 | 35 | 188 | 10 | 24 | 21 |
| **running_water** | 3 | 6 | 14 | . | 15 | 225 | 19 | 18 |
| **engine** | 12 | 3 | 18 | 4 | 14 | 16 | 228 | 5 |
| **typing** | 1 | 1 | 9 | 11 | 10 | 5 | 4 | 259 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 7.8 | 1.7 | 3.3 | 6.2 | 3.3 | 3.2 | 4.2 | 3.8 | 2.2 | 4.7 | 4.2 | 2.9 | 3.1 | 3.1 | 3.2 | 2.6 | 1.7 | 3.4 | 3.0 | 3.2 | 2.6 | 4.3 | 4.3 | 2.3 | 4.9 |

## Delta vs strong baseline (`E3_mirror_tta`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7520 | 0.7545 | +0.0025 |
| joint@5 | 0.7187 | 0.7209 | +0.0022 |
| joint@10 | 0.7609 | 0.7637 | +0.0028 |
| joint@20 | 0.7763 | 0.7790 | +0.0026 |
| class_macro_f1 | 0.7870 | 0.7903 | +0.0033 |
| az_mae | 3.5021 | 3.5708 | +0.0688 |

## Analysis
In-distribution the change is not significant: +0.0025 at seed 17, but across seeds 17/42/2026 the mean is 0.7503 against 0.7531 for E3, so on the random split FilterAugment is neutral to slightly negative. The pseudo-domain stress test tells the opposite story. Holding out an entire nuisance cluster, E5 scores 0.6546 against 0.6432 for E3, winning both hard folds (0.6255 vs 0.5953 and 0.6213 vs 0.6040) and losing only the easy one. That is the signature of a robustness regulariser: it costs a little where train and test match and pays where they do not.

## Decision
KEEP. Accepted on the OOD criterion (+0.0114 pseudo-domain Joint), not the in-distribution one. The competition states that the private set contains unseen HRTF, background and room acoustics, which is exactly the shift this test simulates.

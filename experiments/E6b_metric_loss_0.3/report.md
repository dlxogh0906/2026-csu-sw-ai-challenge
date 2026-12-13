# E6b_metric_loss_0.3

## Hypothesis
Same as E6a with a stronger weight on the utility term.

## Change from previous strong baseline
Loss only: the same utility term at weight 0.3.

## Configuration
```json
{
  "name": "E6b_metric_loss_0.3",
  "gcc_mode": "none",
  "gcc_lags": 64,
  "swap_prob": 0.5,
  "filter_augment": false,
  "fa_bands": 4,
  "fa_db_range": 6.0,
  "spec_augment": true,
  "lambda_utility": 0.3,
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
| 1 | 4.3211 | 0.3304 | 0.3415 | 0.3521 | 0.3537 |
| 2 | 3.0092 | 0.4686 | 0.4787 | 0.5082 | 0.5097 |
| 3 | 2.4530 | 0.5657 | 0.5675 | 0.5914 | 0.5906 |
| 4 | 2.1541 | 0.6251 | 0.6275 | 0.6499 | 0.6522 |
| 5 | 1.9943 | 0.6433 | 0.6472 | 0.6718 | 0.6750 |
| 6 | 1.8929 | 0.6575 | 0.6590 | 0.6869 | 0.6892 |
| 7 | 1.8046 | 0.6690 | 0.6743 | 0.6930 | 0.6966 |
| 8 | 1.7244 | 0.6800 | 0.6859 | 0.7064 | 0.7089 |
| 9 | 1.6680 | 0.6974 | 0.7043 | 0.7166 | 0.7215 |
| 10 | 1.6239 | 0.6980 | 0.7019 | 0.7274 | 0.7324 |
| 11 | 1.5548 | 0.7006 | 0.7053 | 0.7144 | 0.7181 |
| 12 | 1.5397 | 0.7165 | 0.7177 | 0.7315 | 0.7347 |
| 13 | 1.4894 | 0.7089 | 0.7111 | 0.7326 | 0.7344 |
| 14 | 1.4790 | 0.6952 | 0.6978 | 0.7228 | 0.7257 |
| 15 | 1.4313 | 0.7245 | 0.7271 | 0.7415 | 0.7443 |
| 16 | 1.3888 | 0.7172 | 0.7175 | 0.7349 | 0.7358 |

## Validation (2400 held-out clips, frozen split, seed 17)

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact | within 5 | >20 err |
|---|---|---|---|---|---|---|---|---|---|
| `argmax` | 0.7245 | 0.6889 | 0.7322 | 0.7523 | 0.7671 | 3.9708 | 0.5621 | 0.8912 | 0.0250 |
| `metric` | 0.7271 | 0.6957 | 0.7341 | 0.7515 | 0.7671 | 3.8333 | 0.5479 | 0.8979 | 0.0229 |
| `argmax+tta` | 0.7415 | 0.7071 | 0.7492 | 0.7682 | 0.7788 | 3.5375 | 0.5904 | 0.9025 | 0.0175 |
| `metric+tta` **(primary)** | 0.7443 | 0.7133 | 0.7520 | 0.7678 | 0.7788 | 3.3208 | 0.5721 | 0.9108 | 0.0158 |

## Complexity

| parameters | single-forward MMAC | passes | total MMAC |
|---|---|---|---|
| 73,697 | 31.37 | 2 | 62.74 |

Budget check: 62.74 < 100 MMAC.

## Error analysis

- Left / Center / Right azimuth MAE: 3.922 / 2.792 / 2.984
- Left / Center / Right signed error: +0.953 / +0.146 / -0.495
- Overall signed error (left/right bias): +0.212 deg
- Azimuth within 5/10/20 deg: 0.9108 / 0.9625 / 0.9842; beyond 20 deg: 0.0158
- Mirror consistency: class 0.8383, azimuth 0.7000 (mirror MAE 3.258 deg)

- Weakest sound classes by F1: footsteps 0.634, alarm 0.742, engine 0.751


**Sound class confusion**

| true \ pred | speech | dog_bark | alarm | knock | footsteps | running_water | engine | typing |
|---|---|---|---|---|---|---|---|---|
| **speech** | 219 | 18 | 16 | 4 | 21 | 5 | 13 | 4 |
| **dog_bark** | 8 | 272 | 4 | 6 | 6 | . | 3 | 1 |
| **alarm** | 25 | 14 | 217 | 9 | 7 | 10 | 13 | 5 |
| **knock** | . | . | 2 | 269 | 18 | 1 | 4 | 6 |
| **footsteps** | 10 | 1 | 10 | 51 | 195 | 8 | 10 | 15 |
| **running_water** | 7 | 5 | 12 | 2 | 18 | 229 | 19 | 8 |
| **engine** | 9 | 3 | 15 | 6 | 31 | 16 | 219 | 1 |
| **typing** | 2 | 1 | 9 | 12 | 19 | 5 | 2 | 250 |


**Azimuth MAE by true angle**

| angle | -80 | -65 | -55 | -45 | -40 | -35 | -30 | -25 | -20 | -15 | -10 | -5 | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 55 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MAE | 4.6 | 3.3 | 3.1 | 6.2 | 2.4 | 3.2 | 3.8 | 4.8 | 3.5 | 4.2 | 3.5 | 2.4 | 2.8 | 2.3 | 3.0 | 2.7 | 2.0 | 3.5 | 3.2 | 3.1 | 1.6 | 3.9 | 4.3 | 2.7 | 2.9 |

## Delta vs strong baseline (`E3_mirror_tta`)

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7520 | 0.7443 | -0.0076 |
| joint@5 | 0.7187 | 0.7133 | -0.0054 |
| joint@10 | 0.7609 | 0.7520 | -0.0090 |
| joint@20 | 0.7763 | 0.7678 | -0.0086 |
| class_macro_f1 | 0.7870 | 0.7788 | -0.0082 |
| az_mae | 3.5021 | 3.3208 | -0.1812 |

## Analysis
The stronger weight does what it promises for azimuth alone: MAE improves to 3.321 and exact accuracy to 0.5721, the best azimuth numbers of any non-Conformer run. But sound-class macro-F1 falls to 0.7788 and Joint drops 0.0077. With a shared trunk, pushing harder on the localisation objective steals capacity from classification, and the joint metric only pays when the class is right.

## Decision
REJECT. Confirms the trend of E6a rather than reversing it.

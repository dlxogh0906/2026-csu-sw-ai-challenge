# B2_reverb_noise_stretch

## Hypothesis
All three acoustic augmentations at once.

## Implementation
All three acoustic augmentations.

## Configuration
```json
{
  "name": "B2_reverb_noise_stretch",
  "dual_branch": true,
  "semantic_backbone": "convnext",
  "semantic_width": 0.32,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "gradnorm_alpha": 1.5,
  "gradnorm_lr": 0.025,
  "supcon_temperature": 0.1,
  "supcon_dim": 64,
  "supcon_two_views": true,
  "groupdro_eta": 0.01,
  "lambda_kd": 1.0,
  "kd_temperature": 3.0,
  "teacher_run": "E13_teacher_convnext",
  "teacher_width": 0.6,
  "teacher_backbone": "convnext",
  "reverb_prob": 0.5,
  "reverb_rt60": [
    0.1,
    0.4
  ],
  "reverb_wet": [
    0.1,
    0.5
  ],
  "noise_prob": 0.5,
  "noise_snr": [
    10.0,
    30.0
  ],
  "stretch_prob": 0.5,
  "stretch_range": [
    0.9,
    1.1
  ],
  "epochs": 34,
  "batch_size": 32,
  "lr": 0.001,
  "weight_decay": 0.0001,
  "dropout": 0.15,
  "seed": 17,
  "metric_decoder": true,
  "mirror_tta": true
}
```

## Validation

| decoder | joint | joint@5 | joint@10 | joint@20 | class_macro_f1 | az_mae | az exact |
|---|---|---|---|---|---|---|---|
| `argmax` | 0.8362 | 0.8006 | 0.8454 | 0.8626 | 0.8702 | 2.9000 | 0.6479 |
| `metric` | 0.8417 | 0.8120 | 0.8488 | 0.8643 | 0.8702 | 2.8396 | 0.6192 |
| `argmax+tta` | 0.8427 | 0.8136 | 0.8521 | 0.8626 | 0.8702 | 2.5833 | 0.6554 |
| `metric+tta` **(primary)** | 0.8478 | 0.8244 | 0.8547 | 0.8643 | 0.8702 | 2.6104 | 0.6250 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.8242 |
| correct | wrong | 0.0454 |
| wrong | correct | 0.1175 |
| wrong | wrong | 0.0129 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| engine | 0.805 | 0.810 | 0.807 | 300 | 302 |
| footsteps | 0.782 | 0.837 | 0.808 | 300 | 321 |
| alarm | 0.845 | 0.820 | 0.832 | 300 | 291 |
| speech | 0.847 | 0.850 | 0.849 | 300 | 301 |
| running_water | 0.843 | 0.913 | 0.877 | 300 | 325 |
| typing | 0.934 | 0.897 | 0.915 | 300 | 288 |
| knock | 0.963 | 0.873 | 0.916 | 300 | 272 |
| dog_bark | 0.957 | 0.957 | 0.957 | 300 | 300 |

Mean confidence 0.9135, mean entropy 0.2536.

## Additional validation

```json
{
  "recipe": "B2",
  "run": "B2_reverb_noise_stretch",
  "clean_joint": 0.8477890924024747,
  "clean_class_f1": 0.8701590162984465,
  "corrupt_joint": 0.7751066689932911,
  "corrupt_class_f1": 0.8215938476837602,
  "drop": 0.07268242340918363,
  "test_counts": {
    "speech": 593,
    "dog_bark": 499,
    "alarm": 535,
    "knock": 474,
    "footsteps": 872,
    "running_water": 744,
    "engine": 845,
    "typing": 438
  },
  "test_skew": {
    "max_over_min": 1.9908675799086757,
    "mean_abs_dev": 146.5,
    "chi_square": 330.144
  }
}
```

## Delta vs `A0_c1_clean_teacher`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8265 | 0.8478 | +0.0213 |
| joint@5 | 0.8038 | 0.8244 | +0.0207 |
| joint@10 | 0.8313 | 0.8547 | +0.0233 |
| joint@20 | 0.8443 | 0.8643 | +0.0200 |
| class_macro_f1 | 0.8548 | 0.8702 | +0.0154 |
| az_mae | 3.0542 | 2.6104 | -0.4438 |

## Analysis
Best clean-split score of the whole project (0.8478, class macro-F1 0.8702, azimuth MAE 2.610) but corrupted validation falls to 0.7751, below B1. Adding time stretch to B1 buys +0.0056 clean and gives back -0.0086 corrupted. That is the same signature as the capacity increases of round 2, which gained on validation and lost on the leaderboard.

## Decision
REJECT against B1, on the corrupted criterion.

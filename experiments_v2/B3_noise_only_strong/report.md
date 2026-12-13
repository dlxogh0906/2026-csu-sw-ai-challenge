# B3_noise_only_strong

## Hypothesis
Background noise alone was the strongest single result on corrupted validation; applied harder and more often.

## Implementation
Background noise alone at p=0.75 and 5-25 dB SNR.

## Configuration
```json
{
  "name": "B3_noise_only_strong",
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
  "reverb_rt60": [
    0.1,
    0.4
  ],
  "reverb_wet": [
    0.1,
    0.5
  ],
  "noise_prob": 0.75,
  "noise_snr": [
    5.0,
    25.0
  ],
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
| `argmax` | 0.8187 | 0.7824 | 0.8275 | 0.8462 | 0.8570 | 3.5125 | 0.5900 |
| `metric` | 0.8233 | 0.7924 | 0.8300 | 0.8475 | 0.8570 | 3.3354 | 0.5800 |
| `argmax+tta` | 0.8261 | 0.7953 | 0.8329 | 0.8501 | 0.8570 | 2.9562 | 0.6321 |
| `metric+tta` **(primary)** | 0.8296 | 0.8021 | 0.8363 | 0.8505 | 0.8570 | 2.9417 | 0.5992 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.8021 |
| correct | wrong | 0.0546 |
| wrong | correct | 0.1279 |
| wrong | wrong | 0.0154 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.769 | 0.800 | 0.784 | 300 | 312 |
| engine | 0.791 | 0.820 | 0.805 | 300 | 311 |
| speech | 0.800 | 0.840 | 0.820 | 300 | 315 |
| alarm | 0.869 | 0.777 | 0.820 | 300 | 268 |
| running_water | 0.895 | 0.877 | 0.886 | 300 | 294 |
| knock | 0.873 | 0.920 | 0.896 | 300 | 316 |
| typing | 0.918 | 0.897 | 0.907 | 300 | 293 |
| dog_bark | 0.952 | 0.923 | 0.937 | 300 | 291 |

Mean confidence 0.9143, mean entropy 0.2453.

## Additional validation

```json
{
  "recipe": "B3",
  "run": "B3_noise_only_strong",
  "clean_joint": 0.8296248880466939,
  "clean_class_f1": 0.8569696331399009,
  "corrupt_joint": 0.783670886556968,
  "corrupt_class_f1": 0.8260869037498311,
  "drop": 0.04595400148972584,
  "test_counts": {
    "speech": 617,
    "dog_bark": 464,
    "alarm": 515,
    "knock": 581,
    "footsteps": 789,
    "running_water": 579,
    "engine": 927,
    "typing": 528
  },
  "test_skew": {
    "max_over_min": 1.9978448275862069,
    "mean_abs_dev": 116.5,
    "chi_square": 271.43359999999996
  }
}
```

## Delta vs `A0_c1_clean_teacher`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8265 | 0.8296 | +0.0032 |
| joint@5 | 0.8038 | 0.8021 | -0.0017 |
| joint@10 | 0.8313 | 0.8363 | +0.0050 |
| joint@20 | 0.8443 | 0.8505 | +0.0062 |
| class_macro_f1 | 0.8548 | 0.8570 | +0.0022 |
| az_mae | 3.0542 | 2.9417 | -0.1125 |

## Analysis
Matches B1 on corrupted validation (0.7837) with the smallest degradation of any run (0.0460), but the clean score is 0.0126 lower. Pushing one augmentation harder buys robustness by making the training task uniformly harder rather than by covering more kinds of variation.

## Decision
REJECT against B1.

# B1_reverb_noise

## Hypothesis
Reverb bought class accuracy, background noise bought azimuth accuracy and the largest corrupted-validation margin. They act on different axes, so together they should keep both.

## Implementation
Reverb and background noise together.

## Configuration
```json
{
  "name": "B1_reverb_noise",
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
| `argmax` | 0.8344 | 0.8037 | 0.8447 | 0.8548 | 0.8663 | 3.1313 | 0.6425 |
| `metric` | 0.8368 | 0.8086 | 0.8456 | 0.8561 | 0.8663 | 3.1667 | 0.6108 |
| `argmax+tta` | 0.8377 | 0.8108 | 0.8448 | 0.8573 | 0.8663 | 2.7250 | 0.6746 |
| `metric+tta` **(primary)** | 0.8422 | 0.8202 | 0.8474 | 0.8591 | 0.8663 | 2.8708 | 0.6229 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.8200 |
| correct | wrong | 0.0458 |
| wrong | correct | 0.1217 |
| wrong | wrong | 0.0125 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| engine | 0.758 | 0.857 | 0.804 | 300 | 339 |
| footsteps | 0.815 | 0.810 | 0.813 | 300 | 298 |
| alarm | 0.873 | 0.823 | 0.847 | 300 | 283 |
| speech | 0.893 | 0.807 | 0.848 | 300 | 271 |
| running_water | 0.825 | 0.927 | 0.873 | 300 | 337 |
| typing | 0.926 | 0.880 | 0.903 | 300 | 285 |
| knock | 0.927 | 0.883 | 0.904 | 300 | 286 |
| dog_bark | 0.937 | 0.940 | 0.938 | 300 | 301 |

Mean confidence 0.9276, mean entropy 0.2145.

## Additional validation

```json
{
  "recipe": "B1",
  "run": "B1_reverb_noise",
  "clean_joint": 0.8422424581915012,
  "clean_class_f1": 0.8662932860550482,
  "corrupt_joint": 0.7837245224024985,
  "corrupt_class_f1": 0.8343312192288684,
  "drop": 0.05851793578900277,
  "test_counts": {
    "speech": 467,
    "dog_bark": 430,
    "alarm": 588,
    "knock": 455,
    "footsteps": 711,
    "running_water": 821,
    "engine": 1049,
    "typing": 479
  },
  "test_skew": {
    "max_over_min": 2.4395348837209303,
    "mean_abs_dev": 176.5,
    "chi_square": 544.2592
  }
}
```

## Delta vs `A0_c1_clean_teacher`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8265 | 0.8422 | +0.0158 |
| joint@5 | 0.8038 | 0.8202 | +0.0164 |
| joint@10 | 0.8313 | 0.8474 | +0.0161 |
| joint@20 | 0.8443 | 0.8591 | +0.0148 |
| class_macro_f1 | 0.8548 | 0.8663 | +0.0115 |
| az_mae | 3.0542 | 2.8708 | -0.1833 |

## Analysis
The two single augmentations act on different axes and compose almost additively: class macro-F1 0.8663 (above A1 alone) and azimuth MAE 2.871 (near A2 alone). On corrupted validation it reaches 0.7837, the best of the round, with the drop from clean falling to 0.0585 from C1's 0.0877.

## Decision
KEEP. Selected configuration of round 3.

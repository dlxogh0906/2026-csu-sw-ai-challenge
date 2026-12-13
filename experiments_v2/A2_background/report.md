# A2_background

## Hypothesis
Background drawn from the quietest stretches of the training audio fills the silent frames, the other way a clip loses time-axis contrast.

## Implementation
Background drawn from the quietest window of 600 training clips, mixed at 10-30 dB SNR, p=0.5.

## Configuration
```json
{
  "name": "A2_background",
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
  "teacher_clean_input": true,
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
| `argmax` | 0.8208 | 0.7899 | 0.8308 | 0.8417 | 0.8513 | 3.1854 | 0.6492 |
| `metric` | 0.8255 | 0.8003 | 0.8342 | 0.8421 | 0.8513 | 3.2042 | 0.6042 |
| `argmax+tta` | 0.8247 | 0.7990 | 0.8333 | 0.8417 | 0.8513 | 2.7583 | 0.6846 |
| `metric+tta` **(primary)** | 0.8290 | 0.8086 | 0.8350 | 0.8434 | 0.8513 | 2.7521 | 0.6296 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.8087 |
| correct | wrong | 0.0425 |
| wrong | correct | 0.1367 |
| wrong | wrong | 0.0121 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.757 | 0.800 | 0.778 | 300 | 317 |
| engine | 0.821 | 0.780 | 0.800 | 300 | 285 |
| speech | 0.807 | 0.810 | 0.809 | 300 | 301 |
| alarm | 0.838 | 0.813 | 0.826 | 300 | 291 |
| running_water | 0.853 | 0.887 | 0.869 | 300 | 312 |
| typing | 0.890 | 0.893 | 0.892 | 300 | 301 |
| knock | 0.922 | 0.900 | 0.911 | 300 | 293 |
| dog_bark | 0.927 | 0.927 | 0.927 | 300 | 300 |

Mean confidence 0.9313, mean entropy 0.1960.

## Additional validation

```json
{
  "recipe": "A2",
  "run": "A2_background",
  "clean_joint": 0.8290105949486611,
  "clean_class_f1": 0.8513434759074865,
  "corrupt_joint": 0.7628862441905954,
  "corrupt_class_f1": 0.81248708704428,
  "drop": 0.06612435075806578,
  "test_counts": {
    "speech": 631,
    "dog_bark": 451,
    "alarm": 543,
    "knock": 489,
    "footsteps": 798,
    "running_water": 668,
    "engine": 905,
    "typing": 515
  },
  "test_skew": {
    "max_over_min": 2.0066518847006654,
    "mean_abs_dev": 125.5,
    "chi_square": 284.496
  }
}
```

## Delta vs `A0_c1_clean_teacher`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8265 | 0.8290 | +0.0025 |
| joint@5 | 0.8038 | 0.8086 | +0.0049 |
| joint@10 | 0.8313 | 0.8350 | +0.0037 |
| joint@20 | 0.8443 | 0.8434 | -0.0009 |
| class_macro_f1 | 0.8548 | 0.8513 | -0.0034 |
| az_mae | 3.0542 | 2.7521 | -0.3021 |

## Analysis
The mirror image of A1: best azimuth of any single change (MAE 2.752, 94.5% within 5 degrees) and the worst class macro-F1 of the round. On corrupted validation it is the strongest single augmentation by a wide margin (+0.0267 over A0) with the smallest degradation, which is the profile of a genuine robustness regulariser.

## Decision
KEEP.

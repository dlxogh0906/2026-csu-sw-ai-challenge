# A3_stretch

## Hypothesis
Resampling by 0.9-1.1x varies how fast a sound evolves without changing what it is.

## Implementation
Resampling by 0.9-1.1x, p=0.5.

## Configuration
```json
{
  "name": "A3_stretch",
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
| `argmax` | 0.8268 | 0.8016 | 0.8338 | 0.8451 | 0.8576 | 3.2667 | 0.6433 |
| `metric` | 0.8297 | 0.8057 | 0.8367 | 0.8468 | 0.8576 | 3.2188 | 0.6112 |
| `argmax+tta` | 0.8310 | 0.8070 | 0.8376 | 0.8484 | 0.8576 | 2.7938 | 0.6767 |
| `metric+tta` **(primary)** | 0.8350 | 0.8136 | 0.8414 | 0.8501 | 0.8576 | 2.8417 | 0.6246 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.8137 |
| correct | wrong | 0.0437 |
| wrong | correct | 0.1279 |
| wrong | wrong | 0.0146 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| engine | 0.813 | 0.767 | 0.789 | 300 | 283 |
| footsteps | 0.746 | 0.843 | 0.792 | 300 | 339 |
| alarm | 0.832 | 0.827 | 0.829 | 300 | 298 |
| speech | 0.883 | 0.783 | 0.830 | 300 | 266 |
| running_water | 0.820 | 0.910 | 0.863 | 300 | 333 |
| knock | 0.948 | 0.850 | 0.896 | 300 | 269 |
| typing | 0.896 | 0.923 | 0.910 | 300 | 309 |
| dog_bark | 0.947 | 0.957 | 0.952 | 300 | 303 |

Mean confidence 0.9300, mean entropy 0.2020.

## Additional validation

```json
{
  "recipe": "A3",
  "run": "A3_stretch",
  "clean_joint": 0.835041857210384,
  "clean_class_f1": 0.8576460518029927,
  "corrupt_joint": 0.7488463331893603,
  "corrupt_class_f1": 0.8164543089492478,
  "drop": 0.0861955240210237,
  "test_counts": {
    "speech": 427,
    "dog_bark": 504,
    "alarm": 586,
    "knock": 453,
    "footsteps": 923,
    "running_water": 734,
    "engine": 842,
    "typing": 531
  },
  "test_skew": {
    "max_over_min": 2.161592505854801,
    "mean_abs_dev": 156.0,
    "chi_square": 386.49600000000004
  }
}
```

## Delta vs `A0_c1_clean_teacher`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8265 | 0.8350 | +0.0086 |
| joint@5 | 0.8038 | 0.8136 | +0.0099 |
| joint@10 | 0.8313 | 0.8414 | +0.0100 |
| joint@20 | 0.8443 | 0.8501 | +0.0058 |
| class_macro_f1 | 0.8548 | 0.8576 | +0.0029 |
| az_mae | 3.0542 | 2.8417 | -0.2125 |

## Analysis
Ties A1 on the clean split and lands between A1 and A2 on both task axes. On corrupted validation it gains +0.0126 over A0, real but half of A2's margin.

## Decision
KEEP as a component, but see B2: it is the piece that trades robustness for clean score.

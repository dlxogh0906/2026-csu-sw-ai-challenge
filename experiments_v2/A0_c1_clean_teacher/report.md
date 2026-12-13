# A0_c1_clean_teacher

## Hypothesis
C1 with the distillation target taken from the un-augmented clip, so the student must match a stable posterior through FilterAugment and SpecAugment. Free, and it is the setup the acoustic augmentations need.

## Implementation
Distillation target moved from the augmented clip to the clean one.

## Configuration
```json
{
  "name": "A0_c1_clean_teacher",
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
| `argmax` | 0.8129 | 0.7806 | 0.8200 | 0.8380 | 0.8548 | 3.4104 | 0.6467 |
| `metric` | 0.8170 | 0.7892 | 0.8230 | 0.8389 | 0.8548 | 3.3750 | 0.6196 |
| `argmax+tta` | 0.8233 | 0.7997 | 0.8284 | 0.8418 | 0.8548 | 2.9042 | 0.6875 |
| `metric+tta` **(primary)** | 0.8265 | 0.8038 | 0.8313 | 0.8443 | 0.8548 | 3.0542 | 0.6429 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.8037 |
| correct | wrong | 0.0508 |
| wrong | correct | 0.1313 |
| wrong | wrong | 0.0142 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.751 | 0.843 | 0.794 | 300 | 337 |
| speech | 0.848 | 0.780 | 0.812 | 300 | 276 |
| engine | 0.811 | 0.817 | 0.814 | 300 | 302 |
| alarm | 0.837 | 0.807 | 0.822 | 300 | 289 |
| running_water | 0.857 | 0.897 | 0.876 | 300 | 314 |
| typing | 0.931 | 0.853 | 0.890 | 300 | 275 |
| knock | 0.921 | 0.893 | 0.907 | 300 | 291 |
| dog_bark | 0.899 | 0.947 | 0.922 | 300 | 316 |

Mean confidence 0.9260, mean entropy 0.2198.

## Additional validation

```json
{
  "recipe": "A0",
  "run": "A0_c1_clean_teacher",
  "clean_joint": 0.8264699634963116,
  "clean_class_f1": 0.8547756678797455,
  "corrupt_joint": 0.7362133544163668,
  "corrupt_class_f1": 0.8081922636678591,
  "drop": 0.09025660907994482,
  "test_counts": {
    "speech": 528,
    "dog_bark": 518,
    "alarm": 614,
    "knock": 513,
    "footsteps": 848,
    "running_water": 752,
    "engine": 770,
    "typing": 457
  },
  "test_skew": {
    "max_over_min": 1.8555798687089715,
    "mean_abs_dev": 123.75,
    "chi_square": 237.808
  }
}
```

## Analysis
Costs 0.0062 on the clean split and 0.0088 on the corrupted one, so the stable-target idea does not pay on its own. Its one advantage, the lowest test-side prediction skew of any run (chi-square 238 against C1's 573), was set aside once skew was shown not to track the leaderboard.

## Decision
REJECT.

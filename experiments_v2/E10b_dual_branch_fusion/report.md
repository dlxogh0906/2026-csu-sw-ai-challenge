# E10b_dual_branch_fusion

## Hypothesis
Same split, but the azimuth head also sees the semantic embedding as context; the class head stays spatial-free.

## Implementation
Same two encoders as E10a, but the azimuth head now takes the concatenation of the spatial and semantic embeddings through a small MLP. The class head still sees only the semantic embedding.

## Configuration
```json
{
  "name": "E10b_dual_branch_fusion",
  "dual_branch": true,
  "late_fusion": true,
  "semantic_backbone": "ds_cnn",
  "semantic_width": 0.8,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "gradnorm_alpha": 1.5,
  "gradnorm_lr": 0.025,
  "supcon_temperature": 0.1,
  "supcon_dim": 64,
  "supcon_two_views": true,
  "groupdro_eta": 0.01,
  "kd_temperature": 3.0,
  "teacher_width": 1.6,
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
| `argmax` | 0.7642 | 0.7297 | 0.7709 | 0.7920 | 0.8041 | 3.3979 | 0.6225 |
| `metric` | 0.7683 | 0.7362 | 0.7751 | 0.7937 | 0.8041 | 3.2271 | 0.6062 |
| `argmax+tta` | 0.7709 | 0.7440 | 0.7759 | 0.7929 | 0.8041 | 3.0354 | 0.6362 |
| `metric+tta` **(primary)** | 0.7760 | 0.7516 | 0.7814 | 0.7949 | 0.8041 | 2.8563 | 0.6288 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 134,329 | 11.79 | 31.40 | 2 | 74.60 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7508 |
| correct | wrong | 0.0521 |
| wrong | correct | 0.1808 |
| wrong | wrong | 0.0163 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.646 | 0.797 | 0.713 | 300 | 370 |
| alarm | 0.749 | 0.747 | 0.748 | 300 | 299 |
| engine | 0.783 | 0.747 | 0.765 | 300 | 286 |
| speech | 0.834 | 0.737 | 0.782 | 300 | 265 |
| knock | 0.837 | 0.803 | 0.820 | 300 | 288 |
| running_water | 0.855 | 0.807 | 0.830 | 300 | 283 |
| typing | 0.829 | 0.873 | 0.851 | 300 | 316 |
| dog_bark | 0.935 | 0.913 | 0.924 | 300 | 293 |

Mean confidence 0.8492, mean entropy 0.4306.

## Delta vs `E10a_dual_branch`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7866 | 0.7760 | -0.0106 |
| joint@5 | 0.7645 | 0.7516 | -0.0129 |
| joint@10 | 0.7919 | 0.7814 | -0.0106 |
| joint@20 | 0.8032 | 0.7949 | -0.0083 |
| class_macro_f1 | 0.8135 | 0.8041 | -0.0094 |
| az_mae | 3.1000 | 2.8563 | -0.2437 |

## Analysis
Azimuth MAE reaches 2.856, the best of any run in either round, so semantic context genuinely helps localisation. Class macro-F1 falls to 0.8041, below even the single-branch baseline's 0.8072, and Joint lands 0.0106 under E10a.

The reason is structural. Concatenating the semantic embedding into the azimuth head opens a gradient path from the azimuth loss back into the semantic encoder. The class head still never sees spatial features, but its encoder is once again serving two objectives, which is exactly the coupling E10a removed. The interaction table agrees: class-wrong rises from 0.1692 to 0.1808 while azimuth-wrong falls from 0.0488 to 0.0521.

## Decision
REJECT against E10a (-0.0106). Worth recording that a one-way path, semantic features into the azimuth head with the gradient detached, was not tested and is the obvious follow-up: it would keep the localisation gain without re-coupling the encoders.

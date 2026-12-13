# E8a_pcgrad

## Hypothesis
If the two task gradients oppose each other, removing the conflicting component should let class accuracy rise without costing azimuth accuracy.

## Implementation
Gradient handling only: per-step, the component of each task gradient that points against the other task is removed before the two are summed. Optimiser, schedule, augmentation and decoder are untouched. Inference cost is unchanged.

## Configuration
```json
{
  "name": "E8a_pcgrad",
  "semantic_backbone": "ds_cnn",
  "semantic_width": 0.8,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "use_pcgrad": true,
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
| `argmax` | 0.7459 | 0.7085 | 0.7548 | 0.7745 | 0.7897 | 3.8042 | 0.5687 |
| `metric` | 0.7493 | 0.7166 | 0.7559 | 0.7753 | 0.7897 | 3.6521 | 0.5592 |
| `argmax+tta` | 0.7742 | 0.7421 | 0.7829 | 0.7977 | 0.8115 | 3.3917 | 0.6000 |
| `metric+tta` **(primary)** | 0.7784 | 0.7480 | 0.7870 | 0.8002 | 0.8115 | 3.1833 | 0.5887 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 73,697 | 0.00 | 31.37 | 2 | 62.74 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7483 |
| correct | wrong | 0.0642 |
| wrong | correct | 0.1683 |
| wrong | wrong | 0.0192 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.716 | 0.707 | 0.711 | 300 | 296 |
| engine | 0.770 | 0.737 | 0.753 | 300 | 287 |
| speech | 0.874 | 0.720 | 0.790 | 300 | 247 |
| alarm | 0.769 | 0.820 | 0.794 | 300 | 320 |
| running_water | 0.828 | 0.820 | 0.824 | 300 | 297 |
| knock | 0.793 | 0.917 | 0.850 | 300 | 347 |
| typing | 0.895 | 0.853 | 0.874 | 300 | 286 |
| dog_bark | 0.869 | 0.927 | 0.897 | 300 | 320 |

Mean confidence 0.8111, mean entropy 0.5406.

## Gradient conflict

- Mean cosine over training: +0.0154 (first epoch -0.0251, last +0.0378)
- Fraction of steps with cosine < 0: 0.474

## Delta vs `BASE_strong`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7744 | 0.7784 | +0.0040 |
| joint@5 | 0.7459 | 0.7480 | +0.0021 |
| joint@10 | 0.7822 | 0.7870 | +0.0048 |
| joint@20 | 0.7952 | 0.8002 | +0.0050 |
| class_macro_f1 | 0.8072 | 0.8115 | +0.0043 |
| az_mae | 3.2854 | 3.1833 | -0.1021 |

## Analysis
A small gain on both tasks at once (class macro-F1 0.8072 -> 0.8115, azimuth MAE 3.285 -> 3.183), which is unusual: most round-1 changes traded one against the other. But the E8-0 measurement says the gradients are near orthogonal, so there is little conflict for PCGrad to remove, and +0.0040 sits inside the seed spread measured in round 1 (0.002 to 0.006). The mechanism claimed by the method is not the mechanism visible in the data.

## Decision
INCONCLUSIVE pending a multi-seed check. Below the +0.005 bar and unsupported by the diagnostic, but free at inference, so it is worth re-testing across seeds before discarding.

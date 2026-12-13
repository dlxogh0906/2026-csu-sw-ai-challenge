# E14_convnext_w36

## Hypothesis
The largest ConvNeXt semantic backbone that still fits the budget with mirror TTA (93.8 of 100).

## Implementation
Same ConvNeXt semantic backbone as E14, widened from 0.21 to 0.36 so the semantic branch uses 31.1 of the MMAC left over by the spatial branch. Nothing else changes.

## Configuration
```json
{
  "name": "E14_convnext_w36",
  "dual_branch": true,
  "semantic_backbone": "convnext",
  "semantic_width": 0.36,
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
| `argmax` | 0.8110 | 0.7799 | 0.8195 | 0.8335 | 0.8492 | 3.2854 | 0.6683 |
| `metric` | 0.8140 | 0.7883 | 0.8195 | 0.8343 | 0.8492 | 3.4271 | 0.6129 |
| `argmax+tta` | 0.8179 | 0.7913 | 0.8250 | 0.8373 | 0.8492 | 3.0208 | 0.6837 |
| `metric+tta` **(primary)** | 0.8207 | 0.7985 | 0.8259 | 0.8377 | 0.8492 | 3.0917 | 0.6208 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 149,821 | 31.05 | 31.37 | 2 | 93.79 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7987 |
| correct | wrong | 0.0500 |
| wrong | correct | 0.1392 |
| wrong | wrong | 0.0121 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.729 | 0.790 | 0.758 | 300 | 325 |
| engine | 0.779 | 0.823 | 0.801 | 300 | 317 |
| alarm | 0.853 | 0.790 | 0.820 | 300 | 278 |
| speech | 0.876 | 0.800 | 0.836 | 300 | 274 |
| typing | 0.832 | 0.923 | 0.875 | 300 | 333 |
| running_water | 0.862 | 0.893 | 0.877 | 300 | 311 |
| knock | 0.936 | 0.827 | 0.878 | 300 | 265 |
| dog_bark | 0.953 | 0.943 | 0.948 | 300 | 297 |

Mean confidence 0.9093, mean entropy 0.2692.

## Delta vs `E14_convnext`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8117 | 0.8207 | +0.0090 |
| joint@5 | 0.7917 | 0.7985 | +0.0068 |
| joint@10 | 0.8156 | 0.8259 | +0.0103 |
| joint@20 | 0.8277 | 0.8377 | +0.0099 |
| class_macro_f1 | 0.8379 | 0.8492 | +0.0113 |
| az_mae | 2.9312 | 3.0917 | +0.1604 |

## Analysis
Scaling the semantic branch keeps paying, but with clear diminishing returns: 0.21 -> 0.32 is worth +0.0070 Joint, and 0.32 -> 0.36 only +0.0020 while consuming another 4.1 MMAC. Class macro-F1 follows the same curve (0.8379, 0.8452, 0.8492). Azimuth MAE moves within its usual random-stream range and carries no signal, since the spatial branch is untouched.

At width 0.36 the model sits at 93.79 of the 100 MMAC budget. That leaves almost no headroom, which matters because any future change to the spatial branch or to the TTA scheme would push it over.

## Decision
KEEP. Width 0.32 is the preferred operating point: it captures 78% of the gain over width 0.21 for 4.1 MMAC less, and leaves 10 MMAC of budget headroom.

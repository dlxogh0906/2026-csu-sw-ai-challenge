# E14_convnext_w32

## Hypothesis
The ConvNeXt semantic backbone scaled up to use the spare MMAC budget (89.6 of 100).

## Implementation
Same ConvNeXt semantic backbone as E14, widened from 0.21 to 0.32 so the semantic branch uses 26.9 of the MMAC left over by the spatial branch. Nothing else changes.

## Configuration
```json
{
  "name": "E14_convnext_w32",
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
| `argmax` | 0.8064 | 0.7751 | 0.8138 | 0.8304 | 0.8452 | 3.5104 | 0.6608 |
| `metric` | 0.8087 | 0.7821 | 0.8132 | 0.8307 | 0.8452 | 3.5417 | 0.6154 |
| `argmax+tta` | 0.8151 | 0.7892 | 0.8215 | 0.8347 | 0.8452 | 3.0021 | 0.6942 |
| `metric+tta` **(primary)** | 0.8187 | 0.7986 | 0.8227 | 0.8347 | 0.8452 | 3.0958 | 0.6329 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7975 |
| correct | wrong | 0.0471 |
| wrong | correct | 0.1396 |
| wrong | wrong | 0.0158 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.691 | 0.850 | 0.762 | 300 | 369 |
| speech | 0.933 | 0.697 | 0.798 | 300 | 224 |
| engine | 0.800 | 0.800 | 0.800 | 300 | 300 |
| alarm | 0.782 | 0.850 | 0.815 | 300 | 326 |
| typing | 0.891 | 0.870 | 0.880 | 300 | 293 |
| running_water | 0.930 | 0.840 | 0.883 | 300 | 271 |
| knock | 0.879 | 0.900 | 0.890 | 300 | 307 |
| dog_bark | 0.919 | 0.950 | 0.934 | 300 | 310 |

Mean confidence 0.9104, mean entropy 0.2588.

## Delta vs `E14_convnext`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8117 | 0.8187 | +0.0070 |
| joint@5 | 0.7917 | 0.7986 | +0.0069 |
| joint@10 | 0.8156 | 0.8227 | +0.0071 |
| joint@20 | 0.8277 | 0.8347 | +0.0070 |
| class_macro_f1 | 0.8379 | 0.8452 | +0.0073 |
| az_mae | 2.9312 | 3.0958 | +0.1646 |

## Analysis
Scaling the semantic branch keeps paying, but with clear diminishing returns: 0.21 -> 0.32 is worth +0.0070 Joint, and 0.32 -> 0.36 only +0.0020 while consuming another 4.1 MMAC. Class macro-F1 follows the same curve (0.8379, 0.8452, 0.8492). Azimuth MAE moves within its usual random-stream range and carries no signal, since the spatial branch is untouched.

At width 0.36 the model sits at 93.79 of the 100 MMAC budget. That leaves almost no headroom, which matters because any future change to the spatial branch or to the TTA scheme would push it over.

## Decision
KEEP. Width 0.32 is the preferred operating point: it captures 78% of the gain over width 0.21 for 4.1 MMAC less, and leaves 10 MMAC of budget headroom.

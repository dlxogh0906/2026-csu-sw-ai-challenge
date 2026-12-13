# E9b_two_stage_freeze

## Hypothesis
Freezing the semantic layers early in stage 2 should protect the class representation while the azimuth head catches up.

## Implementation
Same curriculum as E9a, plus the semantic layers are frozen for the first 4 epochs of stage 2 so the azimuth head adapts before the encoder moves.

## Configuration
```json
{
  "name": "E9b_two_stage_freeze",
  "semantic_backbone": "ds_cnn",
  "semantic_width": 0.8,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "gradnorm_alpha": 1.5,
  "gradnorm_lr": 0.025,
  "stage1_epochs": 12,
  "az_ramp_epochs": 6,
  "freeze_epochs": 4,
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
| `argmax` | 0.7548 | 0.7060 | 0.7670 | 0.7916 | 0.8119 | 4.9625 | 0.5175 |
| `metric` | 0.7590 | 0.7150 | 0.7687 | 0.7932 | 0.8119 | 4.6813 | 0.5150 |
| `argmax+tta` | 0.7635 | 0.7161 | 0.7752 | 0.7993 | 0.8188 | 4.5417 | 0.5354 |
| `metric+tta` **(primary)** | 0.7661 | 0.7209 | 0.7768 | 0.8006 | 0.8188 | 4.3354 | 0.5279 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 73,697 | 0.00 | 31.37 | 2 | 62.74 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7204 |
| correct | wrong | 0.0975 |
| wrong | correct | 0.1542 |
| wrong | wrong | 0.0279 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.687 | 0.783 | 0.732 | 300 | 342 |
| engine | 0.713 | 0.803 | 0.755 | 300 | 338 |
| alarm | 0.817 | 0.773 | 0.795 | 300 | 284 |
| running_water | 0.838 | 0.773 | 0.804 | 300 | 277 |
| speech | 0.890 | 0.757 | 0.818 | 300 | 255 |
| typing | 0.866 | 0.837 | 0.851 | 300 | 290 |
| knock | 0.885 | 0.873 | 0.879 | 300 | 296 |
| dog_bark | 0.890 | 0.943 | 0.916 | 300 | 318 |

Mean confidence 0.8492, mean entropy 0.4289.

## Delta vs `BASE_strong`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7744 | 0.7661 | -0.0083 |
| joint@5 | 0.7459 | 0.7209 | -0.0250 |
| joint@10 | 0.7822 | 0.7768 | -0.0054 |
| joint@20 | 0.7952 | 0.8006 | +0.0054 |
| class_macro_f1 | 0.8072 | 0.8188 | +0.0115 |
| az_mae | 3.2854 | 4.3354 | +1.0500 |

## Analysis
The freeze recovers part of E9a's loss (0.7599 -> 0.7661) and pushes class macro-F1 to 0.8188, the highest of any experiment so far and +0.0116 over the baseline. Azimuth MAE is unchanged at 4.335, so the freeze protects the semantic representation exactly as intended without helping localisation. Across E9a and E9b the conclusion is the same: class-first curricula reliably buy class accuracy and cannot pay for it while one encoder serves both heads.

## Decision
REJECT (-0.0083). This is the clearest motivation for E10: the two objectives want different encoders, not a different training order.

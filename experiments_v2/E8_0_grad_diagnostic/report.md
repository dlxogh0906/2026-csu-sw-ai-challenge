# E8_0_grad_diagnostic

## Hypothesis
Measure whether the class and azimuth gradients actually conflict on the shared encoder before trying to fix it.

## Implementation
Diagnostic only. Each step computes the class and azimuth gradients separately over the shared encoder, records their cosine similarity, then takes the ordinary summed backward pass. Training is unchanged.

## Configuration
```json
{
  "name": "E8_0_grad_diagnostic",
  "semantic_backbone": "ds_cnn",
  "semantic_width": 0.8,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "grad_diagnostic": true,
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
| `argmax` | 0.7456 | 0.7079 | 0.7553 | 0.7737 | 0.7882 | 3.5417 | 0.5854 |
| `metric` | 0.7488 | 0.7132 | 0.7574 | 0.7758 | 0.7882 | 3.4562 | 0.5687 |
| `argmax+tta` | 0.7704 | 0.7394 | 0.7790 | 0.7928 | 0.8070 | 3.3625 | 0.6000 |
| `metric+tta` **(primary)** | 0.7741 | 0.7455 | 0.7819 | 0.7949 | 0.8070 | 3.2542 | 0.5879 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 73,697 | 0.00 | 31.37 | 2 | 62.74 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7454 |
| correct | wrong | 0.0612 |
| wrong | correct | 0.1721 |
| wrong | wrong | 0.0213 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.706 | 0.720 | 0.713 | 300 | 306 |
| engine | 0.719 | 0.803 | 0.759 | 300 | 335 |
| alarm | 0.782 | 0.777 | 0.779 | 300 | 298 |
| speech | 0.872 | 0.747 | 0.804 | 300 | 257 |
| running_water | 0.850 | 0.777 | 0.812 | 300 | 274 |
| typing | 0.784 | 0.857 | 0.818 | 300 | 328 |
| knock | 0.869 | 0.860 | 0.864 | 300 | 297 |
| dog_bark | 0.898 | 0.913 | 0.906 | 300 | 305 |

Mean confidence 0.8095, mean entropy 0.5385.

## Gradient conflict

- Mean cosine over training: +0.0145 (first epoch -0.0272, last +0.0215)
- Fraction of steps with cosine < 0: 0.475

## Delta vs `BASE_strong`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7744 | 0.7741 | -0.0003 |
| joint@5 | 0.7459 | 0.7455 | -0.0004 |
| joint@10 | 0.7822 | 0.7819 | -0.0003 |
| joint@20 | 0.7952 | 0.7949 | -0.0003 |
| class_macro_f1 | 0.8072 | 0.8070 | -0.0002 |
| az_mae | 3.2854 | 3.2542 | -0.0312 |

## Analysis
Mean cosine over all steps is +0.0145 and the fraction of steps with a negative cosine is 0.475. Two independent random directions in a high-dimensional space would give a cosine near zero and a negative fraction near 0.5, which is almost exactly what is observed. The class and azimuth gradients are close to orthogonal, not opposed. The validation score matches BASE to 0.0003, confirming the diagnostic path does not perturb training.

## Decision
DIAGNOSTIC. The premise of E8, that the two tasks fight over the shared encoder, is not supported by the measurement. Whatever limits class accuracy here, it is not destructive gradient interference.

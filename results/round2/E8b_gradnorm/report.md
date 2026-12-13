# E8b_gradnorm

## Hypothesis
Balancing the two tasks by gradient magnitude should stop the azimuth task from dominating the shared encoder.

## Implementation
Loss weighting only: task weights are learned online from the gradient magnitudes at the last shared convolution, renormalised to sum to two each step.

## Configuration
```json
{
  "name": "E8b_gradnorm",
  "semantic_backbone": "ds_cnn",
  "semantic_width": 0.8,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "use_gradnorm": true,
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
| `argmax` | 0.7454 | 0.7088 | 0.7559 | 0.7715 | 0.7846 | 3.7271 | 0.5875 |
| `metric` | 0.7493 | 0.7192 | 0.7571 | 0.7715 | 0.7846 | 3.6896 | 0.5721 |
| `argmax+tta` | 0.7738 | 0.7430 | 0.7835 | 0.7950 | 0.8061 | 3.2292 | 0.6117 |
| `metric+tta` **(primary)** | 0.7730 | 0.7435 | 0.7807 | 0.7946 | 0.8061 | 3.2292 | 0.5988 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 73,697 | 0.00 | 31.37 | 2 | 62.74 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7425 |
| correct | wrong | 0.0638 |
| wrong | correct | 0.1758 |
| wrong | wrong | 0.0179 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.746 | 0.707 | 0.726 | 300 | 284 |
| engine | 0.755 | 0.750 | 0.753 | 300 | 298 |
| alarm | 0.721 | 0.810 | 0.763 | 300 | 337 |
| running_water | 0.803 | 0.803 | 0.803 | 300 | 300 |
| speech | 0.873 | 0.753 | 0.809 | 300 | 259 |
| knock | 0.799 | 0.903 | 0.848 | 300 | 339 |
| typing | 0.879 | 0.823 | 0.850 | 300 | 281 |
| dog_bark | 0.894 | 0.900 | 0.897 | 300 | 302 |

Mean confidence 0.8238, mean entropy 0.5021.

## Delta vs `BASE_strong`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7744 | 0.7730 | -0.0015 |
| joint@5 | 0.7459 | 0.7435 | -0.0024 |
| joint@10 | 0.7822 | 0.7807 | -0.0015 |
| joint@20 | 0.7952 | 0.7946 | -0.0005 |
| class_macro_f1 | 0.8072 | 0.8061 | -0.0011 |
| az_mae | 3.2854 | 3.2292 | -0.0563 |

## Analysis
No gain (-0.0014). Consistent with E8-0: if the tasks are not in conflict and neither is starving the other, rebalancing their magnitudes has nothing to fix. The second-order gradient term also makes each step roughly 60% slower for no return.

## Decision
REJECT.

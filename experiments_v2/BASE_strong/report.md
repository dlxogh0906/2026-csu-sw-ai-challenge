# BASE_strong

## Hypothesis
Current strong baseline (E5 recipe).

## Implementation
No change. The current strong baseline (E5 recipe) re-run inside the round-2 trainer to confirm the pipelines agree.

## Configuration
```json
{
  "name": "BASE_strong",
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
| `argmax` | 0.7442 | 0.7063 | 0.7542 | 0.7722 | 0.7880 | 3.5604 | 0.5842 |
| `metric` | 0.7485 | 0.7141 | 0.7563 | 0.7751 | 0.7880 | 3.5417 | 0.5671 |
| `argmax+tta` | 0.7699 | 0.7384 | 0.7781 | 0.7931 | 0.8072 | 3.3583 | 0.6029 |
| `metric+tta` **(primary)** | 0.7744 | 0.7459 | 0.7822 | 0.7952 | 0.8072 | 3.2854 | 0.5896 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 73,697 | 0.00 | 31.37 | 2 | 62.74 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7458 |
| correct | wrong | 0.0612 |
| wrong | correct | 0.1713 |
| wrong | wrong | 0.0217 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.717 | 0.727 | 0.722 | 300 | 304 |
| engine | 0.728 | 0.803 | 0.764 | 300 | 331 |
| alarm | 0.763 | 0.773 | 0.768 | 300 | 304 |
| speech | 0.858 | 0.743 | 0.796 | 300 | 260 |
| running_water | 0.849 | 0.770 | 0.808 | 300 | 272 |
| typing | 0.792 | 0.863 | 0.826 | 300 | 327 |
| knock | 0.870 | 0.867 | 0.868 | 300 | 299 |
| dog_bark | 0.901 | 0.910 | 0.905 | 300 | 303 |

Mean confidence 0.8095, mean entropy 0.5382.

## Analysis
Reproduces the round-1 number (0.7752 there, 0.7744 here) and hits 0.7545 at epoch 16, matching the round-1 E5 run exactly. The interaction table is the important part: 17.1% of clips get the azimuth right and the class wrong, against only 6.1% the other way round. Class errors cost roughly three times as many joint true positives as azimuth errors.

## Decision
REFERENCE.

# E9a_two_stage

## Hypothesis
Learning sound identity first should give the encoder a semantic representation before localisation competes for it.

## Implementation
Curriculum only: epochs 1-12 train the class head alone (lambda_az = 0), then the azimuth term ramps linearly to full weight over epochs 13-18. Architecture, augmentation and decoder unchanged.

## Configuration
```json
{
  "name": "E9a_two_stage",
  "semantic_backbone": "ds_cnn",
  "semantic_width": 0.8,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "gradnorm_alpha": 1.5,
  "gradnorm_lr": 0.025,
  "stage1_epochs": 12,
  "az_ramp_epochs": 6,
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
| `argmax` | 0.7432 | 0.6929 | 0.7558 | 0.7809 | 0.8045 | 4.9250 | 0.5312 |
| `metric` | 0.7468 | 0.6974 | 0.7596 | 0.7834 | 0.8045 | 4.8125 | 0.5062 |
| `argmax+tta` | 0.7557 | 0.7067 | 0.7672 | 0.7931 | 0.8139 | 4.5125 | 0.5300 |
| `metric+tta` **(primary)** | 0.7599 | 0.7149 | 0.7719 | 0.7928 | 0.8139 | 4.3229 | 0.5183 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 73,697 | 0.00 | 31.37 | 2 | 62.74 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7142 |
| correct | wrong | 0.0983 |
| wrong | correct | 0.1579 |
| wrong | wrong | 0.0296 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.683 | 0.790 | 0.733 | 300 | 347 |
| engine | 0.735 | 0.760 | 0.748 | 300 | 310 |
| alarm | 0.805 | 0.770 | 0.787 | 300 | 287 |
| speech | 0.792 | 0.800 | 0.796 | 300 | 303 |
| running_water | 0.842 | 0.833 | 0.838 | 300 | 297 |
| typing | 0.874 | 0.810 | 0.841 | 300 | 278 |
| knock | 0.877 | 0.857 | 0.867 | 300 | 293 |
| dog_bark | 0.926 | 0.880 | 0.903 | 300 | 285 |

Mean confidence 0.8531, mean entropy 0.4090.

## Delta vs `BASE_strong`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7744 | 0.7599 | -0.0146 |
| joint@5 | 0.7459 | 0.7149 | -0.0310 |
| joint@10 | 0.7822 | 0.7719 | -0.0104 |
| joint@20 | 0.7952 | 0.7928 | -0.0024 |
| class_macro_f1 | 0.8072 | 0.8139 | +0.0066 |
| az_mae | 3.2854 | 4.3229 | +1.0375 |

## Analysis
Class macro-F1 rises to 0.8139 from the baseline's 0.8072, so giving the encoder to classification first does build a better semantic representation. Azimuth then cannot recover: MAE goes from 3.285 to 4.323 and Joint@5 falls from 0.7459 to 0.7149. The interaction table shows the trade directly, with class-wrong dropping from 0.1713 to 0.1579 while azimuth-wrong rises from 0.0612 to 0.0983. The azimuth branch has only 22 of 34 epochs and inherits an encoder already committed to semantics.

## Decision
REJECT (-0.0145). Kept as evidence: the curriculum improves the half of the problem it targets, and the shared encoder is what makes that improvement unaffordable.

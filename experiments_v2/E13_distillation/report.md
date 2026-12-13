# E13_distillation

## Hypothesis
A wider class specialist trained on the same data should carry soft-label information the small semantic branch cannot learn from hard labels alone.

## Implementation
Training-only loss term. A class specialist is trained first on the same data: the same direction-free power mel, a DS-CNN semantic encoder at width 1.6 and a class head, no localisation. The student then adds a KL term between its class posterior and the teacher's, both at temperature 3, weight 1.0. All weights come from the competition training set only; no pretrained checkpoint is involved. The teacher is discarded at inference, so MMAC is unchanged at 74.53.

## Configuration
```json
{
  "name": "E13_distillation",
  "dual_branch": true,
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
  "lambda_kd": 1.0,
  "kd_temperature": 3.0,
  "teacher_run": "E13_teacher",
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
| `argmax` | 0.7932 | 0.7645 | 0.8024 | 0.8128 | 0.8294 | 3.5042 | 0.6671 |
| `metric` | 0.7952 | 0.7691 | 0.8020 | 0.8145 | 0.8294 | 3.6896 | 0.6167 |
| `argmax+tta` | 0.8005 | 0.7784 | 0.8057 | 0.8174 | 0.8294 | 2.9792 | 0.6987 |
| `metric+tta` **(primary)** | 0.8023 | 0.7813 | 0.8066 | 0.8191 | 0.8294 | 3.0292 | 0.6408 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 101,209 | 11.79 | 31.37 | 2 | 74.53 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7812 |
| correct | wrong | 0.0475 |
| wrong | correct | 0.1525 |
| wrong | wrong | 0.0187 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.684 | 0.773 | 0.726 | 300 | 339 |
| engine | 0.757 | 0.790 | 0.773 | 300 | 313 |
| speech | 0.876 | 0.757 | 0.812 | 300 | 259 |
| alarm | 0.845 | 0.783 | 0.813 | 300 | 278 |
| running_water | 0.843 | 0.857 | 0.850 | 300 | 305 |
| typing | 0.857 | 0.860 | 0.859 | 300 | 301 |
| knock | 0.880 | 0.877 | 0.878 | 300 | 299 |
| dog_bark | 0.915 | 0.933 | 0.924 | 300 | 306 |

Mean confidence 0.8566, mean entropy 0.4185.

## Delta vs `E10a_dual_branch`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7866 | 0.8023 | +0.0158 |
| joint@5 | 0.7645 | 0.7813 | +0.0168 |
| joint@10 | 0.7919 | 0.8066 | +0.0146 |
| joint@20 | 0.8032 | 0.8191 | +0.0159 |
| class_macro_f1 | 0.8135 | 0.8294 | +0.0159 |
| az_mae | 3.1000 | 3.0292 | -0.0708 |

## Analysis
+0.0157 Joint and +0.0159 class macro-F1, the second largest gain of the round and the largest that costs nothing at inference. The teacher itself reaches 0.8172 class macro-F1, and the distilled student reaches 0.8294, which is above its own teacher. That is the familiar soft-label effect: the teacher's full posterior carries information about which classes are confusable that a one-hot label throws away, and it acts as a regulariser on top.

The result does not automatically transfer to the ConvNeXt semantic branch, which already reaches 0.8492 class macro-F1 on its own, well above this teacher. Distilling a stronger student from a weaker teacher would be expected to hurt, so the combination experiment uses a wider ConvNeXt as the teacher instead.

## Decision
KEEP on the DS-CNN semantic branch. Transfer to the ConvNeXt branch is tested as C1.

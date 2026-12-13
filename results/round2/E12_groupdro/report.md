# E12_groupdro

## Hypothesis
Upweighting the hardest nuisance cluster should trade a little average accuracy for worst-domain accuracy, which is what the private set rewards.

## Implementation
Loss weighting only. Training clips are assigned to the three nuisance clusters used by the pseudo-OOD stress test; per-step the group weights are updated multiplicatively by exp(eta * group loss) and renormalised, so the hardest cluster is upweighted.

## Configuration
```json
{
  "name": "E12_groupdro",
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
  "use_groupdro": true,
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
| `argmax` | 0.7658 | 0.7338 | 0.7737 | 0.7900 | 0.8030 | 3.3333 | 0.6292 |
| `metric` | 0.7694 | 0.7407 | 0.7763 | 0.7913 | 0.8030 | 3.4000 | 0.5879 |
| `argmax+tta` | 0.7712 | 0.7479 | 0.7770 | 0.7887 | 0.8030 | 3.1812 | 0.6754 |
| `metric+tta` **(primary)** | 0.7767 | 0.7554 | 0.7821 | 0.7926 | 0.8030 | 2.9188 | 0.6254 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 101,209 | 11.79 | 31.37 | 2 | 74.53 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7554 |
| correct | wrong | 0.0471 |
| wrong | correct | 0.1800 |
| wrong | wrong | 0.0175 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.678 | 0.763 | 0.718 | 300 | 338 |
| alarm | 0.802 | 0.717 | 0.757 | 300 | 268 |
| engine | 0.738 | 0.790 | 0.763 | 300 | 321 |
| speech | 0.804 | 0.763 | 0.783 | 300 | 285 |
| running_water | 0.826 | 0.837 | 0.831 | 300 | 304 |
| typing | 0.880 | 0.807 | 0.842 | 300 | 275 |
| knock | 0.849 | 0.843 | 0.846 | 300 | 298 |
| dog_bark | 0.868 | 0.900 | 0.884 | 300 | 311 |

Mean confidence 0.8523, mean entropy 0.4243.

## Delta vs `E10a_dual_branch`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7866 | 0.7767 | -0.0098 |
| joint@5 | 0.7645 | 0.7554 | -0.0090 |
| joint@10 | 0.7919 | 0.7821 | -0.0098 |
| joint@20 | 0.8032 | 0.7926 | -0.0107 |
| class_macro_f1 | 0.8135 | 0.8030 | -0.0105 |
| az_mae | 3.1000 | 2.9188 | -0.1812 |

## Analysis
Costs 0.0099 Joint in distribution, driven almost entirely by class macro-F1 (0.8135 -> 0.8030). That is the expected shape for a worst-group objective: it gives up average accuracy on purpose. Whether the trade is worth taking depends on the worst-group and cluster-holdout numbers, which are measured separately.

## Decision
PENDING pseudo-OOD and worst-group validation.

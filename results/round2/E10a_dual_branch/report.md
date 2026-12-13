# E10a_dual_branch

## Hypothesis
A direction-free power-mel branch for class and the existing stereo branch for azimuth removes the interference entirely, because the two tasks no longer share an encoder.

## Implementation
Architecture. The class head now sits on its own encoder fed a direction-free power mel, P_sem = (|X_L|^2 + |X_R|^2)/2 projected onto the same 64 mel bands and normalised with the same per-clip dB reference. The azimuth head keeps the original 5-channel stereo features and the original trunk. The two encoders share nothing. Because P_sem is invariant to an L/R swap by construction, mirror TTA runs the semantic branch once and the spatial branch twice.

## Configuration
```json
{
  "name": "E10a_dual_branch",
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
| `argmax` | 0.7754 | 0.7483 | 0.7819 | 0.7960 | 0.8135 | 3.3583 | 0.6538 |
| `metric` | 0.7793 | 0.7571 | 0.7844 | 0.7964 | 0.8135 | 3.4708 | 0.6117 |
| `argmax+tta` | 0.7818 | 0.7587 | 0.7882 | 0.7986 | 0.8135 | 2.9979 | 0.6971 |
| `metric+tta` **(primary)** | 0.7866 | 0.7645 | 0.7919 | 0.8032 | 0.8135 | 3.1000 | 0.6358 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 101,209 | 11.79 | 31.37 | 2 | 74.53 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7646 |
| correct | wrong | 0.0488 |
| wrong | correct | 0.1692 |
| wrong | wrong | 0.0175 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.697 | 0.743 | 0.719 | 300 | 320 |
| engine | 0.748 | 0.750 | 0.749 | 300 | 301 |
| alarm | 0.824 | 0.747 | 0.783 | 300 | 272 |
| speech | 0.793 | 0.803 | 0.798 | 300 | 304 |
| running_water | 0.801 | 0.883 | 0.840 | 300 | 331 |
| typing | 0.937 | 0.790 | 0.857 | 300 | 253 |
| knock | 0.858 | 0.863 | 0.860 | 300 | 302 |
| dog_bark | 0.877 | 0.927 | 0.901 | 300 | 317 |

Mean confidence 0.8690, mean entropy 0.3720.

## Delta vs `BASE_strong`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7744 | 0.7866 | +0.0121 |
| joint@5 | 0.7459 | 0.7645 | +0.0186 |
| joint@10 | 0.7822 | 0.7919 | +0.0097 |
| joint@20 | 0.7952 | 0.8032 | +0.0081 |
| class_macro_f1 | 0.8072 | 0.8135 | +0.0063 |
| az_mae | 3.2854 | 3.1000 | -0.1854 |

## Analysis
The first change in either round to improve both tasks at once. Class macro-F1 rises 0.8072 -> 0.8135 and azimuth MAE falls 3.285 -> 3.100, with azimuth exact accuracy jumping 0.5896 -> 0.6358. The interaction table locates the gain: class-correct-but-azimuth-wrong drops from 0.0612 to 0.0488, the same quantity that E9 pushed up to 0.0983 by starving the azimuth task.

Read together with E8-0, the mechanism is not gradient conflict. The two task gradients were already near orthogonal (mean cosine +0.0145). The constraint was capacity and representation: one 73k-parameter trunk had to encode both what the sound is and where it is. Splitting the encoders removes that competition, and the localisation half benefits more than the classification half, which is the opposite of what the class-bottleneck framing predicted.

## Decision
KEEP. +0.0122 Joint, above the +0.005 bar and above the +0.01 target for this round. Costs 11.79 MMAC for the semantic branch, giving 74.53 MMAC total against the 100 MMAC cap. This becomes the new strong baseline.

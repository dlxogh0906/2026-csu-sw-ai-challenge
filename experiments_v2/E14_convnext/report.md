# E14_convnext

## Hypothesis
A ConvNeXt-style semantic backbone at matched MMAC.

## Implementation
Semantic backbone only. The class encoder's depthwise-separable blocks are replaced by ConvNeXt-style blocks: a 7x7 depthwise convolution, GroupNorm, and an inverted bottleneck expanding 3x with GELU, with a strided projection where the stage changes shape. Width is set to 0.21 so the semantic branch lands at 13.58 MMAC, comparable to the 11.79 MMAC of the DS-CNN it replaces. The spatial branch, augmentation, decoder and TTA are untouched.

## Configuration
```json
{
  "name": "E14_convnext",
  "dual_branch": true,
  "semantic_backbone": "convnext",
  "semantic_width": 0.21,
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
| `argmax` | 0.7990 | 0.7694 | 0.8059 | 0.8218 | 0.8379 | 3.2021 | 0.6667 |
| `metric` | 0.8036 | 0.7791 | 0.8083 | 0.8234 | 0.8379 | 3.3312 | 0.6208 |
| `argmax+tta` | 0.8086 | 0.7866 | 0.8131 | 0.8260 | 0.8379 | 2.6938 | 0.7096 |
| `metric+tta` **(primary)** | 0.8117 | 0.7917 | 0.8156 | 0.8277 | 0.8379 | 2.9312 | 0.6421 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 100,153 | 13.58 | 31.37 | 2 | 76.32 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7921 |
| correct | wrong | 0.0458 |
| wrong | correct | 0.1492 |
| wrong | wrong | 0.0129 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| engine | 0.770 | 0.780 | 0.775 | 300 | 304 |
| footsteps | 0.772 | 0.790 | 0.781 | 300 | 307 |
| speech | 0.830 | 0.780 | 0.804 | 300 | 282 |
| alarm | 0.838 | 0.777 | 0.806 | 300 | 278 |
| running_water | 0.796 | 0.883 | 0.837 | 300 | 333 |
| typing | 0.871 | 0.903 | 0.887 | 300 | 311 |
| knock | 0.893 | 0.887 | 0.890 | 300 | 298 |
| dog_bark | 0.944 | 0.903 | 0.923 | 300 | 287 |

Mean confidence 0.8836, mean entropy 0.3428.

## Delta vs `E10a_dual_branch`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7866 | 0.8117 | +0.0251 |
| joint@5 | 0.7645 | 0.7917 | +0.0272 |
| joint@10 | 0.7919 | 0.8156 | +0.0237 |
| joint@20 | 0.8032 | 0.8277 | +0.0245 |
| class_macro_f1 | 0.8135 | 0.8379 | +0.0244 |
| az_mae | 3.1000 | 2.9312 | -0.1688 |

## Analysis
The largest single gain of either round: +0.0251 over E10a and +0.0373 over the round-2 starting point. Class macro-F1 rises 0.8135 -> 0.8379, and the class-wrong share of the interaction table falls to 0.1492, the first time it has gone below 0.15.

Azimuth MAE also improves (3.100 -> 2.931), but that is not attributable to this change: the two encoders are fully disjoint, so the semantic backbone cannot affect localisation. It is random-stream variation, and the same size of azimuth swing appears between E11 and E11b, which differ only in a loss weight. The real effect is the class gain.

The lesson is that E10a was necessary but not sufficient. Splitting the encoders created room for a better classifier; it took an actual classification backbone, with a large depthwise receptive field over the spectrogram, to use that room.

## Decision
KEEP. New strong baseline at 76.32 MMAC against the 100 MMAC cap.

# E14_mbconv_se

## Hypothesis
An MBConv+SE semantic backbone at matched MMAC.

## Implementation
Semantic backbone only. The class encoder uses inverted-residual MBConv blocks with squeeze-excitation: 1x1 expansion to 3x, 3x3 depthwise, SE gating, 1x1 projection. Width 0.31 puts the semantic branch at 12.10 MMAC, matched to the 11.79 MMAC DS-CNN it replaces. Spatial branch, augmentation, decoder and TTA unchanged.

## Configuration
```json
{
  "name": "E14_mbconv_se",
  "dual_branch": true,
  "semantic_backbone": "mbconv_se",
  "semantic_width": 0.31,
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
| `argmax` | 0.7851 | 0.7545 | 0.7931 | 0.8077 | 0.8251 | 3.2771 | 0.6733 |
| `metric` | 0.7904 | 0.7628 | 0.7974 | 0.8111 | 0.8251 | 3.2833 | 0.6208 |
| `argmax+tta` | 0.7936 | 0.7674 | 0.8007 | 0.8128 | 0.8251 | 2.9458 | 0.7079 |
| `metric+tta` **(primary)** | 0.7985 | 0.7762 | 0.8045 | 0.8148 | 0.8251 | 2.9729 | 0.6408 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 108,355 | 12.10 | 31.37 | 2 | 74.84 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7767 |
| correct | wrong | 0.0483 |
| wrong | correct | 0.1600 |
| wrong | wrong | 0.0150 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.708 | 0.800 | 0.751 | 300 | 339 |
| engine | 0.779 | 0.787 | 0.783 | 300 | 303 |
| alarm | 0.810 | 0.767 | 0.788 | 300 | 284 |
| speech | 0.865 | 0.767 | 0.813 | 300 | 266 |
| running_water | 0.847 | 0.847 | 0.847 | 300 | 300 |
| typing | 0.850 | 0.867 | 0.858 | 300 | 306 |
| knock | 0.924 | 0.810 | 0.863 | 300 | 263 |
| dog_bark | 0.847 | 0.957 | 0.898 | 300 | 339 |

Mean confidence 0.8730, mean entropy 0.3676.

## Delta vs `E10a_dual_branch`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7866 | 0.7985 | +0.0120 |
| joint@5 | 0.7645 | 0.7762 | +0.0117 |
| joint@10 | 0.7919 | 0.8045 | +0.0126 |
| joint@20 | 0.8032 | 0.8148 | +0.0116 |
| class_macro_f1 | 0.8135 | 0.8251 | +0.0116 |
| az_mae | 3.1000 | 2.9729 | -0.1271 |

## Analysis
Beats the DS-CNN semantic backbone by 0.0119 Joint and 0.0116 class macro-F1, confirming that the semantic branch was under-served by the baseline block type. It loses to the ConvNeXt variant by 0.0132 at almost the same cost. The three backbones order monotonically in both Joint and class F1 at matched MMAC (DS-CNN 0.8135, MBConv-SE 0.8251, ConvNeXt 0.8379), which is a consistent enough pattern to read as a real architectural effect rather than seed noise.

The likely reason ConvNeXt wins is receptive field: its 7x7 depthwise kernel spans far more of the time-frequency plane per layer than the 3x3 depthwise used here, and 2-second event spectrograms have structure at that scale.

## Decision
REJECT against the ConvNeXt variant, KEEP as evidence that the block type matters.

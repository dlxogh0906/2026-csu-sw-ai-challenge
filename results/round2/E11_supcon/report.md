# E11_supcon

## Hypothesis
Pulling together the embeddings of same-class clips that differ in direction, EQ and masking should give a class representation invariant to acoustic nuisance.

## Implementation
Training-only loss term. A two-layer projection head maps the semantic embedding to 64 dimensions; a supervised contrastive loss at temperature 0.1 pulls together all same-class embeddings in the batch across two independently augmented views, so clips that differ in direction, EQ curve and spectrogram masking are treated as one semantic identity. Weight 0.5. The projection head is dropped at inference, so the inference graph and MMAC are unchanged.

## Configuration
```json
{
  "name": "E11_supcon",
  "dual_branch": true,
  "semantic_backbone": "ds_cnn",
  "semantic_width": 0.8,
  "swap_prob": 0.5,
  "filter_augment": true,
  "spec_augment": true,
  "gradnorm_alpha": 1.5,
  "gradnorm_lr": 0.025,
  "lambda_supcon": 0.5,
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
| `argmax` | 0.7790 | 0.7543 | 0.7847 | 0.7980 | 0.8124 | 3.2083 | 0.6867 |
| `metric` | 0.7806 | 0.7552 | 0.7881 | 0.7984 | 0.8124 | 3.2667 | 0.6379 |
| `argmax+tta` | 0.7838 | 0.7635 | 0.7869 | 0.8009 | 0.8124 | 3.0208 | 0.6963 |
| `metric+tta` **(primary)** | 0.7860 | 0.7643 | 0.7915 | 0.8022 | 0.8124 | 3.1229 | 0.6388 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 122,905 | 11.79 | 31.37 | 2 | 74.53 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.7650 |
| correct | wrong | 0.0483 |
| wrong | correct | 0.1667 |
| wrong | wrong | 0.0200 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.744 | 0.670 | 0.705 | 300 | 270 |
| engine | 0.737 | 0.813 | 0.773 | 300 | 331 |
| speech | 0.825 | 0.740 | 0.780 | 300 | 269 |
| alarm | 0.772 | 0.803 | 0.788 | 300 | 312 |
| running_water | 0.834 | 0.823 | 0.829 | 300 | 296 |
| knock | 0.849 | 0.863 | 0.856 | 300 | 305 |
| typing | 0.873 | 0.873 | 0.873 | 300 | 300 |
| dog_bark | 0.871 | 0.920 | 0.895 | 300 | 317 |

Mean confidence 0.8666, mean entropy 0.3814.

## Delta vs `E10a_dual_branch`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.7866 | 0.7860 | -0.0006 |
| joint@5 | 0.7645 | 0.7643 | -0.0002 |
| joint@10 | 0.7919 | 0.7915 | -0.0005 |
| joint@20 | 0.8032 | 0.8022 | -0.0010 |
| class_macro_f1 | 0.8135 | 0.8124 | -0.0011 |
| az_mae | 3.1000 | 3.1229 | +0.0229 |

## Analysis
A wash in distribution: -0.0006 Joint, and class macro-F1 moves 0.8135 -> 0.8124. The contrastive objective is aimed at nuisance invariance rather than at raw accuracy on data drawn from the training distribution, which is the same profile FilterAugment showed in round 1 (neutral on the random split, +0.0114 on the cluster holdout). Judging it on the random split alone would repeat that mistake, so the decision is deferred to the pseudo-domain stress test.

## Decision
PENDING pseudo-OOD validation. No in-distribution evidence either way.

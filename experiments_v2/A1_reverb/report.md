# A1_reverb

## Hypothesis
Reverberation flattens a clip along time, which is the cue separating steady classes from transient ones. Training through it should stop the test-side drift toward engine.

## Implementation
Synthetic exponentially decaying impulse response, shared by both ears, p=0.5, RT60 0.10-0.40 s.

## Configuration
```json
{
  "name": "A1_reverb",
  "dual_branch": true,
  "semantic_backbone": "convnext",
  "semantic_width": 0.32,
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
  "teacher_run": "E13_teacher_convnext",
  "teacher_width": 0.6,
  "teacher_backbone": "convnext",
  "teacher_clean_input": true,
  "reverb_prob": 0.5,
  "reverb_rt60": [
    0.1,
    0.4
  ],
  "reverb_wet": [
    0.1,
    0.5
  ],
  "noise_snr": [
    10.0,
    30.0
  ],
  "stretch_range": [
    0.9,
    1.1
  ],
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
| `argmax` | 0.8246 | 0.7956 | 0.8322 | 0.8459 | 0.8643 | 3.5688 | 0.6850 |
| `metric` | 0.8296 | 0.8048 | 0.8352 | 0.8489 | 0.8643 | 3.5750 | 0.6229 |
| `argmax+tta` | 0.8275 | 0.8035 | 0.8331 | 0.8459 | 0.8643 | 3.2854 | 0.7142 |
| `metric+tta` **(primary)** | 0.8350 | 0.8131 | 0.8393 | 0.8526 | 0.8643 | 3.1583 | 0.6383 |

## Complexity

| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |
|---|---|---|---|---|
| 132,157 | 26.91 | 31.37 | 2 | 89.65 |

## Class / azimuth interaction

| class | azimuth (within 5 deg) | share |
|---|---|---|
| correct | correct | 0.8137 |
| correct | wrong | 0.0512 |
| wrong | correct | 0.1242 |
| wrong | wrong | 0.0108 |

## Per-class results

| class | precision | recall | F1 | support | predicted |
|---|---|---|---|---|---|
| footsteps | 0.867 | 0.737 | 0.796 | 300 | 255 |
| engine | 0.771 | 0.853 | 0.810 | 300 | 332 |
| alarm | 0.834 | 0.823 | 0.829 | 300 | 296 |
| speech | 0.863 | 0.820 | 0.841 | 300 | 285 |
| running_water | 0.859 | 0.890 | 0.874 | 300 | 311 |
| knock | 0.905 | 0.917 | 0.911 | 300 | 304 |
| typing | 0.908 | 0.917 | 0.912 | 300 | 303 |
| dog_bark | 0.920 | 0.963 | 0.941 | 300 | 314 |

Mean confidence 0.9387, mean entropy 0.1790.

## Additional validation

```json
{
  "recipe": "A1",
  "run": "A1_reverb",
  "clean_joint": 0.8349915103943566,
  "clean_class_f1": 0.8643068759373678,
  "corrupt_joint": 0.7446153589613361,
  "corrupt_class_f1": 0.8347804049729615,
  "drop": 0.09037615143302047,
  "test_counts": {
    "speech": 462,
    "dog_bark": 523,
    "alarm": 617,
    "knock": 548,
    "footsteps": 585,
    "running_water": 642,
    "engine": 1071,
    "typing": 552
  },
  "test_skew": {
    "max_over_min": 2.3181818181818183,
    "mean_abs_dev": 115.75,
    "chi_square": 398.56000000000006
  }
}
```

## Delta vs `A0_c1_clean_teacher`

| metric | baseline | this | delta |
|---|---|---|---|
| joint | 0.8265 | 0.8350 | +0.0085 |
| joint@5 | 0.8038 | 0.8131 | +0.0093 |
| joint@10 | 0.8313 | 0.8393 | +0.0080 |
| joint@20 | 0.8443 | 0.8526 | +0.0083 |
| class_macro_f1 | 0.8548 | 0.8643 | +0.0095 |
| az_mae | 3.0542 | 3.1583 | +0.1042 |

## Analysis
Buys class accuracy: macro-F1 0.8548 -> 0.8643 and the class-wrong share falls to 0.1242, the lowest of any single-change run. Costs azimuth: MAE 3.054 -> 3.158 and left-side MAE 3.47 -> 3.86, because the reverberant tail decorrelates the ears and blurs the interaural phase even though the direct path is preserved.

## Decision
KEEP as a component; on its own the corrupted-split gain (+0.0084) is below the bar.

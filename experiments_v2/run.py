"""Round-2 driver. Usage: python -m experiments_v2.run E8_0 E8a ..."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace

import numpy as np
import torch

from experiments.spatial.data import Corpus
from experiments.spatial.metrics import SOUND_CLASSES, confusion, decode_expected_utility
from experiments.spatial.v2_train import DEVICE, V2_DIR, V2Config, V2Experiment

STRONG = V2Config(name="BASE_strong", hypothesis="Current strong baseline (E5 recipe).")

CONFIGS: dict[str, V2Config] = {
    "BASE": STRONG,
    "E8_0": replace(STRONG, name="E8_0_grad_diagnostic", grad_diagnostic=True,
                    hypothesis="Measure whether the class and azimuth gradients actually "
                               "conflict on the shared encoder before trying to fix it."),
    "E8a": replace(STRONG, name="E8a_pcgrad", use_pcgrad=True,
                   hypothesis="If the two task gradients oppose each other, removing the "
                              "conflicting component should let class accuracy rise without "
                              "costing azimuth accuracy."),
    "E8b": replace(STRONG, name="E8b_gradnorm", use_gradnorm=True,
                   hypothesis="Balancing the two tasks by gradient magnitude should stop the "
                              "azimuth task from dominating the shared encoder."),
    "E9a": replace(STRONG, name="E9a_two_stage", stage1_epochs=12, az_ramp_epochs=6,
                   hypothesis="Learning sound identity first should give the encoder a "
                              "semantic representation before localisation competes for it."),
    "E9b": replace(STRONG, name="E9b_two_stage_freeze", stage1_epochs=12, az_ramp_epochs=6,
                   freeze_epochs=4,
                   hypothesis="Freezing the semantic layers early in stage 2 should protect "
                              "the class representation while the azimuth head catches up."),
    "E10a": replace(STRONG, name="E10a_dual_branch", dual_branch=True, semantic_width=0.8,
                    hypothesis="A direction-free power-mel branch for class and the existing "
                               "stereo branch for azimuth removes the interference entirely, "
                               "because the two tasks no longer share an encoder."),
    "E10b": replace(STRONG, name="E10b_dual_branch_fusion", dual_branch=True,
                    semantic_width=0.8, late_fusion=True,
                    hypothesis="Same split, but the azimuth head also sees the semantic "
                               "embedding as context; the class head stays spatial-free."),
    "E11": replace(STRONG, name="E11_supcon", dual_branch=True, semantic_width=0.8,
                   lambda_supcon=0.5, supcon_temperature=0.1, supcon_dim=64,
                   hypothesis="Pulling together the embeddings of same-class clips that differ "
                              "in direction, EQ and masking should give a class representation "
                              "invariant to acoustic nuisance."),
    "E11b": replace(STRONG, name="E11b_supcon_0.2", dual_branch=True, semantic_width=0.8,
                    lambda_supcon=0.2, supcon_temperature=0.1, supcon_dim=64,
                    hypothesis="Same as E11 at a weaker contrastive weight."),
    "E12": replace(STRONG, name="E12_groupdro", dual_branch=True, semantic_width=0.8,
                   use_groupdro=True, groupdro_eta=0.01,
                   hypothesis="Upweighting the hardest nuisance cluster should trade a little "
                              "average accuracy for worst-domain accuracy, which is what the "
                              "private set rewards."),
    "E13": replace(STRONG, name="E13_distillation", dual_branch=True, semantic_width=0.8,
                   lambda_kd=1.0, kd_temperature=3.0, teacher_run="E13_teacher",
                   teacher_width=1.6,
                   hypothesis="A wider class specialist trained on the same data should carry "
                              "soft-label information the small semantic branch cannot learn "
                              "from hard labels alone."),
    "E14_convnext": replace(STRONG, name="E14_convnext", dual_branch=True,
                            semantic_backbone="convnext", semantic_width=0.21,
                            hypothesis="A ConvNeXt-style semantic backbone at matched MMAC."),
    "E14_mbconv": replace(STRONG, name="E14_mbconv_se", dual_branch=True,
                          semantic_backbone="mbconv_se", semantic_width=0.31,
                          hypothesis="An MBConv+SE semantic backbone at matched MMAC."),
    "E14_convnext_w32": replace(STRONG, name="E14_convnext_w32", dual_branch=True,
                               semantic_backbone="convnext", semantic_width=0.32,
                               hypothesis="The ConvNeXt semantic backbone scaled up to use the "
                                          "spare MMAC budget (89.6 of 100)."),
    "E14_convnext_w36": replace(STRONG, name="E14_convnext_w36", dual_branch=True,
                               semantic_backbone="convnext", semantic_width=0.36,
                               hypothesis="The largest ConvNeXt semantic backbone that still "
                                          "fits the budget with mirror TTA (93.8 of 100)."),
    "C1": replace(STRONG, name="C1_convnext_kd", dual_branch=True,
                  semantic_backbone="convnext", semantic_width=0.32,
                  lambda_kd=1.0, kd_temperature=3.0, teacher_run="E13_teacher_convnext",
                  teacher_width=0.60, teacher_backbone="convnext",
                  hypothesis="Distillation was worth +0.0157 on the DS-CNN semantic branch. "
                             "Applied to the ConvNeXt branch it needs a teacher stronger than "
                             "the student, so the teacher is a wider ConvNeXt."),
    "C2": replace(STRONG, name="C2_convnext_supcon", dual_branch=True,
                  semantic_backbone="convnext", semantic_width=0.32,
                  lambda_supcon=0.5, supcon_temperature=0.1, supcon_dim=64,
                  hypothesis="SupCon was neutral on the DS-CNN branch; retested on the "
                             "backbone that actually learns the class task well."),
    # ---- round 3: acoustic nuisance augmentation, all on the C1 base ----
    "A0": replace(CONFIGS_C1 := replace(STRONG, name="A0_c1_clean_teacher", dual_branch=True,
                  semantic_backbone="convnext", semantic_width=0.32, lambda_kd=1.0,
                  kd_temperature=3.0, teacher_run="E13_teacher_convnext",
                  teacher_width=0.60, teacher_backbone="convnext"),
                  teacher_clean_input=True,
                  hypothesis="C1 with the distillation target taken from the un-augmented "
                             "clip, so the student must match a stable posterior through "
                             "FilterAugment and SpecAugment. Free, and it is the setup the "
                             "acoustic augmentations need."),
    "A1": replace(CONFIGS_C1, name="A1_reverb", teacher_clean_input=True, reverb_prob=0.5,
                  hypothesis="Reverberation flattens a clip along time, which is the cue "
                             "separating steady classes from transient ones. Training "
                             "through it should stop the test-side drift toward engine."),
    "A2": replace(CONFIGS_C1, name="A2_background", teacher_clean_input=True, noise_prob=0.5,
                  hypothesis="Background drawn from the quietest stretches of the training "
                             "audio fills the silent frames, the other way a clip loses "
                             "time-axis contrast."),
    "A3": replace(CONFIGS_C1, name="A3_stretch", teacher_clean_input=True, stretch_prob=0.5,
                  hypothesis="Resampling by 0.9-1.1x varies how fast a sound evolves without "
                             "changing what it is."),
    "B1": replace(CONFIGS_C1, name="B1_reverb_noise", reverb_prob=0.5, noise_prob=0.5,
                  hypothesis="Reverb bought class accuracy, background noise bought azimuth "
                             "accuracy and the largest corrupted-validation margin. They act "
                             "on different axes, so together they should keep both."),
    "B2": replace(CONFIGS_C1, name="B2_reverb_noise_stretch", reverb_prob=0.5, noise_prob=0.5,
                  stretch_prob=0.5,
                  hypothesis="All three acoustic augmentations at once."),
    "B3": replace(CONFIGS_C1, name="B3_noise_only_strong", noise_prob=0.75,
                  noise_snr=(5.0, 25.0),
                  hypothesis="Background noise alone was the strongest single result on "
                             "corrupted validation; applied harder and more often."),
    "E14_eca": replace(STRONG, name="E14_ds_cnn_eca", dual_branch=True,
                       semantic_backbone="ds_cnn", semantic_width=0.8, use_eca=True,
                       hypothesis="The kept DS-CNN semantic backbone plus efficient channel "
                                  "attention, which costs almost no MACs."),
}


def class_report(true_class, pred_class):
    m = confusion(true_class, pred_class, len(SOUND_CLASSES))
    rows = []
    for c, name in enumerate(SOUND_CLASSES):
        tp, fp, fn = m[c, c], m[:, c].sum() - m[c, c], m[c].sum() - m[c, c]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        rows.append({"class": name, "precision": float(precision), "recall": float(recall),
                     "f1": float(f1), "support": int(m[c].sum()),
                     "predicted": int(m[:, c].sum())})
    return rows, m.tolist()


def interaction(true_class, true_az, pred_class, pred_az):
    """Does class or azimuth cost us more true positives?"""
    cls_ok = np.asarray(pred_class) == np.asarray(true_class)
    az = np.asarray([-80, -65, -55, -45, -40, -35, -30, -25, -20, -15, -10, -5, 0,
                     5, 10, 15, 20, 25, 30, 35, 40, 45, 55, 65, 80], dtype=float)
    az_ok = np.abs(az[np.asarray(pred_az)] - az[np.asarray(true_az)]) <= 5
    n = len(cls_ok)
    return {"class_ok_az_ok": float(np.mean(cls_ok & az_ok)),
            "class_ok_az_bad": float(np.mean(cls_ok & ~az_ok)),
            "class_bad_az_ok": float(np.mean(~cls_ok & az_ok)),
            "class_bad_az_bad": float(np.mean(~cls_ok & ~az_ok))}


def run(cfg: V2Config, corpus: Corpus, group_labels=None, verbose=True) -> dict:
    print(f"\n=== {cfg.name} ===", flush=True)
    exp = V2Experiment(cfg, corpus, group_labels=group_labels)
    history, best = exp.train(verbose=verbose)
    logits = exp.evaluate()
    scored = exp.score(logits)
    complexity = exp.complexity()
    assert complexity["total_inference_mmac"] < 100.0, complexity

    p_class, p_az = exp.posteriors(logits, tta=cfg.mirror_tta)
    pred_class = p_class.argmax(-1)
    pred_az = decode_expected_utility(p_az)
    rows, matrix = class_report(exp.val_class, pred_class)
    out_dir = V2_DIR / cfg.name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": asdict(cfg), "primary_decoder": exp.primary_key(),
        "best_val": best, "history": history, "complexity": complexity,
        "metrics": scored, "primary": scored[exp.primary_key()],
        "class_report": rows, "class_confusion": matrix,
        "interaction": interaction(exp.val_class, exp.val_az, pred_class, pred_az),
        "prediction_counts": {SOUND_CLASSES[i]: int((pred_class == i).sum())
                              for i in range(len(SOUND_CLASSES))},
        "mean_posterior": {SOUND_CLASSES[i]: float(p_class[:, i].mean())
                           for i in range(len(SOUND_CLASSES))},
        "mean_entropy": float(-(p_class * np.log(p_class + 1e-12)).sum(-1).mean()),
        "mean_confidence": float(p_class.max(-1).mean()),
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    np.savez_compressed(out_dir / "val_predictions.npz",
                        sound_prob=p_class, azimuth_prob=p_az,
                        sound_logits=logits["sound"], azimuth_logits=logits["az"],
                        sound_logits_swap=logits["sound_swap"],
                        azimuth_logits_swap=logits["az_swap"],
                        true_class=exp.val_class, true_azimuth=exp.val_az)
    torch.save(exp.model.state_dict(), out_dir / "best_model.pt")
    del exp.train_wav
    torch.cuda.empty_cache()
    return payload


def main(names):
    corpus = Corpus()
    groups = None
    if any(CONFIGS[n].use_groupdro for n in names):
        from experiments_v2.prepare import build_groups
        groups = build_groups(corpus)
    for n in names:
        p = run(CONFIGS[n], corpus, group_labels=groups if CONFIGS[n].use_groupdro else None)
        m = p["primary"]
        print(json.dumps({k: round(m[k], 4) for k in
                          ("joint", "joint@5", "joint@10", "joint@20",
                           "class_macro_f1", "az_mae", "az_exact_acc")}), flush=True)
        print("interaction:", {k: round(v, 4) for k, v in p["interaction"].items()},
              "| MMAC", round(p["complexity"]["total_inference_mmac"], 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

"""Pseudo-domain group labels (E12) and the class-specialist teacher (E13)."""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import torch

from experiments.ood import cluster, descriptors
from experiments.spatial.data import Corpus
from experiments.spatial.metrics import SOUND_CLASSES, AZIMUTHS
from experiments.spatial.v2_train import V2_DIR, V2Config, V2Experiment

GROUPS_PATH = V2_DIR / "pseudo_domains.npy"


def build_groups(corpus: Corpus, k: int = 3) -> np.ndarray:
    """Reuse the pseudo-OOD clustering so training groups match the stress test."""
    V2_DIR.mkdir(parents=True, exist_ok=True)
    if GROUPS_PATH.is_file():
        return np.load(GROUPS_PATH)
    labels = cluster(corpus, descriptors(corpus), k=k)
    np.save(GROUPS_PATH, labels)
    frame = corpus.train
    report = {}
    for c in range(k):
        m = labels == c
        report[f"cluster_{c}"] = {
            "n": int(m.sum()),
            "class_share": {s: round(float(v), 4) for s, v in
                            frame.loc[m, "sound_class"].value_counts(normalize=True).items()},
            "mean_azimuth": round(float(frame.loc[m, "azimuth"].mean()), 3),
            "abs_azimuth_share_center": round(
                float((frame.loc[m, "azimuth"].abs() <= 10).mean()), 4),
        }
    (V2_DIR / "pseudo_domains.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return labels


def train_teacher(corpus: Corpus, width: float = 1.6, epochs: int = 34,
                  name: str = "E13_teacher", backbone: str = "ds_cnn") -> float:
    """Class specialist on the direction-free power mel. Training only, never shipped."""
    cfg = V2Config(name=name, dual_branch=True, class_only=True, semantic_width=width,
                   semantic_backbone=backbone, epochs=epochs, mirror_tta=False,
                   hypothesis="Wide class specialist to distil from.")
    from experiments.spatial.v2_train import DEVICE, ClassSpecialist
    exp = V2Experiment(cfg, corpus)
    exp.model = ClassSpecialist(width, backbone=backbone).to(DEVICE)
    history, best = exp.train(verbose=True)
    out = V2_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(exp.model.state_dict(), out / "teacher.pt")
    (out / "metrics.json").write_text(json.dumps(
        {"class_macro_f1": best, "history": history, "width": width,
         "backbone": backbone}, indent=2))
    print(f"teacher class macro-F1 = {best:.4f}")
    return best


if __name__ == "__main__":
    import sys
    corpus = Corpus()
    if "groups" in sys.argv:
        build_groups(corpus)
    if "teacher" in sys.argv:
        train_teacher(corpus)
    if "teacher_convnext" in sys.argv:
        # ConvNeXt student is already stronger than the DS-CNN teacher, so a
        # distillation target for it has to be a wider ConvNeXt.
        train_teacher(corpus, width=0.60, name="E13_teacher_convnext",
                      backbone="convnext")

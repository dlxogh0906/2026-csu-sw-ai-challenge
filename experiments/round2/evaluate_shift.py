"""Score saved checkpoints on the corrupted held-out split and on test-side skew.

Two signals the clean validation split cannot give:

  corrupted val  the same 2,400 clips through a fixed reverb-plus-noise
                 perturbation, standing in for the recording-condition shift that
                 the leaderboard exposes and the random split hides

  test skew      the spread of predicted class counts on the 5,000 test clips.
                 Train is exactly balanced at 1,500 per class and 5,000 divides by
                 8, so a balanced test set is very likely and any spread is bias.
                 This is the only test-side measurement available without labels.

Usage: python -m experiments.round2.evaluate_shift A0 A1 A2 A3
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np
import torch

from experiments.round2.run import CONFIGS
from experiments.round2.submit_checkpoint import predict
from spatial_audio.data import Corpus
from spatial_audio.metrics import SOUND_CLASSES
from spatial_audio.round2_trainer import DEVICE, ROUND2_DIR, V2Experiment


def load(recipe: str, corpus: Corpus) -> tuple[V2Experiment, str]:
    src = CONFIGS[recipe]
    cfg = replace(src, name=f"SHIFT_{recipe}", lambda_kd=0.0, teacher_run="")
    exp = V2Experiment(cfg, corpus)
    state = torch.load(
        ROUND2_DIR / src.name / "best_model.pt", map_location=DEVICE, weights_only=True
    )
    missing, _ = exp.model.load_state_dict(state, strict=False)
    assert not missing, missing[:5]
    return exp, src.name


def skew(counts: np.ndarray, expected: float) -> dict:
    return {
        "max_over_min": float(counts.max() / counts.min()),
        "mean_abs_dev": float(np.abs(counts - expected).mean()),
        "chi_square": float((((counts - expected) ** 2) / expected).sum()),
    }


def main(recipes):
    corpus = Corpus()
    test_wav = torch.from_numpy(np.ascontiguousarray(corpus.test_wav)).to(DEVICE)
    rows = []
    for recipe in recipes:
        exp, name = load(recipe, corpus)
        clean = exp.score(exp.evaluate())[exp.primary_key()]
        corrupt = exp.score(exp.evaluate(corrupt=True))[exp.primary_key()]
        p_class, _ = predict(exp, test_wav, len(corpus.test))
        counts = np.bincount(p_class.argmax(-1), minlength=len(SOUND_CLASSES))
        row = {
            "recipe": recipe,
            "run": name,
            "clean_joint": clean["joint"],
            "clean_class_f1": clean["class_macro_f1"],
            "corrupt_joint": corrupt["joint"],
            "corrupt_class_f1": corrupt["class_macro_f1"],
            "drop": clean["joint"] - corrupt["joint"],
            "test_counts": {SOUND_CLASSES[i]: int(counts[i]) for i in range(len(counts))},
            "test_skew": skew(counts, len(corpus.test) / len(SOUND_CLASSES)),
        }
        rows.append(row)
        print(
            f"{recipe:4s} clean {row['clean_joint']:.4f} | corrupted {row['corrupt_joint']:.4f}"
            f" (drop {row['drop']:.4f}) | test max/min {row['test_skew']['max_over_min']:.2f}"
            f" chi2 {row['test_skew']['chi_square']:.0f}",
            flush=True,
        )
        del exp.train_wav
        torch.cuda.empty_cache()
    out = ROUND2_DIR / "shift_evaluation.json"
    existing = json.loads(out.read_text()) if out.is_file() else []
    keep = [r for r in existing if r["recipe"] not in recipes]
    out.write_text(json.dumps(keep + rows, indent=2))
    print("saved:", out)


if __name__ == "__main__":
    main(sys.argv[1:])

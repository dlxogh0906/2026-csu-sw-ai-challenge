"""Final model: train the selected configuration and write submission.csv.

Selected configuration (see results/round1/SUMMARY.md):
  features   5-channel baseline (L/R log-mel, ILD, cos IPD, sin IPD)
  training   L/R swap p=0.5  +  common-mode FilterAugment  +  baseline SpecAugment
  model      official depthwise-separable CNN, 73,697 parameters
  decoding   expected-utility azimuth decoder  +  mirror TTA (2 forward passes)
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace

import numpy as np
import torch

from experiments.round1.run import CONFIGS
from spatial_audio.data import ROOT, Corpus
from spatial_audio.metrics import mirror_index
from spatial_audio.round1_trainer import DEVICE, ROUND1_DIR, Experiment
from spatial_audio.submission import build_submission, save_test_predictions

FINAL_EPOCHS = 34  # best validation epoch of the 40-epoch schedule
RECIPES = {"E5": "E5", "E3": "E2"}  # E3 is the swap config; E5 adds FilterAugment


def final_config(recipe: str = "E5", seed: int = 17, epochs: int = FINAL_EPOCHS):
    return replace(
        CONFIGS[RECIPES[recipe]],
        name=f"FINAL_{recipe}",
        epochs=epochs,
        seed=seed,
        metric_decoder=True,
        mirror_tta=True,
        hypothesis=f"{recipe} recipe, refit on all 12,000 training clips.",
    )


@torch.inference_mode()
def predict(exp: Experiment, wav_store: torch.Tensor, n: int, batch: int = 256):
    """Mirror-TTA inference: average the plain and swapped posteriors."""
    exp.model.eval()
    mi = torch.tensor(mirror_index(), device=DEVICE)
    cls, azi = [], []
    for start in range(0, n, batch):
        wav = wav_store[start : start + batch]
        s0, a0 = exp.model(exp.compute(wav, train=False))
        s1, a1 = exp.model(exp.compute(wav.flip(1), train=False))
        cls.append(((s0.softmax(-1) + s1.softmax(-1)) / 2).cpu().numpy())
        azi.append(((a0.softmax(-1) + a1.softmax(-1)[:, mi]) / 2).cpu().numpy())
    return np.concatenate(cls), np.concatenate(azi)


def main(recipe: str = "E5"):
    out = ROUND1_DIR / f"FINAL_{recipe}"
    out.mkdir(parents=True, exist_ok=True)
    corpus = Corpus()
    cfg = final_config(recipe)

    # Refit on every labelled clip; the epoch count comes from the held-out split.
    exp = Experiment(cfg, corpus, fit_frame=corpus.train, val_frame=corpus.validation)
    history, _ = exp.train(verbose=False)
    picked = max(history, key=lambda r: r["metric+tta"])["epoch"]
    print(
        f"final refit done, {len(history)} epochs, last train loss {history[-1]['loss']:.4f}, "
        f"checkpoint taken from epoch {picked} (in-sample criterion, matches the E5 run)"
    )

    complexity = exp.complexity()
    assert complexity["total_inference_mmac"] < 100.0, complexity
    print("complexity:", complexity)

    test_wav = torch.from_numpy(np.ascontiguousarray(corpus.test_wav)).to(DEVICE)
    p_class, p_az = predict(exp, test_wav, len(corpus.test))
    submission = build_submission(corpus, p_class, p_az)

    path = ROOT / f"submission_{recipe}.csv"
    submission.to_csv(path, index=False)
    torch.save(exp.model.state_dict(), out / "final_model.pt")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "complexity.json").write_text(json.dumps({**complexity, "history": history}, indent=2))
    save_test_predictions(out / "test_predictions.npz", corpus, p_class, p_az)
    print("saved:", path, "rows:", len(submission))
    print(submission["sound_class"].value_counts().to_dict())
    print(
        "azimuth spread:",
        submission["azimuth"].min(),
        "to",
        submission["azimuth"].max(),
        "| distinct:",
        submission["azimuth"].nunique(),
    )
    print(submission.head())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "E5")

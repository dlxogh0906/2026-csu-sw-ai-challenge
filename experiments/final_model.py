"""Final model: train the selected configuration and write submission.csv.

Selected configuration (see experiments/SUMMARY.md):
  features   5-channel baseline (L/R log-mel, ILD, cos IPD, sin IPD)
  training   L/R swap p=0.5  +  common-mode FilterAugment  +  baseline SpecAugment
  model      official depthwise-separable CNN, 73,697 parameters
  decoding   expected-utility azimuth decoder  +  mirror TTA (2 forward passes)
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch

from experiments.run import CONFIGS
from experiments.spatial.data import Corpus, ROOT
from experiments.spatial.metrics import AZIMUTHS, SOUND_CLASSES, decode_expected_utility, mirror_index
from experiments.spatial.runner import DEVICE, EXP_DIR, Experiment

FINAL_EPOCHS = 34          # best validation epoch of the 40-epoch schedule
OUT = EXP_DIR / "FINAL"


RECIPES = {"E5": "E5", "E3": "E2"}      # E3 is the swap config; E5 adds FilterAugment


def final_config(recipe: str = "E5", seed: int = 17, epochs: int = FINAL_EPOCHS):
    return replace(CONFIGS[RECIPES[recipe]], name=f"FINAL_{recipe}", epochs=epochs, seed=seed,
                   metric_decoder=True, mirror_tta=True,
                   hypothesis=f"{recipe} recipe, refit on all 12,000 training clips.")


@torch.inference_mode()
def predict(exp: Experiment, wav_store: torch.Tensor, n: int, batch: int = 256):
    """Mirror-TTA inference: average the plain and swapped posteriors."""
    exp.model.eval()
    mi = torch.tensor(mirror_index(), device=DEVICE)
    cls, azi = [], []
    for start in range(0, n, batch):
        wav = wav_store[start:start + batch]
        s0, a0 = exp.model(exp.compute(wav, train=False))
        mask = torch.ones(len(wav), dtype=torch.bool, device=DEVICE)
        s1, a1 = exp.model(exp.compute(wav.flip(1), train=False))
        cls.append(((s0.softmax(-1) + s1.softmax(-1)) / 2).cpu().numpy())
        azi.append(((a0.softmax(-1) + a1.softmax(-1)[:, mi]) / 2).cpu().numpy())
    return np.concatenate(cls), np.concatenate(azi)


def main(recipe: str = "E5"):
    out = EXP_DIR / f"FINAL_{recipe}"
    out.mkdir(parents=True, exist_ok=True)
    corpus = Corpus()
    cfg = final_config(recipe)

    # Refit on every labelled clip; the epoch count comes from the held-out split.
    exp = Experiment(cfg, corpus, fit_frame=corpus.train, val_frame=corpus.validation)
    history, _ = exp.train(verbose=False)
    picked = max(history, key=lambda r: r["metric+tta"])["epoch"]
    print(f"final refit done, {len(history)} epochs, last train loss {history[-1]['loss']:.4f}, "
          f"checkpoint taken from epoch {picked} (in-sample criterion, matches the E5 run)")

    complexity = exp.complexity()
    assert complexity["total_inference_mmac"] < 100.0, complexity
    print("complexity:", complexity)

    test_wav = torch.from_numpy(np.ascontiguousarray(corpus.test_wav)).to(DEVICE)
    p_class, p_az = predict(exp, test_wav, len(corpus.test))
    submission = pd.DataFrame({
        "id": corpus.test["id"].astype(str).tolist(),
        "sound_class": [SOUND_CLASSES[i] for i in p_class.argmax(-1)],
        "azimuth": [AZIMUTHS[i] for i in decode_expected_utility(p_az)],
    })

    sample = corpus.sample
    assert submission.columns.tolist() == ["id", "sound_class", "azimuth"]
    assert submission["id"].tolist() == sample["id"].astype(str).tolist()
    assert submission["id"].is_unique and not submission.isna().any().any()
    assert len(submission) == len(corpus.test) == len(sample)
    assert set(submission["sound_class"]).issubset(SOUND_CLASSES)
    assert set(submission["azimuth"]).issubset(AZIMUTHS)

    path = ROOT / f"submission_{recipe}.csv"
    submission.to_csv(path, index=False)
    torch.save(exp.model.state_dict(), out / "final_model.pt")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "complexity.json").write_text(json.dumps(
        {**complexity, "history": history}, indent=2))
    np.savez_compressed(out / "test_predictions.npz",
                        id=corpus.test["id"].to_numpy().astype(str),
                        sound_prob=p_class, azimuth_prob=p_az)
    print("saved:", path, "rows:", len(submission))
    print(submission["sound_class"].value_counts().to_dict())
    print("azimuth spread:", submission["azimuth"].min(), "to", submission["azimuth"].max(),
          "| distinct:", submission["azimuth"].nunique())
    print(submission.head())


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else "E5")

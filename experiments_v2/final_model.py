"""Round-2 final model: refit the selected configuration and write a submission.

Inference follows the cost model the MMAC figure claims: the semantic branch is
invariant to an L/R swap, so it runs once per clip; only the spatial branch runs
twice for mirror TTA.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch

from experiments.spatial.data import Corpus, ROOT
from experiments.spatial.metrics import (AZIMUTHS, SOUND_CLASSES,
                                         decode_expected_utility, mirror_index)
from experiments.spatial import features as FT
from experiments.spatial.v2_train import DEVICE, V2_DIR, V2Experiment
from experiments_v2.run import CONFIGS

FINAL_EPOCHS = 34


@torch.inference_mode()
def predict(exp: V2Experiment, wav_store: torch.Tensor, n: int, batch: int = 256):
    """Class posterior from one semantic pass; azimuth from two spatial passes."""
    exp.model.eval()
    mi = torch.tensor(mirror_index(), device=DEVICE)
    dual = exp.cfg.dual_branch
    cls, azi = [], []
    for start in range(0, n, batch):
        wav = wav_store[start:start + batch]
        spatial, semantic = exp.batch_features(wav, train=False)
        sound, az_plain, _ = exp.model(spatial, semantic)
        spatial_swapped, _ = exp.batch_features(wav.flip(1), train=False)
        if dual:
            # Semantic input is unchanged by the swap, so it is not recomputed.
            sound_swap, az_swap, _ = exp.model(spatial_swapped, semantic)
        else:
            sound_swap, az_swap, _ = exp.model(spatial_swapped, None)
        cls.append(((sound.softmax(-1) + sound_swap.softmax(-1)) / 2).cpu().numpy())
        azi.append(((az_plain.softmax(-1) + az_swap.softmax(-1)[:, mi]) / 2).cpu().numpy())
    return np.concatenate(cls), np.concatenate(azi)


def main(recipe: str, epochs: int = FINAL_EPOCHS, tag: str = "round2"):
    corpus = Corpus()
    cfg = replace(CONFIGS[recipe], name=f"FINAL_{tag}", epochs=epochs,
                  hypothesis=f"{recipe} refit on all 12,000 labelled clips.")
    exp = V2Experiment(cfg, corpus, fit_frame=corpus.train, val_frame=corpus.validation)
    history, _ = exp.train(verbose=False)
    picked = max(history, key=lambda r: r[exp.primary_key()])["epoch"]
    print(f"refit done: {len(history)} epochs, last loss {history[-1]['loss']:.4f}, "
          f"checkpoint from epoch {picked}", flush=True)

    complexity = exp.complexity()
    assert complexity["total_inference_mmac"] < 100.0, complexity
    print("complexity:", json.dumps(complexity), flush=True)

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

    out = V2_DIR / f"FINAL_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"submission_{tag}.csv"
    submission.to_csv(path, index=False)
    torch.save(exp.model.state_dict(), out / "final_model.pt")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "complexity.json").write_text(json.dumps(
        {**complexity, "epochs": epochs, "history": history}, indent=2))
    np.savez_compressed(out / "test_predictions.npz",
                        id=corpus.test["id"].to_numpy().astype(str),
                        sound_prob=p_class, azimuth_prob=p_az)
    print("saved:", path, "rows:", len(submission), flush=True)
    print(submission["sound_class"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else FINAL_EPOCHS,
         sys.argv[3] if len(sys.argv) > 3 else "round2")

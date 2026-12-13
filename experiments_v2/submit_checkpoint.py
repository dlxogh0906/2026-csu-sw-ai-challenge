"""Write a submission from a saved experiment checkpoint, without retraining.

The checkpoint in experiments_v2/<name>/best_model.pt is the epoch that actually
scored the reported validation Joint on the held-out 2,400 clips, so the number in
metrics.json applies to exactly these weights. Trained on fit (9,600), not on all
12,000.

Usage: python -m experiments_v2.submit_checkpoint C1 c1_valbest
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from experiments.spatial.data import Corpus, ROOT
from experiments.spatial.metrics import (AZIMUTHS, SOUND_CLASSES,
                                         decode_expected_utility, mirror_index)
from experiments.spatial.v2_train import DEVICE, V2_DIR, V2Experiment
from experiments_v2.run import CONFIGS


@torch.inference_mode()
def predict(exp, wav_store, n, batch=256):
    exp.model.eval()
    mi = torch.tensor(mirror_index(), device=DEVICE)
    dual = exp.cfg.dual_branch
    cls, azi = [], []
    for start in range(0, n, batch):
        wav = wav_store[start:start + batch]
        spatial, semantic = exp.batch_features(wav, train=False)
        sound, az_plain, _ = exp.model(spatial, semantic)
        spatial_swapped, _ = exp.batch_features(wav.flip(1), train=False)
        # Semantic input is swap-invariant, so it is reused rather than recomputed.
        sound_swap, az_swap, _ = exp.model(spatial_swapped, semantic if dual else None)
        cls.append(((sound.softmax(-1) + sound_swap.softmax(-1)) / 2).cpu().numpy())
        azi.append(((az_plain.softmax(-1) + az_swap.softmax(-1)[:, mi]) / 2).cpu().numpy())
    return np.concatenate(cls), np.concatenate(azi)


def main(recipe: str, tag: str):
    corpus = Corpus()
    src = CONFIGS[recipe]
    run_dir = V2_DIR / src.name
    metrics = json.loads((run_dir / "metrics.json").read_text())
    val_joint = metrics["primary"]["joint"]

    # lambda_kd only affects training; drop it so no teacher needs loading.
    cfg = replace(src, name=f"CKPT_{tag}", lambda_kd=0.0, teacher_run="")
    exp = V2Experiment(cfg, corpus)
    state = torch.load(run_dir / "best_model.pt", map_location=DEVICE, weights_only=True)
    missing, unexpected = exp.model.load_state_dict(state, strict=False)
    assert not missing, f"missing keys: {missing[:5]}"
    print(f"loaded {src.name} best_model.pt "
          f"(unused keys in checkpoint: {len(unexpected)})", flush=True)

    complexity = exp.complexity()
    assert complexity["total_inference_mmac"] < 100.0, complexity

    # Re-score on the held-out 2,400 to confirm these weights reproduce the number.
    scored = exp.score(exp.evaluate())[exp.primary_key()]
    print(f"validation Joint from these weights: {scored['joint']:.4f} "
          f"(metrics.json reported {val_joint:.4f})", flush=True)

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

    path = ROOT / f"submission_{tag}.csv"
    submission.to_csv(path, index=False)
    out = V2_DIR / f"CKPT_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "test_predictions.npz",
                        id=corpus.test["id"].to_numpy().astype(str),
                        sound_prob=p_class, azimuth_prob=p_az)
    (out / "provenance.json").write_text(json.dumps(
        {"source_run": src.name, "trained_on": "fit 9600", "validation_joint": scored["joint"],
         "complexity": complexity}, indent=2))
    print(f"saved: {path} rows: {len(submission)} | MMAC "
          f"{complexity['total_inference_mmac']:.2f}", flush=True)
    print(submission["sound_class"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

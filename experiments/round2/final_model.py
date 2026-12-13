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
import torch

from experiments.round2.run import CONFIGS
from experiments.round2.submit_checkpoint import predict
from spatial_audio.data import ROOT, Corpus
from spatial_audio.round2_trainer import DEVICE, ROUND2_DIR, V2Experiment
from spatial_audio.submission import build_submission, save_test_predictions

FINAL_EPOCHS = 34


def main(recipe: str, epochs: int = FINAL_EPOCHS, tag: str = "round2"):
    corpus = Corpus()
    cfg = replace(
        CONFIGS[recipe],
        name=f"FINAL_{tag}",
        epochs=epochs,
        hypothesis=f"{recipe} refit on all 12,000 labelled clips.",
    )
    exp = V2Experiment(cfg, corpus, fit_frame=corpus.train, val_frame=corpus.validation)
    history, _ = exp.train(verbose=False)
    picked = max(history, key=lambda r: r[exp.primary_key()])["epoch"]
    print(
        f"refit done: {len(history)} epochs, last loss {history[-1]['loss']:.4f}, "
        f"checkpoint from epoch {picked}",
        flush=True,
    )

    complexity = exp.complexity()
    assert complexity["total_inference_mmac"] < 100.0, complexity
    print("complexity:", json.dumps(complexity), flush=True)

    test_wav = torch.from_numpy(np.ascontiguousarray(corpus.test_wav)).to(DEVICE)
    p_class, p_az = predict(exp, test_wav, len(corpus.test))
    submission = build_submission(corpus, p_class, p_az)

    out = ROUND2_DIR / f"FINAL_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    path = ROOT / f"submission_{tag}.csv"
    submission.to_csv(path, index=False)
    torch.save(exp.model.state_dict(), out / "final_model.pt")
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (out / "complexity.json").write_text(
        json.dumps({**complexity, "epochs": epochs, "history": history}, indent=2)
    )
    save_test_predictions(out / "test_predictions.npz", corpus, p_class, p_az)
    print("saved:", path, "rows:", len(submission), flush=True)
    print(submission["sound_class"].value_counts().to_dict())


if __name__ == "__main__":
    main(
        sys.argv[1],
        int(sys.argv[2]) if len(sys.argv) > 2 else FINAL_EPOCHS,
        sys.argv[3] if len(sys.argv) > 3 else "round2",
    )

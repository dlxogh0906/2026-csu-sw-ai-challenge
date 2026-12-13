"""Multi-seed check for the final candidates. The validation split stays frozen."""

from __future__ import annotations

import json
from dataclasses import replace

from experiments.round1.run import CONFIGS
from spatial_audio.data import Corpus
from spatial_audio.round1_trainer import ROUND1_DIR, run

CANDIDATES = {"E3": CONFIGS["E2"], "E5": CONFIGS["E5"]}
SEEDS = (42, 2026)

if __name__ == "__main__":
    corpus = Corpus()
    table = {}
    for label, base in CANDIDATES.items():
        # E3 is E2's weights read out with the mirror-TTA decoder.
        cfg0 = replace(base, metric_decoder=True, mirror_tta=True)
        for seed in SEEDS:
            cfg = replace(cfg0, name=f"{cfg0.name}_seed{seed}", seed=seed)
            p = run(cfg, corpus, verbose=False)
            table.setdefault(label, {})[seed] = p["metrics"]["metric+tta"]["joint"]
            print(f"{label} seed={seed} joint={table[label][seed]:.4f}", flush=True)
    # seed 17 comes from the runs already on disk
    for label, name in (("E3", "E3_mirror_tta"), ("E5", "E5_filteraugment")):
        d = json.loads((ROUND1_DIR / name / "metrics.json").read_text())
        table[label][17] = d["metrics"]["metric+tta"]["joint"]
    (ROUND1_DIR / "multiseed.json").write_text(json.dumps(table, indent=2))
    print(json.dumps(table, indent=2))

"""Post-ablation checks: pseudo-OOD stress test and multi-seed stability.

Usage: python -m experiments.round2.followup ood BASE E10a  |  seeds E10a E8a
"""

from __future__ import annotations

import json
import sys

from experiments.round2.prepare import build_groups
from experiments.round2.report import multiseed, ood_folds
from experiments.round2.run import CONFIGS
from spatial_audio.data import Corpus
from spatial_audio.round2_trainer import ROUND2_DIR


def merge(path, new):
    data = json.loads(path.read_text()) if path.is_file() else {}
    data.update(new)
    path.write_text(json.dumps(data, indent=2))
    return data


def main(argv):
    mode, names = argv[0], argv[1:]
    corpus = Corpus()
    if mode == "ood":
        labels = build_groups(corpus)
        out = {}
        for n in names:
            cfg = CONFIGS[n]
            print(f"OOD {cfg.name}", flush=True)
            out[cfg.name] = ood_folds(cfg, corpus, labels)
            print(
                f"  mean {out[cfg.name]['mean']:.4f} worst {out[cfg.name]['worst']:.4f}", flush=True
            )
        merge(ROUND2_DIR / "ood_v2.json", out)
    elif mode == "seeds":
        out = {}
        for n in names:
            cfg = CONFIGS[n]
            print(f"seeds {cfg.name}", flush=True)
            out[cfg.name] = multiseed(cfg, corpus)
            print(f"  mean {out[cfg.name]['mean']:.4f} std {out[cfg.name]['std']:.4f}", flush=True)
        merge(ROUND2_DIR / "multiseed_v2.json", out)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])

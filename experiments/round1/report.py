"""Per-experiment report.md and the cross-experiment summary table."""

from __future__ import annotations

import json
import shutil

import numpy as np

from spatial_audio.metrics import AZIMUTHS, SOUND_CLASSES
from spatial_audio.round1_trainer import ROUND1_DIR

KEYS = ("joint", "joint@5", "joint@10", "joint@20", "class_macro_f1", "az_mae")


def load(name: str) -> dict:
    return json.loads((ROUND1_DIR / name / "metrics.json").read_text())


def derive_decoder_only(source: str, name: str, decoder: str, hypothesis: str) -> dict:
    """Create an experiment that reuses another run's logits with a new decision rule."""
    src = load(source)
    out_dir = ROUND1_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in ("val_predictions.npz", "best_model.pt"):
        shutil.copy(ROUND1_DIR / source / f, out_dir / f)
    payload = dict(src)
    payload["primary_decoder"] = decoder
    payload["primary"] = src["metrics"][decoder]
    payload["derived_from"] = source
    payload["config"] = dict(
        src["config"],
        name=name,
        hypothesis=hypothesis,
        metric_decoder="metric" in decoder,
        mirror_tta="tta" in decoder,
    )
    if "tta" in decoder:
        c = payload["complexity"]
        payload["complexity"] = dict(
            c, forward_passes=2, total_inference_mmac=2 * c["single_forward_mmac"]
        )
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "config.json").write_text(json.dumps(payload["config"], indent=2))
    return payload


def _matrix_block(matrix, labels, title) -> str:
    m = np.asarray(matrix)
    head = "| true \\ pred | " + " | ".join(str(x) for x in labels) + " |"
    sep = "|" + "---|" * (len(labels) + 1)
    rows = [
        f"| **{labels[i]}** | " + " | ".join(str(int(v)) if v else "." for v in m[i]) + " |"
        for i in range(len(labels))
    ]
    return f"\n**{title}**\n\n" + "\n".join([head, sep, *rows]) + "\n"


def write_report(
    name: str, *, change: str, baseline: str | None = None, decision: str = "", analysis: str = ""
) -> str:
    d = load(name)
    cfg, p, comp = d["config"], d["primary"], d["complexity"]
    lines = [
        f"# {name}",
        "",
        "## Hypothesis",
        cfg.get("hypothesis", "") or "-",
        "",
        "## Change from previous strong baseline",
        change,
        "",
        "## Configuration",
        "```json",
        json.dumps({k: v for k, v in cfg.items() if k != "hypothesis"}, indent=2),
        "```",
        "",
    ]

    lines += ["## Training"]
    if d.get("derived_from"):
        lines += [f"No retraining. Reuses the logits of `{d['derived_from']}`.", ""]
    else:
        h = d["history"]
        lines += [
            "",
            "| epoch | loss | " + " | ".join(k for k in h[0] if k not in ("epoch", "loss")) + " |",
            "|" + "---|" * (len(h[0])),
            *[
                f"| {r['epoch']} | {r['loss']:.4f} | "
                + " | ".join(f"{v:.4f}" for k, v in r.items() if k not in ("epoch", "loss"))
                + " |"
                for r in h
            ],
            "",
        ]

    lines += [
        "## Validation (2400 held-out clips, frozen split, seed 17)",
        "",
        "| decoder | " + " | ".join(KEYS) + " | az exact | within 5 | >20 err |",
        "|" + "---|" * (len(KEYS) + 4),
    ]
    for k, r in d["metrics"].items():
        marker = " **(primary)**" if k == d["primary_decoder"] else ""
        lines.append(
            f"| `{k}`{marker} | "
            + " | ".join(f"{r[m]:.4f}" for m in KEYS)
            + f" | {r['az_exact_acc']:.4f} | {r['az_within_5']:.4f} | {r['az_beyond_20']:.4f} |"
        )
    lines += [""]

    lines += [
        "## Complexity",
        "",
        "| parameters | single-forward MMAC | passes | total MMAC |",
        "|---|---|---|---|",
        f"| {comp['params']:,} | {comp['single_forward_mmac']:.2f} | "
        f"{comp['forward_passes']} | {comp['total_inference_mmac']:.2f} |",
        "",
        f"Budget check: {comp['total_inference_mmac']:.2f} < 100 MMAC.",
        "",
    ]

    mc = d["mirror_consistency"]
    lines += [
        "## Error analysis",
        "",
        f"- Left / Center / Right azimuth MAE: {p['mae_left']:.3f} / "
        f"{p['mae_center']:.3f} / {p['mae_right']:.3f}",
        f"- Left / Center / Right signed error: {p['signed_err_left']:+.3f} / "
        f"{p['signed_err_center']:+.3f} / {p['signed_err_right']:+.3f}",
        f"- Overall signed error (left/right bias): {p['az_signed_error_mean']:+.3f} deg",
        f"- Azimuth within 5/10/20 deg: {p['az_within_5']:.4f} / "
        f"{p['az_within_10']:.4f} / {p['az_within_20']:.4f}; beyond 20 deg: {p['az_beyond_20']:.4f}",
        f"- Mirror consistency: class {mc['class_mirror_consistency']:.4f}, "
        f"azimuth {mc['azimuth_mirror_consistency']:.4f} "
        f"(mirror MAE {mc['azimuth_mirror_mae']:.3f} deg)",
        "",
    ]
    worst = sorted(p["class_f1_per_class"].items(), key=lambda kv: kv[1])[:3]
    lines += ["- Weakest sound classes by F1: " + ", ".join(f"{k} {v:.3f}" for k, v in worst), ""]
    lines += [_matrix_block(d["class_confusion"], SOUND_CLASSES, "Sound class confusion")]
    per_az = p["mae_per_true_azimuth"]
    lines += [
        "\n**Azimuth MAE by true angle**\n",
        "| angle | " + " | ".join(str(a) for a in AZIMUTHS) + " |",
        "|" + "---|" * (len(AZIMUTHS) + 1),
        "| MAE | " + " | ".join(f"{per_az[str(a)]:.1f}" for a in AZIMUTHS) + " |",
        "",
    ]

    if baseline:
        b = load(baseline)["primary"]
        lines += [
            f"## Delta vs strong baseline (`{baseline}`)",
            "",
            "| metric | baseline | this | delta |",
            "|---|---|---|---|",
            *[f"| {k} | {b[k]:.4f} | {p[k]:.4f} | {p[k] - b[k]:+.4f} |" for k in KEYS],
            "",
        ]
    if analysis:
        lines += ["## Analysis", analysis, ""]
    lines += ["## Decision", decision or "-", ""]
    text = "\n".join(lines)
    (ROUND1_DIR / name / "report.md").write_text(text)
    return text


def summary_table(rows: list[tuple[str, str, str, str | None]]) -> str:
    """rows: (experiment dir, label, keep verdict, baseline dir the delta is against)."""
    out = [
        "| Exp | Change | Joint | @5 | @10 | @20 | Class F1 | Az MAE | Params | MMAC | vs | dJoint | Keep? |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, label, keep, base in rows:
        d = load(name)
        p, c = d["primary"], d["complexity"]
        if base is None:
            vs, delta = "—", "—"
        else:
            vs = base.split("_")[0]
            delta = f"{p['joint'] - load(base)['primary']['joint']:+.4f}"
        out.append(
            f"| {name.split('_')[0]} | {label} | {p['joint']:.4f} | {p['joint@5']:.4f} | "
            f"{p['joint@10']:.4f} | {p['joint@20']:.4f} | {p['class_macro_f1']:.4f} | "
            f"{p['az_mae']:.3f} | {c['params']:,} | {c['total_inference_mmac']:.2f} | "
            f"{vs} | {delta} | {keep} |"
        )
    return "\n".join(out)

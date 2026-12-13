"""Round-2 reports, summary table, OOD stress test and multi-seed checks."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import torch

from spatial_audio.data import Corpus
from spatial_audio.round2_trainer import DEVICE, ROUND2_DIR, ClassSpecialist, V2Config, V2Experiment

KEYS = ("joint", "joint@5", "joint@10", "joint@20", "class_macro_f1", "az_mae")


def load(name: str) -> dict:
    return json.loads((ROUND2_DIR / name / "metrics.json").read_text())


def ood_folds(cfg: V2Config, corpus: Corpus, labels: np.ndarray, k: int = 3) -> dict:
    """Hold out one nuisance cluster at a time; report mean and worst group.

    A distillation teacher trained on the full split would already have seen the
    held-out cluster, which would make the number optimistic, so configs using KD
    get a fold-specific teacher trained only on that fold's training clusters.
    """
    frame = corpus.train
    folds = []
    for c in range(k):
        fit = frame[labels != c].reset_index(drop=True)
        val = frame[labels == c].reset_index(drop=True)
        groups = labels if cfg.use_groupdro else None
        fold_cfg = replace(cfg, name=f"ood_{cfg.name}_f{c}")
        if cfg.lambda_kd > 0:
            teacher_name = f"ood_teacher_{cfg.name}_f{c}"
            t_cfg = replace(
                cfg,
                name=teacher_name,
                class_only=True,
                lambda_kd=0.0,
                teacher_run="",
                mirror_tta=False,
                semantic_backbone=cfg.teacher_backbone,
                semantic_width=cfg.teacher_width,
            )
            t_exp = V2Experiment(t_cfg, corpus, fit, val)
            t_exp.model = ClassSpecialist(cfg.teacher_width, backbone=cfg.teacher_backbone).to(
                DEVICE
            )
            _, t_score = t_exp.train(verbose=False)
            out = ROUND2_DIR / teacher_name
            out.mkdir(parents=True, exist_ok=True)
            torch.save(t_exp.model.state_dict(), out / "teacher.pt")
            print(f"  fold {c} teacher class F1 {t_score:.4f}", flush=True)
            del t_exp.train_wav
            torch.cuda.empty_cache()
            fold_cfg = replace(fold_cfg, teacher_run=teacher_name)
        exp = V2Experiment(fold_cfg, corpus, fit, val, group_labels=groups)
        exp.train(verbose=False)
        scored = exp.score(exp.evaluate(), *corpus.labels(val))
        folds.append(scored[exp.primary_key()]["joint"])
        print(f"  {cfg.name} fold {c}: {folds[-1]:.4f}", flush=True)
        del exp.train_wav
        torch.cuda.empty_cache()
    return {"folds": folds, "mean": float(np.mean(folds)), "worst": float(np.min(folds))}


def multiseed(cfg: V2Config, corpus: Corpus, seeds=(42, 2026)) -> dict:
    out = {cfg.seed: load(cfg.name)["primary"]["joint"]}
    for seed in seeds:
        exp = V2Experiment(replace(cfg, name=f"{cfg.name}_seed{seed}", seed=seed), corpus)
        _, best = exp.train(verbose=False)
        out[seed] = best
        print(f"  {cfg.name} seed {seed}: {best:.4f}", flush=True)
        del exp.train_wav
        torch.cuda.empty_cache()
    values = np.array(list(out.values()))
    return {
        "seeds": {str(k): float(v) for k, v in out.items()},
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
    }


def write_report(
    name: str,
    *,
    change: str,
    baseline: str = "BASE_strong",
    analysis: str = "",
    decision: str = "",
    extra: dict | None = None,
) -> str:
    d = load(name)
    cfg, p, c = d["config"], d["primary"], d["complexity"]
    lines = [
        f"# {name}",
        "",
        "## Hypothesis",
        cfg.get("hypothesis") or "-",
        "",
        "## Implementation",
        change,
        "",
        "## Configuration",
        "```json",
        json.dumps(
            {k: v for k, v in cfg.items() if k != "hypothesis" and v not in (False, 0, 0.0, "")},
            indent=2,
        ),
        "```",
        "",
        "## Validation",
        "",
        "| decoder | " + " | ".join(KEYS) + " | az exact |",
        "|" + "---|" * (len(KEYS) + 2),
    ]
    for k, r in d["metrics"].items():
        mark = " **(primary)**" if k == d["primary_decoder"] else ""
        lines.append(
            f"| `{k}`{mark} | "
            + " | ".join(f"{r[m]:.4f}" for m in KEYS)
            + f" | {r['az_exact_acc']:.4f} |"
        )
    lines += [
        "",
        "## Complexity",
        "",
        "| parameters | semantic MMAC | spatial MMAC | passes | total MMAC |",
        "|---|---|---|---|---|",
        f"| {c['params']:,} | {c['semantic_mmac']:.2f} | {c['spatial_mmac']:.2f} | "
        f"{c['forward_passes']} | {c['total_inference_mmac']:.2f} |",
        "",
    ]

    it = d["interaction"]
    lines += [
        "## Class / azimuth interaction",
        "",
        "| class | azimuth (within 5 deg) | share |",
        "|---|---|---|",
        f"| correct | correct | {it['class_ok_az_ok']:.4f} |",
        f"| correct | wrong | {it['class_ok_az_bad']:.4f} |",
        f"| wrong | correct | {it['class_bad_az_ok']:.4f} |",
        f"| wrong | wrong | {it['class_bad_az_bad']:.4f} |",
        "",
    ]

    lines += [
        "## Per-class results",
        "",
        "| class | precision | recall | F1 | support | predicted |",
        "|---|---|---|---|---|---|",
    ]
    for row in sorted(d["class_report"], key=lambda r: r["f1"]):
        lines.append(
            f"| {row['class']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['support']} | {row['predicted']} |"
        )
    lines += [
        "",
        f"Mean confidence {d['mean_confidence']:.4f}, mean entropy {d['mean_entropy']:.4f}.",
        "",
    ]

    if any("grad_cosine" in h for h in d["history"]):
        cos = [h["grad_cosine"] for h in d["history"] if "grad_cosine" in h]
        conf = [h["conflict_ratio"] for h in d["history"] if "conflict_ratio" in h]
        lines += [
            "## Gradient conflict",
            "",
            f"- Mean cosine over training: {np.mean(cos):+.4f} "
            f"(first epoch {cos[0]:+.4f}, last {cos[-1]:+.4f})",
            f"- Fraction of steps with cosine < 0: {np.mean(conf):.3f}",
            "",
        ]

    if extra:
        lines += ["## Additional validation", "", "```json", json.dumps(extra, indent=2), "```", ""]

    if baseline and baseline != name:
        b = load(baseline)["primary"]
        lines += [
            f"## Delta vs `{baseline}`",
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
    (ROUND2_DIR / name / "report.md").write_text(text)
    return text


def summary_table(rows) -> str:
    out = [
        "| Exp | Method | Joint | @5 | @10 | @20 | Class F1 | Az MAE | OOD Joint | MMAC | dJoint | Decision |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    base = load("BASE_strong")["primary"]["joint"]
    ood = {}
    path = ROUND2_DIR / "ood_v2.json"
    if path.is_file():
        ood = json.loads(path.read_text())
    for tag, name, label, decision in rows:
        d = load(name)
        p, c = d["primary"], d["complexity"]
        o = f"{ood[name]['mean']:.4f}" if name in ood else "—"
        delta = "—" if name == "BASE_strong" else f"{p['joint'] - base:+.4f}"
        out.append(
            f"| {tag} | {label} | {p['joint']:.4f} | {p['joint@5']:.4f} | "
            f"{p['joint@10']:.4f} | {p['joint@20']:.4f} | {p['class_macro_f1']:.4f} | "
            f"{p['az_mae']:.3f} | {o} | {c['total_inference_mmac']:.2f} | "
            f"{delta} | {decision} |"
        )
    return "\n".join(out)

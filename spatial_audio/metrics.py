"""Competition metric, metric-aware decoder, and error analysis.

`joint_macro_f1` is a line-by-line port of the official baseline notebook so
that E0 numbers stay comparable with the published reference run.
"""

from __future__ import annotations

import numpy as np

SOUND_CLASSES = (
    "speech",
    "dog_bark",
    "alarm",
    "knock",
    "footsteps",
    "running_water",
    "engine",
    "typing",
)
AZIMUTHS = (
    -80,
    -65,
    -55,
    -45,
    -40,
    -35,
    -30,
    -25,
    -20,
    -15,
    -10,
    -5,
    0,
    5,
    10,
    15,
    20,
    25,
    30,
    35,
    40,
    45,
    55,
    65,
    80,
)
TOLERANCES = (5.0, 10.0, 20.0)


def utility(d: float) -> float:
    """Per-tolerance credit for an absolute angle error of ``d`` degrees."""
    if d <= 5:
        return 1.0
    if d <= 10:
        return 2.0 / 3.0
    if d <= 20:
        return 1.0 / 3.0
    return 0.0


def utility_matrix(azimuths=AZIMUTHS) -> np.ndarray:
    """``U[i, j]`` = credit for predicting ``azimuths[i]`` when truth is ``azimuths[j]``.

    Plain absolute difference, never a circular distance: -80 and +80 are 160
    degrees apart in this competition.
    """
    a = np.asarray(azimuths, dtype=np.float64)
    return np.vectorize(utility)(np.abs(a[:, None] - a[None, :]))


def mirror_index(azimuths=AZIMUTHS) -> np.ndarray:
    """Index permutation implementing ``theta -> -theta``."""
    lookup = {int(a): i for i, a in enumerate(azimuths)}
    return np.array([lookup[-int(a)] for a in azimuths], dtype=np.int64)


def joint_macro_f1(true_class, true_azimuth, pred_class, pred_azimuth):
    """Official Joint Macro-F1: mean over tolerances of the macro-F1 of joint TPs."""
    true_class = np.asarray(true_class)
    pred_class = np.asarray(pred_class)
    true_azimuth = np.asarray(true_azimuth, dtype=float)
    pred_azimuth = np.asarray(pred_azimuth, dtype=float)
    per_tolerance = []
    for tolerance in TOLERANCES:
        matched = (true_class == pred_class) & (np.abs(true_azimuth - pred_azimuth) <= tolerance)
        class_scores = []
        for label in SOUND_CLASSES:
            true_positive = int(np.sum(matched & (true_class == label)))
            false_negative = int(np.sum(true_class == label)) - true_positive
            false_positive = int(np.sum(pred_class == label)) - true_positive
            denominator = 2 * true_positive + false_positive + false_negative
            class_scores.append(2 * true_positive / denominator if denominator else 0.0)
        per_tolerance.append(float(np.mean(class_scores)))
    return float(np.mean(per_tolerance)), per_tolerance


def decode_argmax(azimuth_prob: np.ndarray) -> np.ndarray:
    return azimuth_prob.argmax(-1)


def decode_expected_utility(azimuth_prob: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
    """Pick the angle maximising expected metric credit under the posterior."""
    if U is None:
        U = utility_matrix()
    scores = azimuth_prob @ U.T
    # The utility is a step function, so several candidates often tie exactly.
    # Breaking ties by posterior mass avoids a systematic pull toward index 0
    # (which is -80 degrees and would show up as a left bias).
    return (scores + 1e-9 * azimuth_prob).argmax(-1)


def class_f1_scores(true_idx, pred_idx) -> list[float]:
    """F1 of every sound class, in SOUND_CLASSES order."""
    scores = []
    for c in range(len(SOUND_CLASSES)):
        tp = int(np.sum((pred_idx == c) & (true_idx == c)))
        fp = int(np.sum((pred_idx == c) & (true_idx != c)))
        fn = int(np.sum((pred_idx != c) & (true_idx == c)))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return scores


def full_metrics(true_class_idx, true_az_idx, pred_class_idx, pred_az_idx):
    """Every quantity the experiment protocol requires, as a plain dict."""
    tc = np.asarray(true_class_idx)
    ta = np.asarray(true_az_idx)
    pc = np.asarray(pred_class_idx)
    pa = np.asarray(pred_az_idx)
    az = np.asarray(AZIMUTHS, dtype=float)
    true_angle, pred_angle = az[ta], az[pa]

    joint, per_tol = joint_macro_f1(
        [SOUND_CLASSES[i] for i in tc],
        true_angle,
        [SOUND_CLASSES[i] for i in pc],
        pred_angle,
    )
    abs_err = np.abs(pred_angle - true_angle)
    signed_err = pred_angle - true_angle

    class_f1 = class_f1_scores(tc, pc)

    out = {
        "joint": joint,
        "joint@5": per_tol[0],
        "joint@10": per_tol[1],
        "joint@20": per_tol[2],
        "class_acc": float(np.mean(pc == tc)),
        "class_macro_f1": float(np.mean(class_f1)),
        "class_f1_per_class": {SOUND_CLASSES[i]: class_f1[i] for i in range(len(SOUND_CLASSES))},
        "az_exact_acc": float(np.mean(pa == ta)),
        "az_mae": float(np.mean(abs_err)),
        "az_median_ae": float(np.median(abs_err)),
        "az_within_5": float(np.mean(abs_err <= 5)),
        "az_within_10": float(np.mean(abs_err <= 10)),
        "az_within_20": float(np.mean(abs_err <= 20)),
        "az_beyond_20": float(np.mean(abs_err > 20)),
        "az_signed_error_mean": float(np.mean(signed_err)),
    }

    # Left / Center / Right breakdown probes left-right asymmetry.
    for name, mask in (
        ("left", true_angle < -10),
        ("center", np.abs(true_angle) <= 10),
        ("right", true_angle > 10),
    ):
        if mask.any():
            out[f"mae_{name}"] = float(np.mean(abs_err[mask]))
            out[f"signed_err_{name}"] = float(np.mean(signed_err[mask]))
            out[f"class_acc_{name}"] = float(np.mean(pc[mask] == tc[mask]))
    out["mae_per_true_azimuth"] = {
        str(int(a)): float(np.mean(abs_err[ta == i])) if np.any(ta == i) else None
        for i, a in enumerate(AZIMUTHS)
    }
    return out


def confusion(true_idx, pred_idx, n):
    m = np.zeros((n, n), dtype=np.int64)
    np.add.at(m, (np.asarray(true_idx), np.asarray(pred_idx)), 1)
    return m

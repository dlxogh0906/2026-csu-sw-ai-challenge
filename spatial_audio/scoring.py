"""Decoding and scoring shared by the round-1 and round-2 trainers."""

from __future__ import annotations

import torch

from .metrics import (
    decode_argmax,
    decode_expected_utility,
    full_metrics,
    mirror_index,
    utility_matrix,
)


def softmax(logits):
    return torch.softmax(torch.from_numpy(logits), dim=-1).numpy()


class ScoringMixin:
    """Expects ``cfg``, ``val_class`` and ``val_az`` on the host class."""

    def primary_key(self) -> str:
        """Name of the decoder x TTA combination this configuration is judged by."""
        return ("metric" if self.cfg.metric_decoder else "argmax") + (
            "+tta" if self.cfg.mirror_tta else ""
        )

    def posteriors(self, logits, *, tta: bool):
        """Softmax posteriors, optionally averaged with the mirrored pass."""
        p_class, p_az = softmax(logits["sound"]), softmax(logits["az"])
        if not tta:
            return p_class, p_az
        p_class = (p_class + softmax(logits["sound_swap"])) / 2
        p_az = (p_az + softmax(logits["az_swap"])[:, mirror_index()]) / 2
        return p_class, p_az

    def score(self, logits, true_class=None, true_az=None) -> dict:
        """Metrics under every decoder x TTA combination, for clean attribution."""
        true_class = self.val_class if true_class is None else true_class
        true_az = self.val_az if true_az is None else true_az
        utility = utility_matrix()
        results = {}
        for tta in (False, True):
            p_class, p_az = self.posteriors(logits, tta=tta)
            pred_class = p_class.argmax(-1)
            suffix = "+tta" if tta else ""
            results["argmax" + suffix] = full_metrics(
                true_class, true_az, pred_class, decode_argmax(p_az)
            )
            results["metric" + suffix] = full_metrics(
                true_class, true_az, pred_class, decode_expected_utility(p_az, utility)
            )
        return results

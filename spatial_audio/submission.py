"""Build and save test-set submissions. Shared by every final-model script."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import Corpus
from .metrics import AZIMUTHS, SOUND_CLASSES, decode_expected_utility


def build_submission(corpus: Corpus, p_class: np.ndarray, p_az: np.ndarray) -> pd.DataFrame:
    """Decode posteriors into the competition format and check it against the sample."""
    submission = pd.DataFrame(
        {
            "id": corpus.test["id"].astype(str).tolist(),
            "sound_class": [SOUND_CLASSES[i] for i in p_class.argmax(-1)],
            "azimuth": [AZIMUTHS[i] for i in decode_expected_utility(p_az)],
        }
    )
    assert submission["id"].tolist() == corpus.sample["id"].astype(str).tolist()
    assert submission["id"].is_unique and not submission.isna().any().any()
    return submission


def save_test_predictions(path: Path, corpus: Corpus, p_class: np.ndarray, p_az: np.ndarray):
    np.savez_compressed(
        path, id=corpus.test["id"].to_numpy().astype(str), sound_prob=p_class, azimuth_prob=p_az
    )

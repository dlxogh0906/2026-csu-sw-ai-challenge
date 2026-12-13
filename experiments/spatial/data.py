"""Waveform cache and the frozen train/validation split.

`stratified_split` is copied verbatim from the baseline notebook so every
experiment scores on exactly the same 2400 clips.
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .metrics import AZIMUTHS, SOUND_CLASSES

SEED = 17
CLIP_SAMPLES = 32000


def project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "train.csv").is_file():
            return parent
    raise FileNotFoundError("train.csv not found above " + str(here))


ROOT = project_root()


def stratified_split(frame: pd.DataFrame, seed: int = SEED):
    """Verbatim from the baseline: 20% held out per (sound_class, azimuth) cell."""
    rng = np.random.default_rng(seed)
    fit_indices, validation_indices = [], []
    for _, indices in frame.groupby(["sound_class", "azimuth"], sort=True).groups.items():
        indices = np.asarray(list(indices), dtype=np.int64)
        rng.shuffle(indices)
        validation_count = max(1, int(round(0.20 * len(indices))))
        validation_indices.extend(indices[:validation_count])
        fit_indices.extend(indices[validation_count:])
    fit = frame.loc[fit_indices].sort_values("id").reset_index(drop=True)
    validation = frame.loc[validation_indices].sort_values("id").reset_index(drop=True)
    assert set(fit["id"]).isdisjoint(validation["id"])
    return fit, validation


def _read_wav_int16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 2 and w.getframerate() == 16000 and w.getsampwidth() == 2
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2).T.copy()


def build_cache(split: str, filenames, cache_dir: Path) -> np.ndarray:
    """Decode every clip once into an int16 memmap of shape [N, 2, 32000]."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{split}_waveforms.npy"
    if path.is_file():
        store = np.load(path, mmap_mode="r")
        if store.shape == (len(filenames), 2, CLIP_SAMPLES):
            return store
    store = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.int16, shape=(len(filenames), 2, CLIP_SAMPLES))
    audio_dir = ROOT / f"{split}_audio"
    for i, name in enumerate(filenames):
        arr = _read_wav_int16(audio_dir / name)
        assert arr.shape == (2, CLIP_SAMPLES), f"{name}: {arr.shape}"
        store[i] = arr
        if (i + 1) % 2000 == 0:
            print(f"  cached {split} {i + 1}/{len(filenames)}", flush=True)
    store.flush()
    return np.load(path, mmap_mode="r")


class Corpus:
    """Frames, labels, and cached waveforms for the whole competition dataset."""

    def __init__(self, cache_dir: Path | None = None):
        self.train = pd.read_csv(ROOT / "train.csv")
        self.test = pd.read_csv(ROOT / "test.csv")
        self.sample = pd.read_csv(ROOT / "sample_submission.csv")
        self.fit, self.validation = stratified_split(self.train)
        cache_dir = cache_dir or (ROOT / "artifacts" / "cache")
        self.train_wav = build_cache("train", self.train["filename"], cache_dir)
        self.test_wav = build_cache("test", self.test["filename"], cache_dir)
        self._row_of_id = {i: r for r, i in enumerate(self.train["id"])}
        self.class_to_index = {c: i for i, c in enumerate(SOUND_CLASSES)}
        self.azimuth_to_index = {a: i for i, a in enumerate(AZIMUTHS)}

    def rows(self, frame: pd.DataFrame) -> np.ndarray:
        return np.array([self._row_of_id[i] for i in frame["id"]], dtype=np.int64)

    def labels(self, frame: pd.DataFrame):
        c = np.array([self.class_to_index[s] for s in frame["sound_class"]], dtype=np.int64)
        a = np.array([self.azimuth_to_index[int(x)] for x in frame["azimuth"]], dtype=np.int64)
        return c, a


class WaveformDataset(torch.utils.data.Dataset):
    """Serves int16 waveforms; features are computed on the GPU by the trainer."""

    def __init__(self, store, rows, class_idx=None, az_idx=None):
        self.store, self.rows = store, rows
        self.class_idx, self.az_idx = class_idx, az_idx

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        wav = torch.from_numpy(np.asarray(self.store[self.rows[i]], dtype=np.int16))
        if self.class_idx is None:
            return wav, i
        return wav, self.class_idx[i], self.az_idx[i]


def to_float(wav_int16: torch.Tensor) -> torch.Tensor:
    """Match the baseline's PCM scaling exactly."""
    return wav_int16.to(torch.float32) / 32768.0

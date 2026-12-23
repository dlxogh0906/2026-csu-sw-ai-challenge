"""Run the released round-2 weights. No training data, teacher or retraining needed.

Usage:
    python -m experiments.round2.predict clip1.wav clip2.wav   # print predictions
    python -m experiments.round2.predict --submission out.csv  # full test set
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from spatial_audio import features as FT
from spatial_audio.data import CLIP_SAMPLES, ROOT, _read_wav_int16, to_float
from spatial_audio.dual_branch import DualBranchNet, semantic_features
from spatial_audio.metrics import AZIMUTHS, SOUND_CLASSES, decode_expected_utility, mirror_index

WEIGHTS = ROOT / "weights" / "round2_c1.pt"


def load_model(path: Path = WEIGHTS, device: str = "cpu") -> DualBranchNet:
    """The C1 architecture with the weights behind the Public 0.72191 submission."""
    model = DualBranchNet(
        semantic_backbone="convnext",
        semantic_width=0.32,
        num_classes=len(SOUND_CLASSES),
        num_azimuths=len(AZIMUTHS),
        dropout=0.15,
        late_fusion=False,
        use_eca=False,
        supcon_dim=0,
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def read_clip(path: Path) -> np.ndarray:
    wav = _read_wav_int16(path)
    if wav.shape != (2, CLIP_SAMPLES):
        raise ValueError(f"{path}: expected 2 s of 16 kHz stereo, got shape {wav.shape}")
    return wav


@torch.inference_mode()
def predict(paths, device: str, batch: int = 256) -> pd.DataFrame:
    """Mirror TTA on the spatial branch, then the expected-utility azimuth decoder."""
    model = load_model(device=device)
    extractor = FT.SpatialFeatureExtractor(device=device)
    mirror = torch.tensor(mirror_index(), device=device)
    p_class, p_az = [], []
    for start in range(0, len(paths), batch):
        clips = np.stack([read_clip(p) for p in paths[start : start + batch]])
        wav = to_float(torch.from_numpy(clips).to(device))
        spectra = extractor.stft(wav)
        semantic = semantic_features(spectra, extractor.mel)
        swapped = extractor.from_spectra(extractor.stft(wav.flip(1)))
        sound, az, _ = model(extractor.from_spectra(spectra), semantic)
        sound_swap, az_swap, _ = model(swapped, semantic)
        p_class.append(((sound.softmax(-1) + sound_swap.softmax(-1)) / 2).cpu().numpy())
        p_az.append(((az.softmax(-1) + az_swap.softmax(-1)[:, mirror]) / 2).cpu().numpy())
    p_class, p_az = np.concatenate(p_class), np.concatenate(p_az)
    return pd.DataFrame(
        {
            "sound_class": [SOUND_CLASSES[i] for i in p_class.argmax(-1)],
            "azimuth": [AZIMUTHS[i] for i in decode_expected_utility(p_az)],
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wav", nargs="*", type=Path, help="2 s, 16 kHz, stereo 16-bit WAV files")
    parser.add_argument("--submission", type=Path, help="predict test_audio/ and write this CSV")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if bool(args.wav) == bool(args.submission):
        parser.error("give either WAV files or --submission")

    if args.submission:
        test = pd.read_csv(ROOT / "test.csv")
        result = predict([ROOT / "test_audio" / f for f in test["filename"]], args.device)
        result.insert(0, "id", test["id"].astype(str))
        result.to_csv(args.submission, index=False)
        print(f"saved {args.submission}: {len(result)} rows")
    else:
        result = predict(args.wav, args.device)
        result.insert(0, "file", [p.name for p in args.wav])
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()

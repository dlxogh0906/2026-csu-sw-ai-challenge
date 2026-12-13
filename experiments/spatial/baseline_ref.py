"""VERBATIM copy of the official baseline feature/model cell.

Extracted programmatically from spatial-audio-baseline.ipynb so the GPU pipeline
in features.py can be proven numerically identical to the reference. Do not edit.
"""
import math, random, wave
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from .metrics import AZIMUTHS, SOUND_CLASSES

DEFAULT_FEATURE_CONFIG = {'sample_rate': 16000, 'clip_seconds': 2.0, 'n_fft': 512, 'win_length': 400, 'hop_length': 160, 'n_mels': 64, 'f_min': 50.0, 'f_max': 8000.0, 'center': True, 'normalization': 'fixed', 'dynamic_range_db': 80.0, 'ild_clip_db': 30.0, 'eps': 1e-10}

_WINDOW_CACHE = {}

_MEL_CACHE = {}

def _pcm_bytes_to_float(raw: bytes, sample_width: int, channels: int) -> np.ndarray:
    if sample_width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        values_i32 = (
            packed[:, 0].astype(np.int32)
            | (packed[:, 1].astype(np.int32) << 8)
            | (packed[:, 2].astype(np.int32) << 16)
        )
        values_i32 = np.where(values_i32 & 0x800000, values_i32 - 0x1000000, values_i32)
        values = values_i32.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM sample width: {sample_width} bytes")
    if values.size % channels:
        raise ValueError("Malformed WAV: sample count is not divisible by channel count")
    return values.reshape(-1, channels).T.copy()


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    """Load an integer PCM WAV as a float tensor shaped ``[channels, samples]``.

    Competition audio is PCM WAV, so the standard-library reader keeps this
    module independent of optional audio backends.  ``torchaudio`` is attempted
    only for uncommon WAV encodings that ``wave`` cannot decode.
    """

    audio_path = Path(path)
    try:
        with wave.open(str(audio_path), "rb") as wav_file:
            channels = wav_file.getnchannels()
            sample_rate = wav_file.getframerate()
            sample_width = wav_file.getsampwidth()
            frames = wav_file.getnframes()
            raw = wav_file.readframes(frames)
        array = _pcm_bytes_to_float(raw, sample_width, channels)
        return torch.from_numpy(array), int(sample_rate)
    except (wave.Error, ValueError, EOFError) as wave_error:
        try:
            import torchaudio

            waveform, sample_rate = torchaudio.load(str(audio_path))
            return waveform.to(torch.float32), int(sample_rate)
        except Exception as backend_error:  # pragma: no cover - backend-dependent
            raise RuntimeError(
                f"Could not decode {audio_path} as PCM WAV ({wave_error}); "
                f"torchaudio fallback also failed ({backend_error})"
            ) from backend_error


def _resample_linear(waveform: torch.Tensor, old_rate: int, new_rate: int) -> torch.Tensor:
    if old_rate == new_rate:
        return waveform
    new_length = int(round(waveform.shape[-1] * new_rate / old_rate))
    return F.interpolate(
        waveform.unsqueeze(0), size=new_length, mode="linear", align_corners=False
    ).squeeze(0)


def prepare_waveform(
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    target_sample_rate: int = 16_000,
    target_samples: int = 32_000,
    random_crop: bool = False,
    strict_stereo: bool = True,
) -> torch.Tensor:
    """Validate/resample and crop or zero-pad audio without per-ear gain changes."""

    if waveform.ndim != 2:
        raise ValueError(f"Expected [channels, samples], got {tuple(waveform.shape)}")
    waveform = waveform.to(torch.float32)
    if not torch.isfinite(waveform).all():
        raise ValueError("Audio contains NaN or Inf")
    if waveform.shape[0] != 2:
        if strict_stereo:
            raise ValueError(f"Expected stereo audio, found {waveform.shape[0]} channel(s)")
        if waveform.shape[0] == 1:
            waveform = waveform.repeat(2, 1)
        else:
            waveform = waveform[:2]
    waveform = _resample_linear(waveform, int(sample_rate), int(target_sample_rate))

    difference = waveform.shape[-1] - int(target_samples)
    if difference > 0:
        start = random.randint(0, difference) if random_crop else difference // 2
        waveform = waveform[:, start : start + target_samples]
    elif difference < 0:
        pad = -difference
        if random_crop:
            left_pad = random.randint(0, pad)
        else:
            left_pad = pad // 2
        waveform = F.pad(waveform, (left_pad, pad - left_pad))
    return waveform.contiguous()


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def _mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    key = (sample_rate, n_fft, n_mels, f_min, f_max, dtype)
    if key in _MEL_CACHE:
        return _MEL_CACHE[key]

    fft_frequencies = torch.linspace(0.0, sample_rate / 2, n_fft // 2 + 1, dtype=dtype)
    mel_min = _hz_to_mel(torch.tensor(float(f_min), dtype=dtype))
    mel_max = _hz_to_mel(torch.tensor(float(f_max), dtype=dtype))
    edges_hz = _mel_to_hz(torch.linspace(mel_min, mel_max, n_mels + 2, dtype=dtype))

    lower = edges_hz[:-2, None]
    center = edges_hz[1:-1, None]
    upper = edges_hz[2:, None]
    up_slope = (fft_frequencies[None, :] - lower) / (center - lower).clamp_min(1.0e-12)
    down_slope = (upper - fft_frequencies[None, :]) / (upper - center).clamp_min(1.0e-12)
    filters = torch.minimum(up_slope, down_slope).clamp_min(0.0)
    # Unit-sum filters make each mel value a local band average.
    filters = filters / filters.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
    _MEL_CACHE[key] = filters
    return filters


def extract_spatial_features(
    waveform: torch.Tensor,
    sample_rate: int = 16_000,
    feature_config: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Extract five stereo STFT features, returning ``[5, mel, time]``."""

    cfg = dict(DEFAULT_FEATURE_CONFIG)
    if feature_config:
        cfg.update(feature_config)
    target_rate = int(cfg["sample_rate"])
    target_samples = int(round(target_rate * float(cfg["clip_seconds"])))
    waveform = prepare_waveform(
        waveform,
        sample_rate,
        target_sample_rate=target_rate,
        target_samples=target_samples,
        random_crop=False,
        strict_stereo=True,
    )

    n_fft = int(cfg["n_fft"])
    win_length = int(cfg["win_length"])
    hop_length = int(cfg["hop_length"])
    window_key = (win_length, waveform.dtype)
    if window_key not in _WINDOW_CACHE:
        _WINDOW_CACHE[window_key] = torch.hann_window(win_length, dtype=waveform.dtype)
    window = _WINDOW_CACHE[window_key].to(waveform.device)
    spectra = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=bool(cfg.get("center", True)),
        pad_mode="reflect",
        return_complex=True,
    )

    mel_filters = _mel_filterbank(
        target_rate,
        n_fft,
        int(cfg["n_mels"]),
        float(cfg["f_min"]),
        float(cfg["f_max"]),
        waveform.dtype,
    ).to(waveform.device)
    power = spectra.abs().square()
    mel_power = torch.einsum("mf,cft->cmt", mel_filters, power)
    eps = float(cfg.get("eps", 1.0e-10))
    scale = 10.0 / math.log(10.0)
    mel_db = scale * torch.log(mel_power.clamp_min(eps))

    cross_spectrum = spectra[0] * spectra[1].conj()
    cross_real = torch.einsum("mf,ft->mt", mel_filters, cross_spectrum.real)
    cross_imag = torch.einsum("mf,ft->mt", mel_filters, cross_spectrum.imag)
    cross_norm = torch.sqrt(cross_real.square() + cross_imag.square()).clamp_min(eps)
    cos_ipd = cross_real / cross_norm
    sin_ipd = cross_imag / cross_norm
    ild_db = mel_db[0] - mel_db[1]

    normalization = str(cfg.get("normalization", "fixed")).lower()
    if normalization == "fixed":
        # One common reference is essential: separate references would erase ILD.
        if mel_power.max().item() > eps * 10:
            common_reference = mel_db.max()
        else:
            common_reference = mel_db.new_tensor(0.0)
        dynamic_range = float(cfg.get("dynamic_range_db", 80.0))
        relative_db = (mel_db - common_reference).clamp(-dynamic_range, 0.0)
        log_mel = 2.0 * (relative_db + dynamic_range) / dynamic_range - 1.0
        ild_clip = float(cfg.get("ild_clip_db", 30.0))
        ild = ild_db.clamp(-ild_clip, ild_clip) / ild_clip
    elif normalization in {"none", "db"}:
        log_mel = mel_db
        ild = ild_db
    else:
        raise ValueError(
            f"Unknown feature normalization {normalization!r}; expected 'fixed' or 'none'"
        )

    features = torch.stack((log_mel[0], log_mel[1], ild, cos_ipd, sin_ipd), dim=0)
    return torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0).to(torch.float32)


def apply_time_frequency_mask(
    features: torch.Tensor,
    *,
    max_time_frames: int = 20,
    max_frequency_bins: int = 8,
    probability: float = 0.5,
) -> torch.Tensor:
    """Apply one shared time mask and one shared frequency mask to all channels."""

    result = features.clone()
    if max_time_frames > 0 and random.random() < probability:
        width = random.randint(1, min(max_time_frames, result.shape[-1]))
        start = random.randint(0, result.shape[-1] - width)
        result[..., start : start + width] = 0.0
    if max_frequency_bins > 0 and random.random() < probability:
        width = random.randint(1, min(max_frequency_bins, result.shape[-2]))
        start = random.randint(0, result.shape[-2] - width)
        result[:, start : start + width, :] = 0.0
    return result


class SpatialAudioDataset(Dataset[dict[str, Any]]):
    """CSV-backed dataset for both labeled training and unlabeled inference."""

    def __init__(
        self,
        manifest: str | Path | pd.DataFrame,
        *,
        audio_dir: str | Path | None = None,
        class_names: Sequence[str] = SOUND_CLASSES,
        azimuths: Sequence[int] = AZIMUTHS,
        feature_config: Mapping[str, Any] | None = None,
        augment: bool = False,
        strict_stereo: bool = True,
        mask_probability: float = 0.5,
        max_time_mask: int = 20,
        max_frequency_mask: int = 8,
    ) -> None:
        if isinstance(manifest, pd.DataFrame):
            self.manifest = manifest.reset_index(drop=True).copy()
            self.manifest_path: Path | None = None
        else:
            self.manifest_path = Path(manifest)
            self.manifest = pd.read_csv(self.manifest_path)
        required = {"id", "filename"}
        missing = required.difference(self.manifest.columns)
        if missing:
            raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

        self.audio_dir = Path(audio_dir) if audio_dir is not None else None
        self.class_names = tuple(str(name) for name in class_names)
        self.azimuths = tuple(int(angle) for angle in azimuths)
        self.class_to_index = {name: index for index, name in enumerate(self.class_names)}
        self.azimuth_to_index = {angle: index for index, angle in enumerate(self.azimuths)}
        self.feature_config = dict(DEFAULT_FEATURE_CONFIG)
        if feature_config:
            self.feature_config.update(feature_config)
        self.augment = bool(augment)
        self.strict_stereo = bool(strict_stereo)
        self.mask_probability = float(mask_probability)
        self.max_time_mask = int(max_time_mask)
        self.max_frequency_mask = int(max_frequency_mask)
        self.has_targets = {"sound_class", "azimuth"}.issubset(self.manifest.columns)

        if self.has_targets:
            unknown_classes = set(self.manifest["sound_class"].astype(str)) - set(self.class_names)
            if unknown_classes:
                raise ValueError(f"Unknown sound classes: {sorted(unknown_classes)}")
            unknown_angles = set(self.manifest["azimuth"].astype(int)) - set(self.azimuths)
            if unknown_angles:
                raise ValueError(f"Unknown azimuth values: {sorted(unknown_angles)}")

    def __len__(self) -> int:
        return len(self.manifest)

    def _audio_path(self, filename: str) -> Path:
        candidate = Path(filename)
        if candidate.is_absolute():
            return candidate
        if self.audio_dir is not None:
            return self.audio_dir / candidate
        if self.manifest_path is not None:
            return self.manifest_path.parent / candidate
        return candidate

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.manifest.iloc[index]
        audio_path = self._audio_path(str(row["filename"]))
        waveform, sample_rate = load_audio(audio_path)
        target_rate = int(self.feature_config["sample_rate"])
        target_samples = int(
            round(target_rate * float(self.feature_config["clip_seconds"]))
        )
        waveform = prepare_waveform(
            waveform,
            sample_rate,
            target_sample_rate=target_rate,
            target_samples=target_samples,
            random_crop=self.augment,
            strict_stereo=self.strict_stereo,
        )
        features = extract_spatial_features(waveform, target_rate, self.feature_config)
        if self.augment:
            features = apply_time_frequency_mask(
                features,
                max_time_frames=self.max_time_mask,
                max_frequency_bins=self.max_frequency_mask,
                probability=self.mask_probability,
            )

        item: dict[str, Any] = {
            "features": features,
            "id": str(row["id"]),
            "filename": str(row["filename"]),
        }
        if self.has_targets:
            sound_class = str(row["sound_class"])
            azimuth = int(row["azimuth"])
            item.update(
                {
                    "class_idx": self.class_to_index[sound_class],
                    "azimuth_idx": self.azimuth_to_index[azimuth],
                    "sound_class": sound_class,
                    "azimuth": azimuth,
                }
            )
        return item


DEFAULT_CHANNELS = (32, 48, 48, 64, 64, 96, 96, 128, 160)

DEFAULT_STRIDES = ((1, 1), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1), (2, 2), (1, 1))

class ConvNormActivation(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int = 3,
        stride: tuple[int, int] = (1, 1),
        groups: int = 1,
    ) -> None:
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class DepthwiseSeparableBlock(nn.Module):
    """3x3 depthwise convolution followed by a 1x1 pointwise convolution."""

    def __init__(
        self, in_channels: int, out_channels: int, stride: tuple[int, int] = (1, 1)
    ) -> None:
        super().__init__()
        self.depthwise = ConvNormActivation(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            groups=in_channels,
        )
        self.pointwise = ConvNormActivation(
            in_channels, out_channels, kernel_size=1, stride=(1, 1)
        )
        self.use_residual = stride == (1, 1) and in_channels == out_channels

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.pointwise(self.depthwise(inputs))
        if self.use_residual:
            outputs = outputs + inputs
        return outputs


class SpatialBaselineCNN(nn.Module):
    """Official network-only baseline, designed for roughly 31 MMAC.

    With the default ``[1, 5, 64, 201]`` feature input the convolutions and two
    linear heads stay comfortably below the 100 MMAC competition limit.
    """

    def __init__(
        self,
        *,
        input_channels: int = 5,
        num_classes: int = 8,
        num_azimuths: int = 25,
        channels: Sequence[int] = DEFAULT_CHANNELS,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        channels = tuple(int(channel) for channel in channels)
        if len(channels) != len(DEFAULT_STRIDES) + 1:
            raise ValueError(
                f"channels must contain {len(DEFAULT_STRIDES) + 1} values, got {len(channels)}"
            )
        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.num_azimuths = int(num_azimuths)
        self.channels = channels
        self.dropout_probability = float(dropout)

        # Early 2x downsampling plus two full-resolution separable blocks puts
        # useful capacity where spatial spectrogram detail is still available.
        self.stem = ConvNormActivation(
            self.input_channels, channels[0], kernel_size=3, stride=(2, 2)
        )
        self.blocks = nn.Sequential(
            *[
                DepthwiseSeparableBlock(in_ch, out_ch, stride)
                for in_ch, out_ch, stride in zip(channels[:-1], channels[1:], DEFAULT_STRIDES)
            ]
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(self.dropout_probability)
        self.sound_head = nn.Linear(channels[-1], self.num_classes)
        self.azimuth_head = nn.Linear(channels[-1], self.num_azimuths)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def model_config(self) -> dict[str, object]:
        return {
            "input_channels": self.input_channels,
            "num_classes": self.num_classes,
            "num_azimuths": self.num_azimuths,
            "channels": list(self.channels),
            "dropout": self.dropout_probability,
        }

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.ndim != 4 or inputs.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected [batch, {self.input_channels}, mel, time], got {tuple(inputs.shape)}"
            )
        embedding = self.pool(self.blocks(self.stem(inputs))).flatten(1)
        embedding = self.dropout(embedding)
        return self.sound_head(embedding), self.azimuth_head(embedding)


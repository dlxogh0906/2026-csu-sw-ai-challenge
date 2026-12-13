"""Batched GPU feature extraction, numerically identical to the official baseline.

The official pipeline extracts features one clip at a time on CPU worker
processes.  Every training clip here is exactly 2.000 s of 16 kHz stereo, so the
baseline's `random_crop` is a no-op and features are a deterministic function of
the waveform.  That lets us hoist extraction onto the GPU in batches, which is
what makes an 8-experiment ablation affordable.  `tests/test_all.py`
asserts the two paths agree to float tolerance.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

# Identical to FEATURE_CONFIG in the baseline notebook's dataloader cell.
BASE_FEATURE_CONFIG: dict[str, Any] = {
    "sample_rate": 16000,
    "clip_seconds": 2.0,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "n_mels": 64,
    "f_min": 50.0,
    "f_max": 7800.0,
    "center": True,
    "normalization": "fixed",
    "dynamic_range_db": 80.0,
    "ild_clip_db": 30.0,
    "eps": 1.0e-6,
}


def _hz_to_mel(hz):
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel):
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def mel_filterbank(sample_rate, n_fft, n_mels, f_min, f_max, dtype=torch.float32, device="cpu"):
    """Unit-sum triangular mel filters; same construction as the baseline."""
    fft_frequencies = torch.linspace(0.0, sample_rate / 2, n_fft // 2 + 1, dtype=dtype)
    mel_min = _hz_to_mel(torch.tensor(float(f_min), dtype=dtype))
    mel_max = _hz_to_mel(torch.tensor(float(f_max), dtype=dtype))
    edges_hz = _mel_to_hz(torch.linspace(mel_min, mel_max, n_mels + 2, dtype=dtype))
    lower, center, upper = edges_hz[:-2, None], edges_hz[1:-1, None], edges_hz[2:, None]
    up = (fft_frequencies[None, :] - lower) / (center - lower).clamp_min(1.0e-12)
    down = (upper - fft_frequencies[None, :]) / (upper - center).clamp_min(1.0e-12)
    filters = torch.minimum(up, down).clamp_min(0.0)
    filters = filters / filters.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
    return filters.to(device)


class SpatialFeatureExtractor(torch.nn.Module):
    """[B, 2, N] waveform -> [B, C, n_mels, T] spatial features.

    Channels 0-4 always reproduce the baseline's (L log-mel, R log-mel, ILD,
    cos IPD, sin IPD).  GCC-PHAT channels are appended only when requested.
    """

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        gcc_mode: str = "none",
        gcc_lags: int = 64,
        device="cuda",
    ):
        super().__init__()
        cfg = dict(BASE_FEATURE_CONFIG)
        if config:
            cfg.update(config)
        self.cfg = cfg
        self.gcc_mode = gcc_mode  # "none" | "map" (E4-B) | "compact" (E4-A)
        self.gcc_lags = int(gcc_lags)
        self.device = device
        n_fft, win = int(cfg["n_fft"]), int(cfg["win_length"])
        self.register_buffer("window", torch.hann_window(win, dtype=torch.float32, device=device))
        self.register_buffer(
            "mel",
            mel_filterbank(
                int(cfg["sample_rate"]),
                n_fft,
                int(cfg["n_mels"]),
                float(cfg["f_min"]),
                float(cfg["f_max"]),
                device=device,
            ),
        )

    @property
    def num_channels(self) -> int:
        return 5 + {"none": 0, "map": 1, "compact": 2}[self.gcc_mode]

    def stft(self, waveform: torch.Tensor) -> torch.Tensor:
        """[B, 2, N] -> complex [B, 2, F, T]."""
        cfg = self.cfg
        b, c, n = waveform.shape
        spectra = torch.stft(
            waveform.reshape(b * c, n),
            n_fft=int(cfg["n_fft"]),
            hop_length=int(cfg["hop_length"]),
            win_length=int(cfg["win_length"]),
            window=self.window,
            center=bool(cfg.get("center", True)),
            pad_mode="reflect",
            return_complex=True,
        )
        return spectra.reshape(b, c, spectra.shape[-2], spectra.shape[-1])

    def from_spectra(self, spectra: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        eps = float(cfg["eps"])
        power = spectra.abs().square()
        mel_power = torch.einsum("mf,bcft->bcmt", self.mel, power)
        mel_db = (10.0 / math.log(10.0)) * torch.log(mel_power.clamp_min(eps))

        cross = spectra[:, 0] * spectra[:, 1].conj()
        cross_real = torch.einsum("mf,bft->bmt", self.mel, cross.real)
        cross_imag = torch.einsum("mf,bft->bmt", self.mel, cross.imag)
        cross_norm = torch.sqrt(cross_real.square() + cross_imag.square()).clamp_min(eps)
        cos_ipd, sin_ipd = cross_real / cross_norm, cross_imag / cross_norm
        ild_db = mel_db[:, 0] - mel_db[:, 1]

        # One common dB reference per clip; separate per-ear references would erase ILD.
        flat_max = mel_db.flatten(1).amax(1).view(-1, 1, 1, 1)
        silent = (mel_power.flatten(1).amax(1) <= eps * 10).view(-1, 1, 1, 1)
        reference = torch.where(silent, torch.zeros_like(flat_max), flat_max)
        dr = float(cfg["dynamic_range_db"])
        log_mel = 2.0 * ((mel_db - reference).clamp(-dr, 0.0) + dr) / dr - 1.0
        ild_clip = float(cfg["ild_clip_db"])
        ild = ild_db.clamp(-ild_clip, ild_clip) / ild_clip

        channels = [log_mel[:, 0], log_mel[:, 1], ild, cos_ipd, sin_ipd]
        if self.gcc_mode != "none":
            channels.extend(self._gcc(cross, log_mel.shape[-2]))
        features = torch.stack(channels, dim=1)
        return torch.nan_to_num(features, nan=0.0, posinf=1.0, neginf=-1.0).float()

    def _gcc(self, cross: torch.Tensor, n_mels: int) -> list[torch.Tensor]:
        """GCC-PHAT in the lag domain, cropped to physically plausible ITDs."""
        n_fft = int(self.cfg["n_fft"])
        phat = cross / (cross.abs() + 1.0e-8)
        r = torch.fft.irfft(phat, n=n_fft, dim=1)  # [B, n_fft, T], lag 0 first
        r = torch.roll(r, shifts=n_fft // 2, dims=1)  # lag 0 now centred
        half = self.gcc_lags // 2
        # An ODD, zero-centred window (-half..+half) is what makes an L/R swap an
        # exact flip of the lag axis; an even window would be off by one sample.
        window = r[:, n_fft // 2 - half : n_fft // 2 + half + 1]  # [B, 2*half+1, T]
        if self.gcc_mode == "map":
            if window.shape[1] != n_mels:
                # Linear resampling with align_corners keeps the lag axis symmetric,
                # so flip() stays an exact mirror after the resize.
                window = torch.nn.functional.interpolate(
                    window.transpose(1, 2), size=n_mels, mode="linear", align_corners=True
                ).transpose(1, 2)
            return [window]
        # compact (E4-A): peak lag and peak sharpness, broadcast along the mel axis
        peak_val, peak_idx = window.max(dim=1)
        lag = (peak_idx.float() - half) / float(half)
        expand = lambda x: x.unsqueeze(1).expand(-1, n_mels, -1)
        return [expand(lag), expand(peak_val.clamp(-1.0, 1.0))]

    def forward(self, waveform: torch.Tensor, *, eq_gain: torch.Tensor | None = None):
        spectra = self.stft(waveform)
        if eq_gain is not None:  # E5 FilterAugment
            spectra = spectra * eq_gain.unsqueeze(1).unsqueeze(-1)
        return self.from_spectra(spectra)


# --------------------------------------------------------------------------- #
# Augmentations
# --------------------------------------------------------------------------- #
def swap_waveform(waveform: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exchange L and R for the batch entries selected by ``mask``."""
    swapped = waveform.flip(1)
    return torch.where(mask.view(-1, 1, 1), swapped, waveform)


def swap_features(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Feature-domain equivalent of an L/R waveform swap.

    Derived from the feature definitions and verified against the waveform path
    in tests: log-mel channels exchange, ILD negates, cos(IPD) is invariant and
    sin(IPD) negates because the cross spectrum conjugates.  GCC-PHAT lag axis
    reverses. Applied so E2/E3 need only one STFT per clip.
    """
    out = features.clone()
    idx = mask.view(-1)
    if not bool(idx.any()):
        return out
    sel = out[idx]
    mirrored = torch.stack([sel[:, 1], sel[:, 0], -sel[:, 2], sel[:, 3], -sel[:, 4]], dim=1)
    if sel.shape[1] > 5:
        extra = sel[:, 5:]
        if extra.shape[1] == 1:  # GCC map: lag axis reverses
            extra = extra.flip(2)
        else:  # compact: peak lag negates
            extra = torch.stack([-extra[:, 0], extra[:, 1]], dim=1)
        mirrored = torch.cat([mirrored, extra], dim=1)
    out[idx] = mirrored
    return out


def filter_augment_gain(
    batch: int,
    n_freq: int,
    generator: torch.Generator,
    *,
    device,
    n_bands: int = 4,
    db_range: float = 6.0,
) -> torch.Tensor:
    """Common-mode random EQ: one piecewise-linear gain curve shared by L and R.

    Applying independent curves per ear would corrupt ILD, which is the primary
    localisation cue, so a single curve is broadcast to both channels.
    """
    control = (
        torch.rand((batch, n_bands + 1), generator=generator, device=device) * 2 - 1
    ) * db_range
    curve_db = torch.nn.functional.interpolate(
        control.unsqueeze(1), size=n_freq, mode="linear", align_corners=True
    ).squeeze(1)
    return torch.pow(10.0, curve_db / 20.0)  # amplitude gain, [B, F]


def spec_augment(
    features: torch.Tensor,
    generator: torch.Generator,
    *,
    max_time: int = 20,
    max_freq: int = 8,
    probability: float = 0.5,
):
    """Baseline SpecAugment: one time and one frequency mask shared across channels."""
    out = features.clone()
    b, _, n_mels, n_time = out.shape
    device = out.device
    rand = lambda: torch.rand(b, generator=generator, device=device)
    for axis_len, limit, dim in ((n_time, max_time, 3), (n_mels, max_freq, 2)):
        if limit <= 0:
            continue
        apply = rand() < probability
        width = (rand() * min(limit, axis_len)).long() + 1
        start = (rand() * (axis_len - width + 1).float()).long()
        ar = torch.arange(axis_len, device=device).view(1, -1)
        band = (ar >= start.view(-1, 1)) & (ar < (start + width).view(-1, 1)) & apply.view(-1, 1)
        shape = [b, 1, 1, 1]
        shape[dim] = axis_len
        out = out * (~band).view(shape).float()
    return out

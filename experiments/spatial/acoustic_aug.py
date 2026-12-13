"""Acoustic nuisance augmentation: synthetic reverb, background noise, time stretch.

Motivation: on the leaderboard every model over-predicts the classes with the
lowest time-axis variability (engine, footsteps) and under-predicts the most
variable ones (speech, dog_bark), while the held-out split shows no such bias.
Reverberation and background noise both flatten a clip along time, which is the
mechanism that would produce exactly that shift.

Everything here is synthesised from noise or drawn from the competition's own
training audio, so no external RIR, noise corpus or recording is involved.

Stereo cues are protected: one impulse response is shared by both ears, so the
direct-path level and time differences that carry azimuth survive intact.
"""
from __future__ import annotations

import torch

SAMPLE_RATE = 16000
CLIP_SAMPLES = 32000


def make_reverb_ir(batch: int, generator: torch.Generator, *, device,
                   rt60_range=(0.10, 0.40), wet_range=(0.10, 0.50),
                   length: int = 6400) -> torch.Tensor:
    """Exponentially decaying noise impulse responses, one per clip: [B, length].

    Sample 0 is the direct path at unit gain, so the dry signal keeps its level
    and only a reverberant tail is added.
    """
    rt60 = torch.empty(batch, 1, device=device).uniform_(*rt60_range, generator=generator)
    wet = torch.empty(batch, 1, device=device).uniform_(*wet_range, generator=generator)
    t = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(0) / SAMPLE_RATE
    # exp(-t/tau) reaches -60 dB at t = rt60
    tau = rt60 / 6.907755
    envelope = torch.exp(-t / tau.clamp_min(1e-4))
    noise = torch.randn(batch, length, generator=generator, device=device)
    tail = noise * envelope
    tail = tail / tail.norm(dim=1, keepdim=True).clamp_min(1e-8) * wet
    ir = tail.clone()
    ir[:, 0] = ir[:, 0] + 1.0
    return ir


def apply_reverb(waveform: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
    """FFT convolution of [B, 2, N] with one shared IR per clip, cropped back to N."""
    b, c, n = waveform.shape
    size = 1 << int(torch.tensor(n + ir.shape[1] - 1).log2().ceil().item())
    spectrum = torch.fft.rfft(waveform, n=size, dim=-1)
    ir_spectrum = torch.fft.rfft(ir, n=size, dim=-1).unsqueeze(1)   # shared across ears
    wet = torch.fft.irfft(spectrum * ir_spectrum, n=size, dim=-1)[..., :n]
    peak = wet.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    # Keep clips inside the int16-equivalent range without changing their balance.
    return torch.where(peak > 1.0, wet / peak, wet)


@torch.no_grad()
def build_noise_bank(waveform_store, extractor, *, device, n_clips: int = 600,
                     window: int = 8000, seed: int = 0) -> torch.Tensor:
    """Collect the quietest window of each of ``n_clips`` training clips: [K, 2, window].

    Low-energy stretches of the competition audio are the closest thing to a
    background-noise sample that the rules allow.
    """
    generator = torch.Generator().manual_seed(seed)
    rows = torch.randperm(len(waveform_store), generator=generator)[:n_clips]
    bank = []
    for start in range(0, len(rows), 128):
        chunk = torch.from_numpy(waveform_store[rows[start:start + 128].numpy()].copy())
        wav = chunk.to(device).float() / 32768.0
        energy = wav.square().mean(1)                                  # [B, N]
        smoothed = torch.nn.functional.avg_pool1d(
            energy.unsqueeze(1), window, stride=window // 4).squeeze(1)
        offsets = smoothed.argmin(dim=1) * (window // 4)
        idx = offsets.view(-1, 1, 1) + torch.arange(window, device=device).view(1, 1, -1)
        bank.append(torch.gather(wav, 2, idx.expand(-1, 2, -1)).cpu())
    out = torch.cat(bank)
    rms = out.square().mean(dim=(1, 2), keepdim=True).sqrt()
    return (out / rms.clamp_min(1e-6)).to(device)                      # unit RMS


def add_background(waveform: torch.Tensor, bank: torch.Tensor, generator: torch.Generator,
                   *, snr_range=(10.0, 30.0)) -> torch.Tensor:
    """Mix a random low-energy excerpt in at a random signal-to-noise ratio."""
    b, c, n = waveform.shape
    pick = torch.randint(0, bank.shape[0], (b,), generator=generator, device=waveform.device)
    noise = bank[pick]
    if noise.shape[-1] < n:
        noise = noise.repeat(1, 1, n // noise.shape[-1] + 1)
    noise = noise[..., :n]
    signal_rms = waveform.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8)
    snr = torch.empty(b, 1, 1, device=waveform.device).uniform_(*snr_range, generator=generator)
    scale = signal_rms / torch.pow(10.0, snr / 20.0)
    mixed = waveform + noise * scale
    peak = mixed.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return torch.where(peak > 1.0, mixed / peak, mixed)


def time_stretch(waveform: torch.Tensor, generator: torch.Generator,
                 *, rate_range=(0.9, 1.1)) -> torch.Tensor:
    """Resample by a random rate, then centre-crop or zero-pad back to the clip length.

    Both ears are stretched identically, so the interaural delay scales by the same
    factor; over this range that is a fraction of the 5 degree tolerance.
    """
    b, c, n = waveform.shape
    rate = float(torch.empty(1, device=waveform.device).uniform_(*rate_range,
                                                                generator=generator))
    length = max(8, int(round(n / rate)))
    stretched = torch.nn.functional.interpolate(
        waveform, size=length, mode="linear", align_corners=False)
    if length >= n:
        offset = (length - n) // 2
        return stretched[..., offset:offset + n].contiguous()
    pad = n - length
    return torch.nn.functional.pad(stretched, (pad // 2, pad - pad // 2))

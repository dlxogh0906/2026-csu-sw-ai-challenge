"""Pseudo-domain (OOD-like) stress test.

There is no recording-condition metadata, so nuisance descriptors are extracted
from the audio itself and clustered.  Holding out a whole cluster is NOT proof of
an HRTF or room split; it is a stress test that is strictly harder than a random
split, used only to check whether a change survives a distribution shift.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import torch

from experiments.run import CONFIGS
from experiments.spatial.data import Corpus, ROOT
from experiments.spatial.features import SpatialFeatureExtractor
from experiments.spatial.runner import DEVICE, EXP_DIR, Experiment

N_CLUSTERS = 3


@torch.inference_mode()
def descriptors(corpus: Corpus) -> np.ndarray:
    """Nuisance descriptors: spectral colour, background, stereo coherence, reverb proxy."""
    ext = SpatialFeatureExtractor(device=DEVICE)
    mel = ext.mel                                     # [64, 257]
    wav_all = torch.from_numpy(np.ascontiguousarray(corpus.train_wav))
    out = []
    for start in range(0, len(wav_all), 256):
        wav = wav_all[start:start + 256].to(DEVICE).float() / 32768.0
        X = ext.stft(wav)                             # [B, 2, F, T]
        power = X.abs().square()
        mono = power.mean(1)                          # [B, F, T]
        eps = 1e-10

        long_term = torch.log10(torch.einsum("mf,bft->bm", mel, mono) / mono.shape[-1] + eps)
        long_term = long_term - long_term.mean(1, keepdim=True)          # level invariant

        frame_energy = mono.sum(1)                                        # [B, T]
        quiet = frame_energy <= frame_energy.quantile(0.2, dim=1, keepdim=True)
        w = quiet.float() / quiet.float().sum(1, keepdim=True).clamp_min(1)
        background = torch.log10(torch.einsum("mf,bft,bt->bm", mel, mono, w) + eps)
        background = background - background.mean(1, keepdim=True) - long_term
        background = torch.nn.functional.avg_pool1d(background.unsqueeze(1), 4).squeeze(1)

        bins = torch.arange(long_term.shape[1], device=DEVICE, dtype=torch.float32)
        bins = (bins - bins.mean()) / bins.std()
        tilt = (long_term * bins).mean(1, keepdim=True)

        mel_p = torch.einsum("mf,bcft->bcmt", mel, power)
        ild = 10.0 * torch.log10(mel_p[:, 0] + eps) - 10.0 * torch.log10(mel_p[:, 1] + eps)
        ild_stats = torch.stack([ild.mean((1, 2)), ild.std((1, 2))], dim=1)

        cross = (X[:, 0] * X[:, 1].conj()).mean(-1)
        denom = (power[:, 0].mean(-1) * power[:, 1].mean(-1)).sqrt().clamp_min(eps)
        coherence = (cross.abs() / denom).clamp(0, 1)
        coh_bands = torch.einsum("mf,bf->bm", mel, coherence)
        coh_bands = torch.nn.functional.avg_pool1d(coh_bands.unsqueeze(1), 8).squeeze(1)

        phat = (X[:, 0] * X[:, 1].conj())
        phat = phat / (phat.abs() + 1e-8)
        r = torch.roll(torch.fft.irfft(phat, n=512, dim=1), 256, dims=1)[:, 224:289]
        gcc_peak = r.max(1).values.mean(1, keepdim=True)

        env = frame_energy.clamp_min(eps).log10()
        crest = (env.max(1).values - env.median(1).values).unsqueeze(1)
        decay = (env[:, 1:] - env[:, :-1]).clamp(max=0).mean(1, keepdim=True)

        out.append(torch.cat([long_term, background, tilt, ild_stats, coh_bands,
                              gcc_peak, crest, decay], dim=1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def cluster(corpus: Corpus, D: np.ndarray, k: int = N_CLUSTERS) -> np.ndarray:
    """Cluster on nuisance variation only, with class/azimuth effects removed."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    frame = corpus.train
    cell = frame["sound_class"].astype(str) + "|" + frame["azimuth"].astype(str)
    R = D.copy()
    for value in cell.unique():                       # residualise within each label cell
        m = (cell == value).to_numpy()
        R[m] -= R[m].mean(0)
    Z = PCA(n_components=12, random_state=0).fit_transform(StandardScaler().fit_transform(R))
    return KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Z)


def main():
    corpus = Corpus()
    D = descriptors(corpus)
    labels = cluster(corpus, D)
    frame = corpus.train
    print("cluster sizes:", np.bincount(labels))
    for c in range(N_CLUSTERS):
        m = labels == c
        cls = frame.loc[m, "sound_class"].value_counts(normalize=True)
        print(f"  cluster {c}: n={m.sum()}  class share min/max="
              f"{cls.min():.3f}/{cls.max():.3f}  "
              f"|mean azimuth|={abs(frame.loc[m, 'azimuth'].mean()):.2f}")

    results = {}
    for label, name in (("E3", "E2"), ("E5", "E5"), ("E4B", "E4B"), ("E7b", "E7b")):
        base = replace(CONFIGS[name], metric_decoder=True, mirror_tta=True)
        folds = []
        for c in range(N_CLUSTERS):
            fit = frame[labels != c].reset_index(drop=True)
            val = frame[labels == c].reset_index(drop=True)
            exp = Experiment(replace(base, name=f"ood_{label}_f{c}"), corpus, fit, val)
            exp.train(verbose=False)
            scored = exp.score(exp.evaluate(), *corpus.labels(val))
            folds.append(scored["metric+tta"]["joint"])
            print(f"{label} fold {c}: joint={folds[-1]:.4f}", flush=True)
            del exp.train_wav
            torch.cuda.empty_cache()
        results[label] = {"folds": folds, "mean": float(np.mean(folds))}
    prev = EXP_DIR / "ood_validation.json"
    if prev.is_file():
        results = {**json.loads(prev.read_text())["results"], **results}
    (EXP_DIR / "ood_validation.json").write_text(json.dumps(
        {"cluster_sizes": np.bincount(labels).tolist(), "results": results}, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

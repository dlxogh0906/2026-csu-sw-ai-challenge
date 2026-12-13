"""Experiment configuration, training, evaluation and artifact writing.

Every experiment differs from the previous strong baseline by exactly the fields
set on its ExperimentConfig, so attribution stays unambiguous.  All waveforms
live on the GPU as int16 and features are computed per batch, which keeps a full
16-epoch run to well under a minute.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import features as FT
from .data import Corpus, ROOT
from .metrics import (AZIMUTHS, SOUND_CLASSES, confusion, decode_argmax,
                      decode_expected_utility, full_metrics, mirror_index, utility_matrix)
from .models import SpatialCNN, count_macs, count_parameters

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP_DIR = ROOT / "experiments"


@dataclass
class ExperimentConfig:
    name: str
    hypothesis: str = ""
    # features
    gcc_mode: str = "none"           # none | map (E4-B) | compact (E4-A)
    gcc_lags: int = 64
    # augmentation
    swap_prob: float = 0.0           # E2
    filter_augment: bool = False     # E5
    fa_bands: int = 4
    fa_db_range: float = 6.0
    spec_augment: bool = True
    # loss
    lambda_utility: float = 0.0      # E6
    # architecture
    conformer_layers: int = 0        # E7
    d_model: int = 96
    num_heads: int = 4
    conv_kernel: int = 15
    # inference
    metric_decoder: bool = False     # E1
    mirror_tta: bool = False         # E3
    # optimisation (kept at baseline values unless an experiment targets them)
    epochs: int = 16
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.15
    seed: int = 17

    def channels(self) -> int:
        return 5 + {"none": 0, "map": 1, "compact": 2}[self.gcc_mode]


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Experiment:
    def __init__(self, config: ExperimentConfig, corpus: Corpus,
                 fit_frame=None, val_frame=None):
        self.cfg, self.corpus = config, corpus
        seed_everything(config.seed)
        self.gen = torch.Generator(device=DEVICE).manual_seed(config.seed)
        self.extractor = FT.SpatialFeatureExtractor(
            gcc_mode=config.gcc_mode, gcc_lags=config.gcc_lags, device=DEVICE)
        self.model = SpatialCNN(
            input_channels=config.channels(), num_classes=len(SOUND_CLASSES),
            num_azimuths=len(AZIMUTHS), dropout=config.dropout,
            conformer_layers=config.conformer_layers, d_model=config.d_model,
            num_heads=config.num_heads, conv_kernel=config.conv_kernel).to(DEVICE)
        self.U = torch.tensor(utility_matrix(), dtype=torch.float32, device=DEVICE)
        self.mirror = torch.tensor(mirror_index(), dtype=torch.long, device=DEVICE)

        wav = torch.from_numpy(np.ascontiguousarray(corpus.train_wav))
        self.train_wav = wav.to(DEVICE)
        fit_frame = corpus.fit if fit_frame is None else fit_frame
        val_frame = corpus.validation if val_frame is None else val_frame
        self.fit_frame, self.val_frame = fit_frame, val_frame
        self.fit_rows = torch.tensor(corpus.rows(fit_frame), device=DEVICE)
        self.val_rows = torch.tensor(corpus.rows(val_frame), device=DEVICE)
        fc, fa = corpus.labels(fit_frame)
        vc, va = corpus.labels(val_frame)
        self.fit_class = torch.tensor(fc, device=DEVICE)
        self.fit_az = torch.tensor(fa, device=DEVICE)
        self.val_class, self.val_az = vc, va

    # ------------------------------------------------------------- features
    def compute(self, wav_int16: torch.Tensor, *, train: bool) -> torch.Tensor:
        wav = wav_int16.to(torch.float32) / 32768.0
        spectra = self.extractor.stft(wav)
        if train and self.cfg.filter_augment:
            gain = FT.filter_augment_gain(
                wav.shape[0], spectra.shape[-2], self.gen, device=DEVICE,
                n_bands=self.cfg.fa_bands, db_range=self.cfg.fa_db_range)
            spectra = spectra * gain.unsqueeze(1).unsqueeze(-1)
        return self.extractor.from_spectra(spectra)

    # ------------------------------------------------------------- training
    def train(self, verbose: bool = True):
        cfg = self.cfg
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                      weight_decay=cfg.weight_decay)
        criterion = nn.CrossEntropyLoss()
        history, best = [], (-1.0, None)
        n = len(self.fit_rows)
        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            perm = torch.randperm(n, generator=self.gen, device=DEVICE)
            loss_sum = 0.0
            for start in range(0, n, cfg.batch_size):
                idx = perm[start:start + cfg.batch_size]
                wav = self.train_wav[self.fit_rows[idx]]
                y_class, y_az = self.fit_class[idx], self.fit_az[idx]

                if cfg.swap_prob > 0:                      # E2: mirror the stereo pair
                    swap = torch.rand(len(idx), generator=self.gen,
                                      device=DEVICE) < cfg.swap_prob
                    wav = FT.swap_waveform(wav, swap)
                    y_az = torch.where(swap, self.mirror[y_az], y_az)

                x = self.compute(wav, train=True)
                if cfg.spec_augment:
                    x = FT.spec_augment(x, self.gen)
                sound_logits, az_logits = self.model(x)
                loss = criterion(sound_logits, y_class) + criterion(az_logits, y_az)
                if cfg.lambda_utility > 0:                 # E6: metric-aware loss
                    p = torch.softmax(az_logits, dim=-1)
                    expected = (p * self.U[:, y_az].T).sum(-1)
                    loss = loss - cfg.lambda_utility * expected.mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                loss_sum += float(loss.detach()) * len(idx)

            scored = self.score(self.evaluate())
            key = scored[self.primary_key()]["joint"]
            history.append({"epoch": epoch, "loss": loss_sum / n,
                            **{k: v["joint"] for k, v in scored.items()}})
            if key > best[0]:
                best = (key, {k: v.detach().clone() for k, v in self.model.state_dict().items()})
            if verbose:
                print(f"  epoch={epoch:02d} loss={loss_sum / n:.4f} "
                      f"joint[{self.primary_key()}]={key:.4f}", flush=True)
        self.model.load_state_dict(best[1])
        return history, best[0]

    def primary_key(self) -> str:
        return f"{'metric' if self.cfg.metric_decoder else 'argmax'}" \
               f"{'+tta' if self.cfg.mirror_tta else ''}"

    # ----------------------------------------------------------- evaluation
    @torch.inference_mode()
    def evaluate(self, rows: torch.Tensor | None = None, store: torch.Tensor | None = None):
        """Return raw logits for the plain pass and the L/R-swapped pass."""
        rows = self.val_rows if rows is None else rows
        store = self.train_wav if store is None else store
        self.model.eval()
        out = {k: [] for k in ("sound", "az", "sound_swap", "az_swap")}
        for start in range(0, len(rows), 256):
            wav = store[rows[start:start + 256]]
            s, a = self.model(self.compute(wav, train=False))
            out["sound"].append(s.float().cpu())
            out["az"].append(a.float().cpu())
            mask = torch.ones(len(wav), dtype=torch.bool, device=DEVICE)
            ss, sa = self.model(self.compute(FT.swap_waveform(wav, mask), train=False))
            out["sound_swap"].append(ss.float().cpu())
            out["az_swap"].append(sa.float().cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items()}

    def posteriors(self, logits, *, tta: bool):
        """Softmax posteriors, optionally averaged with the mirrored pass."""
        soft = lambda z: torch.softmax(torch.from_numpy(z), dim=-1).numpy()
        p_class, p_az = soft(logits["sound"]), soft(logits["az"])
        if not tta:
            return p_class, p_az
        mi = mirror_index()
        p_class = (p_class + soft(logits["sound_swap"])) / 2
        p_az = (p_az + soft(logits["az_swap"])[:, mi]) / 2
        return p_class, p_az

    def score(self, logits, true_class=None, true_az=None):
        """Metrics under every decoder x TTA combination, for clean attribution."""
        true_class = self.val_class if true_class is None else true_class
        true_az = self.val_az if true_az is None else true_az
        U = utility_matrix()
        results = {}
        for tta in (False, True):
            p_class, p_az = self.posteriors(logits, tta=tta)
            pred_class = p_class.argmax(-1)
            for name, decode in (("argmax", decode_argmax),
                                 ("metric", lambda p: decode_expected_utility(p, U))):
                key = name + ("+tta" if tta else "")
                results[key] = full_metrics(true_class, true_az, pred_class, decode(p_az))
        return results

    def mirror_consistency(self, logits):
        """Ideal model: class invariant to a swap, azimuth negated by it."""
        mi = mirror_index()
        c_plain = logits["sound"].argmax(-1)
        c_swap = logits["sound_swap"].argmax(-1)
        a_plain = logits["az"].argmax(-1)
        a_swap_restored = mi[logits["az_swap"].argmax(-1)]
        az = np.asarray(AZIMUTHS, float)
        return {
            "class_mirror_consistency": float(np.mean(c_plain == c_swap)),
            "azimuth_mirror_consistency": float(np.mean(a_plain == a_swap_restored)),
            "azimuth_mirror_mae": float(np.mean(np.abs(az[a_plain] - az[a_swap_restored]))),
        }

    # ------------------------------------------------------------ artifacts
    def complexity(self):
        macs = count_macs(self.model, (self.cfg.channels(), 64, 201))
        passes = 2 if self.cfg.mirror_tta else 1
        return {"params": count_parameters(self.model),
                "single_forward_mmac": macs / 1e6,
                "forward_passes": passes,
                "total_inference_mmac": passes * macs / 1e6}


def run(config: ExperimentConfig, corpus: Corpus, *, verbose=True) -> dict:
    print(f"\n=== {config.name} ===", flush=True)
    exp = Experiment(config, corpus)
    history, best = exp.train(verbose=verbose)
    logits = exp.evaluate()
    scored = exp.score(logits)
    complexity = exp.complexity()
    assert complexity["total_inference_mmac"] < 100.0, complexity

    out_dir = EXP_DIR / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    p_class, p_az = exp.posteriors(logits, tta=config.mirror_tta)
    np.savez_compressed(
        out_dir / "val_predictions.npz",
        id=corpus.validation["id"].to_numpy().astype(str),
        sound_logits=logits["sound"], azimuth_logits=logits["az"],
        sound_logits_swap=logits["sound_swap"], azimuth_logits_swap=logits["az_swap"],
        sound_prob=p_class, azimuth_prob=p_az,
        true_class=exp.val_class, true_azimuth=exp.val_az,
        class_names=np.array(SOUND_CLASSES), azimuths=np.array(AZIMUTHS))
    primary = scored[exp.primary_key()]
    payload = {
        "config": asdict(config), "primary_decoder": exp.primary_key(),
        "best_val_joint": best, "history": history, "complexity": complexity,
        "metrics": scored, "primary": primary,
        "mirror_consistency": exp.mirror_consistency(logits),
        "class_confusion": confusion(exp.val_class, p_class.argmax(-1), 8).tolist(),
        "azimuth_confusion": confusion(
            exp.val_az,
            (decode_expected_utility(p_az) if config.metric_decoder else p_az.argmax(-1)),
            25).tolist(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    torch.save(exp.model.state_dict(), out_dir / "best_model.pt")
    exp.model.cpu()
    del exp.train_wav
    torch.cuda.empty_cache()
    return payload

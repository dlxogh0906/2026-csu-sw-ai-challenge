"""Round-2 trainer: gradient surgery, curriculum, dual branch, SupCon, GroupDRO, KD.

Everything the current strong baseline does (L/R swap, common-mode FilterAugment,
SpecAugment, metric-aware decoding, mirror TTA) stays on unless a config turns it
off, so each experiment differs from the reference by one idea.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import features as FT
from .data import Corpus, ROOT
from .metrics import (AZIMUTHS, SOUND_CLASSES, confusion, decode_argmax,
                      decode_expected_utility, full_metrics, mirror_index, utility_matrix)
from .models import SpatialCNN, count_macs, count_parameters
from . import acoustic_aug as AA
from .v2_models import DualBranchNet, SemanticCNN, dual_branch_complexity, semantic_features

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V2_DIR = ROOT / "experiments_v2"


@dataclass
class V2Config:
    name: str
    hypothesis: str = ""
    # architecture
    dual_branch: bool = False
    late_fusion: bool = False
    semantic_backbone: str = "ds_cnn"
    semantic_width: float = 0.8
    use_eca: bool = False
    # data pipeline (current strong baseline defaults)
    swap_prob: float = 0.5
    filter_augment: bool = True
    spec_augment: bool = True
    # E8 gradient handling
    grad_diagnostic: bool = False
    use_pcgrad: bool = False
    use_gradnorm: bool = False
    gradnorm_alpha: float = 1.5
    gradnorm_lr: float = 0.025
    # E9 curriculum
    stage1_epochs: int = 0
    az_ramp_epochs: int = 0
    freeze_epochs: int = 0
    # E11 supervised contrastive
    lambda_supcon: float = 0.0
    supcon_temperature: float = 0.1
    supcon_dim: int = 64
    supcon_two_views: bool = True
    # E12 GroupDRO
    use_groupdro: bool = False
    groupdro_eta: float = 0.01
    # E13 distillation
    lambda_kd: float = 0.0
    kd_temperature: float = 3.0
    teacher_run: str = ""
    teacher_width: float = 1.6
    teacher_backbone: str = "ds_cnn"
    class_only: bool = False          # for training a class specialist teacher
    teacher_clean_input: bool = False # teacher scores the un-corrupted clip
    # Acoustic nuisance augmentation (round 3)
    reverb_prob: float = 0.0
    reverb_rt60: tuple = (0.10, 0.40)
    reverb_wet: tuple = (0.10, 0.50)
    noise_prob: float = 0.0
    noise_snr: tuple = (10.0, 30.0)
    stretch_prob: float = 0.0
    stretch_range: tuple = (0.9, 1.1)
    # optimisation
    epochs: int = 34
    batch_size: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.15
    seed: int = 17
    metric_decoder: bool = True
    mirror_tta: bool = True


class SingleBranchNet(nn.Module):
    """The current strong baseline behind the dual-branch interface."""

    def __init__(self, *, spatial_channels=5, num_classes=8, num_azimuths=25,
                 dropout=0.15, supcon_dim=0):
        super().__init__()
        self.net = SpatialCNN(input_channels=spatial_channels, num_classes=num_classes,
                              num_azimuths=num_azimuths, dropout=dropout)
        self.projection = None
        self.late_fusion = False

    def shared_parameters(self):
        return list(self.net.stem.parameters()) + list(self.net.blocks.parameters())

    def forward(self, spatial_x, semantic_x=None):
        h = self.net.pool(self.net.blocks(self.net.stem(spatial_x))).flatten(1)
        h = self.net.dropout(h)
        return self.net.sound_head(h), self.net.azimuth_head(h), h


class ClassSpecialist(nn.Module):
    """Teacher: a wider semantic-only encoder, training-only, class head alone.

    Exposes the same (spatial, semantic) -> (class, azimuth, embedding) interface as
    the dual-branch model so the shared trainer can drive it unchanged. The azimuth
    output is a constant placeholder; the teacher never learns localisation.
    """

    def __init__(self, width=1.6, num_classes=8, num_azimuths=25, dropout=0.15,
                 backbone="ds_cnn"):
        super().__init__()
        self.semantic = SemanticCNN(backbone, width)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.semantic.out_dim, num_classes)
        self.register_buffer("_azimuth_placeholder", torch.zeros(num_azimuths))
        self.projection = None
        self.late_fusion = False

    def shared_parameters(self):
        return list(self.semantic.parameters())

    def semantic_embedding(self, semantic_x):
        return self.semantic(semantic_x)

    def forward(self, spatial_x, semantic_x=None):
        x = spatial_x if semantic_x is None else semantic_x
        embedding = self.semantic(x)
        logits = self.head(self.dropout(embedding))
        azimuth = self._azimuth_placeholder.expand(logits.shape[0], -1)
        return logits, azimuth, embedding


# --------------------------------------------------------------------------- #
# Losses and gradient handling
# --------------------------------------------------------------------------- #
def supcon_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float):
    """Supervised contrastive loss; every same-class sample in the batch is a positive."""
    z = nn.functional.normalize(embeddings, dim=-1)
    sim = z @ z.T / temperature
    n = z.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    positives = (labels[:, None] == labels[None, :]) & ~eye
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    counts = positives.sum(1)
    valid = counts > 0
    if not bool(valid.any()):
        return embeddings.sum() * 0.0
    per_sample = -(log_prob * positives).sum(1)[valid] / counts[valid]
    return per_sample.mean()


def flat_grads(losses, params, retain_last=False):
    """Per-task gradients over ``params``, flattened."""
    out = []
    for i, loss in enumerate(losses):
        grads = torch.autograd.grad(
            loss, params, retain_graph=(i < len(losses) - 1) or retain_last,
            allow_unused=True)
        out.append(torch.cat([
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params)]))
    return out


def pcgrad_project(task_grads: list[torch.Tensor]) -> torch.Tensor:
    """Drop the component of each task gradient that opposes another task."""
    projected = [g.clone() for g in task_grads]
    indices = list(range(len(task_grads)))
    for i in range(len(task_grads)):
        random.shuffle(indices)
        for j in indices:
            if i == j:
                continue
            dot = torch.dot(projected[i], task_grads[j])
            if dot < 0:
                projected[i] = projected[i] - dot / (task_grads[j].dot(task_grads[j]) + 1e-12) \
                               * task_grads[j]
    return torch.stack(projected).sum(0)


def write_grads(total: torch.Tensor, params):
    offset = 0
    for p in params:
        n = p.numel()
        p.grad = total[offset:offset + n].view_as(p).clone()
        offset += n


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class V2Experiment:
    def __init__(self, cfg: V2Config, corpus: Corpus, fit_frame=None, val_frame=None,
                 group_labels: np.ndarray | None = None):
        self.cfg, self.corpus = cfg, corpus
        random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        self.gen = torch.Generator(device=DEVICE).manual_seed(cfg.seed)
        self.extractor = FT.SpatialFeatureExtractor(device=DEVICE)
        self.mel = self.extractor.mel

        if cfg.dual_branch:
            self.model = DualBranchNet(
                semantic_backbone=cfg.semantic_backbone, semantic_width=cfg.semantic_width,
                num_classes=len(SOUND_CLASSES), num_azimuths=len(AZIMUTHS),
                dropout=cfg.dropout, late_fusion=cfg.late_fusion, use_eca=cfg.use_eca,
                supcon_dim=cfg.supcon_dim if cfg.lambda_supcon > 0 else 0).to(DEVICE)
        else:
            self.model = SingleBranchNet(dropout=cfg.dropout).to(DEVICE)

        self.teacher = None
        if cfg.lambda_kd > 0 and cfg.teacher_run:
            self.teacher = ClassSpecialist(
                cfg.teacher_width, backbone=cfg.teacher_backbone).to(DEVICE)
            self.teacher.load_state_dict(torch.load(
                V2_DIR / cfg.teacher_run / "teacher.pt", map_location=DEVICE))
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

        self.U = torch.tensor(utility_matrix(), dtype=torch.float32, device=DEVICE)
        self.mirror = torch.tensor(mirror_index(), dtype=torch.long, device=DEVICE)
        self.train_wav = torch.from_numpy(np.ascontiguousarray(corpus.train_wav)).to(DEVICE)

        fit_frame = corpus.fit if fit_frame is None else fit_frame
        val_frame = corpus.validation if val_frame is None else val_frame
        self.fit_rows = torch.tensor(corpus.rows(fit_frame), device=DEVICE)
        self.val_rows = torch.tensor(corpus.rows(val_frame), device=DEVICE)
        fc, fa = corpus.labels(fit_frame)
        self.val_class, self.val_az = corpus.labels(val_frame)
        self.fit_class = torch.tensor(fc, device=DEVICE)
        self.fit_az = torch.tensor(fa, device=DEVICE)
        self.noise_bank = None
        if cfg.noise_prob > 0:
            self.noise_bank = AA.build_noise_bank(corpus.train_wav, self.extractor,
                                                  device=DEVICE)
        if group_labels is not None:
            rows = corpus.rows(fit_frame)
            self.fit_group = torch.tensor(group_labels[rows], device=DEVICE)
            self.n_groups = int(group_labels.max()) + 1
            self.dro_q = torch.ones(self.n_groups, device=DEVICE) / self.n_groups
        else:
            self.fit_group, self.n_groups = None, 0

    # ---------------------------------------------------------------- features
    def acoustic_augment(self, wav: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """Reverb, background noise and time stretch, applied on the waveform.

        Takes and returns int16 at the store's scale. The augmentation helpers work
        in [-1, 1], so the conversion has to happen here: feeding them int16 directly
        makes their peak normalisation silence the clip once the caller divides by
        32768 again.

        Each effect is drawn per clip; a shared impulse response and a shared stretch
        rate keep the interaural cues that carry azimuth intact.
        """
        cfg = self.cfg
        if cfg.reverb_prob <= 0 and cfg.noise_prob <= 0 and cfg.stretch_prob <= 0:
            return wav
        was_int = not wav.is_floating_point()
        if was_int:
            wav = wav.to(torch.float32) / 32768.0
        n = wav.shape[0]
        if cfg.reverb_prob > 0:
            hit = torch.rand(n, generator=generator, device=DEVICE) < cfg.reverb_prob
            if bool(hit.any()):
                ir = AA.make_reverb_ir(n, generator, device=DEVICE,
                                       rt60_range=tuple(cfg.reverb_rt60),
                                       wet_range=tuple(cfg.reverb_wet))
                wav = torch.where(hit.view(-1, 1, 1), AA.apply_reverb(wav, ir), wav)
        if cfg.noise_prob > 0 and self.noise_bank is not None:
            hit = torch.rand(n, generator=generator, device=DEVICE) < cfg.noise_prob
            if bool(hit.any()):
                mixed = AA.add_background(wav, self.noise_bank, generator,
                                          snr_range=tuple(cfg.noise_snr))
                wav = torch.where(hit.view(-1, 1, 1), mixed, wav)
        if cfg.stretch_prob > 0:
            if float(torch.rand(1, generator=generator, device=DEVICE)) < cfg.stretch_prob:
                wav = AA.time_stretch(wav, generator, rate_range=tuple(cfg.stretch_range))
        if was_int:
            wav = (wav.clamp(-1.0, 1.0) * 32768.0).round().clamp(-32768, 32767).to(torch.int16)
        return wav

    def batch_features(self, wav_int16, *, train: bool, filter_augment=None):
        fa = self.cfg.filter_augment if filter_augment is None else filter_augment
        wav = wav_int16.to(torch.float32) / 32768.0
        spectra = self.extractor.stft(wav)
        if train and fa:
            gain = FT.filter_augment_gain(wav.shape[0], spectra.shape[-2], self.gen,
                                          device=DEVICE, n_bands=4, db_range=6.0)
            spectra = spectra * gain.unsqueeze(1).unsqueeze(-1)
        spatial = self.extractor.from_spectra(spectra)
        semantic = semantic_features(spectra, self.mel) if self.cfg.dual_branch else None
        if train and self.cfg.spec_augment:
            spatial = FT.spec_augment(spatial, self.gen)
            if semantic is not None:
                semantic = FT.spec_augment(semantic, self.gen)
        return spatial, semantic

    # ---------------------------------------------------------------- training
    def train(self, verbose=True):
        cfg = self.cfg
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr,
                                      weight_decay=cfg.weight_decay)
        criterion = nn.CrossEntropyLoss()
        per_sample_ce = nn.CrossEntropyLoss(reduction="none")
        shared = self.model.shared_parameters()
        history, best, diagnostics = [], (-1.0, None), []

        task_weights = None
        if cfg.use_gradnorm:
            task_weights = torch.nn.Parameter(torch.ones(2, device=DEVICE))
            weight_optimizer = torch.optim.Adam([task_weights], lr=cfg.gradnorm_lr)
            initial_losses = None
            gradnorm_target = [p for p in shared if p.dim() == 4][-1]

        n = len(self.fit_rows)
        for epoch in range(1, cfg.epochs + 1):
            stage1 = epoch <= cfg.stage1_epochs
            if cfg.az_ramp_epochs > 0 and not stage1:
                progress = min(1.0, (epoch - cfg.stage1_epochs) / cfg.az_ramp_epochs)
            else:
                progress = 1.0
            lambda_az = 0.0 if (stage1 or cfg.class_only) else progress
            if cfg.freeze_epochs > 0:
                frozen = cfg.stage1_epochs < epoch <= cfg.stage1_epochs + cfg.freeze_epochs
                for p in self.semantic_params():
                    p.requires_grad_(not frozen)

            self.model.train()
            perm = torch.randperm(n, generator=self.gen, device=DEVICE)
            loss_sum, cos_sum, conflict, batches = 0.0, 0.0, 0, 0
            for start in range(0, n, cfg.batch_size):
                idx = perm[start:start + cfg.batch_size]
                wav = self.train_wav[self.fit_rows[idx]]
                y_class, y_az = self.fit_class[idx], self.fit_az[idx]
                if cfg.swap_prob > 0:
                    swap = torch.rand(len(idx), generator=self.gen, device=DEVICE) < cfg.swap_prob
                    wav = FT.swap_waveform(wav, swap)
                    y_az = torch.where(swap, self.mirror[y_az], y_az)

                clean_wav = wav
                wav = self.acoustic_augment(wav, self.gen)
                spatial, semantic = self.batch_features(wav, train=True)
                sound_logits, az_logits, embedding = self.model(spatial, semantic)

                if cfg.use_groupdro and self.fit_group is not None:
                    per = per_sample_ce(sound_logits, y_class) + \
                          lambda_az * per_sample_ce(az_logits, y_az)
                    groups = self.fit_group[idx]
                    losses_g, present = [], []
                    for g in range(self.n_groups):
                        m = groups == g
                        if bool(m.any()):
                            losses_g.append(per[m].mean()); present.append(g)
                    with torch.no_grad():
                        for g, lg in zip(present, losses_g):
                            self.dro_q[g] = self.dro_q[g] * torch.exp(cfg.groupdro_eta * lg)
                        self.dro_q /= self.dro_q.sum()
                    loss_class = sum(self.dro_q[g] * lg for g, lg in zip(present, losses_g)) \
                                 * self.n_groups
                    loss_az = torch.zeros((), device=DEVICE)
                else:
                    loss_class = criterion(sound_logits, y_class)
                    loss_az = lambda_az * criterion(az_logits, y_az)

                extra = torch.zeros((), device=DEVICE)
                if cfg.lambda_supcon > 0 and self.model.projection is not None:
                    z = self.model.projection(embedding)
                    if cfg.supcon_two_views:
                        spatial2, semantic2 = self.batch_features(wav, train=True)
                        emb2 = self.model.semantic_embedding(semantic2)
                        z = torch.cat([z, self.model.projection(emb2)], dim=0)
                        labels = torch.cat([y_class, y_class])
                    else:
                        labels = y_class
                    extra = extra + cfg.lambda_supcon * supcon_loss(
                        z, labels, cfg.supcon_temperature)
                if cfg.lambda_kd > 0 and self.teacher is not None:
                    with torch.no_grad():
                        if cfg.teacher_clean_input:
                            # Stable target from the un-corrupted clip: the student has
                            # to match it through reverb, noise and masking.
                            t_spatial, t_semantic = self.batch_features(
                                clean_wav, train=False)
                        else:
                            t_spatial, t_semantic = spatial, semantic
                        t_logits = self.teacher(t_spatial, t_semantic)[0]
                    T = cfg.kd_temperature
                    extra = extra + cfg.lambda_kd * (T * T) * nn.functional.kl_div(
                        torch.log_softmax(sound_logits / T, -1),
                        torch.softmax(t_logits / T, -1), reduction="batchmean")

                optimizer.zero_grad(set_to_none=True)
                if cfg.use_gradnorm and lambda_az > 0:
                    if initial_losses is None:
                        initial_losses = torch.tensor(
                            [float(loss_class.detach()), float(loss_az.detach())], device=DEVICE)
                    weighted = [task_weights[0] * loss_class, task_weights[1] * loss_az]
                    norms = torch.stack([
                        torch.autograd.grad(w, gradnorm_target, retain_graph=True,
                                            create_graph=True)[0].norm() for w in weighted])
                    with torch.no_grad():
                        ratio = torch.stack([loss_class.detach(), loss_az.detach()]) / \
                                initial_losses.clamp_min(1e-8)
                        target = norms.mean() * (ratio / ratio.mean()).pow(cfg.gradnorm_alpha)
                    weight_optimizer.zero_grad(set_to_none=True)
                    (norms - target).abs().sum().backward(retain_graph=True)
                    weight_optimizer.step()
                    with torch.no_grad():
                        task_weights.clamp_(min=1e-3)
                        task_weights.mul_(2.0 / task_weights.sum())
                    total = task_weights[0].detach() * loss_class + \
                            task_weights[1].detach() * loss_az + extra
                    optimizer.zero_grad(set_to_none=True)
                    total.backward()
                    loss_value = float(total.detach())
                elif (cfg.use_pcgrad or cfg.grad_diagnostic) and lambda_az > 0:
                    task_grads = flat_grads([loss_class, loss_az], shared, retain_last=True)
                    denom = task_grads[0].norm() * task_grads[1].norm() + 1e-12
                    cosine = float(torch.dot(task_grads[0], task_grads[1]) / denom)
                    cos_sum += cosine; conflict += int(cosine < 0); batches += 1
                    if cfg.use_pcgrad:
                        write_grads(pcgrad_project(task_grads), shared)
                        head_loss = loss_class + loss_az + extra
                        head_params = [p for p in self.model.parameters()
                                       if all(p is not s for s in shared)]
                        if head_params:
                            grads = torch.autograd.grad(head_loss, head_params,
                                                        allow_unused=True, retain_graph=True)
                            for p, g in zip(head_params, grads):
                                p.grad = torch.zeros_like(p) if g is None else g.clone()
                        if float(extra) != 0.0:
                            extra.backward(retain_graph=True)
                    else:
                        (loss_class + loss_az + extra).backward()
                    loss_value = float((loss_class + loss_az).detach())
                else:
                    total = loss_class + loss_az + extra
                    total.backward()
                    loss_value = float(total.detach())

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                optimizer.step()
                loss_sum += loss_value * len(idx)

            record = {"epoch": epoch, "loss": loss_sum / n, "lambda_az": lambda_az}
            if batches:
                record.update({"grad_cosine": cos_sum / batches,
                               "conflict_ratio": conflict / batches})
                diagnostics.append(record["grad_cosine"])
            if not cfg.class_only:
                scored = self.score(self.evaluate())
                key = scored[self.primary_key()]["joint"]
                record.update({k: v["joint"] for k, v in scored.items()})
            else:
                key = self.class_only_score()
                record["class_macro_f1"] = key
            if key > best[0] and not stage1:
                best = (key, {k: v.detach().clone() for k, v in self.model.state_dict().items()})
            history.append(record)
            if verbose:
                bits = f"  epoch={epoch:02d} loss={record['loss']:.4f} score={key:.4f}"
                if "grad_cosine" in record:
                    bits += f" cos={record['grad_cosine']:+.3f} conflict={record['conflict_ratio']:.2f}"
                print(bits, flush=True)
        if best[1] is not None:
            self.model.load_state_dict(best[1])
        for p in self.model.parameters():
            p.requires_grad_(True)
        return history, best[0]

    def semantic_params(self):
        if self.cfg.dual_branch:
            return list(self.model.semantic.parameters())
        return list(self.model.net.stem.parameters()) + list(self.model.net.blocks.parameters())

    def primary_key(self):
        return ("metric" if self.cfg.metric_decoder else "argmax") + \
               ("+tta" if self.cfg.mirror_tta else "")

    # -------------------------------------------------------------- evaluation
    @torch.inference_mode()
    def evaluate(self, rows=None, store=None, corrupt: bool = False):
        """``corrupt`` applies a fixed reverb-plus-noise perturbation to the held-out
        clips, simulating the recording-condition shift that the clean split cannot show."""
        rows = self.val_rows if rows is None else rows
        store = self.train_wav if store is None else store
        self.model.eval()
        corrupt_gen = torch.Generator(device=DEVICE).manual_seed(12345)
        bank = self.noise_bank
        if corrupt and bank is None:
            bank = AA.build_noise_bank(self.corpus.train_wav, self.extractor, device=DEVICE)
        out = {k: [] for k in ("sound", "az", "sound_swap", "az_swap")}
        for start in range(0, len(rows), 256):
            wav = store[rows[start:start + 256]]
            if corrupt:
                wav = wav.to(torch.float32) / 32768.0
                ir = AA.make_reverb_ir(wav.shape[0], corrupt_gen, device=DEVICE,
                                       rt60_range=(0.25, 0.40), wet_range=(0.30, 0.50))
                wav = AA.add_background(AA.apply_reverb(wav, ir), bank, corrupt_gen,
                                        snr_range=(8.0, 18.0))
                wav = (wav.clamp(-1.0, 1.0) * 32768.0).round().clamp(
                    -32768, 32767).to(torch.int16)
            spatial, semantic = self.batch_features(wav, train=False)
            s, a, _ = self.model(spatial, semantic)
            out["sound"].append(s.float().cpu()); out["az"].append(a.float().cpu())
            mask = torch.ones(len(wav), dtype=torch.bool, device=DEVICE)
            sp2, se2 = self.batch_features(FT.swap_waveform(wav, mask), train=False)
            s2, a2, _ = self.model(sp2, se2)
            out["sound_swap"].append(s2.float().cpu()); out["az_swap"].append(a2.float().cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items()}

    def posteriors(self, logits, *, tta):
        soft = lambda z: torch.softmax(torch.from_numpy(z), dim=-1).numpy()
        p_class, p_az = soft(logits["sound"]), soft(logits["az"])
        if not tta:
            return p_class, p_az
        mi = mirror_index()
        return (p_class + soft(logits["sound_swap"])) / 2, \
               (p_az + soft(logits["az_swap"])[:, mi]) / 2

    def score(self, logits, true_class=None, true_az=None):
        true_class = self.val_class if true_class is None else true_class
        true_az = self.val_az if true_az is None else true_az
        U = utility_matrix()
        results = {}
        for tta in (False, True):
            p_class, p_az = self.posteriors(logits, tta=tta)
            pred_class = p_class.argmax(-1)
            for name, decode in (("argmax", decode_argmax),
                                 ("metric", lambda p: decode_expected_utility(p, U))):
                results[name + ("+tta" if tta else "")] = full_metrics(
                    true_class, true_az, pred_class, decode(p_az))
        return results

    @torch.inference_mode()
    def class_only_score(self):
        self.model.eval()
        preds = []
        for start in range(0, len(self.val_rows), 256):
            wav = self.train_wav[self.val_rows[start:start + 256]]
            spatial, semantic = self.batch_features(wav, train=False)
            preds.append(self.model(spatial, semantic)[0].argmax(-1).cpu().numpy())
        pred = np.concatenate(preds)
        f1 = []
        for c in range(len(SOUND_CLASSES)):
            tp = int(np.sum((pred == c) & (self.val_class == c)))
            fp = int(np.sum((pred == c) & (self.val_class != c)))
            fn = int(np.sum((pred != c) & (self.val_class == c)))
            d = 2 * tp + fp + fn
            f1.append(2 * tp / d if d else 0.0)
        return float(np.mean(f1))

    def complexity(self):
        if self.cfg.dual_branch:
            return dual_branch_complexity(self.model, mirror_tta=self.cfg.mirror_tta)
        macs = count_macs(self.model.net, (5, 64, 201))
        passes = 2 if self.cfg.mirror_tta else 1
        return {"params": count_parameters(self.model), "semantic_mmac": 0.0,
                "spatial_mmac": macs / 1e6, "single_forward_mmac": macs / 1e6,
                "forward_passes": passes, "total_inference_mmac": passes * macs / 1e6}

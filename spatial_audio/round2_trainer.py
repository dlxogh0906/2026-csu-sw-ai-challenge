"""Round-2 trainer: gradient surgery, curriculum, dual branch, SupCon, GroupDRO, KD.

Everything the current strong baseline does (L/R swap, common-mode FilterAugment,
SpecAugment, metric-aware decoding, mirror TTA) stays on unless a config turns it
off, so each experiment differs from the reference by one idea.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import acoustic_aug as AA
from . import features as FT
from .data import ROOT, Corpus, to_float, to_int16
from .dual_branch import DualBranchNet, SemanticCNN, dual_branch_complexity, semantic_features
from .gradients import GradNorm, flat_grads, pcgrad_project, write_grads
from .losses import distillation_loss, supcon_loss
from .metrics import AZIMUTHS, SOUND_CLASSES, class_f1_scores, mirror_index
from .models import SpatialCNN, count_macs, count_parameters
from .scoring import ScoringMixin

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROUND2_DIR = ROOT / "results" / "round2"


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
    class_only: bool = False  # for training a class specialist teacher
    teacher_clean_input: bool = False  # teacher scores the un-corrupted clip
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

    def __init__(
        self, *, spatial_channels=5, num_classes=8, num_azimuths=25, dropout=0.15, supcon_dim=0
    ):
        super().__init__()
        self.net = SpatialCNN(
            input_channels=spatial_channels,
            num_classes=num_classes,
            num_azimuths=num_azimuths,
            dropout=dropout,
        )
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

    def __init__(self, width=1.6, num_classes=8, num_azimuths=25, dropout=0.15, backbone="ds_cnn"):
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
# Trainer
# --------------------------------------------------------------------------- #
class V2Experiment(ScoringMixin):
    def __init__(
        self,
        cfg: V2Config,
        corpus: Corpus,
        fit_frame=None,
        val_frame=None,
        group_labels: np.ndarray | None = None,
    ):
        self.cfg, self.corpus = cfg, corpus
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        torch.cuda.manual_seed_all(cfg.seed)
        self.gen = torch.Generator(device=DEVICE).manual_seed(cfg.seed)
        self.extractor = FT.SpatialFeatureExtractor(device=DEVICE)
        self.mel = self.extractor.mel

        if cfg.dual_branch:
            self.model = DualBranchNet(
                semantic_backbone=cfg.semantic_backbone,
                semantic_width=cfg.semantic_width,
                num_classes=len(SOUND_CLASSES),
                num_azimuths=len(AZIMUTHS),
                dropout=cfg.dropout,
                late_fusion=cfg.late_fusion,
                use_eca=cfg.use_eca,
                supcon_dim=cfg.supcon_dim if cfg.lambda_supcon > 0 else 0,
            ).to(DEVICE)
        else:
            self.model = SingleBranchNet(dropout=cfg.dropout).to(DEVICE)

        self.teacher = None
        if cfg.lambda_kd > 0 and cfg.teacher_run:
            self.teacher = ClassSpecialist(cfg.teacher_width, backbone=cfg.teacher_backbone).to(
                DEVICE
            )
            self.teacher.load_state_dict(
                torch.load(ROUND2_DIR / cfg.teacher_run / "teacher.pt", map_location=DEVICE)
            )
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad_(False)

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
            self.noise_bank = AA.build_noise_bank(corpus.train_wav, self.extractor, device=DEVICE)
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
            wav = to_float(wav)
        n = wav.shape[0]
        if cfg.reverb_prob > 0:
            hit = torch.rand(n, generator=generator, device=DEVICE) < cfg.reverb_prob
            if bool(hit.any()):
                ir = AA.make_reverb_ir(
                    n,
                    generator,
                    device=DEVICE,
                    rt60_range=tuple(cfg.reverb_rt60),
                    wet_range=tuple(cfg.reverb_wet),
                )
                wav = torch.where(hit.view(-1, 1, 1), AA.apply_reverb(wav, ir), wav)
        if cfg.noise_prob > 0 and self.noise_bank is not None:
            hit = torch.rand(n, generator=generator, device=DEVICE) < cfg.noise_prob
            if bool(hit.any()):
                mixed = AA.add_background(
                    wav, self.noise_bank, generator, snr_range=tuple(cfg.noise_snr)
                )
                wav = torch.where(hit.view(-1, 1, 1), mixed, wav)
        if cfg.stretch_prob > 0:
            if float(torch.rand(1, generator=generator, device=DEVICE)) < cfg.stretch_prob:
                wav = AA.time_stretch(wav, generator, rate_range=tuple(cfg.stretch_range))
        if was_int:
            wav = to_int16(wav)
        return wav

    def batch_features(self, wav_int16, *, train: bool, filter_augment=None):
        fa = self.cfg.filter_augment if filter_augment is None else filter_augment
        wav = to_float(wav_int16)
        spectra = self.extractor.stft(wav)
        if train and fa:
            gain = FT.filter_augment_gain(
                wav.shape[0], spectra.shape[-2], self.gen, device=DEVICE, n_bands=4, db_range=6.0
            )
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
        """Train, restore the best epoch's weights, and return (history, best score)."""
        cfg = self.cfg
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        shared = self.model.shared_parameters()
        gradnorm = (
            GradNorm(shared, alpha=cfg.gradnorm_alpha, lr=cfg.gradnorm_lr, device=DEVICE)
            if cfg.use_gradnorm
            else None
        )
        history, best_score, best_state = [], -1.0, None

        for epoch in range(1, cfg.epochs + 1):
            stage1 = epoch <= cfg.stage1_epochs
            lambda_az = self.azimuth_weight(epoch)
            if cfg.freeze_epochs > 0:
                self.set_semantic_frozen(
                    cfg.stage1_epochs < epoch <= cfg.stage1_epochs + cfg.freeze_epochs
                )

            record = {"epoch": epoch, **self.train_epoch(optimizer, shared, gradnorm, lambda_az)}
            if cfg.class_only:
                score = self.class_only_score()
                record["class_macro_f1"] = score
            else:
                scored = self.score(self.evaluate())
                score = scored[self.primary_key()]["joint"]
                record.update({k: v["joint"] for k, v in scored.items()})
            history.append(record)

            if score > best_score and not stage1:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            if verbose:
                self.print_epoch(record, score)

        if best_state is not None:
            self.model.load_state_dict(best_state)
        for p in self.model.parameters():
            p.requires_grad_(True)
        return history, best_score

    def train_epoch(self, optimizer, shared, gradnorm, lambda_az) -> dict:
        cfg = self.cfg
        self.model.train()
        n = len(self.fit_rows)
        perm = torch.randperm(n, generator=self.gen, device=DEVICE)
        loss_sum, cosines = 0.0, []
        for start in range(0, n, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            clean_wav, y_class, y_az = self.sample_batch(idx)
            wav = self.acoustic_augment(clean_wav, self.gen)
            spatial, semantic = self.batch_features(wav, train=True)
            sound_logits, az_logits, embedding = self.model(spatial, semantic)

            loss_class, loss_az = self.task_losses(
                idx, sound_logits, az_logits, y_class, y_az, lambda_az
            )
            extra = torch.zeros((), device=DEVICE)
            if cfg.lambda_supcon > 0 and self.model.projection is not None:
                extra = extra + cfg.lambda_supcon * self.contrastive_loss(wav, embedding, y_class)
            if cfg.lambda_kd > 0 and self.teacher is not None:
                teacher_logits = self.teacher_logits(clean_wav, spatial, semantic)
                extra = extra + cfg.lambda_kd * distillation_loss(
                    sound_logits, teacher_logits, cfg.kd_temperature
                )

            optimizer.zero_grad(set_to_none=True)
            if gradnorm is not None and lambda_az > 0:
                total = gradnorm.weighted_loss(loss_class, loss_az) + extra
                optimizer.zero_grad(set_to_none=True)
                total.backward()
            elif (cfg.use_pcgrad or cfg.grad_diagnostic) and lambda_az > 0:
                cosines.append(self.backward_per_task(loss_class, loss_az, extra, shared))
                total = loss_class + loss_az
            else:
                total = loss_class + loss_az + extra
                total.backward()

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(total.detach()) * len(idx)

        record = {"loss": loss_sum / n, "lambda_az": lambda_az}
        if cosines:
            record["grad_cosine"] = sum(cosines) / len(cosines)
            record["conflict_ratio"] = sum(c < 0 for c in cosines) / len(cosines)
        return record

    def azimuth_weight(self, epoch: int) -> float:
        """Azimuth loss weight: 0 in stage 1, then an optional linear ramp to 1 (E9)."""
        cfg = self.cfg
        if epoch <= cfg.stage1_epochs or cfg.class_only:
            return 0.0
        if cfg.az_ramp_epochs > 0:
            return min(1.0, (epoch - cfg.stage1_epochs) / cfg.az_ramp_epochs)
        return 1.0

    def set_semantic_frozen(self, frozen: bool):
        for p in self.semantic_params():
            p.requires_grad_(not frozen)

    def sample_batch(self, idx):
        """Waveforms and labels, with a random L/R swap that negates the azimuth."""
        wav = self.train_wav[self.fit_rows[idx]]
        y_class, y_az = self.fit_class[idx], self.fit_az[idx]
        if self.cfg.swap_prob > 0:
            swap = torch.rand(len(idx), generator=self.gen, device=DEVICE) < self.cfg.swap_prob
            wav = FT.swap_waveform(wav, swap)
            y_az = torch.where(swap, self.mirror[y_az], y_az)
        return wav, y_class, y_az

    def task_losses(self, idx, sound_logits, az_logits, y_class, y_az, lambda_az):
        if self.cfg.use_groupdro and self.fit_group is not None:
            # GroupDRO weighs both tasks per group, so they come back as one loss.
            per_sample = nn.functional.cross_entropy(
                sound_logits, y_class, reduction="none"
            ) + lambda_az * nn.functional.cross_entropy(az_logits, y_az, reduction="none")
            return self.groupdro_loss(per_sample, self.fit_group[idx]), torch.zeros(
                (), device=DEVICE
            )
        return nn.functional.cross_entropy(
            sound_logits, y_class
        ), lambda_az * nn.functional.cross_entropy(az_logits, y_az)

    def groupdro_loss(self, per_sample, groups):
        """Upweight the nuisance groups with the highest loss (E12)."""
        present = [g for g in range(self.n_groups) if bool((groups == g).any())]
        losses = [per_sample[groups == g].mean() for g in present]
        with torch.no_grad():
            for g, loss in zip(present, losses):
                self.dro_q[g] = self.dro_q[g] * torch.exp(self.cfg.groupdro_eta * loss)
            self.dro_q /= self.dro_q.sum()
        return sum(self.dro_q[g] * loss for g, loss in zip(present, losses)) * self.n_groups

    def contrastive_loss(self, wav, embedding, y_class):
        z, labels = self.model.projection(embedding), y_class
        if self.cfg.supcon_two_views:
            _, semantic = self.batch_features(wav, train=True)
            second = self.model.projection(self.model.semantic_embedding(semantic))
            z, labels = torch.cat([z, second], dim=0), torch.cat([y_class, y_class])
        return supcon_loss(z, labels, self.cfg.supcon_temperature)

    @torch.no_grad()
    def teacher_logits(self, clean_wav, spatial, semantic):
        if self.cfg.teacher_clean_input:
            # Stable target from the un-corrupted clip: the student has to match it
            # through reverb, noise and masking.
            spatial, semantic = self.batch_features(clean_wav, train=False)
        return self.teacher(spatial, semantic)[0]

    def backward_per_task(self, loss_class, loss_az, extra, shared) -> float:
        """Backward pass with per-task gradients; returns their cosine similarity (E8)."""
        g_class, g_az = flat_grads([loss_class, loss_az], shared, retain_last=True)
        cosine = float(torch.dot(g_class, g_az) / (g_class.norm() * g_az.norm() + 1e-12))
        if not self.cfg.use_pcgrad:
            (loss_class + loss_az + extra).backward()
            return cosine

        write_grads(pcgrad_project([g_class, g_az]), shared)
        shared_ids = {id(p) for p in shared}
        head_params = [p for p in self.model.parameters() if id(p) not in shared_ids]
        if head_params:
            grads = torch.autograd.grad(
                loss_class + loss_az + extra, head_params, allow_unused=True, retain_graph=True
            )
            for p, g in zip(head_params, grads):
                p.grad = torch.zeros_like(p) if g is None else g.clone()
        if float(extra) != 0.0:
            extra.backward(retain_graph=True)
        return cosine

    @staticmethod
    def print_epoch(record, score):
        line = f"  epoch={record['epoch']:02d} loss={record['loss']:.4f} score={score:.4f}"
        if "grad_cosine" in record:
            line += f" cos={record['grad_cosine']:+.3f} conflict={record['conflict_ratio']:.2f}"
        print(line, flush=True)

    def semantic_params(self):
        return (
            list(self.model.semantic.parameters())
            if self.cfg.dual_branch
            else self.model.shared_parameters()
        )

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
            wav = store[rows[start : start + 256]]
            if corrupt:
                wav = to_float(wav)
                ir = AA.make_reverb_ir(
                    wav.shape[0],
                    corrupt_gen,
                    device=DEVICE,
                    rt60_range=(0.25, 0.40),
                    wet_range=(0.30, 0.50),
                )
                wav = AA.add_background(
                    AA.apply_reverb(wav, ir), bank, corrupt_gen, snr_range=(8.0, 18.0)
                )
                wav = to_int16(wav)
            spatial, semantic = self.batch_features(wav, train=False)
            s, a, _ = self.model(spatial, semantic)
            out["sound"].append(s.float().cpu())
            out["az"].append(a.float().cpu())
            mask = torch.ones(len(wav), dtype=torch.bool, device=DEVICE)
            sp2, se2 = self.batch_features(FT.swap_waveform(wav, mask), train=False)
            s2, a2, _ = self.model(sp2, se2)
            out["sound_swap"].append(s2.float().cpu())
            out["az_swap"].append(a2.float().cpu())
        return {k: torch.cat(v).numpy() for k, v in out.items()}

    @torch.inference_mode()
    def class_only_score(self):
        self.model.eval()
        preds = []
        for start in range(0, len(self.val_rows), 256):
            wav = self.train_wav[self.val_rows[start : start + 256]]
            spatial, semantic = self.batch_features(wav, train=False)
            preds.append(self.model(spatial, semantic)[0].argmax(-1).cpu().numpy())
        return float(np.mean(class_f1_scores(self.val_class, np.concatenate(preds))))

    def complexity(self):
        if self.cfg.dual_branch:
            return dual_branch_complexity(self.model, mirror_tta=self.cfg.mirror_tta)
        macs = count_macs(self.model.net, (5, 64, 201))
        passes = 2 if self.cfg.mirror_tta else 1
        return {
            "params": count_parameters(self.model),
            "semantic_mmac": 0.0,
            "spatial_mmac": macs / 1e6,
            "single_forward_mmac": macs / 1e6,
            "forward_passes": passes,
            "total_inference_mmac": passes * macs / 1e6,
        }

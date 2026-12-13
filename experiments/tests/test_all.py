"""Unit tests required by the experiment protocol."""
import numpy as np
import torch
import pytest

from experiments.spatial.metrics import (AZIMUTHS, SOUND_CLASSES, joint_macro_f1,
                                         utility, utility_matrix, mirror_index,
                                         decode_argmax, decode_expected_utility)
from experiments.spatial import features as FT
from experiments.spatial import baseline_ref as REF
from experiments.spatial.data import Corpus, to_float
from experiments.spatial.models import SpatialCNN, count_macs


# --------------------------------------------------------------------- metric
def _joint(true_c, true_a, pred_c, pred_a):
    return joint_macro_f1([true_c], [true_a], [pred_c], [pred_a])[1]


def test_metric_within_5_is_tp_at_every_tolerance():
    per_tol = _joint("speech", 0, "speech", 5)
    assert all(t > 0 for t in per_tol), per_tol


def test_metric_15_degrees_only_counts_at_20():
    per_tol = _joint("speech", 0, "speech", 15)
    assert per_tol[0] == 0.0 and per_tol[1] == 0.0 and per_tol[2] > 0.0


def test_metric_wrong_class_is_never_tp():
    assert all(t == 0.0 for t in _joint("speech", 0, "dog_bark", 0))


def test_extremes_are_160_degrees_apart_not_circular():
    """A circular distance would make -80 and +80 look 200-160=... adjacent."""
    assert abs(-80 - 80) == 160
    assert all(t == 0.0 for t in _joint("speech", -80, "speech", 80))
    assert utility(160.0) == 0.0
    assert utility_matrix()[0, -1] == 0.0     # -80 predicted, +80 true


def test_utility_thresholds():
    assert utility(5.0) == 1.0 and utility(5.1) == pytest.approx(2 / 3)
    assert utility(10.0) == pytest.approx(2 / 3) and utility(10.1) == pytest.approx(1 / 3)
    assert utility(20.0) == pytest.approx(1 / 3) and utility(20.1) == 0.0


def test_joint_matches_baseline_implementation_on_random_data():
    rng = np.random.default_rng(0)
    n = 500
    tc = rng.integers(0, 8, n); pc = rng.integers(0, 8, n)
    ta = rng.integers(0, 25, n); pa = rng.integers(0, 25, n)
    names = lambda x: [SOUND_CLASSES[i] for i in x]
    angles = lambda x: [AZIMUTHS[i] for i in x]
    ours = joint_macro_f1(names(tc), angles(ta), names(pc), angles(pa))[0]
    # Reference: the notebook's own loop, re-derived here.
    scores = []
    for tol in (5.0, 10.0, 20.0):
        matched = (np.array(names(tc)) == np.array(names(pc))) & (
            np.abs(np.array(angles(ta), float) - np.array(angles(pa), float)) <= tol)
        cs = []
        for label in SOUND_CLASSES:
            tp = int(np.sum(matched & (np.array(names(tc)) == label)))
            fn = int(np.sum(np.array(names(tc)) == label)) - tp
            fp = int(np.sum(np.array(names(pc)) == label)) - tp
            d = 2 * tp + fp + fn
            cs.append(2 * tp / d if d else 0.0)
        scores.append(float(np.mean(cs)))
    assert ours == pytest.approx(float(np.mean(scores)))


# --------------------------------------------------------------------- mirror
def test_every_azimuth_has_a_mirror():
    for a in AZIMUTHS:
        assert -a in AZIMUTHS


def test_mirror_is_an_involution():
    mi = mirror_index()
    assert np.array_equal(mi[mi], np.arange(len(AZIMUTHS)))
    for i, a in enumerate(AZIMUTHS):
        assert AZIMUTHS[mi[i]] == -a


# -------------------------------------------------------------------- decoder
def test_expected_utility_decoder_can_disagree_with_argmax():
    """Mass spread over neighbours should pull the decision toward the centre."""
    p = np.zeros((1, 25))
    idx = {a: i for i, a in enumerate(AZIMUTHS)}
    p[0, idx[-45]] = 0.34                 # lone modal spike, far from the rest
    for a, w in ((25, 0.22), (30, 0.22), (35, 0.22)):
        p[0, idx[a]] = w
    assert AZIMUTHS[decode_argmax(p)[0]] == -45
    assert AZIMUTHS[decode_expected_utility(p)[0]] == 30
    assert decode_argmax(p)[0] != decode_expected_utility(p)[0]


def test_decoder_is_a_no_op_on_one_hot_posteriors():
    """Ties inside the +/-5 degree plateau must resolve to the posterior mode."""
    p = np.eye(25)
    assert np.array_equal(decode_argmax(p), decode_expected_utility(p))


def test_decoder_has_no_left_right_bias_on_mirrored_posteriors():
    rng = np.random.default_rng(3)
    p = rng.dirichlet(np.ones(25) * 0.3, size=400)
    mi = mirror_index()
    forward = decode_expected_utility(p)
    backward = decode_expected_utility(p[:, mi])
    assert np.array_equal(mi[forward], backward)


# ------------------------------------------------------- feature equivalence
@pytest.fixture(scope="module")
def corpus():
    return Corpus()


def test_gpu_features_match_baseline_cpu_path(corpus):
    """The batched GPU extractor must reproduce the official per-clip features."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = np.arange(0, 12000, 1500)[:8]
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[rows]))).to(dev)
    ours = FT.SpatialFeatureExtractor(device=dev)(wav).cpu()
    cfg = FT.BASE_FEATURE_CONFIG
    ref = torch.stack([
        REF.extract_spatial_features(to_float(torch.from_numpy(np.asarray(corpus.train_wav[r]))),
                                     16000, cfg) for r in rows])
    assert ours.shape == ref.shape == (len(rows), 5, 64, 201)
    # float32 accumulation order differs between the CPU per-clip path and the
    # batched GPU einsum; the IPD ratio amplifies that near-silent bins.
    assert (ours - ref).abs().max() < 1e-3
    assert (ours - ref).abs().mean() < 1e-5


def test_feature_domain_swap_equals_waveform_swap(corpus):
    """Justifies using the cheap feature-domain mirror in E2/E3."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = np.arange(0, 12000, 971)[:8]
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[rows]))).to(dev)
    for mode, lags in (("none", 64), ("map", 64), ("compact", 64)):
        ext = FT.SpatialFeatureExtractor(gcc_mode=mode, gcc_lags=lags, device=dev)
        mask = torch.ones(len(rows), dtype=torch.bool, device=dev)
        from_waveform = ext(FT.swap_waveform(wav, mask))
        from_features = FT.swap_features(ext(wav), mask)
        diff = (from_waveform - from_features).abs()
        assert diff.max() < 1e-3, (mode, diff.max().item())


def test_swap_mask_leaves_unselected_items_untouched(corpus):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:6]))).to(dev)
    f = FT.SpatialFeatureExtractor(device=dev)(wav)
    mask = torch.tensor([True, False, True, False, True, False], device=dev)
    out = FT.swap_features(f, mask)
    assert torch.equal(out[1], f[1]) and torch.equal(out[3], f[3])
    assert not torch.equal(out[0], f[0])


# ------------------------------------------------------------------ gcc / nan
def test_gcc_shapes_and_ranges(corpus):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:16]))).to(dev)
    m = FT.SpatialFeatureExtractor(gcc_mode="map", device=dev)(wav)
    assert m.shape == (16, 6, 64, 201) and torch.isfinite(m).all()
    assert m[:, 5].abs().max() <= 1.5
    c = FT.SpatialFeatureExtractor(gcc_mode="compact", device=dev)(wav)
    assert c.shape == (16, 7, 64, 201) and torch.isfinite(c).all()
    assert c[:, 5].abs().max() <= 1.0 and c[:, 6].abs().max() <= 1.0


def test_features_are_finite_and_bounded(corpus):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:32]))).to(dev)
    f = FT.SpatialFeatureExtractor(device=dev)(wav)
    assert torch.isfinite(f).all()
    assert f[:, :3].abs().max() <= 1.0001 and f[:, 3:5].abs().max() <= 1.0001


def test_silent_input_does_not_produce_nan():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    f = FT.SpatialFeatureExtractor(device=dev)(torch.zeros(2, 2, 32000, device=dev))
    assert torch.isfinite(f).all()


def test_filter_augment_is_common_mode():
    """A shared EQ curve must disturb ILD far less than independent per-ear EQ.

    ILD is the dominant lateralisation cue, so the augmentation is only safe if
    it is genuinely common-mode.
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device=dev).manual_seed(0)
    wav = torch.randn(8, 2, 32000, generator=g, device=dev) * 0.1
    ext = FT.SpatialFeatureExtractor(device=dev)
    gain = FT.filter_augment_gain(8, 257, g, device=dev, n_bands=4, db_range=6.0)
    plain = ext(wav)
    common = ext(wav, eq_gain=gain)
    # Independent curves per ear: the thing we must NOT do.
    spectra = ext.stft(wav)
    other = FT.filter_augment_gain(8, 257, g, device=dev, n_bands=4, db_range=6.0)
    independent = ext.from_spectra(
        spectra * torch.stack([gain, other], dim=1).unsqueeze(-1))

    ild_common = (plain[:, 2] - common[:, 2]).abs().mean()
    ild_independent = (plain[:, 2] - independent[:, 2]).abs().mean()
    assert ild_common < 0.05
    assert ild_independent > 10 * ild_common
    assert (plain[:, 0] - common[:, 0]).abs().max() > 1e-3     # log-mel does change
    assert torch.isfinite(common).all()


# ------------------------------------------------------------------- capacity
def test_mac_counter_reproduces_official_baseline_figure():
    """Baseline docstring: 'designed for roughly 31 MMAC'."""
    macs = count_macs(REF.SpatialBaselineCNN(num_classes=8, num_azimuths=25), (5, 64, 201))
    assert 30e6 < macs < 32e6
    assert count_macs(SpatialCNN(input_channels=5), (5, 64, 201)) == macs


def test_every_candidate_fits_the_budget_with_mirror_tta():
    for ch in (5, 6, 7):
        for layers in (0, 1, 2):
            m = SpatialCNN(input_channels=ch, conformer_layers=layers)
            assert 2 * count_macs(m, (ch, 64, 201)) < 100e6


# ------------------------------------------------- acoustic nuisance augmentation
from experiments.spatial import acoustic_aug as AA


def _gen(seed=0, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    return torch.Generator(device=dev).manual_seed(seed), dev


def test_reverb_preserves_the_direct_path_and_stays_finite(corpus):
    g, dev = _gen()
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:8]).copy())).to(dev)
    ir = AA.make_reverb_ir(8, g, device=dev)
    assert (ir[:, 0] > 0.9).all(), "direct path must survive at roughly unit gain"
    out = AA.apply_reverb(wav, ir)
    assert out.shape == wav.shape and torch.isfinite(out).all()
    assert out.abs().max() <= 1.0001


def test_reverb_is_common_mode_and_keeps_ild(corpus):
    """One shared IR must leave the interaural level difference nearly untouched."""
    g, dev = _gen(1)
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:16]).copy())).to(dev)
    ext = FT.SpatialFeatureExtractor(device=dev)
    ir = AA.make_reverb_ir(16, g, device=dev)
    plain, wet = ext(wav), ext(AA.apply_reverb(wav, ir))
    shared = (plain[:, 2] - wet[:, 2]).abs().mean()

    # Independent per-ear impulse responses: what we must NOT do.
    ir2 = AA.make_reverb_ir(16, g, device=dev)
    left = AA.apply_reverb(wav[:, :1].repeat(1, 2, 1), ir)[:, :1]
    right = AA.apply_reverb(wav[:, 1:].repeat(1, 2, 1), ir2)[:, :1]
    independent = (plain[:, 2] - ext(torch.cat([left, right], dim=1))[:, 2]).abs().mean()
    assert shared < independent, (float(shared), float(independent))


def test_background_noise_respects_the_requested_snr(corpus):
    g, dev = _gen(2)
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:16]).copy())).to(dev)
    ext = FT.SpatialFeatureExtractor(device=dev)
    bank = AA.build_noise_bank(corpus.train_wav, ext, device=dev, n_clips=64)
    assert bank.ndim == 3 and bank.shape[1] == 2 and torch.isfinite(bank).all()
    quiet = AA.add_background(wav, bank, g, snr_range=(40.0, 40.0))
    loud = AA.add_background(wav, bank, g, snr_range=(0.0, 0.0))
    assert (quiet - wav).abs().mean() < (loud - wav).abs().mean()
    assert torch.isfinite(loud).all() and loud.abs().max() <= 1.0001


def test_time_stretch_keeps_shape_and_is_finite(corpus):
    g, dev = _gen(3)
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:8]).copy())).to(dev)
    for rate in ((0.9, 0.9), (1.0, 1.0), (1.1, 1.1)):
        out = AA.time_stretch(wav, g, rate_range=rate)
        assert out.shape == wav.shape and torch.isfinite(out).all()


def test_augmentations_flatten_the_time_axis(corpus):
    """The point of the augmentation: reduce time-axis variability, the cue that
    separates steady classes like engine from transient ones like speech."""
    g, dev = _gen(4)
    wav = to_float(torch.from_numpy(np.asarray(corpus.train_wav[:64]).copy())).to(dev)
    ext = FT.SpatialFeatureExtractor(device=dev)
    variability = lambda w: float(ext(w)[:, 0].std(dim=2).mean())
    plain = variability(wav)
    reverbed = variability(AA.apply_reverb(wav, AA.make_reverb_ir(64, g, device=dev,
                                                                 rt60_range=(0.3, 0.4),
                                                                 wet_range=(0.4, 0.5))))
    bank = AA.build_noise_bank(corpus.train_wav, ext, device=dev, n_clips=64)
    noised = variability(AA.add_background(wav, bank, g, snr_range=(5.0, 10.0)))
    assert reverbed < plain, (reverbed, plain)
    assert noised < plain, (noised, plain)


def test_acoustic_augment_preserves_loudness(corpus):
    """Regression: the helpers work in [-1,1], the store is int16. Converting in the
    wrong order silences the clip by a factor of 32768 once features are computed."""
    from dataclasses import replace as _replace
    from experiments.spatial.v2_train import V2Experiment
    from experiments_v2.run import CONFIGS
    cfg = _replace(CONFIGS["A1"], name="test_aug_scale", epochs=1, lambda_kd=0.0,
                   teacher_run="", reverb_prob=1.0, noise_prob=1.0, stretch_prob=1.0)
    exp = V2Experiment(cfg, corpus)
    raw = exp.train_wav[:16]
    out = exp.acoustic_augment(raw, exp.gen)
    assert out.dtype == raw.dtype, (out.dtype, raw.dtype)
    rms = lambda x: float(x.to(torch.float32).square().mean().sqrt())
    ratio = rms(out) / max(rms(raw), 1e-9)
    assert 0.3 < ratio < 3.0, f"loudness moved by {ratio:.4g}x"
    del exp.train_wav
    torch.cuda.empty_cache()

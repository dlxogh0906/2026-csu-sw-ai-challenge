"""Sequential ablation driver.  Usage: python -m experiments.round1.run E0 [E1 ...]"""

from __future__ import annotations

import json
import sys

from spatial_audio.data import Corpus
from spatial_audio.round1_trainer import ExperimentConfig, run

CONFIGS: dict[str, ExperimentConfig] = {
    "E0": ExperimentConfig(
        name="E0_baseline",
        hypothesis="Reproduce the official baseline unchanged as the reference point.",
    ),
    "E2": ExperimentConfig(
        name="E2_swap",
        metric_decoder=True,
        swap_prob=0.5,
        hypothesis="Stereo mirror symmetry is an exact label-preserving transform of this "
        "task, so training on (R, L, class, -theta) should double the effective "
        "data for localisation and remove the model's left/right asymmetry.",
    ),
    "E4A": ExperimentConfig(
        name="E4a_gcc_compact",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        gcc_mode="compact",
        hypothesis="Two compact GCC-PHAT channels (peak lag, peak sharpness) inject an "
        "explicit TDOA estimate that mel-band IPD only encodes implicitly, which "
        "should help most at the strict 5-degree tolerance.",
    ),
    "E4B": ExperimentConfig(
        name="E4b_gcc_map",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        gcc_mode="map",
        hypothesis="A full small-lag GCC-PHAT correlation map keeps the whole lag profile "
        "instead of collapsing it to a peak, at the cost of one extra channel.",
    ),
    "E5": ExperimentConfig(
        name="E5_filteraugment",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        filter_augment=True,
        fa_bands=4,
        fa_db_range=6.0,
        hypothesis="A random EQ curve applied identically to both ears perturbs timbre "
        "without touching the interaural cues, so it should regularise the sound "
        "class branch and add robustness to unseen recording chains.",
    ),
    "E6a": ExperimentConfig(
        name="E6a_metric_loss_0.1",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        lambda_utility=0.1,
        hypothesis="Rewarding expected metric utility during training should shape the "
        "azimuth posterior toward the tolerance bands the metric actually pays for.",
    ),
    "E6b": ExperimentConfig(
        name="E6b_metric_loss_0.3",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        lambda_utility=0.3,
        hypothesis="Same as E6a with a stronger weight on the utility term.",
    ),
    "E7a": ExperimentConfig(
        name="E7a_conformer_L1",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        filter_augment=True,
        conformer_layers=1,
        d_model=96,
        num_heads=4,
        conv_kernel=15,
        hypothesis="Global average pooling discards when in the clip the event happened. One "
        "tiny Conformer block over the 13-step time axis should let the model weight "
        "the frames where the source is actually active.",
    ),
    "E7b": ExperimentConfig(
        name="E7b_conformer_L2",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        filter_augment=True,
        conformer_layers=2,
        d_model=96,
        num_heads=4,
        conv_kernel=15,
        hypothesis="Same as E7a with two blocks, still far inside the MMAC budget.",
    ),
    "E7c": ExperimentConfig(
        name="E7c_conformer_L2_nofa",
        metric_decoder=True,
        mirror_tta=True,
        swap_prob=0.5,
        conformer_layers=2,
        d_model=96,
        num_heads=4,
        conv_kernel=15,
        hypothesis="Two Conformer blocks on the E3 base, to separate the Conformer effect "
        "from the FilterAugment effect.",
    ),
}


def main(names):
    corpus = Corpus()
    for n in names:
        payload = run(CONFIGS[n], corpus)
        p = payload["primary"]
        print(
            json.dumps(
                {
                    k: round(p[k], 4)
                    for k in (
                        "joint",
                        "joint@5",
                        "joint@10",
                        "joint@20",
                        "class_macro_f1",
                        "az_mae",
                        "az_exact_acc",
                    )
                },
                indent=None,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main(sys.argv[1:])

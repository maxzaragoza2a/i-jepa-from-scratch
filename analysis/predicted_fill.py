"""Visualise the predictions of the model on test images.

I-JEPA predicts embeddings, not pixels: there is no decoder. To see a
prediction, each masked patch is replaced by the patch of ANOTHER test image
whose embedding (target encoder) is nearest, in L2 distance, to the predicted
embedding (nearest-neighbour retrieval).

Rows: original image, what the model sees (context), prediction (context +
patches retrieved in the target blocks). A single mask for every image, as in
training.

Usage (from the project root):
    python analysis/predicted_fill.py
    python analysis/predicted_fill.py --seed 3 --images 3
    python analysis/predicted_fill.py --run cifar10_d128
    python analysis/predicted_fill.py --target-scale 0.07 0.10   # blocks 2x smaller
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jepa.config import DEFAULT_RUN, PRESETS, get_config  # noqa: E402
from jepa.data import build_probe_dataset  # noqa: E402
from jepa.masking import sample_masks  # noqa: E402
from jepa.model import JEPA  # noqa: E402
from jepa.train import checkpoint_path  # noqa: E402
from jepa.visualise import (BLOCK_COLOURS, block_bounds,  # noqa: E402
                            context_view, denormalise, patch_region)

# 2048 test images, i.e. 131k candidate patches on the 8x8 grid and 295k on
# the 12x12 grid (stl10_vits), whatever the batch size of the run.
BANK_IMAGES = 2048


def load_model(config, images, rng, run):
    """Same build sequence as in train.py, then load the weights of the run."""
    model = JEPA(config)
    model.init_target_encoder()
    model(images, *sample_masks(config, rng))
    model.load_weights(checkpoint_path(run, ROOT))
    return model


class PatchBank:
    """Target embedding and pixels of every patch of N test images of the run's dataset."""

    def __init__(self, model, config, num_images=BANK_IMAGES):
        test = build_probe_dataset(config, split="test").unbatch().take(num_images).batch(128)
        batches = [img for img, _ in test]
        self.batches = batches
        self.images = np.concatenate(batches)  # standardised
        self.pixels = denormalise(self.images, config)
        emb = np.concatenate([np.asarray(model.target_encoder(b, training=False)) for b in batches])
        self.emb = emb.reshape(len(self.images) * config.num_patches, -1)
        self.sq = (self.emb ** 2).sum(axis=1)
        self.owner = np.repeat(np.arange(len(self.images)), config.num_patches)
        self.config = config

    def __len__(self):
        return len(self.emb)

    def distances(self, query):
        """L2 distance (up to a constant) from query (D,) to every patch."""
        return self.sq - 2 * self.emb @ query

    def patch(self, flat_index):
        """Pixels of patch number flat_index of the bank."""
        image, token = divmod(int(flat_index), self.config.num_patches)
        rows, cols = patch_region(token, self.config)
        return self.pixels[image][rows, cols]


def predicted_tokens(model, images, context_indices, target_indices):
    """-> {token: (B, D)}, the prediction of every masked token.

    The target blocks can overlap: their predictions are averaged.
    """
    preds = model.predict_targets(images, context_indices, target_indices, training=False)
    sums, counts = {}, {}
    for block, pred in zip(target_indices, preds):
        pred = np.asarray(pred)
        for j, token in enumerate(block):
            sums[int(token)] = sums.get(int(token), 0) + pred[:, j]
            counts[int(token)] = counts.get(int(token), 0) + 1
    return {t: sums[t] / counts[t] for t in sums}


def fill_images(model, bank, images, context_indices, target_indices, exclude=None):
    """Fill the target blocks of each image by retrieval in the bank.

    Args:
        images: (B, H, W, C), standardised.
        exclude: for each image, its index in the bank (its own patches are
            then forbidden), or None if it is not in the bank.

    Returns:
        (fills, hits, total): filled images in [0, 1] and, if exclude is
        given, how many true patches are the nearest neighbour of their
        prediction, over the whole bank.
    """
    config = bank.config
    preds = predicted_tokens(model, images, context_indices, target_indices)
    originals = denormalise(images, config)
    fills, hits, total = [], 0, 0
    for i in range(len(images)):
        fill = context_view(originals[i], context_indices, config)
        for token, pred in preds.items():
            dist = bank.distances(pred[i])
            if exclude is not None:
                hits += int(np.argmin(dist) == exclude[i] * config.num_patches + token)
                total += 1
                dist[bank.owner == exclude[i]] = np.inf
            rows, cols = patch_region(token, config)
            fill[rows, cols] = bank.patch(np.argmin(dist))
        fills.append(fill)
    return fills, hits, total


def plot_fills(originals, fills, context_indices, target_indices, config, title, out,
               names=None):
    """3-row grid: original, context, prediction. Saved to out."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(originals)
    fig, axes = plt.subplots(3, n, figsize=(2.6 * n, 8.2), squeeze=False)
    labels = ["original image", f"seen by the model ({context_indices.size} patches)",
              "prediction (retrieval)"]
    for col in range(n):
        panels = [originals[col], context_view(originals[col], context_indices, config), fills[col]]
        for row, panel in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(panel, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(labels[row], fontsize=9)
        if names:
            axes[0, col].set_title(names[col], fontsize=8)
        for k, block in enumerate(target_indices):
            left, top, width, height = block_bounds(block, config)
            axes[2, col].add_patch(Rectangle(
                (left - 0.5, top - 0.5), width, height, fill=False, linewidth=1.4,
                edgecolor=BLOCK_COLOURS[k % len(BLOCK_COLOURS)]))
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"saved to {out}")


def mask_summary(context_indices, target_indices, config):
    hidden = np.unique(np.concatenate(target_indices)).size
    return f"{hidden} patches masked in {len(target_indices)} blocks (out of {config.num_patches})"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=DEFAULT_RUN, choices=sorted(PRESETS),
                        help="run to load (preset of jepa/config.py)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the mask and of the images")
    parser.add_argument("--images", type=int, default=3)
    parser.add_argument("--out", default=None,
                        help="output image (default: figures/<run>/predictions.png)")
    parser.add_argument("--target-scale", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="area of each target block as a fraction of the grid "
                             "(default: the training one, 0.15 0.20)")
    args = parser.parse_args()
    if args.out:
        out = args.out
    else:
        out = ROOT / "figures" / args.run / "predictions.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out = str(out)

    config = get_config(args.run)
    if args.target_scale:
        config.target_scale = tuple(args.target_scale)
    rng = np.random.default_rng(args.seed)
    first_batch = next(iter(build_probe_dataset(config, split="test")))[0]
    model = load_model(config, first_batch, rng, args.run)
    bank = PatchBank(model, config)

    context_indices, target_indices = sample_masks(config, rng)
    chosen = rng.choice(len(bank.images), size=args.images, replace=False)
    images = bank.images[chosen]

    fills, hits, total = fill_images(model, bank, images, context_indices, target_indices,
                                     exclude=chosen)
    title = (f"I-JEPA ({args.run}), test set  --  seed {args.seed}, "
             f"{mask_summary(context_indices, target_indices, config)}\n"
             f"each masked patch = patch of another image whose embedding is nearest "
             f"to the prediction\ntrue patch retrieved 1st among {len(bank) // 1000}k: "
             f"{100 * hits / total:.0f}% ({hits}/{total})")
    plot_fills(denormalise(images, config), fills, context_indices, target_indices, config,
               title, out)
    print(f"true patch in top-1: {hits}/{total} ({100 * hits / total:.1f}%)")


if __name__ == "__main__":
    main()

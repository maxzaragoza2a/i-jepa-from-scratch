"""Test the model on images from outside the dataset, put in images/.

Each image (.jpg, .jpeg, .png, .bmp, .webp) is cropped to a square (centre),
resized to the resolution of the run (32x32 for CIFAR-10, 64x64 for STL-10,
96x96 for stl10_vits), then handled as in analysis/predicted_fill.py: one
mask, the prediction of the target blocks, and the retrieval of the nearest
patches among the test images of the run's dataset.

The "true patch in top-1" score is computed too: the patches of the tested
image are added to the bank for this measure only.

Usage (from the project root):
    python analysis/predict_image.py                  # every image of images/
    python analysis/predict_image.py --seed 3
    python analysis/predict_image.py cat.jpg          # -> figures/<run>/cat.png
    python analysis/predict_image.py --run cifar10_d128
    python analysis/predict_image.py --target-scale 0.07 0.10   # blocks 2x smaller
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "images"
sys.path.insert(0, str(ROOT))

from jepa.config import DEFAULT_RUN, PRESETS, get_config  # noqa: E402
from jepa.masking import sample_masks  # noqa: E402
from predicted_fill import (PatchBank, fill_images, load_model,  # noqa: E402
                            mask_summary, plot_fills, predicted_tokens)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path, config):
    """File -> (image_size, image_size, 3) in [0, 1], centre-cropped then resized."""
    img = Image.open(path).convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    img = img.resize((config.image_size, config.image_size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


def standardise(images, config):
    return ((images - np.array(config.mean)) / np.array(config.std)).astype(np.float32)


def self_hits(model, bank, images, context_indices, target_indices):
    """How many true patches are the nearest neighbour of their prediction,
    in the test bank completed with the patches of the image itself."""
    config = bank.config
    own = np.asarray(model.target_encoder(images, training=False))  # (B, N, D)
    preds = predicted_tokens(model, images, context_indices, target_indices)
    hits = total = 0
    for i in range(len(images)):
        own_sq = (own[i] ** 2).sum(axis=1)
        for token, pred in preds.items():
            best_bank = bank.distances(pred[i]).min()
            own_dist = own_sq - 2 * own[i] @ pred[i]
            hits += int(np.argmin(own_dist) == token and own_dist[token] < best_bank)
            total += 1
    return hits, total


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="images of images/ to test (default: all)")
    parser.add_argument("--run", default=DEFAULT_RUN, choices=sorted(PRESETS),
                        help="run to load (preset of jepa/config.py)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the mask")
    parser.add_argument("--out", default=None,
                        help="output image (default: figures/<run>/<image>.png, "
                             "or images.png for several images)")
    parser.add_argument("--target-scale", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="area of each target block as a fraction of the grid "
                             "(default: the training one, 0.15 0.20)")
    args = parser.parse_args()
    paths = ([IMAGES / f for f in args.files] if args.files else
             sorted(p for p in IMAGES.iterdir() if p.suffix.lower() in EXTENSIONS))
    if not paths:
        sys.exit(f"No image found in {IMAGES}. Put a .jpg or a .png there.")
    if not args.out:
        name = paths[0].stem if len(paths) == 1 else "images"
        out = ROOT / "figures" / args.run / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        args.out = str(out)

    config = get_config(args.run)
    if args.target_scale:
        config.target_scale = tuple(args.target_scale)
    rng = np.random.default_rng(args.seed)
    originals = np.stack([load_image(p, config) for p in paths])
    images = standardise(originals, config)

    model = load_model(config, images, rng, args.run)
    bank = PatchBank(model, config)
    context_indices, target_indices = sample_masks(config, rng)

    fills, _, _ = fill_images(model, bank, images, context_indices, target_indices)
    hits, total = self_hits(model, bank, images, context_indices, target_indices)

    title = (f"I-JEPA ({args.run}), images outside {config.dataset}  --  seed {args.seed}, "
             f"{mask_summary(context_indices, target_indices, config)}\n"
             f"each masked patch = {config.dataset} test patch whose embedding is nearest "
             f"to the prediction\ntrue patch retrieved 1st (among {len(bank) // 1000}k + its "
             f"own): {100 * hits / total:.0f}% ({hits}/{total})")
    plot_fills(originals, fills, context_indices, target_indices, config, title, args.out,
               names=[p.name for p in paths])
    print(f"true patch in top-1: {hits}/{total} ({100 * hits / total:.1f}%)")


if __name__ == "__main__":
    main()

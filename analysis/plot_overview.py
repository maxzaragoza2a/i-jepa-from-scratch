"""Simplified overview of I-JEPA, from left to right.

A stripped-down version of plot_architecture.py, for a presentation: the
image, its masking, the two encoders drawn as stacked layers, the predictor,
and the comparison of the embeddings. The numbers (patches, context, layers)
come from the run's preset, the mask is a real draw.

Usage (from the project root):
    python analysis/plot_overview.py                     # stl10_vits
    python analysis/plot_overview.py --run cifar10_d128
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jepa.config import PRESETS, get_config  # noqa: E402
from jepa.masking import sample_masks  # noqa: E402
from plot_architecture import BLOCK_COLOURS, draw_image, load_thumbnail  # noqa: E402

BLUE = "#a6c8ff"
BLUE_DARK = "#78a9ff"
LAVENDER = "#d4bbff"
GREY_BLUE = "#c6d4e8"
PINK = "#ff8389"
PINK_LIGHT = "#ffb3b8"
GREEN = "#42be65"
TEXT = "#161616"
LINE = "#393939"


def label(ax, x, y, text, size=12, va="center", color=TEXT, **kw):
    ax.text(x, y, text, ha="center", va=va, fontsize=size, color=color, **kw)


def stack(ax, x, y, w, h, n, colour, dx=0.9, dy=0.9):
    """n layers stacked in depth; (x, y) = bottom-left corner of the first one."""
    for k in range(n):
        ax.add_patch(Rectangle((x + k * dx, y - k * dy), w, h, facecolor=colour,
                               edgecolor="white", lw=1.2, zorder=2 + k))
    return x + (n - 1) * dx + w, y - (n - 1) * dy  # right and bottom edges of the last one


def tokens(ax, x, ymid, n, colour, size=1.3, gap=0.35, edge="white"):
    """Column of n vectors (small squares), centred on ymid."""
    total = n * size + (n - 1) * gap
    y0 = ymid - total / 2
    for k in range(n):
        ax.add_patch(Rectangle((x, y0 + k * (size + gap)), size, size, facecolor=colour,
                               edgecolor=edge, lw=1.0, zorder=3))
    return y0, y0 + total


def dashed(ax, p, q, colour=LINE):
    ax.plot([p[0], q[0]], [p[1], q[1]], ls=(0, (4, 3)), color=colour, lw=1.1, zorder=1)


def arrow(ax, p, q, colour=LINE, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=colour,
                                 lw=1.3, ls=ls, connectionstyle=f"arc3,rad={rad}", zorder=1))


def brace(ax, x0, x1, y, text):
    ax.plot([x0, x0, x1, x1], [y + 1.0, y, y, y + 1.0], color=LINE, lw=1.1)
    label(ax, (x0 + x1) / 2, y - 2.6, text, size=12.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="stl10_vits", choices=sorted(PRESETS),
                        help="run whose dimensions are used (preset of jepa/config.py)")
    parser.add_argument("--image", default="bird1.jpg", help="image of images/ for the example")
    parser.add_argument("--seed", type=int, default=1, help="seed of the mask")
    parser.add_argument("--out", default=None, help="default: figures/<run>/overview.png (+ .svg)")
    args = parser.parse_args()

    c = get_config(args.run)
    rng = np.random.default_rng(args.seed)
    context, targets = sample_masks(c, rng)
    img = load_thumbnail(ROOT / "images" / args.image, c.image_size)

    fig = plt.figure(figsize=(17, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 170)
    ax.set_ylim(-1, 74)
    ax.axis("off")

    top, bot = 50, 21  # context branch / target branch

    # Input (1 unit = 0.1 inch on both axes: square extent = square image)
    label(ax, 11, 45.5, "Input", size=14)
    draw_image(ax, img, (2, 20, 25, 43), c, context, targets, "full")
    label(ax, 11, 22.6, f"{c.num_patches} patches ({c.grid_size}×{c.grid_size})", size=10.5)
    label(ax, 11, 20.2, f"{len(targets)} target blocks in colour", size=10.5)

    # Masking: thumbnail of the context
    draw_image(ax, img, (30, 42, top - 6, top + 6), c, context, targets, "context")
    label(ax, 36, top + 8.2, "Masking", size=12.5)
    label(ax, 36, top - 8.0, f"context: {len(context)} patches", size=10.5)
    arrow(ax, (20, 39), (29.5, top - 1))
    arrow(ax, (20, 29), (46.5, bot + 1))

    # Context encoder: stacked layers
    n = 6
    right, low = stack(ax, 48, top - 4.5, 9, 10, n, BLUE)
    dashed(ax, (42, top + 3), (48, top + 3))
    dashed(ax, (42, top - 3), (48, top - 4.5))
    label(ax, 55, top + 8.8, "Context encoder", size=12.5)
    label(ax, 55, low - 2.4, f"ViT · {c.depth} blocks", size=10.5)

    # Context embeddings
    tx = 73
    y0, y1 = tokens(ax, tx, top, 9, BLUE_DARK)
    dashed(ax, (right, top + 3), (tx, y1))
    dashed(ax, (right, low + 1), (tx, y0))
    label(ax, tx + 0.65, y1 + 4.0, f"{len(context)} embeddings", size=10.5)
    label(ax, tx + 0.65, y1 + 1.8, f"of size {c.embed_dim}", size=10.5)

    # Predictor
    px = 83
    pright, plow = stack(ax, px, top - 3.5, 7, 8, 4, LAVENDER)
    dashed(ax, (tx + 1.3, y1), (px, top + 4.5))
    dashed(ax, (tx + 1.3, y0), (px, top - 3.5))
    label(ax, px + 5, top + 8.8, "Predictor", size=12.5)
    label(ax, px + 5, plow - 2.4, f"{c.predictor_depth} blocks", size=10.5)
    label(ax, px + 5, plow - 4.6, "+ position of the block\nto guess", size=10, style="italic", va="top")

    # Predictions
    qx = 104
    q0, q1 = tokens(ax, qx, top, 5, PINK)
    dashed(ax, (pright, top + 3), (qx, q1))
    dashed(ax, (pright, plow + 1), (qx, q0))
    label(ax, qx + 0.65, q1 + 2.6, "Predictions", size=12.5)

    # Target branch
    tright, tlow = stack(ax, 48, bot - 4.5, 9, 10, n, GREY_BLUE)
    label(ax, 55, tlow - 2.4, "Target encoder", size=12.5)
    label(ax, 55, tlow - 4.8, "whole image, no gradient", size=10)
    z0, z1 = tokens(ax, tx, bot, 9, GREY_BLUE, edge="#8d8d8d")
    dashed(ax, (tright, bot + 3), (tx, z1))
    dashed(ax, (tright, tlow + 1), (tx, z0))
    label(ax, tx + 0.65, z0 - 2.4, f"{c.num_patches} embeddings", size=10.5)

    # Selection of the target tokens (colours of the blocks)
    c0, c1 = tokens(ax, qx, bot, 5, PINK_LIGHT)
    for k, col in enumerate(BLOCK_COLOURS[:len(targets)]):
        ax.add_patch(Rectangle((qx - 0.9, c0 + k * 1.65 + 0.2), 0.5, 0.9, color=col, zorder=4))
    arrow(ax, (tx + 2.2, bot), (qx - 1.4, bot))
    label(ax, (tx + qx) / 2 + 0.5, bot + 2.4, "keep the target blocks", size=10.5)
    label(ax, qx + 0.65, c0 - 2.6, "Targets", size=12.5)

    # EMA between the encoders
    arrow(ax, (52, low - 4.6), (52, bot + 6.3), colour=GREEN, ls="--")
    ax.text(53.5, (low - 4.6 + bot + 6.3) / 2, "slow copy of the weights\n(moving average, EMA)",
            ha="left", va="center", fontsize=10, color="#198038")

    # Comparison
    lx, ly = 124, (top + bot) / 2
    ax.add_patch(FancyBboxPatch((lx - 9.5, ly - 6), 19, 12, boxstyle="round,pad=0,rounding_size=1.4",
                                facecolor=PINK_LIGHT, edgecolor="none", zorder=2))
    label(ax, lx, ly + 2.2, "Error", size=13, zorder=3, weight="bold")
    label(ax, lx, ly - 1.8, "‖ prediction − target ‖²", size=11, zorder=3)
    dashed(ax, (qx + 1.3, top), (lx - 9.5, ly + 3))
    dashed(ax, (qx + 1.3, bot), (lx - 9.5, ly - 3))
    label(ax, lx, ly - 8.6, "loss to minimise: its gradients\nupdate the context encoder\nand the predictor",
          size=10, va="top", color="#a2191f")

    # Key message
    ax.text(155, ly + 3, "The pixels are not\nreconstructed:\ntheir representation\nis predicted.",
            ha="center", va="center", fontsize=13, color=TEXT, linespacing=1.5, weight="bold")
    ax.text(155, ly - 9,"Afterwards, the encoder\nalone serves as a\nfeature extractor (linear\nprobe, classification).",
            ha="center", va="center", fontsize=10.5, color="#525252", linespacing=1.4)

    # Bottom braces
    brace(ax, 2, 43, 3.5, "Masking")
    brace(ax, 46, 77, 3.5, "Encoding")
    brace(ax, 80, 107, 3.5, "Prediction")
    brace(ax, 113, 135, 3.5, "Comparison in the latent space")

    label(ax, 85, 70.5, "I-JEPA: learning by guessing the hidden parts of an image", size=16, weight="bold")

    out = Path(args.out) if args.out else ROOT / "figures" / args.run / "overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    fig.savefig(out.with_suffix(".svg"), facecolor="white")
    print(f"saved to {out} (+ .svg)")


if __name__ == "__main__":
    main()

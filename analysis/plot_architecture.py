"""Diagram of the project's I-JEPA architecture, layer by layer.

At the top, the full pipeline: masking, context encoder, predictor, target
encoder (EMA) and loss. At the bottom, the detail of each building block,
from bottom to top as in LLM diagrams: ViT encoder, transformer block,
multi-head attention and predictor. The dimensions are read from the run's
preset (jepa/config.py), the mask is a real draw of jepa/masking.py.

Usage (from the project root):
    python analysis/plot_architecture.py                     # stl10_vits
    python analysis/plot_architecture.py --run cifar10_d128
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jepa.config import PRESETS, get_config  # noqa: E402
from jepa.masking import sample_masks  # noqa: E402

# One colour per kind of layer (fill, edge).
KINDS = {
    "linear": ("#dbe9fb", "#3b78c2"),   # Dense
    "norm":   ("#fdf3c8", "#c79a12"),   # LayerNorm
    "attn":   ("#fde2cc", "#d66a1c"),   # attention
    "act":    ("#f9d5dc", "#c2354f"),   # GELU, softmax
    "embed":  ("#d8f0dc", "#2f8a45"),   # positions, mask token
    "op":     ("#ececec", "#6b6b6b"),   # patching, selection, concat
    "block":  ("#efe3fa", "#7d4bb3"),   # stacked transformer block
    "tensor": ("#ffffff", "#9a9a9a"),   # input / output tensor
    "loss":   ("#fbd3d3", "#b02a2a"),
}
TEXT = "#222222"
ARROW = "#555555"


def box(ax, cx, cy, w, h, text, kind, size=9.5, dashed=False, bold=False):
    face, edge = KINDS[kind]
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.6",
        facecolor=face, edgecolor=edge, linewidth=1.6,
        linestyle="--" if dashed or kind == "tensor" else "-", zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=size, color=TEXT,
            weight="bold" if bold else "normal", zorder=3, linespacing=1.25)
    return cx, cy, w, h


def add_node(ax, cx, cy, r=0.9):
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=ARROW, lw=1.5, zorder=3))
    ax.text(cx, cy, "+", ha="center", va="center", fontsize=13, color=TEXT, zorder=4)


def arrow(ax, p, q, color=ARROW, dashed=False, lw=1.5, rad=0.0, style="-|>"):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle=style, mutation_scale=13, color=color, lw=lw,
        linestyle="--" if dashed else "-", connectionstyle=f"arc3,rad={rad}",
        shrinkA=0, shrinkB=0, zorder=1))


def path(ax, points, color=ARROW, dashed=False):
    """Polyline ending in an arrow (residual connections)."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=1.5, ls="--" if dashed else "-", zorder=1)
    arrow(ax, points[-2], points[-1], color=color, dashed=dashed)


def vstack(ax, cx, w, items):
    """Boxes stacked from bottom to top, joined by arrows.

    items: (y, height, text, kind[, dashed]). Returns the boxes.
    """
    boxes = [box(ax, cx, it[0], w, it[1], it[2], it[3], dashed=len(it) > 4 and it[4])
             for it in items]
    for (_, y0, _, h0), (_, y1, _, h1) in zip(boxes, boxes[1:]):
        arrow(ax, (cx, y0 + h0 / 2), (cx, y1 - h1 / 2))
    return boxes


def panel(ax, x0, x1, y0, y1, title, subtitle=""):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
        facecolor="#fafafa", edgecolor="#c8c8c8", lw=1.2, zorder=0))
    ax.text((x0 + x1) / 2, y1 - 1.3, title, ha="center", va="center",
            fontsize=12.5, weight="bold", color=TEXT)
    if subtitle:
        ax.text((x0 + x1) / 2, y1 - 3.0, subtitle, ha="center", va="center",
                fontsize=9, color="#666666", style="italic")


def bracket(ax, x, y0, y1, text):
    ax.plot([x, x - 0.6, x - 0.6, x], [y0, y0, y1, y1], color=KINDS["block"][1], lw=1.6)
    ax.text(x - 1.2, (y0 + y1) / 2, text, ha="right", va="center", fontsize=11,
            weight="bold", color=KINDS["block"][1], rotation=90)


def millions(n):
    return f"{n / 1e6:.1f}M"


def count_weights(c):
    """Trainable weights of the encoder and the predictor (same formulas as Keras)."""
    def block(d):
        hidden = int(d * c.mlp_ratio)
        return 4 * (d * d + d) + 2 * 2 * d + (d * hidden + hidden) + (hidden * d + d)
    d, pd = c.embed_dim, c.predictor_embed_dim
    patch_dim = c.patch_size ** 2 * c.num_channels
    encoder = (patch_dim * d + d) + c.depth * block(d) + 2 * d
    predictor = (d * pd + pd) + pd + c.predictor_depth * block(pd) + 2 * pd + (pd * d + d)
    return encoder, predictor


def load_thumbnail(path, size):
    img = Image.open(path).convert("RGB")
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((size, size), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) / 255.0


BLOCK_COLOURS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4"]


def draw_image(ax, img, extent, config, context, targets, mode):
    """mode: "full" (targets highlighted), "context" (targets hidden)."""
    g, p = config.grid_size, config.patch_size
    shown = img.copy()
    if mode == "context":
        visible = np.zeros(g * g, bool)
        visible[context] = True
        for t in range(g * g):
            if not visible[t]:
                r, col = divmod(t, g)
                shown[r * p:(r + 1) * p, col * p:(col + 1) * p] = 0.25 * shown[r * p:(r + 1) * p, col * p:(col + 1) * p] + 0.55
    x0, x1, y0, y1 = extent
    ax.imshow(shown, extent=extent, aspect="auto", zorder=2, interpolation="nearest")
    cell = (x1 - x0) / g
    for k in range(g + 1):
        ax.plot([x0 + k * cell] * 2, [y0, y1], color="white", lw=0.4, alpha=0.6, zorder=3)
        ax.plot([x0, x1], [y0 + k * cell * (y1 - y0) / (x1 - x0)] * 2, color="white", lw=0.4, alpha=0.6, zorder=3)
    if mode == "full":
        ch = (y1 - y0) / g
        for b, idx in enumerate(targets):
            colour = BLOCK_COLOURS[b % len(BLOCK_COLOURS)]
            for t in idx:
                r, col = divmod(int(t), g)
                ax.add_patch(Rectangle((x0 + col * cell, y1 - (r + 1) * ch), cell, ch,
                                       facecolor=colour, alpha=0.35, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#444444", lw=1.2, zorder=4))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="stl10_vits", choices=sorted(PRESETS),
                        help="run whose dimensions are used (preset of jepa/config.py)")
    parser.add_argument("--image", default="bird1.jpg", help="image of images/ for the example")
    parser.add_argument("--seed", type=int, default=1, help="seed of the mask")
    parser.add_argument("--out", default=None, help="default: figures/<run>/architecture.png (+ .svg)")
    args = parser.parse_args()

    c = get_config(args.run)
    D, PD, H, PH = c.embed_dim, c.predictor_embed_dim, c.num_heads, c.predictor_num_heads
    N, g, p = c.num_patches, c.grid_size, c.patch_size
    S, C = c.image_size, c.num_channels
    hidden, phidden = int(D * c.mlp_ratio), int(PD * c.mlp_ratio)
    patch_dim = p * p * C
    n_enc, n_pred = count_weights(c)

    rng = np.random.default_rng(args.seed)
    context, targets = sample_masks(c, rng)
    M, T = len(context), [len(t) for t in targets]
    img = load_thumbnail(ROOT / "images" / args.image, S)

    fig = plt.figure(figsize=(20, 15.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 77)
    ax.axis("off")

    ax.text(50, 75.8, f"I-JEPA architecture of the project — run {args.run}",
            ha="center", va="center", fontsize=17, weight="bold", color=TEXT)
    ax.text(50, 73.9,
            f"image {S}×{S} · patches {p}×{p} · grid {g}×{g} = {N} tokens · "
            f"encoder: width {D}, {c.depth} blocks, {H} heads ({millions(n_enc)} weights) · "
            f"predictor: width {PD}, {c.predictor_depth} blocks, {PH} heads ({millions(n_pred)} weights)",
            ha="center", va="center", fontsize=10.5, color="#555555")

    # ------------------------------------------------------------------ #
    # 1. Full pipeline
    # ------------------------------------------------------------------ #
    panel(ax, 1, 99, 47.5, 70.5, "1. Pre-training: predict the embedding of the masked blocks from the context")
    top, bot = 63.0, 51.5          # context branch / target branch
    side = 8.2                     # side of the thumbnails

    draw_image(ax, img, (2.5, 2.5 + side, 57.3 - side / 2, 57.3 + side / 2), c, context, targets, "full")
    ax.text(2.5 + side / 2, 57.3 - side / 2 - 1.0, f"image {S}×{S}\n{len(targets)} target blocks in colour",
            ha="center", va="top", fontsize=8.8, color=TEXT)

    draw_image(ax, img, (15, 15 + side, top - side / 2 + 1.2, top + side / 2 + 1.2), c, context, targets, "context")
    ax.text(15 + side / 2, top - side / 2 + 0.2, f"context: {M} patches\n(targets removed)",
            ha="center", va="top", fontsize=8.8, color=TEXT)
    arrow(ax, (2.5 + side, 59.5), (15, top + 0.6))
    arrow(ax, (2.5 + side, 55.0), (27, bot))
    ax.text(10.6, 61.0, "masking", fontsize=8.5, color="#666666", rotation=24)

    box(ax, 33, top + 1.2, 11, 4.4, f"Context encoder\nViT · {c.depth} blocks × {D}", "block", size=10, bold=True)
    arrow(ax, (15 + side, top + 1.2), (27.5, top + 1.2))
    box(ax, 33, bot, 11, 4.4, f"Target encoder\nViT · {c.depth} blocks × {D}", "block", size=10, bold=True)
    ax.text(33, bot - 3.0, "whole image · no gradient", ha="center", fontsize=8.5,
            color="#666666", style="italic")

    path(ax, [(33, top - 1.0), (33, bot + 2.2)], color=KINDS["embed"][1], dashed=True)
    ax.text(33.8, (top + bot) / 2 + 0.6, "EMA of the weights, after every step:", fontsize=8.8,
            color=KINDS["embed"][1], weight="bold")
    ax.text(33.8, (top + bot) / 2 - 1.0,
            f"θ_target ← m·θ_target + (1 − m)·θ_context,  m: {c.ema_start} → {c.ema_end}",
            fontsize=8.8, color=KINDS["embed"][1])

    box(ax, 44.5, top + 1.2, 6.5, 2.6, f"(B, {M}, {D})", "tensor", size=9)
    arrow(ax, (38.5, top + 1.2), (41.25, top + 1.2))
    box(ax, 56, top + 1.2, 11, 4.4, f"Predictor\n{c.predictor_depth} blocks × {PD}", "block", size=10, bold=True)
    arrow(ax, (47.75, top + 1.2), (50.5, top + 1.2))
    ax.text(56, top + 4.6, "+ positions of one target block", ha="center", fontsize=8.5,
            color="#666666", style="italic")
    ax.text(56, top - 2.3, f"called once per block ({len(targets)}×)", ha="center",
            fontsize=8.5, color="#666666", style="italic")

    box(ax, 44.5, bot, 6.5, 2.6, f"(B, {N}, {D})", "tensor", size=9)
    arrow(ax, (38.5, bot), (41.25, bot))
    box(ax, 56, bot, 11, 3.4, "Selection of the tokens\nof each target block", "op", size=9.5)
    arrow(ax, (47.75, bot), (50.5, bot))

    tsizes = " / ".join(str(t) for t in T)
    box(ax, 71, top + 1.2, 11, 3.4, f"Predictions\n(B, T, {D}), T = {tsizes}", "tensor", size=9.5)
    arrow(ax, (61.5, top + 1.2), (65.5, top + 1.2))
    box(ax, 71, bot, 11, 3.4, f"Targets\n(B, T, {D}), T = {tsizes}", "tensor", size=9.5)
    arrow(ax, (61.5, bot), (65.5, bot))

    box(ax, 89, (top + bot) / 2 + 0.6, 15, 6.6,
        "Loss: MSE\naveraged over the blocks\n‖prediction − target‖²", "loss", size=10.5, bold=True)
    arrow(ax, (76.5, top + 1.2), (81.5, (top + bot) / 2 + 2.0))
    arrow(ax, (76.5, bot), (81.5, (top + bot) / 2 - 0.8))
    ax.text(89, (top + bot) / 2 - 4.4,
            "gradients → context encoder\nand predictor only",
            ha="center", va="top", fontsize=8.5, color="#666666", style="italic")

    # ------------------------------------------------------------------ #
    # 2. ViT encoder
    # ------------------------------------------------------------------ #
    y0, y1 = 1, 46
    panel(ax, 1, 24.5, y0, y1, "2. ViT encoder", "context and target: same architecture")
    cx, w = 12.75, 17
    b = vstack(ax, cx, w, [
        (4.5, 2.8, f"Image (B, {S}, {S}, {C})", "tensor"),
        (9.5, 3.4, f"Split into {p}×{p} patches\n→ (B, {N}, {patch_dim})", "op"),
        (14.5, 3.4, f"Linear {patch_dim} → {D}\n(patch projection)", "linear"),
    ])
    add_node(ax, cx, 19.0)
    arrow(ax, (cx, 16.2), (cx, 18.1))
    box(ax, 4.7, 19.0, 5.4, 3.6, f"position\n2D sin-cos\n(fixed)", "embed", size=8.3)
    arrow(ax, (7.4, 19.0), (cx - 0.9, 19.0))
    b2 = vstack(ax, cx, w, [
        (23.8, 3.4, f"Keep the {M} context patches\n(context encoder only)", "op", True),
        (30.0, 5.0, f"Transformer block\n× {c.depth}\n(width {D}, {H} heads)", "block"),
        (35.6, 2.6, "LayerNorm", "norm"),
        (40.0, 2.8, f"Tokens (B, N, {D})", "tensor"),
    ])
    arrow(ax, (cx, 19.9), (cx, 22.1))
    bracket(ax, cx - w / 2 - 0.4, 27.5, 32.5, f"×{c.depth}")

    # ------------------------------------------------------------------ #
    # 3. Transformer block (pre-norm)
    # ------------------------------------------------------------------ #
    panel(ax, 25.5, 49.5, y0, y1, "3. Transformer block", "pre-norm, two residual connections")
    cx, w = 38.5, 15
    box(ax, cx, 4.5, w, 2.8, f"x (B, N, {D})", "tensor")
    vstack(ax, cx, w, [
        (9.0, 2.6, "LayerNorm", "norm"),
        (13.5, 3.6, f"Multi-head self-attention\n{H} heads × {D // H}", "attn"),
    ])
    add_node(ax, cx, 17.6)
    vstack(ax, cx, w, [
        (21.2, 2.6, "LayerNorm", "norm"),
        (25.0, 2.6, f"Linear {D} → {hidden}", "linear"),
        (28.6, 2.6, "GELU", "act"),
        (32.2, 2.6, f"Linear {hidden} → {D}", "linear"),
    ])
    add_node(ax, cx, 36.0)
    box(ax, cx, 40.0, w, 2.8, f"output (B, N, {D})", "tensor")
    arrow(ax, (cx, 5.9), (cx, 7.7))
    arrow(ax, (cx, 15.3), (cx, 16.7))
    arrow(ax, (cx, 18.5), (cx, 19.9))
    arrow(ax, (cx, 33.5), (cx, 35.1))
    arrow(ax, (cx, 36.9), (cx, 38.6))
    rx = cx + w / 2 + 2.2
    path(ax, [(cx, 6.8), (rx, 6.8), (rx, 17.6), (cx + 0.9, 17.6)])
    path(ax, [(cx, 19.2), (rx, 19.2), (rx, 36.0), (cx + 0.9, 36.0)])
    ax.text(rx + 0.4, 12.2, "residual", rotation=90, va="center", fontsize=8.5, color="#666666")
    ax.text(rx + 0.4, 27.6, "residual", rotation=90, va="center", fontsize=8.5, color="#666666")
    ax.text(cx - w / 2 - 0.6, 28.6, "MLP", rotation=90, ha="right", va="center", fontsize=10,
            weight="bold", color=KINDS["linear"][1])
    ax.plot([cx - w / 2 - 0.2] * 2, [23.5, 33.7], color=KINDS["linear"][1], lw=1.6)

    # ------------------------------------------------------------------ #
    # 4. Multi-head attention
    # ------------------------------------------------------------------ #
    panel(ax, 50.5, 74.5, y0, y1, "4. Multi-head self-attention", f"{H} heads of {D // H} dimensions")
    cx = 62.5
    box(ax, cx, 4.5, 15, 2.8, f"x (B, N, {D})", "tensor")
    for dx, name in ((-6, "Q"), (0, "K"), (6, "V")):
        box(ax, cx + dx, 9.6, 5.2, 3.4, f"{name}\nLinear\n{D} → {D}", "linear", size=8.3)
        arrow(ax, (cx, 5.9), (cx + dx, 7.9), rad=0)
    box(ax, cx, 14.6, 17, 2.8, f"split into {H} heads → (B, {H}, N, {D // H})", "op", size=8.8)
    for dx in (-6, 0, 6):
        arrow(ax, (cx + dx, 11.3), (cx + dx, 13.2))
    box(ax, cx - 3, 19.4, 11, 3.0, f"scores = Q·Kᵀ / √{D // H}\n(B, {H}, N, N)", "attn", size=8.8)
    arrow(ax, (cx - 3, 16.0), (cx - 3, 17.9))
    box(ax, cx - 3, 23.8, 11, 2.6, "softmax (over the keys)", "act", size=9)
    arrow(ax, (cx - 3, 20.9), (cx - 3, 22.5))
    box(ax, cx, 28.2, 15, 2.8, f"weights × V → (B, {H}, N, {D // H})", "attn", size=9)
    arrow(ax, (cx - 3, 25.1), (cx - 3, 26.8))
    path(ax, [(cx + 6, 16.0), (cx + 6, 26.8)])
    ax.text(cx + 6.4, 21.5, "V", fontsize=9, color="#666666")
    vstack(ax, cx, 15, [
        (32.4, 2.6, f"merge the heads → (B, N, {D})", "op"),
        (36.2, 2.6, f"Linear {D} → {D} (projection)", "linear"),
        (40.0, 2.8, f"output (B, N, {D})", "tensor"),
    ])
    arrow(ax, (cx, 29.6), (cx, 31.1))

    # ------------------------------------------------------------------ #
    # 5. Predictor
    # ------------------------------------------------------------------ #
    panel(ax, 75.5, 99, y0, y1, "5. Predictor", f"for one target block of T tokens · width {PD}")
    cx = 87.25
    lx, rxx = cx - 5.6, cx + 5.6
    box(ax, lx, 4.5, 10.4, 2.8, f"context (B, M, {D})", "tensor", size=8.8)
    box(ax, lx, 9.3, 10.4, 2.8, f"Linear {D} → {PD}", "linear", size=9)
    arrow(ax, (lx, 5.9), (lx, 7.9))
    add_node(ax, lx, 13.4)
    arrow(ax, (lx, 10.7), (lx, 12.5))
    box(ax, rxx, 7.0, 10.4, 3.4, f"learned mask token\n(1, 1, {PD}), shared", "embed", size=8.6)
    add_node(ax, rxx, 13.4)
    arrow(ax, (rxx, 8.7), (rxx, 12.5))
    box(ax, cx, 13.4, 2.6, 2.4, "pos\nfixed", "embed", size=7.6)
    arrow(ax, (cx - 1.3, 13.4), (lx + 0.9, 13.4))
    arrow(ax, (cx + 1.3, 13.4), (rxx - 0.9, 13.4))
    ax.text(lx + 0.5, 15.6, "+ pos of the\ncontext", ha="left", fontsize=7.8, color="#666666")
    ax.text(rxx - 0.5, 15.6, "+ pos of the\nT targets", ha="right", fontsize=7.8, color="#666666")
    box(ax, cx, 18.6, 19, 2.8, f"Concat [context | masks] → (B, M + T, {PD})", "op", size=8.8)
    arrow(ax, (lx, 14.3), (lx, 17.2))
    arrow(ax, (rxx, 14.3), (rxx, 17.2))
    vstack(ax, cx, 17, [
        (23.8, 5.0, f"Transformer block\n× {c.predictor_depth}\n(width {PD}, {PH} heads)", "block"),
        (29.0, 2.6, "LayerNorm", "norm"),
        (32.6, 2.6, "Keep the last T tokens", "op"),
        (36.2, 2.6, f"Linear {PD} → {D}", "linear"),
        (40.0, 2.8, f"prediction (B, T, {D})", "tensor"),
    ])
    arrow(ax, (cx, 20.0), (cx, 21.3))
    bracket(ax, cx - 8.5 - 0.4, 21.3, 26.3, f"×{c.predictor_depth}")

    # Links between the panels: a transformer block points to panel 3.
    ax.annotate("", xy=(25.5, 30.0), xytext=(21.25, 30.0),
                arrowprops=dict(arrowstyle="-|>", color=KINDS["block"][1], lw=1.2, ls=":"))
    ax.annotate("", xy=(49.5, 13.5), xytext=(46.0, 13.5),
                arrowprops=dict(arrowstyle="-|>", color=KINDS["attn"][1], lw=1.2, ls=":"))

    # Legend
    legend = [("Linear (Dense)", "linear"), ("LayerNorm", "norm"), ("Attention", "attn"),
              ("Activation", "act"), ("Position parameters / mask token", "embed"),
              ("Operation without weights", "op"), ("Stacked blocks", "block"), ("Tensor", "tensor")]
    x = 50 - 47
    for label, kind in legend:
        face, edge = KINDS[kind]
        ax.add_patch(FancyBboxPatch((x, 71.9 - 0.6), 1.6, 1.2, boxstyle="round,pad=0,rounding_size=0.3",
                                    facecolor=face, edgecolor=edge, lw=1.3,
                                    ls="--" if kind == "tensor" else "-"))
        ax.text(x + 2.1, 71.9, label, va="center", fontsize=8.8, color=TEXT)
        x += 4.2 + 0.5 * len(label)

    out = Path(args.out) if args.out else ROOT / "figures" / args.run / "architecture.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor="white")
    fig.savefig(out.with_suffix(".svg"), facecolor="white")
    print(f"saved to {out} (+ .svg)")


if __name__ == "__main__":
    main()

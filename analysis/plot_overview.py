"""Vue d'ensemble simplifiée d'I-JEPA, de gauche à droite.

Version épurée de plot_architecture.py, pour une présentation : l'image, son
masquage, les deux encodeurs dessinés comme des couches empilées, le
prédicteur, et la comparaison des embeddings. Les nombres (patchs, contexte,
couches) viennent du preset du run, le masque est un vrai tirage.

Usage (depuis la racine du projet) :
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
    """n couches empilées en profondeur ; (x, y) = coin bas-gauche de la première."""
    for k in range(n):
        ax.add_patch(Rectangle((x + k * dx, y - k * dy), w, h, facecolor=colour,
                               edgecolor="white", lw=1.2, zorder=2 + k))
    return x + (n - 1) * dx + w, y - (n - 1) * dy  # bord droit et bas de la dernière


def tokens(ax, x, ymid, n, colour, size=1.3, gap=0.35, edge="white"):
    """Colonne de n vecteurs (petits carrés), centrée sur ymid."""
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
                        help="run dont on prend les dimensions (preset de jepa/config.py)")
    parser.add_argument("--image", default="bird1.jpg", help="image de images/ pour l'exemple")
    parser.add_argument("--seed", type=int, default=1, help="tirage du masque")
    parser.add_argument("--out", default=None, help="défaut : figures/<run>/overview.png (+ .svg)")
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

    top, bot = 50, 21  # branche contexte / branche cible

    # Entrée (1 unité = 0,1 pouce sur les deux axes : extent carré = image carrée)
    label(ax, 11, 45.5, "Entrée", size=14)
    draw_image(ax, img, (2, 20, 25, 43), c, context, targets, "full")
    label(ax, 11, 22.6, f"{c.num_patches} patchs ({c.grid_size}×{c.grid_size})", size=10.5)
    label(ax, 11, 20.2, f"{len(targets)} blocs cibles en couleur", size=10.5)

    # Masquage : vignette du contexte
    draw_image(ax, img, (30, 42, top - 6, top + 6), c, context, targets, "context")
    label(ax, 36, top + 8.2, "Masquage", size=12.5)
    label(ax, 36, top - 8.0, f"contexte : {len(context)} patchs", size=10.5)
    arrow(ax, (20, 39), (29.5, top - 1))
    arrow(ax, (20, 29), (46.5, bot + 1))

    # Encodeur de contexte : couches empilées
    n = 6
    right, low = stack(ax, 48, top - 4.5, 9, 10, n, BLUE)
    dashed(ax, (42, top + 3), (48, top + 3))
    dashed(ax, (42, top - 3), (48, top - 4.5))
    label(ax, 55, top + 8.8, "Encodeur de contexte", size=12.5)
    label(ax, 55, low - 2.4, f"ViT · {c.depth} blocs", size=10.5)

    # Embeddings du contexte
    tx = 73
    y0, y1 = tokens(ax, tx, top, 9, BLUE_DARK)
    dashed(ax, (right, top + 3), (tx, y1))
    dashed(ax, (right, low + 1), (tx, y0))
    label(ax, tx + 0.65, y1 + 4.0, f"{len(context)} embeddings", size=10.5)
    label(ax, tx + 0.65, y1 + 1.8, f"de taille {c.embed_dim}", size=10.5)

    # Prédicteur
    px = 83
    pright, plow = stack(ax, px, top - 3.5, 7, 8, 4, LAVENDER)
    dashed(ax, (tx + 1.3, y1), (px, top + 4.5))
    dashed(ax, (tx + 1.3, y0), (px, top - 3.5))
    label(ax, px + 5, top + 8.8, "Prédicteur", size=12.5)
    label(ax, px + 5, plow - 2.4, f"{c.predictor_depth} blocs", size=10.5)
    label(ax, px + 5, plow - 4.6, "+ position du bloc\nà deviner", size=10, style="italic", va="top")

    # Prédictions
    qx = 104
    q0, q1 = tokens(ax, qx, top, 5, PINK)
    dashed(ax, (pright, top + 3), (qx, q1))
    dashed(ax, (pright, plow + 1), (qx, q0))
    label(ax, qx + 0.65, q1 + 2.6, "Prédictions", size=12.5)

    # Branche cible
    tright, tlow = stack(ax, 48, bot - 4.5, 9, 10, n, GREY_BLUE)
    label(ax, 55, tlow - 2.4, "Encodeur cible", size=12.5)
    label(ax, 55, tlow - 4.8, "image entière, sans gradient", size=10)
    z0, z1 = tokens(ax, tx, bot, 9, GREY_BLUE, edge="#8d8d8d")
    dashed(ax, (tright, bot + 3), (tx, z1))
    dashed(ax, (tright, tlow + 1), (tx, z0))
    label(ax, tx + 0.65, z0 - 2.4, f"{c.num_patches} embeddings", size=10.5)

    # Sélection des tokens cibles (couleurs des blocs)
    c0, c1 = tokens(ax, qx, bot, 5, PINK_LIGHT)
    for k, col in enumerate(BLOCK_COLOURS[:len(targets)]):
        ax.add_patch(Rectangle((qx - 0.9, c0 + k * 1.65 + 0.2), 0.5, 0.9, color=col, zorder=4))
    arrow(ax, (tx + 2.2, bot), (qx - 1.4, bot))
    label(ax, (tx + qx) / 2 + 0.5, bot + 2.4, "garder les blocs cibles", size=10.5)
    label(ax, qx + 0.65, c0 - 2.6, "Cibles", size=12.5)

    # EMA entre les encodeurs
    arrow(ax, (52, low - 4.6), (52, bot + 6.3), colour=GREEN, ls="--")
    ax.text(53.5, (low - 4.6 + bot + 6.3) / 2, "copie lente des poids\n(moyenne mobile, EMA)",
            ha="left", va="center", fontsize=10, color="#198038")

    # Comparaison
    lx, ly = 124, (top + bot) / 2
    ax.add_patch(FancyBboxPatch((lx - 9.5, ly - 6), 19, 12, boxstyle="round,pad=0,rounding_size=1.4",
                                facecolor=PINK_LIGHT, edgecolor="none", zorder=2))
    label(ax, lx, ly + 2.2, "Erreur", size=13, zorder=3, weight="bold")
    label(ax, lx, ly - 1.8, "‖ prédiction − cible ‖²", size=11, zorder=3)
    dashed(ax, (qx + 1.3, top), (lx - 9.5, ly + 3))
    dashed(ax, (qx + 1.3, bot), (lx - 9.5, ly - 3))
    label(ax, lx, ly - 8.6, "loss à minimiser : ses gradients\nmettent à jour l'encodeur de\ncontexte et le prédicteur",
          size=10, va="top", color="#a2191f")

    # Message clé
    ax.text(155, ly + 3, "On ne reconstruit\npas les pixels :\non prédit leur\nreprésentation.",
            ha="center", va="center", fontsize=13, color=TEXT, linespacing=1.5, weight="bold")
    ax.text(155, ly - 9,"Ensuite : l'encodeur seul\nsert d'extracteur de\ncaractéristiques (probe\nlinéaire, classification).",
            ha="center", va="center", fontsize=10.5, color="#525252", linespacing=1.4)

    # Accolades du bas
    brace(ax, 2, 43, 3.5, "Masquage")
    brace(ax, 46, 77, 3.5, "Encodage")
    brace(ax, 80, 107, 3.5, "Prédiction")
    brace(ax, 113, 135, 3.5, "Comparaison dans l'espace latent")

    label(ax, 85, 70.5, "I-JEPA : apprendre en devinant les parties cachées d'une image", size=16, weight="bold")

    out = Path(args.out) if args.out else ROOT / "figures" / args.run / "overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    fig.savefig(out.with_suffix(".svg"), facecolor="white")
    print(f"saved to {out} (+ .svg)")


if __name__ == "__main__":
    main()

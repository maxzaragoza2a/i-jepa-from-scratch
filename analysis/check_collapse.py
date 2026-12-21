"""Check whether the target encoder has collapsed, on test images.

For each encoder (trained, and random as a reference), on N images:
    - std per dimension of the L2-normalised embeddings, averaged over the dims.
      Collapse -> ~0. Well spread embeddings -> ~1/sqrt(d) (0.088 for d=128,
      0.0625 for d=256).
    - number of dead dimensions (std < 1e-3).
    - effective rank (exp of the entropy of the normalised singular values).
      Dimensional collapse -> small compared with d.
Measured at two levels: the mean embedding of each image (mean of the 64
tokens, 144 for stl10_vits), and every token taken separately.

Usage (from the project root):
    python analysis/check_collapse.py                    # DEFAULT_RUN
    python analysis/check_collapse.py --run cifar10_d128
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

NUM_BATCHES = 8  # 8 x 128 = 1024 test images


def build_model(config, images, run=None):
    """Same build sequence as in train.py, then load the weights of the run
    (none if run is None: random encoder)."""
    model = JEPA(config)
    model.init_target_encoder()
    model(images, *sample_masks(config, np.random.default_rng(0)))
    if run is not None:
        model.load_weights(checkpoint_path(run, ROOT))
    return model


def stats(x):
    """x: (n, d) -> dict of collapse metrics."""
    x = x - x.mean(axis=0, keepdims=True)
    raw_std = x.std(axis=0)
    z = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    s = np.linalg.svd(z, compute_uv=False)
    p = s / s.sum()
    return {
        "mean raw std": raw_std.mean(),
        "normalised std": z.std(axis=0).mean(),
        "dead dims": int((raw_std < 1e-3).sum()),
        "effective rank": float(np.exp(-(p * np.log(p + 1e-12)).sum())),
    }


def embed(encoder, batches):
    """-> (mean embedding per image (n, d), every token (n * N, d))."""
    tokens = np.concatenate([np.asarray(encoder(b, training=False)) for b in batches])
    return tokens.mean(axis=1), tokens.reshape(-1, tokens.shape[-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default=DEFAULT_RUN, choices=sorted(PRESETS),
                        help="run to analyse (preset of jepa/config.py)")
    args = parser.parse_args()

    config = get_config(args.run)
    batches = [img for img, _ in build_probe_dataset(config, split="test").take(NUM_BATCHES)]

    encoders = {
        "random (ref.)": build_model(config, batches[0]).target_encoder,
        "trained": build_model(config, batches[0], args.run).target_encoder,
    }
    embeddings = {name: embed(enc, batches) for name, enc in encoders.items()}

    print(f"\nrun {args.run}, {len(batches) * config.batch_size} test images, "
          f"d={config.embed_dim} "
          f"(ideal normalised std ~{1 / np.sqrt(config.embed_dim):.3f}, "
          f"max effective rank {config.embed_dim})")
    for i, level in enumerate(("per image (mean of the tokens)", "per token")):
        print(f"\n--- {level} ---")
        print(f"{'encoder':<18}" + "".join(f"{k:>17}" for k in stats(np.eye(2))))
        for name, emb in embeddings.items():
            m = stats(emb[i])
            print(f"{name:<18}" + "".join(
                f"{v:>17}" if isinstance(v, int) else f"{v:>17.4f}" for v in m.values()))


if __name__ == "__main__":
    main()

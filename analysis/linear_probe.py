"""Linear probe: measure the quality of the representations by classification.

The target encoder is frozen. Each image becomes a vector, the mean of its
tokens (64 or 144 depending on the run), then a logistic regression learns the
classes from these vectors. The higher the test accuracy, the more linearly
readable the class information is in the representations.

Data: the labelled splits of the run's dataset (CIFAR-10: 50k train / 10k
test; STL-10: 5k train / 8k test), without augmentation. The regularisation C
is chosen on 10% of the train split held out, then the classifier is
re-trained on the whole train split.

A random encoder of the same architecture serves as a reference: the gap
between the two is what the pre-training has learned.

Usage (from the project root):
    python analysis/linear_probe.py --run cifar10_d128
    python analysis/linear_probe.py --run cifar10_d128 stl10_vits
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from jepa.config import PRESETS, get_config  # noqa: E402
from jepa.data import build_probe_dataset  # noqa: E402
from jepa.masking import sample_masks  # noqa: E402
from jepa.model import JEPA  # noqa: E402
from jepa.train import checkpoint_path  # noqa: E402

C_GRID = (0.01, 0.1, 1.0, 10.0)
VALIDATION_FRACTION = 0.1


def build_model(config, images, run=None):
    """Same build sequence as in train.py, then load the weights of the run
    (none if run is None: random encoder)."""
    model = JEPA(config)
    model.init_target_encoder()
    model(images, *sample_masks(config, np.random.default_rng(0)))
    if run is not None:
        path = checkpoint_path(run, ROOT)
        if not Path(path).exists():
            sys.exit(f"no checkpoint for {run}: {path}")
        model.load_weights(path)
    return model


def features(encoder, dataset):
    """-> (mean of the tokens per image (n, d), labels (n,))."""
    feats, labels = [], []
    for images, labs in dataset:
        tokens = encoder(images, training=False)
        feats.append(np.asarray(tokens).mean(axis=1))
        labels.append(np.asarray(labs))
    return np.concatenate(feats), np.concatenate(labels)


def fit(x, y, c):
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(x), y)
    return scaler, clf


def accuracy(scaler, clf, x, y):
    return float((clf.predict(scaler.transform(x)) == y).mean())


def probe(x_train, y_train, x_test, y_test, seed=0):
    """Choose C on a validation split, re-train on the whole train split.

    Returns:
        (test accuracy, train accuracy, chosen C).
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x_train))
    n_val = int(len(x_train) * VALIDATION_FRACTION)
    val, tr = order[:n_val], order[n_val:]
    scores = {c: accuracy(*fit(x_train[tr], y_train[tr], c), x_train[val], y_train[val])
              for c in C_GRID}
    best_c = max(scores, key=scores.get)
    scaler, clf = fit(x_train, y_train, best_c)
    return (accuracy(scaler, clf, x_test, y_test),
            accuracy(scaler, clf, x_train, y_train), best_c)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", nargs="+", required=True, choices=sorted(PRESETS),
                        help="run(s) to evaluate (presets of jepa/config.py)")
    parser.add_argument("--no-random", action="store_true",
                        help="do not evaluate the random reference encoder")
    args = parser.parse_args()

    rows = []
    for run in args.run:
        config = get_config(run)
        train_ds = build_probe_dataset(config, split="train", shuffle=False)
        test_ds = build_probe_dataset(config, split="test", shuffle=False)
        first = next(iter(train_ds))[0]

        encoders = {} if args.no_random else {"random": None}
        encoders["trained"] = run
        for name, weights in encoders.items():
            t0 = time.time()
            encoder = build_model(config, first, weights).target_encoder
            x_train, y_train = features(encoder, train_ds)
            x_test, y_test = features(encoder, test_ds)
            test_acc, train_acc, c = probe(x_train, y_train, x_test, y_test, config.seed)
            rows.append((run, name, test_acc, train_acc, c, len(x_train), len(x_test)))
            print(f"{run} / {name}: {100 * test_acc:.1f}% on test "
                  f"({time.time() - t0:.0f} s)", flush=True)

    print(f"\n{'run':<14}{'encoder':<11}{'test':>8}{'train':>8}{'C':>7}"
          f"{'n train':>9}{'n test':>8}")
    for run, name, test_acc, train_acc, c, n_train, n_test in rows:
        print(f"{run:<14}{name:<11}{100 * test_acc:>7.1f}%{100 * train_acc:>7.1f}%"
              f"{c:>7g}{n_train:>9}{n_test:>8}")


if __name__ == "__main__":
    main()

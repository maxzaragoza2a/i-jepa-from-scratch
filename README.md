# i-jepa-from-scratch

A from-scratch implementation of I-JEPA ([Assran et al., 2023](https://arxiv.org/abs/2301.08243)) in TensorFlow/Keras. The model learns image representations by predicting the embeddings of masked regions, not their pixels.

**Key result.** A ViT-Small pre-trained on STL-10 at 96×96 reaches **74.1%** linear-probe accuracy on STL-10. A random encoder of the same architecture reaches 45.7%, so pre-training adds **+28.4 points**. The collapse check finds no collapse: the normalised std is at its ideal value and no dimension is dead.

## Results

Two runs, each compared with a random encoder of the same architecture:

| | `cifar10_d128` | `stl10_vits` |
|---|---|---|
| Data | CIFAR-10, 32×32 | STL-10, 96×96 |
| Encoder | ViT, width 128, 4 blocks | ViT-Small, width 384, 12 blocks |
| Hardware | CPU, ~4 h | 1 GPU, ~3 h 10 |
| Linear probe, test accuracy | 45.0% → **56.6%** | 45.7% → **74.1%** |
| Effective rank per image | 37.2 → 65.3 (max 128) | 94.4 → 227.8 (max 384) |
| Normalised std (ideal) | 0.082 → 0.087 (≈ 0.088) | 0.0483 → 0.0507 (≈ 0.051) |
| Dead dimensions (trained) | 0 | 0 |

The two linear probes use different test sets (CIFAR-10 and STL-10), so they cannot be compared directly.

![Predictions of stl10_vits on STL-10 test images](figures/stl10_vits/predictions.png)

*Rows: the original image, the context the model sees, and the prediction for the masked blocks.*
*I-JEPA predicts embeddings, not pixels. Each masked patch is therefore shown as the test patch whose embedding is nearest to the prediction.*

For 68% of the masked patches, the true patch is the nearest neighbour of the prediction, out of 294k candidates (51% for `cifar10_d128`). Treat this figure with caution. Some STL-10 images have black letterbox bands, and those patches are easy to match, which can inflate the rate.

## How it works

- A **context encoder** (a ViT) sees only the visible patches of an image.
- A **target encoder** sees the whole image. Its weights are an exponential moving average (EMA) of the context encoder's and get no gradient.
- A **predictor** takes the context embeddings and the positions of a masked block, and predicts the target encoder's embeddings for that block.
- The loss is the MSE between predicted and target embeddings, computed in the latent space. Its gradients update the context encoder and the predictor only.
- After pre-training, the encoder alone is used as a feature extractor.

![Overview of I-JEPA](figures/stl10_vits/overview.png)

A layer-by-layer diagram is in [`figures/stl10_vits/architecture.png`](figures/stl10_vits/architecture.png).

## What's implemented

Written from scratch in Keras 3:
- patch embedding with fixed 2D sin-cos position embeddings;
- multi-head self-attention, the pre-norm transformer block and the ViT encoder;
- multi-block masking: several target blocks, and a context made of the patches that are not in any target block;
- the predictor, with a learned mask token;
- the EMA update of the target encoder, and AdamW with linear warmup followed by cosine decay.

Tooling:
- 265 `pytest` tests;
- a training step and an EMA update compiled with `tf.function`, so a single trace serves every mask size;
- `--resume`, which goes on from the last finished epoch, for jobs with a time limit, plus a SLURM job script;
- analysis scripts in [`analysis/`](analysis/): loss curve, collapse check, linear probe, nearest-neighbour visualisation and diagrams.

## Quick start

```bash
pip install -r requirements.txt        # CPU
pip install -r requirements-gpu.txt    # or: Linux with an NVIDIA GPU

python -m pytest -q                    # unit tests

# Pre-training (presets are defined in jepa/config.py)
mkdir -p logs
python -m jepa.train --run cifar10_d128 --max-steps 20 --out checkpoints/smoke  # smoke test
python -m jepa.train --run cifar10_d128 > logs/cifar10_d128.log 2>&1  # ~4 h on CPU
python -u -m jepa.train --run stl10_vits --resume >> logs/stl10_vits.log 2>&1  # GPU

# Evaluation (needs checkpoints/<run>/jepa.weights.h5, written by the training run)
python analysis/check_collapse.py --run cifar10_d128   # collapse check
python analysis/linear_probe.py --run cifar10_d128     # linear probe
python analysis/predicted_fill.py --run cifar10_d128   # -> figures/cifar10_d128/predictions.png
```

The weights are not included in the repository: run the training first.

## Project structure

```
jepa/        model, masking, data pipeline and training loop
analysis/    evaluation and figure scripts
tests/       pytest suite
docs/        detailed results, progress log and to-do list
figures/     figures for each run
images/      images from outside the datasets, for qualitative tests
scripts/     SLURM job script
notebooks/   notebook for training on a Kaggle GPU
```

## Limitations and next steps

- **Small models, little compute.** The models have 0.9M and 24.2M trainable parameters, trained for ~4 h on a CPU and ~3 h 10 on one GPU. The results are far from those published for large ViTs.
- **Unnormalised targets.** The paper normalises the targets before the loss; this implementation does not. Part of the rise in the loss during training comes from the growing scale of the embeddings. Normalising the targets is planned as a separate run.
- **One mask per batch.** A single mask is drawn for each batch and shared by all its images.
- **Effect of model size not isolated.** The jump from `cifar10_d128` to `stl10_vits` changes the model size, the resolution and the data at once. The `stl10_d128` / `stl10_d256` runs, not trained yet, should separate these effects.
- **Pixel-level view.** The predictions are visualised by nearest-neighbour retrieval only. A pixel decoder trained on top of the frozen model is planned.

## More detail

- [docs/RESULTS.md](docs/RESULTS.md): all the numbers, tables and figures.
- [docs/PROGRESS.md](docs/PROGRESS.md): progress log.
- [docs/TODO.md](docs/TODO.md): plan and status of each task.

---

Maxime Zaragoza, engineering student at ENSEA · [github.com/maxzaragoza2a](https://github.com/maxzaragoza2a)

# Summary of the results — I-JEPA

Two runs:
- `cifar10_d128` (13–14/10/2026): CIFAR-10 32×32, ViT d = 128, on CPU, sections 1 to 5;
- `stl10_vits` (12/11/2026): STL-10 96×96, ViT-Small d = 384, on a GPU of the ETIS lab, section 6.

## In short

| Check | `cifar10_d128` | `stl10_vits` | Verdict |
|---|---|---|---|
| Unit tests (`pytest`) | 265 passed, 0 failed (12/11/2026) | same | ✅ |
| Pre-training | 30/30 epochs, final loss 0.260 | 100/100 epochs, final loss 0.397 | ✅ finished |
| Collapse of the target encoder | normalised std 0.087 (ideal ~0.088), 0 dead dim. | normalised std 0.051 (ideal ~0.051), 0 dead dim. | ✅ no collapse |
| Quality of the representations (linear probe) | 56.6% on test (random: 45.0%) | **74.1%** on test (random: 45.7%) | ✅ +11.6 / **+28.4 points** |

## 1. Unit tests

`python -m pytest -q`: **265 passed** in 5 min 39 s, over 10 files (attention, config, data, masking, model, patching, predictor, train, transformer, visualise), on 12/11/2026. At the time of the run (13–14/10), there were 157.
The 767 warnings are `DeprecationWarning`s from NumPy 2 / gast, with no effect on the results.

## 2. Pre-training

| Parameter | Value |
|---|---|
| Data | CIFAR-10 train, 4×4 patches (8×8 grid, 64 tokens) |
| Encoder | ViT, d = 128, 4 blocks, 4 heads |
| Predictor | d = 64, 2 blocks |
| Parameters | 916.4K trainable, 820.1K frozen (target encoder, positions) |
| Schedule | 30 epochs × 390 steps = 11,700 steps, batch 128 |
| LR | linear warmup over 3 epochs up to 1e-3, then cosine down to 0 |
| EMA | 0.996 → 1.0 |
| Hardware | CPU only (no TensorFlow GPU on native Windows), ~8 min/epoch, ~4 h in total |

### Loss over training

![Loss per step](../figures/cifar10_d128/loss.png)

*Made by `plot_loss.py` from `logs/cifar10_d128.log` (loss logged every 50 steps).*

| Epoch | 1 | 2 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---|---|---|---|---|---|---|---|
| Mean loss | 0.449 | 0.158 | 0.195 | 0.246 | 0.276 | 0.279 | 0.269 | 0.260 |

- Very fast drop during the warmup: minimum **0.151 at step 550**.
- Gradual rise to ~0.28 around epochs 15–18, then a slight decrease to **0.265** at the last step.
- This rise is expected in JEPA: the target (EMA encoder) gets richer, so it is harder to predict. Section 3 confirms that it was not a collapse.

## 3. Collapse check

Script: `check_collapse.py`, on 1,024 test images. Trained target encoder compared with a random encoder.

| Encoder | Normalised std | Dead dims | Effective rank (per image) | Effective rank (per token) |
|---|---|---|---|---|
| Random (ref.) | 0.082 | 0 | 37.2 | 59.4 |
| **Trained** | **0.087** | **0** | **65.3** | **86.6** |

*Normalised std: standard deviation per dimension after L2 normalisation (collapse → 0, ideal ≈ 1/√128 ≈ 0.088). Effective rank: exponential of the entropy of the singular values (max 128).*

- The embeddings are well spread and no dimension is dead.
- The effective rank is almost **doubled** compared with the random encoder: training has enriched the representations.
- The very low loss at the start was only a transient phase.

## 4. Visualisation of the predictions

Script: `predicted_fill.py`. I-JEPA predicts embeddings, not pixels. Each masked patch is therefore replaced by the patch of **another** test image whose embedding (target encoder) is nearest to the prediction. The bank holds 2,048 images, i.e. 131k patches.

![Predictions](../figures/cifar10_d128/predictions.png)

- The true patch is the nearest neighbour of its prediction in **51% of cases** (40/78), among 131k candidates.
- The retrieved patches are consistent in colour and texture: blue-grey background, brown fur, dry grass. For object areas, the consistency of shape is weaker.

## 5. Linear probe

Script: `linear_probe.py` (added on 12/11/2026). The target encoder is frozen; each image becomes the mean of its 64 tokens, then a logistic regression learns the 10 classes on the 50k train images (without augmentation). The regularisation C is chosen on 10% of the train split held out.

| Encoder | Test accuracy | Train accuracy | Chosen C |
|---|---|---|---|
| Random (ref.) | 45.0% | 45.0% | 10 |
| **Trained** | **56.6%** | 57.5% | 1 |

- Pre-training brings **+11.6 points** over a random encoder of the same architecture: the representations hold class information, without ever having seen a label.
- The random encoder is already at 45%: on 32×32 images, random projections of patches already capture the dominant colours and textures of each class.
- This figure is still far from the published results for large ViTs, which is consistent with a model of 0.9M parameters trained for 4 h on a CPU. It serves as a **baseline** to compare the next runs (`cifar10_d256`, `stl10_vits`).

## 6. Run `stl10_vits`: STL-10 96×96, ViT-Small, GPU

*Run of 12/11/2026, checkpoint `checkpoints/stl10_vits/jepa.weights.h5`.*

### Pre-training

| Parameter | Value |
|---|---|
| Data | STL-10 `unlabelled` (100k images) at native 96×96, 8×8 patches (12×12 grid, 144 tokens) |
| Encoder | ViT-Small, d = 384, 12 blocks, 6 heads |
| Predictor | d = 192, 6 blocks, 6 heads |
| Parameters | 24.2M trainable, 21.5M frozen (target encoder, positions) |
| Schedule | 100 epochs × 390 steps = 39,000 steps, batch 256 |
| LR | linear warmup over 10 epochs up to 5e-4, then cosine down to 0 |
| EMA | 0.996 → 1.0 |
| Hardware | 1 NVIDIA RTX PRO 6000 Blackwell (ETIS server), ~112 s/epoch (~0.29 s/step), ~3 h 10 in total |

![Loss per step, stl10_vits](../figures/stl10_vits/loss.png)

*Made by `plot_loss.py --run stl10_vits` from `logs/stl10_vits.log` (minimum 0.095 at step 750).*

| Epoch | 1 | 2 | 3 | 20 | 65 | 70 | 80 | 90 | 100 |
|---|---|---|---|---|---|---|---|---|---|
| Mean loss | 0.531 | 0.108 | 0.105 | 0.283 | 0.420 | 0.411 | 0.398 | 0.391 | 0.397 |

- Same shape as on CIFAR-10: a minimum very early (0.105 at epoch 3), a rise to a peak around 0.42 (epochs 65–68), then a slight decrease as the LR goes to 0 and the EMA to 1.
- The rise is stronger than with `cifar10_d128`. Part of it comes from the scale of the embeddings: the raw std of the target encoder goes from 0.47 (random) to 0.85 per image and from 0.58 to 1.24 per token. The loss is an unnormalised MSE, so it grows with this scale. The I-JEPA paper normalises the targets (layer norm without parameters) before the loss; this is not done here.

### Collapse check

`check_collapse.py`, on 2,048 test images.

| Encoder | Raw std (image / token) | Normalised std (image / token) | Dead dims | Effective rank (per image) | Effective rank (per token) |
|---|---|---|---|---|---|
| Random (ref.) | 0.472 / 0.575 | 0.0483 / 0.0492 | 0 | 94.4 | 165.8 |
| **Trained** | 0.846 / 1.244 | **0.0507 / 0.0506** | **0** | **227.8** | **291.5** |

*Ideal ≈ 1/√384 ≈ 0.051; max effective rank 384.*

- Normalised std right at the ideal, no dead dimension: no collapse.
- The effective rank is multiplied by **2.4** per image (94 → 228) and by 1.8 per token: the representations use many more directions than the random encoder.

### Visualisation of the predictions

`predicted_fill.py --run stl10_vits`: bank of 2,048 test images, i.e. 294k patches.

![Predictions stl10_vits](../figures/stl10_vits/predictions.png)

- The true patch is the nearest neighbour of its prediction in **68% of cases** (140/207), against 51% for `cifar10_d128`, although the bank is more than 2× larger.
- The model follows the **layout** of the scene and no longer only the colours: on the cargo ship, the red and black hull is continued at the right height, with the water below and the sky above; on the liner, the decks with portholes and the quay are roughly in place.
- Fine details (eye, horse's bridle) are not recovered, and areas with little context around them stay approximate.

On an image from outside the dataset (`analysis/predict_image.py --run stl10_vits bird1.jpg`):

![Bird, stl10_vits](../figures/stl10_vits/bird1.png)

- True patch retrieved in **51%** of cases (35/69), against ~46% with `cifar10_d128`.
- Blue appears where the body of the bird is and the dark background is recovered, whereas v1 filled the area with brown-green textures. The black head, the eye and the branch are not rebuilt; the mask hid almost the whole bird.

### Linear probe

`linear_probe.py`, labelled splits of STL-10 (5k train / 8k test), 10 classes, mean of the 144 tokens.

| Encoder | Test accuracy | Train accuracy | Chosen C |
|---|---|---|---|
| Random (ref.) | 45.7% | 60.8% | 1 |
| **Trained** | **74.1%** | 80.6% | 0.01 |

- **+28.4 points** over the random encoder, against +11.6 for `cifar10_d128`: more resolution, more data and a model 26× larger give clearly more useful representations.
- The train/test gap stays moderate (6.5 points) despite only 5k labelled images; the chosen C is small (strong regularisation), which is consistent with 384 dimensions for 4.5k examples.
- The two figures are not on the same test set (CIFAR-10 against STL-10); the direct comparison will be made with `stl10_d128` / `stl10_d256` once they are trained.

## 7. Limits and next steps

- Loss logged every 50 steps only: change `jepa/train.py` for a step-by-step curve.
- Normalise the targets before the loss, as in the I-JEPA paper, to test on a separate run.
- Compare with `stl10_d128` / `stl10_d256` to isolate the effect of the model size.

## Reproduce

```bash
python -m pytest -q                       # unit tests
python -m jepa.train --run cifar10_d128 > logs/cifar10_d128.log 2>&1  # pre-training (~4 h on CPU)
python analysis/plot_loss.py --run cifar10_d128       # loss curve
python analysis/check_collapse.py --run cifar10_d128  # collapse check
python analysis/predicted_fill.py --run cifar10_d128  # visualisation of the predictions
python analysis/linear_probe.py --run cifar10_d128    # linear probe (~5 min on CPU)

# stl10_vits, on a Linux GPU (requirements-gpu.txt)
python -u -m jepa.train --run stl10_vits --resume >> logs/stl10_vits.log 2>&1  # ~3 h 10
python analysis/check_collapse.py --run stl10_vits
python analysis/linear_probe.py --run stl10_vits     # ~2 min on GPU
```

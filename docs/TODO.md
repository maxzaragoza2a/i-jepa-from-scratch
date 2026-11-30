# TODO

Every task carries a status and its dates, taken from the git history of this file:
- **fini**: done, with the date it was added and the date it was finished;
- **en cours**: started, or done for some runs only, with the date it was added;
- **non commencé**: not started yet, with the date it was added.

The 30-epoch run on CIFAR-10 shows no collapse, but the predictions only capture local colours and textures (see [PROGRESS.md](PROGRESS.md)). The next iteration has two goals:

1. re-train on a higher-resolution dataset;
2. increase the dimension of the embedding space.

Make the two changes **one at a time**, so the effect of each can be measured separately: first the larger dimension on CIFAR-10 (run `cifar10_d256`, compared with the `cifar10_d128` baseline), then the dataset.

---

## 1. Higher-resolution dataset

**Choice: STL-10 resized to 64x64**, available through `tensorflow_datasets`:
- `unlabelled` split (100k images) for pre-training, which is what it was built for;
- labelled `train` (5k) / `test` (8k) splits for the probe and the analysis scripts.

Tiny ImageNet (64x64) is the alternative, but it is not in `tfds` as standard and has to be downloaded manually.

**Patch size: 8 instead of 4.** At 64x64 this keeps an 8x8 grid of 64 patches, so the masking, the tests and the cost of the attention stay the same, and each patch carries more detail. Keeping patches of 4 would give 256 tokens and an attention about 16x more expensive.

### Data pipeline: `jepa/data.py`
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Add a `dataset` field to `JEPAConfig` (`"cifar10"` | `"stl10"`); `DATASETS` in `jepa/config.py` sets `image_size`, `patch_size`, `mean` and `std` for each dataset.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `load_split()` dispatches on `config.dataset`. For STL-10: load with `tfds`, resize 96 -> 64 (bilinear, antialiased, back to uint8).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `build_pretrain_dataset`: the `unlabelled` split for STL-10 (781 steps per epoch), streamed from `tfds` (< 0.8 GB of RAM for the pipeline).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `build_probe_dataset`: labelled `train` / `test` splits for STL-10.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Compute the per-channel mean / std of STL-10 (unlabelled split, resized to 64x64) and store them in the config: mean (0.4406, 0.4273, 0.3858), std (0.2592, 0.2519, 0.2597).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `augment`: the reflect padding is `image_size // 8` (4 px at 32x32, 8 px at 64x64).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Keep `CIFAR10_CLASSES` and add `STL10_CLASSES` (`frog` is replaced by `monkey`).

### Training: `jepa/train.py`
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Update the module docstring (it says "on CIFAR-10").
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Choose the dataset: through `--run`, the presets carry the dataset.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Write checkpoints and logs to a folder per run so the first run is not overwritten: `--run <preset>` (presets in `jepa/config.py`), weights in `checkpoints/<run>/`, log in `logs/<run>.log`. The first run was moved to `checkpoints/cifar10_d128/` and `logs/cifar10_d128.log`.
- [x] **fini** (added 2026-10-23, finished 2026-10-23) — Add the STL-10 presets to `PRESETS` in `jepa/config.py`: `stl10_d128`, `stl10_d256`.
- [ ] **non commencé** (added 2026-10-14) — Re-check the batch size and the number of epochs of `stl10_d128` / `stl10_d256`: 100k images instead of 50k, so twice as many steps per epoch. (Done for `stl10_vits` only, section 5.)

### Analysis scripts
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `analysis/check_collapse.py`, `analysis/predicted_fill.py`, `analysis/predict_image.py`: `--run` loads the matching config and checkpoint.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `analysis/predicted_fill.py`: update the "CIFAR-10" docstrings and labels; the retrieval bank is the test split of the run's dataset.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `analysis/plot_loss.py`: `--run` reads `logs/<run>.log`.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `analysis/predict_image.py`: update the comments and plot titles that mention 32x32 / CIFAR-10.
- [ ] **non commencé** (added 2026-10-23) — Once `stl10_d128` is trained, re-run on `images/bird1.jpg` (`figures/stl10_d128/bird1.png`) to compare with `figures/cifar10_d128/bird1.png`.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `jepa/visualise.py`: `--run`, masks plot checked at 64x64.

### Tests
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Parametrise `tests/test_data.py` on both datasets (shapes, standardisation, augmentation, 96x96 before the resize, unlabelled split).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Every preset runs through the full model, and both datasets keep the 8x8 grid (`tests/test_config.py`).

### Docstrings
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Update the shape comments written for 32x32 and 4x4 patches (`jepa/patch_embed.py`, `jepa/model.py`).

---

## 2. Larger embedding dimension

Mostly a config change in `jepa/config.py`:
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `embed_dim`: 128 -> 256.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — `predictor_embed_dim`: 64 -> 128 (keep the predictor narrower than the encoder, as in I-JEPA).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Keep `embed_dim` divisible by `num_heads` (and by 4, for the sin-cos position embedding): `num_heads` 4 -> 8 to keep 32 dims per head, `predictor_num_heads` 4 -> 8 to keep 16 dims per head (`tests/test_config.py`).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Update the shape comments written for `embed_dim=128` (`jepa/attention.py`, `jepa/model.py`, `jepa/patch_embed.py`).
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Check the tests that hard-code 128 / 64.
- [x] **fini** (added 2026-10-14, finished 2026-10-23) — Watch memory and training time: the parameter count grows about 4x (0.92M -> 3.63M trainable). On a Kaggle T4: ~470 s per epoch (~1.2 s per step), ~4 h for 30 epochs.
- [ ] **en cours** (added 2026-10-23) — Train `cifar10_d256`. The 30 epochs ran on Kaggle on 2026-10-23 (final loss 0.260, see `notebooks/kaggle_train.ipynb`), but `cifar10_d256.zip` was not brought back: `checkpoints/cifar10_d256/` and `logs/cifar10_d256.log` are missing locally. Download it from the *Output* tab of the notebook version and unzip it at the project root, then run the evaluation of section 4.

---

## 3. Training on a cloud GPU (Kaggle)

The CPU is too slow for the new runs (the baseline already took ~4 h). TensorFlow has had no GPU support on native Windows since 2.11, so the runs go to a free Kaggle GPU (T4 or P100, ~30 h per week).

- [x] **fini** (added 2026-10-23, finished 2026-10-23) — `notebooks/kaggle_train.ipynb`: clones the repo, checks that a GPU is visible, runs a 20-step smoke test, then trains the `RUN` preset. It keeps Kaggle's own TensorFlow, writes `checkpoints/<run>/` and `logs/<run>.log`, and zips them into `<run>.zip`, to unzip at the project root.
- [x] **fini** (added 2026-10-23, finished 2026-10-23) — Import the notebook into Kaggle (Accelerator: GPU, Internet: on) and run `cifar10_d256` with *Save & Run All* (version 1 of the notebook, committed in `3807b00`).
- [x] **fini** (added 2026-10-23, finished 2026-11-12) — Compile `train_step` with `tf.function`. The indices are passed as int32 tensors of unknown length, so one trace serves every mask draw (`tests/test_train.py`). The EMA is compiled too, and the loss is only read every 50 steps. On the local CPU: ~0.5 s per step on `cifar10_d128`, against ~1.2 s before.
- [x] **fini** (added 2026-10-23, finished 2026-11-12) — Note the time per step in the smoke test on a GPU: ~1.2 s per step on a Kaggle T4 (`cifar10_d256`, before the compiled step), ~0.29 s per step on the lab GPU (`stl10_vits`).
- [x] **fini** (added 2026-10-23, finished 2026-11-12) — Resume from a checkpoint: `python -m jepa.train --run <run> --resume`. `checkpoints/<run>/resume/` holds the weights, the AdamW state, the step and the state of the mask generator after every epoch; a resumed run takes exactly the same next step (`tests/test_train.py`).

---

## 4. Evaluation and comparison

For each run (`cifar10_d128` as the baseline, `cifar10_d256`, then STL-10 and `stl10_vits`). Done so far for `cifar10_d128` and `stl10_vits`:
- [ ] **en cours** (added 2026-10-14) — Loss curve (`plot_loss.py`). Done: `cifar10_d128`, `stl10_vits`.
- [ ] **en cours** (added 2026-10-14) — Collapse check: normalised std (ideal ~`1/sqrt(embed_dim)`), dead dimensions, effective rank. Done: `cifar10_d128`, `stl10_vits`.
- [ ] **en cours** (added 2026-10-14) — Nearest-neighbour retrieval rate of the true patch (`predicted_fill.py`): 51% for `cifar10_d128`, 68% for `stl10_vits`.
- [ ] **en cours** (added 2026-10-14) — Qualitative test on `images/bird1.jpg`: ~46% for `cifar10_d128`, 51% for `stl10_vits`. Is the shape of the bird / branch recovered? Not yet.
- [x] **fini** (added 2026-10-14, finished 2026-11-12) — Linear probe on the labelled splits: `analysis/linear_probe.py` (frozen target encoder, mean of the tokens, logistic regression, C chosen on 10% of the train split). `cifar10_d128`: **56.6%** test accuracy, against 45.0% for a random encoder.
- [ ] **en cours** (added 2026-11-12) — Linear probe of every new run (`stl10_vits`: **74.1%**, against 45.7% for a random encoder).
- [ ] **en cours** (added 2026-10-14) — Add the results to `docs/RESULTATS.md` and update `PROGRESS.md`. Done for `stl10_vits`, but the smaller-mask results (73% and 80% of true patches with blocks 2x and 4x smaller) are only in the commit message `69b0c0d` and the figures, not in `RESULTATS.md`.

---

## 5. STL-10 at 96x96 with a ViT-Small (lab GPU)

The ETIS lab gives access to GPUs, enough for a larger model. A larger model only helps if the image is cut into more patches and there is more data, so the three change together:
- **data**: STL-10 at its native 96x96 (no resize), the 100k unlabelled images;
- **patches**: 8x8 pixels, a 12x12 grid of 144 tokens instead of 64 (attention ~5x more expensive);
- **model**: ViT-Small, width 384, 12 blocks, 6 heads (~21.4M weights), predictor of width 192, 6 blocks, 6 heads (~2.8M).

Branch `stl10-vits`.

### Code
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `jepa/config.py`: `stl10_96` dataset (mean / std of the unlabelled split recomputed at 96x96: std (0.2687, 0.2613, 0.2685), higher than at 64x64 where the resize smooths the images) and `stl10_vits` preset: batch 256, 100 epochs, learning rate 5e-4, 10 epochs of warmup.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `jepa/data.py`: no resize when the image is already at `image_size`. `$TFDS_DATA_DIR` sets where STL-10 is read.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `jepa/train.py`: compiled step and EMA, `--resume` (section 3 above).
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `analysis/linear_probe.py` (section 4 above).
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `analysis/predicted_fill.py`: the retrieval bank is 2048 images whatever the batch size (295k candidate patches on the 12x12 grid).
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `requirements-gpu.txt` (Linux, `tensorflow[and-cuda]`), `scikit-learn` added to `requirements.txt`.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `scripts/train_slurm.sh`: one-GPU SLURM job, `--resume` on every submission, `MAX_STEPS=50` for a smoke test.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Tests: masks on the 12x12 grid, the `stl10_vits` preset and its weight count, the compiled step (one trace, the right loss, the target encoder left to the EMA), the resume.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Shape comments for the 12x12 grid (`jepa/model.py`, `jepa/patch_embed.py`, analysis scripts).

### On the lab server
The ETIS server is reached over SSH, with no job scheduler: the run goes in `tmux` instead of SLURM (`scripts/train_slurm.sh` is kept for a SLURM cluster).
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Set up the environment: Python 3.12 venv with `uv`, `pip install -r requirements-gpu.txt`, `LD_LIBRARY_PATH` to the pip CUDA libraries, `CUDA_CACHE_MAXSIZE` raised for the PTX compilation on Blackwell. TensorFlow sees the 2 GPUs.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — STL-10: the server cannot reach the download site, so `~/tensorflow_datasets/stl10` was copied from the local machine with `scp`.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Smoke test (50 steps): 55 s, compilation included.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Full run: `python -u -m jepa.train --run stl10_vits --resume >> logs/stl10_vits.log 2>&1` in `tmux`, 100 epochs, ~112 s per epoch (~0.29 s per step), ~3 h 10. Final loss 0.397.
- [ ] **non commencé** (added 2026-11-12) — Optional: mixed precision (`mixed_float16`, with a `LossScaleOptimizer` in the step). Not needed at this speed.

### Evaluation
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Collapse check: normalised std 0.0507 (ideal ~1/sqrt(384) = 0.051), 0 dead dimensions, effective rank 228 per image (94 for a random encoder).
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Linear probe on the STL-10 labelled splits (5k train / 8k test): **74.1%** test accuracy, against 45.7% for a random encoder.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Loss curve: [`figures/stl10_vits/loss.png`](../figures/stl10_vits/loss.png), minimum 0.095 at step 750, peak ~0.42, end 0.400.
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — Retrieval rate (`predicted_fill.py`): **68%** of true patches found among 294k (51% for `cifar10_d128`).
- [x] **fini** (added 2026-11-12, finished 2026-11-12) — `bird1.jpg` at 96x96 ([`figures/stl10_vits/bird1.png`](../figures/stl10_vits/bird1.png)): 51% (~46% before); blue now appears where the bird is, but the head and the branch are not recovered.
- [ ] **non commencé** (added 2026-11-12) — Compare with `stl10_d128` / `stl10_d256` once trained (the second GPU is free). This also tells whether a larger model pays off, since the jump from 51% to 68% mixes the model size, the resolution and the data.
- [ ] **non commencé** (added 2026-11-12) — Normalise the targets before the loss (parameter-free layer norm, as in the I-JEPA paper) and compare on a separate run.

---

## 6. Better visualisation of the predictions

Today a masked patch is shown as the real test patch whose embedding is nearest to the prediction (`analysis/predicted_fill.py`). Each patch is sharp, but 32% are wrong, the 8x8 mosaic shows seams, and a wrong patch looks as sure as a right one. Two complementary ways to improve the picture, cheapest first. Steps 6.1 to 6.3 need no training and run on the CPU; 6.4 needs a lab GPU.

None of these can recover what the prediction does not hold: when the head of the bird is fully masked, the predictor outputs the mean of the possibilities, and the best any method can show is a plausible continuation or a blur. They are **post-processing of the visualisation**: the raw retrieval rate (68% for `stl10_vits`) stays the measure of the model, reported apart.

### 6.1 Is the nearest-neighbour distance a confidence signal?
- [ ] **non commencé** (added 2026-11-30) — On the test set, where we know whether the true patch is retrieved, measure how well the distance to the 1st neighbour separates hits from misses (ROC curve, AUC).
- [ ] **non commencé** (added 2026-11-30) — Same with the ratio test, distance to the 1st / distance to the 2nd neighbour (as in SIFT matching), more robust than the raw distance, whose scale changes with the image and the run.
- [ ] **non commencé** (added 2026-11-30) — If one of them separates well, choose a threshold and draw the low-confidence patches with a marker in `predicted_fill.py` / `predict_image.py`. If neither does, drop the threshold idea.

### 6.2 Re-rank the candidates by coherence in pixel space (image quilting)
- [ ] **non commencé** (added 2026-11-30) — Keep the k nearest candidates (e.g. k = 20) instead of the 1st only.
- [ ] **non commencé** (added 2026-11-30) — Score each candidate by `α · embedding distance + β · border mismatch`: difference of pixels **and of gradients** (Sobel) along the sides shared with the neighbouring patches, visible or already placed. The continuity of the gradients makes edges and curves carry on from one patch to the next, without detecting shapes explicitly.
- [ ] **non commencé** (added 2026-11-30) — Fill from the border of the context inwards, so each patch has reliable neighbours to match.
- [ ] **non commencé** (added 2026-11-30) — Measure against plain retrieval: retrieval rate, PSNR on the masked region, mean border mismatch. Choose α / β on a few images, report on the others.
- [ ] **non commencé** (added 2026-11-30) — `--rerank` option in `predicted_fill.py` and `predict_image.py`, and tests (the border term on a hand-made pair of patches, the filling order).

### 6.3 Feedback loop: back into the embedding space
- [ ] **non commencé** (added 2026-11-30) — Re-encode the filled image with the target encoder and compare its embeddings at the masked positions with the predicted ones (embedding -> pixels -> embedding cycle). The encoder sees each patch in its context, so a patch that fits alone but not with its neighbours moves away from the prediction.
- [ ] **non commencé** (added 2026-11-30) — Swap the candidates with the largest gap for the next ones and repeat a few times. One forward pass per iteration: for a handful of images, not the whole test set.

### 6.4 Pixel decoder (lab GPU)
A decoder learned on top of the frozen I-JEPA, tokens -> pixels, in place of the retrieval or as its fallback below the threshold of 6.1. It changes nothing in the encoder or the predictor (the 74.1% probe stays). Expected result: a continuous image without seams, a plausible continuation where the context constrains the masked area (sky, water, hull), and a blur where the model hesitates (the bird's head), since an MSE decoder renders the mean prediction as a blur. No invented detail and no resolution above 96x96: that would need a generative decoder (diffusion), a separate project.
- [ ] **non commencé** (added 2026-11-30) — `jepa/decoder.py`: Linear 384 -> 256, reshape to (12, 12, 256), three x2 upsamplings (Conv2DTranspose + Conv 3x3 + GELU, 256 -> 128 -> 64 -> 32 channels), Conv 3x3 -> 3 channels in standardised pixels. ~1-2M weights, works on the 8x8 and 12x12 grids.
- [ ] **non commencé** (added 2026-11-30) — Grid assembly, with no leak from the masked area: visible positions = target encoder on the **context only**, masked positions = true target embeddings in training, predictions at visualisation. The context is the complement of the union of the target blocks, so no position is left empty.
- [ ] **non commencé** (added 2026-11-30) — `jepa/train_decoder.py` (`python -m jepa.train_decoder --run stl10_vits`): I-JEPA frozen, a mask per batch on the 100k unlabelled images, MSE on the pixels of the whole image, AdamW with cosine and warmup, `tf.function`, `--max-steps`. Writes `checkpoints/<run>/decoder.weights.h5` and `logs/<run>_decoder.log`.
- [ ] **non commencé** (added 2026-11-30) — Tests: output shapes on both grids, every token at the right position in the assembled grid, I-JEPA weights unchanged after a decoder step, the loss decreases on a small batch.
- [ ] **non commencé** (added 2026-11-30) — Smoke test, then ~20 epochs in `tmux` on the lab GPU (~30-60 min estimated).
- [ ] **non commencé** (added 2026-11-30) — `analysis/decoded_fill.py`: rows original, context, retrieval, decoded true targets (the ceiling of the decoder), decoded predictions, with the visible pixels pasted back. PSNR on the masked region for each method. `--target-scale`, output `figures/<run>/decoded.png`.
- [ ] **non commencé** (added 2026-11-30) — Hybrid: retrieval above the confidence threshold of 6.1, decoder below. Watch the mix of sharp and blurred patches in one image.
- [ ] **non commencé** (added 2026-11-30) — `predict_image.py --decoder` for `bird1.jpg` / `horse1.png`.
- [ ] **non commencé** (added 2026-11-30) — Results in `docs/RESULTATS.md` (section 7), `PROGRESS.md` updated.
- [ ] **non commencé** (added 2026-11-30) — Variant to decide later: train the decoder on the predictions instead of the true targets. Nicer images, but it then learns to correct the predictor and becomes an inpainting model of its own, which hides what I-JEPA knows.

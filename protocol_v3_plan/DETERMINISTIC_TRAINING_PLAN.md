# Deterministic training plan (Protocol v3, Task 3)

Date: 2026-12-12. Status: **plan only**. No code was changed and no GPU was used.

Labels:
- **[V]** verified: repository code, local library source, or a CPU check in `evidence/`;
- **[V-doc]** stated in official PyTorch documentation, but not yet confirmed on the Kaggle GPU;
- **[R]** recommendation;
- **[H]** hypothesis.

Sources for **[V-doc]**:
- PyTorch `torch.use_deterministic_algorithms` documentation, and the "Reproducibility" notes (docs.pytorch.org, version 2.15 pages, read 2026-12-12);
- v2.1 Kaggle runs: torch 2.10.0+cu128, Tesla T4.

The op lists change between releases, so everything marked [V-doc] must be confirmed in the Stage-R1 GPU test below.

---

## 1. What v2.1 actually did (verified)

| Item | v2.1 behaviour | Evidence |
|---|---|---|
| Seeds | `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all` | `protocol_v2/train.py` `set_seed` |
| `PYTHONHASHSEED` | Set inside the running process. This does **not** change hash randomisation of the already-running interpreter. File discovery is sorted, so no order-dependence was found | `train.py`; `protocol_v2/files.py` sorts all listings |
| cuDNN | `deterministic=True`, `benchmark=False` | `set_seed` |
| `torch.use_deterministic_algorithms` | **Not called** | `train.py` |
| `CUBLAS_WORKSPACE_CONFIG` | **Not set** | repository grep |
| DataLoader shuffling | Seeded `torch.Generator`, plus `worker_init_fn` that seeds NumPy and `random` per worker (the PyTorch-documented pattern) | `train.py` |
| **Augmentation RNG** | **Not controlled by the seed** (below) | `evidence/scripts/aug_rng_check.py` |
| Config label `deterministic: true` | Only sets the two cuDNN flags | `base.yaml`, `train.py` |

### 1.1 Newly found defect: augmentation randomness is unseeded, shared across workers, and repeats every epoch

**[V] The library ignores global seeds.** Albumentations 2.0.8 is the version both locally and in the v2.1 Kaggle runs. In that version, `A.Compose` owns an internal `np.random.default_rng` and `random.Random`. Its docstring says global seeds such as `np.random.seed()` have **no effect**, and that with `seed=None` each `Compose` instance gets fresh randomness. `protocol_v2.data.get_transforms` creates the training `Compose` **without a seed**.

**[V] A CPU check with the real code confirms it.** The check used `get_transforms`, `set_seed` and `_worker_init` from `protocol_v2`, a synthetic image, 2 workers and the same DataLoader seeding. Its output is in `evidence/model_prototype/aug_rng_check_output.txt`:
- Two runs with the same seed (42) load images in **the same order**, but apply **different augmentations**.
- Worker 0 and worker 1 produce **identical augmentation sequences**. Each worker received a copy of the same internal RNG state.
- Epoch 2 repeats epoch 1's augmentation sequence exactly. Workers are re-created each epoch from the main process's copy, and that copy never advances.

The check ran on Windows, where DataLoader uses spawn. **[H]** Kaggle uses Linux fork, which copies the same state, so the same behaviour is expected. Confirm it in Stage R1.

**[H] Consequences for v2.0 and v2.1:**
1. **Runs are not repeatable.** No two runs saw the same augmentations, even with the same seed. This is a main cause, together with GPU nondeterminism, of `history.csv` differing from epoch 1 between v2.0 and v2.1.
2. **Augmentation diversity was lower than designed.** About 272 distinct parameter draws per epoch (17 batches × 16 per worker) were reused every epoch, with only the image-to-draw pairing reshuffled. This applied equally to all five models, so it does not bias the comparison between them. It may have changed absolute performance.

---

## 2. Ops in our models that block strict deterministic mode

**[V-doc]** With `torch.use_deterministic_algorithms(True)`, the PyTorch documentation lists these as **raising `RuntimeError`** on CUDA:
- `torch.nn.functional.interpolate` with linear, bilinear, bicubic or trilinear mode, when differentiating a CUDA tensor;
- `torch.nn.NLLLoss` called on a CUDA tensor. `nn.CrossEntropyLoss` is built on it; the page does not name `cross_entropy` explicitly.

**[V] Where these ops occur in our code:**

| Op | Where | Affected arms |
|---|---|---|
| `nn.CrossEntropyLoss` (→ NLLLoss) | `evaluation/losses.py` `CombinedSegmentationLoss` | **all arms** |
| Bilinear `F.interpolate`, **backward** | `models/swin.py` head (×32); `models/resnet50_unet.py` `DecoderBlock` (×2, `align_corners=True`); new arms A and B | Swin, Swin-MoE, ResNet-50 U-Net, A, B (and ConvNeXt arms) |
| Bilinear `F.interpolate`, forward only | `protocol_v2/evaluate.py` (native-resolution scoring) | Not affected: forward is deterministic |
| Bilinear interpolate in `AttentionGate` | Only if shapes differ, which does not happen at 224 × 224 | — |
| `ConvTranspose2d` | U-Net, Attention U-Net | **[V-doc]** Becomes deterministic under the flag |
| `index_put_` (accumulate=False), `gather`, `scatter_` (scalar, forward only), `topk`, `unique` | Swin-MoE router and layer | **[V-doc]** `index_put` (accumulate=False) and `gather` are on the "becomes deterministic" list |
| Dropout, stochastic depth (`drop_path_rate` 0.1 in the Swin-T config), noisy gating `randn_like` | Swin, Swin-MoE | Deterministic given the same CUDA RNG seed and the same call order |

**[H]** Turning on strict mode without code changes will therefore make every v3 arm raise an error at the first backward pass. Stage R1 confirms or refutes this.

---

## 3. Proposed deterministic configuration

**[R]** Applied identically to every arm, in a new `protocol_v3` package; v2 code is left untouched.

### 3.1 Environment (first notebook cell, before `import torch`)

```python
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # PyTorch's own error message names :4096:8 or :16:8;
                                                    # confirm on the Kaggle stack in Stage R1
os.environ["PYTHONHASHSEED"] = "0"                  # inherited by DataLoader worker processes
```

**[R]** The cuBLAS value comes from PyTorch's runtime error text and NVIDIA's cuBLAS "Results Reproducibility" section. I could not open the NVIDIA page in this session. **Confirm it in Stage R1:** with the variable unset, strict mode should raise the cuBLAS error; with it set, it should not.

### 3.2 In `set_seed` / trainer start

```python
random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False      # no effect on T4 (Turing has no TF32); portability
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=False)
# torch.utils.deterministic.fill_uninitialized_memory stays at its default (True)
```

### 3.3 Deterministic replacements for the two blocking ops

The function computed does not change; only the CUDA kernel does.
- **Cross-entropy:** `-(F.log_softmax(logits.float(), 1).gather(1, target[:, None]).mean())`. This is mathematically identical to `nn.CrossEntropyLoss()` (mean reduction, no weights). **[V-doc]** `gather` with grad on CUDA becomes deterministic under the flag.
- **Bilinear resize:** a separable matrix form, `out = A_h @ x @ A_wᵀ`.
  - Build `A_h` and `A_w` once per (input size, output size, `align_corners`) by applying `F.interpolate(mode="linear")` to an identity matrix in float64 on the CPU. That reproduces PyTorch's interpolation weights exactly.
  - The backward pass is a matmul (cuBLAS), which is deterministic once `CUBLAS_WORKSPACE_CONFIG` is set.
  - Run it in float32 with autocast disabled, to stay numerically close to `F.interpolate`.
  - Covers the Swin and A heads (7 → 224, `align_corners=False`) and every `DecoderBlock` upsample (×2, `align_corners=True`).
- **Required unit tests (CPU):**
  - forward outputs and input gradients match `F.interpolate` / `nn.CrossEntropyLoss` within 1e-5;
  - for both `align_corners` settings and scale factors 2 and 32;
  - for non-square sizes.

**[R] Fallback** if a replacement cannot be made bit-reproducible: `use_deterministic_algorithms(True, warn_only=True)` with the original ops. Then measure the residual run-to-run spread (§5, R3) and report it. Decide this before Stage 2, never after seeing test results.

### 3.4 Augmentation seeding fix

```python
def _worker_init(worker_id):
    s = torch.initial_seed() % 2**32          # = DataLoader base_seed + worker_id; base_seed is drawn
    np.random.seed(s); random.seed(s)         #   from the seeded loader generator anew each epoch
    info = torch.utils.data.get_worker_info()
    info.dataset.transform.set_random_seed(s)  # albumentations 2.x: reseed Compose and all child transforms
```

- **[V]** `A.Compose.set_random_seed` exists and propagates to the child transforms in albumentations 2.0.8 (library source).
- **[R]** With `num_workers=0`, call `transform.set_random_seed(seed)` once at construction.
- **[R] Unit test (CPU):**
  - the same seed gives identical augmentation hashes across two runs;
  - two workers give different streams;
  - consecutive epochs give different streams.

### 3.5 Pinning the environment

- **[V-doc] PyTorch's limits.** PyTorch states that completely reproducible results are not guaranteed across releases, commits or platforms. Reproducibility is only expected on the same platform, device and release.
- **[R] Pinning:**
  - run every v3 job on the same GPU type (T4);
  - pin the Kaggle notebook environment (Kaggle offers an option to pin the original environment instead of always using the latest; check the setting name in the notebook UI);
  - record torch, CUDA, cuDNN (`torch.backends.cudnn.version()`), driver, GPU name, albumentations, transformers and torchvision versions in `run_metadata.json`.
- **[R] Two T4s.** If the Kaggle "T4 × 2" accelerator is used, run one training process per GPU (`CUDA_VISIBLE_DEVICES`), never one run across both GPUs. Include a parallel pair in the Stage-R1 test.

---

## 4. Expected costs

- **[V-doc]** PyTorch notes that deterministic algorithms are often slower. `fill_uninitialized_memory` also costs time.
- **[H]** The overhead for these models is unknown. Measure it in R1 and R2, and use those timings to plan the compute budget. Timings are not outcome data.

---

## 5. Two-run reproducibility test (before any full training)

**None of these steps evaluates BUSI test or BUS-BRA data.** Use `--no_test_eval` and `external: []`.

| Stage | Hardware | What | Pass criterion |
|---|---|---|---|
| R0 | CPU (local or Kaggle CPU) | All unit tests: augmentation streams (§3.4), deterministic CE and interpolation equivalence (§3.3), DataLoader order, model shapes and parameter counts | All pass |
| R1 | Kaggle T4 | Every v3 architecture, fold 0, seed 1, **2 epochs**, each run **twice** in one session. Then, once, the same with seed 2. Also once with `CUBLAS_WORKSPACE_CONFIG` unset, expecting the cuBLAS error | Twice-runs: identical per-step loss trace (exact float equality), identical `history.csv` bytes, identical final `state_dict` SHA-256. Seed 2 differs from seed 1 |
| R2 | Kaggle T4 | One full-length pair: `swin_skip_unet` (B), which exercises the Swin encoder, the decoder interpolation and the Swin drop path. Fold 0, seed 1, full schedule, twice | Identical best epoch, `history.csv` and checkpoint SHA-256 |
| R2b (optional) | A new Kaggle session (same pinned environment, T4) | Repeat one R1 run | Identical to R1. If not, document that reproducibility is per-session only |
| R3 (only if R1 or R2 fails and the fallback is chosen) | Kaggle T4 | Three repeats of one arm on fold 0, seed 1 | Report the spread of validation lesion Dice as "irreducible GPU noise" |

**[R] Failure procedure:**
1. Find the first step where the loss traces diverge.
2. Re-run with `warn_only=True` to list the offending ops.
3. Fix them and repeat R1.
4. Any change to the training recipe needed for determinism is documented and applied to **all** arms before Stage 2.

**[R] Logging changes needed for this test:**
- a per-step loss trace (`train_steps.csv`: epoch, step, loss);
- the checkpoint SHA-256 in `run_metadata.json`;
- the augmentation seed for each worker and epoch (optional debug flag).

---

## 6. What "reproducible" will and will not mean in v3

- **[R] Will:** the same code commit, split file, config, seed, pinned environment and GPU type give bit-identical checkpoints and outputs.
- **[R] Will not:** identical results on a different GPU type, driver or PyTorch release. Seeds are then a source of variation and are modelled explicitly (3 seeds × 5 folds; see `PROTOCOL_V3_RESEARCH_PLAN.md` §6.4).

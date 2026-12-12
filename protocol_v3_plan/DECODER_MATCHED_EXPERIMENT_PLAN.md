# Decoder-matched experiment plan (Protocol v3, Task 1)

Date: 2026-12-12. Status: **plan only**. No code in the repository was changed, nothing was trained, and no GPU was used.

The numbers below come from a CPU prototype, `evidence/scripts/proto_models.py`. It builds every model with random weights and pushes random tensors through it to read off shapes, parameter counts and saved-activation sizes. It loaded no data and took no optimiser steps.

Each statement is labelled with its evidence status:
- **[V] Verified repository fact.** Checked in the code, the v2.1 run metadata, or the prototype.
- **[R] Recommendation.** A design choice proposed here.
- **[H] Hypothesis.** Something the experiment is meant to test. It is not a claim about the outcome.

**Nothing in this document predicts that any model will perform better.**

---

## 1. The confound being resolved

- **[V] Swin decodes from one coarse map.** `models/swin.py`, `SwinSegmentation`, takes `last_hidden_state` from HuggingFace `SwinModel`: one 7 × 7 × 768 map at stride 32. The decode head is Conv3×3(768→256) + BatchNorm + ReLU + Dropout(0.1) + Conv1×1(256→2), followed by a single 32× bilinear upsample (`align_corners=False`). There are no skip connections.
- **[V] All three CNNs decode with skips.** They are U-Nets with skip connections down to stride 1 or stride 2:
  - U-Net and Attention U-Net: skips at 224, 112, 56 and 28.
  - ResNet-50 U-Net: skips at 112, 56, 28 and 14.
- **[V] On BUS-BRA, the v2.1 transformers missed lesions less often.** They had fewer near-zero-Dice images (5.6–6.8% vs 17.6–25.7%) and over-segmented more (median area ratio about 1.25). The CNNs had higher precision.
- **[H] The coarse head may explain part of the advantage.** A single 7 × 7 prediction upsampled 32× is a strong low-frequency shape prior. It may be less sensitive to scanner-specific speckle and texture than a full-resolution skip decoder. If so, part or all of the BUS-BRA advantage would belong to the decoder, not to the transformer encoder.

**[R] The test is a 2 × 2 factorial.** Encoder ∈ {Swin-T, ResNet-50} × Decoder ∈ {single-scale (SS), multi-scale skip (MS)}:

| | Single-scale 7 × 7 head (SS) | Multi-scale skip decoder (MS) |
|---|---|---|
| **Swin-T encoder** | `swin_vanilla`: exists, run in v2.1 | **B: `swin_skip_unet`** (new) |
| **ResNet-50 encoder** | **A: `resnet50_single_scale`** (new) | `resnet50_unet`: exists, run in v2.1 |

The two new cells, A and B, are the two controlled experiments requested. Both encoders start from ImageNet-1k weights in all four cells. The pretraining factor is handled separately (§7).

---

## 2. Experiment A: ResNet-50 encoder + Swin-style single-scale decoder

### 2.1 Architecture

**[R]** The encoder is the ResNet-50 already used in `models/resnet50_unet.py`: the same torchvision module and the same weights. Only the last stage feeds the head, and the head is a copy of the `SwinSegmentation.decode_head` recipe.

| Step | Operation | Output shape (224 × 224 input) |
|---|---|---|
| input | — | 3 × 224 × 224 |
| conv1 + bn1 + relu | 7×7 s2 | 64 × 112 × 112 |
| maxpool | 3×3 s2 | 64 × 56 × 56 |
| layer1 | bottleneck × 3 | 256 × 56 × 56 |
| layer2 | bottleneck × 4 | 512 × 28 × 28 |
| layer3 | bottleneck × 6 | 1024 × 14 × 14 |
| layer4 | bottleneck × 3 | **2048 × 7 × 7** |
| head | Conv3×3(2048→256) + BN + ReLU + Dropout(0.1) + Conv1×1(256→2) | 2 × 7 × 7 |
| upsample | bilinear × 32, `align_corners=False` (as Swin) | 2 × 224 × 224 |

**[V]** The prototype confirms these stage shapes and the 2 × 224 × 224 output.

### 2.2 Parameter count

| Part | Parameters |
|---|---|
| ResNet-50 encoder (conv1 … layer4) | 23,508,032 |
| Head (in-channels 2048) | 4,719,874 |
| **Total A** | **28,227,906** |
| *Reference:* Swin-T total (v2.1 `swin_vanilla`) | 29,290,108 |
| *Reference:* Swin head (in-channels 768) | 1,770,754 |

**[V] The head is larger in A.** The head's design is the same, but its first 3×3 conv sees 2,048 input channels rather than 768, so A's head has about 2.7× more parameters than Swin's.

**[R] Primary choice: no projection layer.** This applies the same decoder operation directly to the encoder's last stage, exactly as Swin does. A variant that first projects 2048→768 with a 1×1 conv + BN makes the head itself identical to Swin's:
- variant total 26,853,186 parameters: projection 1,574,400 + head 1,770,754;
- it adds a learned layer that Swin does not have;
- it is listed as an optional sensitivity arm, not a primary arm.

### 2.3 Pretraining

- **[V]** The encoder loads torchvision `ResNet50_Weights.IMAGENET1K_V1`. This is the same path as `resnet50_unet`, which raises a `RuntimeError` rather than falling back silently.
- **[V]** The head starts from PyTorch's default initialisation, like every head in v2.1.
- **[R]** The scratch variant (§7) uses `weights=None`.

---

## 3. Experiment B: Swin-T encoder + U-Net-style multi-scale skip decoder

### 3.1 Architecture

**[R]** The encoder is the same `SwinModel` as `SwinSegmentation`, loaded from the same checkpoint (`microsoft/swin-tiny-patch4-window7-224`). Features come from the four stages **before** each patch-merging step. The decoder reuses `DecoderBlock` from `models/resnet50_unet.py` unchanged: bilinear ×2 with `align_corners=True`, then concat skip, then two Conv3×3 + BN + ReLU blocks. Its output widths match ResNet-50 U-Net's decoder (256 / 128 / 64 / 32 / 16).

| Feature | Source | Shape |
|---|---|---|
| s1 | stage 1 output before merging, then a new LayerNorm(96) | 96 × 56 × 56 |
| s2 | stage 2 output before merging, then a new LayerNorm(192) | 192 × 28 × 28 |
| s3 | stage 3 output before merging, then a new LayerNorm(384) | 384 × 14 × 14 |
| s4 | stage 4 output, then the **pretrained** final `backbone.layernorm` | 768 × 7 × 7 |

| Decoder block | Input + skip → output | Resolution |
|---|---|---|
| dec1 | 768 + 384 (s3) → 256 | 7 → 14 |
| dec2 | 256 + 192 (s2) → 128 | 14 → 28 |
| dec3 | 128 + 96 (s1) → 64 | 28 → 56 |
| dec4 | 64 + 0 → 32 | 56 → 112 |
| dec5 | 32 + 0 → 16 | 112 → 224 |
| head | Conv1×1(16 → 2) | 224 |

**[V] Feature extraction is checked.** The prototype calls `backbone.encoder(..., output_hidden_states=True, output_hidden_states_before_downsampling=True)` (transformers 4.57.3 locally; Kaggle v2.1 used 4.57.6). It returns s1–s4 with the shapes above.

**[V] B's bottleneck sees exactly what the Swin head sees.** s4 is bit-identical to `SwinModel.last_hidden_state`, the input of the existing Swin head (maximum absolute difference 0.0).

**[V] HuggingFace does the same.** Its own `SwinBackbone` adds new per-stage LayerNorms in the same way.

### 3.2 Parameter count

| Part | Parameters |
|---|---|
| Swin-T encoder (incl. pretrained final LayerNorm) | 27,519,354 |
| New LayerNorms s1–s3 | 1,344 |
| Decoder + head | 4,110,050 |
| **Total B** | **31,630,748** |
| *Reference:* ResNet-50 U-Net total | 32,520,994 |
| *Reference:* ResNet-50 U-Net decoder + head | 9,012,962 |

### 3.3 Remaining asymmetries in the MS column (disclose; not removable without new code)

**[V]** ResNet-50 U-Net and B differ in two ways that the encoder swap cannot remove:
- **A stride-2 skip.** ResNet-50 U-Net has a 112 × 112 skip (64 ch). Swin has no stride-2 feature map.
- **Skip widths.** ResNet-50 skips are wider (1024 / 512 / 256 / 64 vs 384 / 192 / 96). Its decoder therefore has 9.0M parameters against 4.1M.

**[R] Optional extension that makes the decoders exact (§6):** use ConvNeXt-T as the CNN encoder. Its stages have exactly Swin-T's widths and strides, so both decoders become parameter-identical.

### 3.4 Pretraining

- **[V]** The encoder loads with `SwinModel.from_pretrained(...)`, the path `SwinSegmentation` already uses.
- **[R]** The new LayerNorms and the decoder start from default initialisation. The scratch variant uses `SwinModel(config)`, as `SwinSegmentation(pretrained=False)` already does.

---

## 4. Training configuration (all arms identical)

**[V] Carried over from v2.1** (`configs/protocol_v2/base.yaml`):

| Setting | Value |
|---|---|
| Optimiser | AdamW, lr 1e-4, weight decay 0.05, one parameter group (no layer-wise lr) |
| Schedule | CosineAnnealingLR, T_max = max epochs |
| Batch / resolution / precision | Batch 16, 224 × 224, AMP |
| Loss | CE + FocalTversky(0.3, 0.7, 1.33) + 0.5 · Sobel boundary |
| Augmentation | The `protocol_v2.data.get_transforms` list |
| Selection metric | Validation `img_dice_lesion` |
| Evaluation | Native-resolution per-image metrics |

**[R] Changes for v3,** applied to every arm, including the re-run existing arms:
1. Deterministic training and seeded augmentation (see `DETERMINISTIC_TRAINING_PLAN.md`).
2. The stricter BUSI split (see `DUPLICATE_GROUPING_AND_SPLIT_PLAN.md`).
3. **A training budget for the supervisor to decide.** In v2.1, 5 of 25 runs hit the 50-epoch cap, and two peaked at epoch 48; this is validation evidence only. The recommendation is max 100 epochs, patience 15, T_max 100 for every arm, which matters most for the scratch arms. Keeping 50 / 10 preserves comparability with v2.1 but risks under-training the scratch arms.
4. **No per-arm tuning.** One shared recipe is a deliberate choice: it isolates architecture. It may not be optimal for any single architecture, and that is a stated limitation.

---

## 5. Required implementation changes (proposed, not made)

**[R]** Protocol v2.1 stays frozen. All new code goes into a new package and leaves `protocol_v2/` and the existing model files byte-identical. Tag `protocol-v2.1` at `a79ef0e` first.

| File | Change |
|---|---|
| `models/decoder_matched.py` (new) | `ResNet50SingleScale`, `SwinSkipUNet`, and optionally `ConvNeXtSingleScale` / `ConvNeXtSkipUNet`. Import `DecoderBlock` from `models/resnet50_unet.py`. Copy the Swin head recipe into a small `single_scale_head(cin, num_classes)` builder, so `models/swin.py` is not edited. Keep the attribute name `backbone` in `SwinSkipUNet` so that `replace_swin_ffn_with_standard_moe` still works if ever needed |
| `protocol_v3/models.py` (new) | Factory: v2 architectures plus `resnet50_single_scale`, `swin_skip_unet`, `swin_vanilla_scratch`, `swin_skip_unet_scratch`, `resnet50_single_scale_scratch`, `resnet50_unet_scratch` (and optionally `convnext_t_*`) |
| `protocol_v3/train.py` (new) | Copy of the v2 trainer plus: the deterministic setup; augmentation reseeding per worker and epoch; deterministic loss and interpolation where required; peak GPU memory (`torch.cuda.max_memory_allocated`) and per-step loss trace in `run_metadata.json`; a `--no_test_eval` flag for the reproducibility test |
| `configs/protocol_v3/*.yaml` (new) | One file per arm, sharing `base.yaml` |
| `notebooks/Protocol_v3_Kaggle_T4.ipynb` (new) | Stage 0–3 cells (see `PROTOCOL_V3_RESEARCH_PLAN.md`) |

### Unit tests (CPU unless marked GPU)

1. **Shapes:** a 224 × 224 input gives B × 2 × 224 × 224 for batch sizes 1 and 2, for A and B.
2. **Exact parameter counts** at `num_classes=2`: A = 28,227,906; B = 31,630,748. Also assert the encoder and decoder split.
3. **Head identity:** A's head is layer-for-layer the Swin head recipe except for `in_channels`.
4. **Swin bottleneck equivalence:** B's s4 equals `SwinModel(...).last_hidden_state` reshaped to 7 × 7, with maximum absolute difference 0.
5. **Pretrained loading** (integration test; needs network on Kaggle): after `build_model`, the encoder `state_dict` equals the source checkpoint. That is torchvision IMAGENET1K_V1 for A and the HF Swin-T checkpoint for B, compared tensor by tensor.
6. **Every parameter receives a gradient:** after one backward pass, no `requires_grad` parameter has `grad is None`. This catches unused layers, such as B's s1–s3 LayerNorms.
7. **Factory registration and errors:** every new arch name builds; `num_classes != 2` raises; unknown names raise.
8. **MoE compatibility** (only if Swin-MoE is kept): `replace_swin_ffn_with_standard_moe(SwinSkipUNet)` replaces 12 blocks.
9. **Deterministic replacements:** see `DETERMINISTIC_TRAINING_PLAN.md`. Forward and gradient equality against `F.interpolate` and `nn.CrossEntropyLoss` within 1e-5.
10. **GPU smoke** (marked GPU): two identical 1-epoch runs give identical `state_dict` SHA-256.

---

## 6. Optional strictly matched extension: ConvNeXt-T

**[V]** torchvision `convnext_tiny` has stages of 96 / 192 / 384 / 768 channels at strides 4 / 8 / 16 / 32, exactly Swin-T's widths and strides. Prototype counts:

| Arm | Total | Encoder | Decoder / head |
|---|---|---|---|
| A′ ConvNeXt-T + single-scale head | 29,589,346 | 27,818,592 | 1,770,754, **identical to Swin's head** |
| B′ ConvNeXt-T + skip decoder | 31,928,642 | 27,818,592 | 4,110,050, **identical to B's decoder** |

**[R] This removes three asymmetries of the ResNet-50 pair:** head width, skip widths and the stride-2 skip.

The ImageNet-1k top-1 figures below are model-card values, not re-measured here; check them before citing:

| Encoder | ImageNet-1k top-1 |
|---|---|
| ConvNeXt-T IMAGENET1K_V1 | about 82.5 |
| Swin-T | about 81.2 |
| ResNet-50 IMAGENET1K_V1 | about 76.1 |

So ConvNeXt-T also matches Swin-T's pretraining strength more closely than ResNet-50 does. Pinto et al. (ECCV 2022) report that ConvNeXt can be as robust as current transformers.

**[R]** Run this pair if compute allows, as Tier 4 in the master plan. It costs 30 runs.

---

## 7. Pretraining factor (links to Task 4 objective 3)

**[R] Minimal set (Tier 2):** each existing pretrained diagonal cell, run from random initialisation.
- `swin_vanilla_scratch`;
- `resnet50_unet_scratch`, whose config already exists as `configs/protocol_v2/resnet50_unet_scratch.yaml`.

**[R] Full 2 × 2 × 2:** also run A and B from scratch, adding 30 runs.

**[H] Swin trained from scratch on about 540 images is expected to do poorly.** This is a common expectation for ViT-style models on small data. If it holds, the pretraining factor will be large for Swin and will interact with the encoder factor. The plan treats this as a measured outcome, not an assumption.

---

## 8. Expected GPU memory (estimates; to be measured)

**[V] Saved activation tensors.** These were measured on the CPU in fp32: one training-mode forward at batch 4, scaled ×4 to batch 16. This captures what autograd keeps for backward. It is a proxy, not a GPU measurement.

| Model | Params | Saved activations, fp32, batch 16 | Ran on T4, batch 16 + AMP in v2.1? |
|---|---|---|---|
| Swin-MoE | 81.1M | 5.55 GB | yes |
| Attention U-Net | 31.4M | 5.29 GB | yes |
| U-Net | 31.0M | 4.38 GB | yes |
| B (Swin skip) / B′ | 31.6M / 31.9M | 2.68 / 2.69 GB | new |
| ResNet-50 U-Net | 32.5M | 2.47 GB | yes |
| A′ ConvNeXt single-scale | 29.6M | 2.07 GB | new |
| Swin | 29.3M | 2.03 GB | yes |
| A (ResNet-50 single-scale) | 28.2M | 1.70 GB | new |

**[V] All 25 v2.1 runs completed on a 16 GB T4 at batch 16 with AMP.** That includes Attention U-Net and Swin-MoE, whose activation proxies are about twice those of A and B.

**[H] A and B should therefore fit at batch 16 with AMP.** Parameters + gradients + AdamW states take about 16 bytes per parameter: about 0.45 GB for A and about 0.51 GB for B.

**[R] Deterministic mode may change memory and speed.** Record peak memory (`torch.cuda.max_memory_allocated`) in the Stage-1 smoke run and treat it as the measured value. Do not reduce the batch size unless an arm runs out of memory; if one does, apply the same batch size to all arms.

---

## 9. How results will be read (pre-specified, outcome-neutral)

The primary contrasts and their statistics are defined in `PROTOCOL_V3_RESEARCH_PLAN.md` §6. Endpoint: BUS-BRA lesion Dice. Smallest effect of interest (SESOI): 3 pp.

| Pattern on BUS-BRA | Reading |
|---|---|
| Decoder main effect (SS − MS) ≥ SESOI; encoder main effect within ±SESOI | The v2.1 "transformer" advantage is better described as a single-scale-head advantage |
| Encoder main effect (Swin − ResNet) ≥ SESOI; decoder effect within ±SESOI | Encoder explanation better supported |
| Both effects present, or a clear interaction | Both factors matter; report the cell means and do not attribute the effect to one factor |
| Contrasts inconclusive (CIs include both 0 and ±SESOI) | The design could not separate the factors at this sample size; say so |

Any of these readings is reportable. None is assumed in advance.

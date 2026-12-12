# SAM-family model availability and feasibility (Stage 2)

Date: 2026-12-12. Every entry below was checked against the official repository files or papers, which were fetched during this work (list in §7). Anything not confirmed is marked **unverified**. No checkpoint, API or number was inferred from memory. Runtime and memory figures marked *estimate* are only planning numbers: the Kaggle pilot measures the real values (`feasibility_pilot.csv`), and only measured values may be reported.

**Naming guard.** *SAM 3 / SAM 3.1* are Meta's models (`facebookresearch/sam3`, arXiv 2511.16719). *MedSAM* (`bowang-lab/MedSAM`, Nat. Commun. 2024) is a SAM ViT-B fine-tuned on medical images. *MedSAM2* (arXiv 2504.03600) and *MedSAM-3* (arXiv 2511.19046) are separate academic works. None of them is a Meta "SAM 3" checkpoint, and none is used as a stand-in for one.

## 1. SAM (Segment Anything, v1)

| Field | Value |
|---|---|
| Version | SAM v1, Kirillov et al., ICCV 2023, arXiv 2304.02643 |
| Repository | github.com/facebookresearch/segment-anything (`pip install git+…`) |
| Checkpoints (official README) | `sam_vit_b_01ec64.pth`, `sam_vit_l_0b3195.pth`, `sam_vit_h_4b8939.pth` at `https://dl.fbaipublicfiles.com/segment_anything/` |
| Architecture | ViT-B / ViT-L / ViT-H image encoder (1024×1024 input, 64×64×256 embedding) + prompt encoder + light mask decoder. The parameter counts are not given in the README, so the notebook records checkpoint sizes. |
| Prompts | points (XY, original pixels), **box (XYXY, original pixels)**, low-res mask. `SamAutomaticMaskGenerator` (32×32 point grid; defaults `pred_iou_thresh = 0.88`, `stability_score_thresh = 0.95`, "chosen for ViT-H") |
| Input | HWC uint8 RGB. The predictor resizes the longest side to 1024 and normalises internally. Grayscale ultrasound is replicated to three channels. |
| Licence | Apache-2.0 (code and weights) |
| Fine-tuning | No official fine-tuning script (the decoder is easy to fine-tune with custom code) |
| T4 requirement (*estimate*) | ViT-H in fp32 fits in 16 GB. The image embedding is the cost: about 0.5–1 s per image for ViT-H. AMG decodes about 1,024 prompts per image: several seconds per image. |
| Feasibility | **Feasible** (zero-shot: Exp 1, 2, 3) |
| Status | Code ready (`models.py::SAMv1`). Not yet run on GPU. |

## 2. MedSAM

| Field | Value |
|---|---|
| Version | MedSAM, Ma et al., *Nature Communications* 15:654 (2024). The paper page redirected to a login, so the paper text is **unverified**. The repository was read. |
| Repository | github.com/bowang-lab/MedSAM (licence Apache-2.0, verified earlier in this project) |
| Checkpoint | `medsam_vit_b.pth`, distributed **only via a Google Drive folder** linked in the README. There is no direct URL and no Hugging Face mirror in the README. The user must download it and attach it as a private Kaggle dataset. The notebook records its sha256. |
| Architecture | SAM ViT-B, all weights fine-tuned on about 1.57 M medical image–mask pairs (paper claim, unverified here) |
| Prompts | **Box only** (`MedSAM_Inference.py --box`) |
| Preprocessing (reproduced exactly from `MedSAM_Inference.py`) | grayscale → 3 channels. `skimage.transform.resize` to 1024×1024 (order 3, anti-aliased, uint8). **Per-image min–max to [0, 1], with no mean/std**. Box scaled by 1024/W, 1024/H. `multimask_output = False`. Sigmoid on 256×256 logits, bilinear upsampling to H×W, threshold 0.5. |
| Automatic mode | **None.** Exp 2 is marked *unsupported*: no whole-image-box workaround is reported as "automatic". |
| Licence | Apache-2.0. Note that MedSAM's training data include public datasets, possibly ultrasound sets overlapping BUSI. The repository does not list them per image, so **possible contamination is unverified** and is reported as a limitation. |
| T4 requirement (*estimate*) | ViT-B, about 0.2–0.4 s per image embedding. Trivial memory use. |
| Feasibility | **Feasible**, subject to the user downloading the checkpoint |
| Status | Code ready (`models.py::MedSAM`). Not yet run. |

## 3. SAM 2.1

| Field | Value |
|---|---|
| Version | SAM 2 (Ravi et al., arXiv 2408.00714); SAM 2.1 checkpoints dated 2024-09-28 |
| Repository | github.com/facebookresearch/sam2. Requires Python ≥ 3.10, torch ≥ 2.5.1. `SAM2_BUILD_CUDA=0` skips the optional CUDA extension, which only removes small-hole post-processing. |
| Checkpoints | `sam2.1_hiera_{tiny,small,base_plus,large}.pt` at `https://dl.fbaipublicfiles.com/segment_anything_2/092824/`. Configs are `configs/sam2.1/sam2.1_hiera_{t,s,b+,l}.yaml`. |
| Architecture | Hiera image encoder + memory attention (video) + SAM-style decoder. Size 38.9 M / 46 M / 80.8 M / 224.4 M parameters (README table). |
| Prompts | points, **box (XYXY, original pixels**: `normalize_coords=True` divides by the original size internally, verified in `sam2/utils/transforms.py`), mask. `SAM2AutomaticMaskGenerator` (defaults: 32 points per side, `pred_iou_thresh = 0.8`, `stability_score_thresh = 0.95`) |
| Input | HWC uint8 RGB or PIL. The model resolution is 1024. |
| Licence | Apache-2.0 (code and checkpoints) |
| Fine-tuning | Official training code available |
| T4 requirement (*estimate*) | The README examples use bf16 autocast, **which the T4 (sm_75) lacks**. We run fp32 without autocast. Large is about 0.3–0.6 s per image embedding. |
| Feasibility | **Feasible** (all four sizes) |
| Status | Code ready (`models.py::SAM2`). Not yet run. |

## 4. SAM 3 and SAM 3.1

| Field | Value |
|---|---|
| Version | SAM 3 (Carion et al., arXiv 2511.16719, 20 Nov 2025). SAM 3.1 "Object Multiplex" released 27 Mar 2026. |
| Repository | github.com/facebookresearch/sam3. Requires Python ≥ 3.12, PyTorch ≥ 2.7, CUDA ≥ 12.6. The Kaggle image (Python 3.12, torch 2.10 + cu128) meets this on paper, **to be confirmed by the pilot**. |
| Checkpoints | Hugging Face `facebook/sam3` (`sam3.pt`, `config.json`), downloaded automatically by `build_sam3_image_model()`. **Gated**: each user must request access and authenticate. `facebook/sam3.1` holds the 3.1 weights. |
| SAM 3.1 image API | **None found.** In `model_builder.py`, SAM 3.1 entry points are video-only (`build_sam3_multiplex_video_model`, `build_sam3_predictor(version="sam3.1")`). `build_sam3_image_model` always loads `sam3.pt`. Hence **SAM 3.1 is not evaluated** on single images. Treating a video tracker as an image model, or relabelling SAM 3 as 3.1, would be wrong. |
| Architecture | 848 M parameters (paper). Detector + tracker sharing a perception encoder. Input 1008×1008 (`Sam3Processor(resolution=1008)`), normalisation mean 0.5 / std 0.5. |
| Prompts | **Text (noun phrase)**, image exemplars, **box** (`add_geometric_prompt(box=[cx, cy, w, h] normalised to [0, 1], label=True)`; the text is then set internally to `"visual"`), points (interactive mode). Output: `masks` [N,1,H,W] bool, `boxes` [N,4] xyxy pixels, `scores` [N] (detection × presence). The default confidence threshold is 0.5. |
| Automatic mode | Text prompting is the automatic mode (no ground truth used). AMG-style grids are not part of the image API. |
| Licence | "SAM License" (19 Nov 2025): royalty-free and not research-only, but it bans reverse engineering and ITAR/military use and requires acknowledgement. **Not Apache.** |
| Fine-tuning | Supported per the repository |
| T4 requirement (*estimate*) | 848 M parameters in fp32 is about 3.4 GB of weights, which fits in 16 GB. The code has no autocast. TF32 is enabled only on sm ≥ 8, so the T4 runs plain fp32. Whether every kernel (e.g. optional flash-attention) works on sm_75 is **unverified**, which is the main feasibility risk. Estimated 1–3 s per image. |
| Feasibility | **Conditionally feasible**: needs (a) HF access granted to the user, (b) the pilot passing on the T4 |
| Status | Code ready (`models.py::SAM3`). **Access not assumed.** The notebook reports SAM 3 as NOT RUN if the `HF_TOKEN` secret is absent. |

## 5. Not evaluated (and why)

| Model | Reason |
|---|---|
| SAM 3.1 (image) | No image API in the official repository (§4) |
| MedSAM2 | Its focus is 3D/video. Out of scope for this first pass and listed in `SAM_NEXT_STEPS.md`. |
| MedSAM-3, SAMUS, other ultrasound SAMs | Not official SAM releases. SAMUS was trained on US30K, **which contains BUSI** (7:1:2 split), so it is contaminated for BUSI. Their checkpoint availability was not verified. Literature context only. |

## 6. Kaggle T4 budget for the full matrix (*estimates, pilot replaces them*)

Image counts: BUSI 780, BUS-BRA 1,875, so 2,655 images per condition. The image embedding is computed once per image per run. Oracle margins and multiple boxes reuse it.

| Run group | Estimated GPU time |
|---|---|
| Exp 1 oracle: 9 model configurations × 2,655 images | about 2–4 h in total |
| Exp 2 automatic: SAM ×3 and SAM 2.1 ×4 with AMG (about 1,024 prompts per image) | the dominant cost, about 6–12 h. Can be split across sessions (the notebook resumes). |
| Exp 2 SAM 3 text: 3 prompts | about 1–2 h |
| Exp 3 predicted box: BUSI 1 generator + BUS-BRA 5 generators per image | about 2–3 h for all models |
| Box generator (v2.1 Swin inference, 5 folds) | about 10 min |

Storage: the masks are PNGs at native size, roughly 2–5 kB each × 2,655 × variants, so a few hundred MB per full matrix. The notebook measures this. Kaggle allows 12 h per session and the notebook stops launching runs at `TIME_BUDGET_H = 11` and resumes from `RESUME_FROM`. The likely total is **2–3 Kaggle sessions**.

## 7. Sources read (official)

- segment-anything: `README.md`, `segment_anything/predictor.py`, `segment_anything/automatic_mask_generator.py`
- MedSAM: `README.md`, `MedSAM_Inference.py`
- sam2: `README.md`, `INSTALL.md`, `sam2/sam2_image_predictor.py`, `sam2/automatic_mask_generator.py`, `sam2/utils/transforms.py`
- sam3: `README.md`, `sam3/model_builder.py`, `sam3/model/sam3_image_processor.py`; licence text and paper metadata (earlier in this project)
- Not reachable: the MedSAM Nature page (login redirect)

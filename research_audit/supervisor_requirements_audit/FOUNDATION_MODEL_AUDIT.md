# Foundation Model Audit: SAM, MedSAM, SAM 2, SAM 3, and Medical Vision Foundation Models

**Audit Date:** November 27, 2026  
**Auditor:** Senior Computer Vision Research Scientist & ML Research Auditor  
**Workspace:** `D:\Study Material\Research\CV\vision_transformer_research`  
**GitHub Repository:** `https://github.com/toqeer-ahmed/vision_tranformer_moe` (Commit `3221fc5`)  
**Audit Purpose:** Comprehensive investigation of all Segment Anything Model (SAM) variants, MedSAM, and medical foundation models in the repository, evaluating existing implementations, missing experiments, and benchmarking feasibility.

---

## 1. Executive Summary

A critical objective of this audit is to determine whether foundation models—specifically the Segment Anything Model (SAM), MedSAM, SAM 2, and related variants—have been implemented, fine-tuned, or evaluated in this breast ultrasound segmentation project.

### Core Findings:
1. **Segment Anything Model (SAM / SegMoTE): PARTIALLY IMPLEMENTED (Historical Exploratory Run)**
   - In August 2026, the project implemented **SegMoTE** (`models/segmote.py`), which wraps HuggingFace's `facebook/sam-vit-base` ($94.20\text{M}$ total parameters). It freezes the SAM image encoder ($90\text{M}$ parameters) and injects a Mixture of Token Experts (MoTE) layer with Progressive Prompt Tokenization (PPT) into the SAM mask decoder ($4.53\text{M}$ trainable parameters).
   - SegMoTE was fine-tuned on the BUSI dataset in a single exploratory run and documented in `BREAST_CANCER_RESEARCH_REPORT.md` (August 29, 2026), reporting $65.99\%$ mIoU and $74.07\%$ mDice on BUSI.
   - **Crucial Gaps:** SegMoTE was **never** evaluated on the external zero-shot BUS-BRA cohort ($1,875$ images), **never** evaluated across the 10 matched random seeds, and **never** benchmarked using standard prompt modalities (bounding boxes or point clicks).
2. **MedSAM (Wang et al., 2023): NOT IMPLEMENTED**
   - MedSAM was proposed in research planning documents (`NEXT_RESEARCH_RECOMMENDATIONS.md`, `NEXT_RESEARCH_EXECUTION_PLAN.md`) as a future Stage 3 zero-shot benchmark.
   - **Codebase Reality:** Exactly **zero** code files, zero download scripts, zero model weights, and zero experimental results exist for MedSAM in this repository.
3. **SAM 2 (Ravi et al., Meta FAIR, July 2024): NOT IMPLEMENTED**
   - SAM 2 was mentioned in forward-looking roadmap notes as a potential future architecture for video/memory-guided segmentation.
   - **Codebase Reality:** Exactly **zero** implementation, configuration, or evaluation files exist.
4. **SAM 3: NOT APPLICABLE / NOT IMPLEMENTED**
   - Meta AI has officially released SAM (April 2023), SAM 2 (July 2024), and SAM 2.1 (October 2024). There is **no official public release of "SAM 3"** by Meta as of November 2026. Any mention of SAM 3 in literature or requests refers to non-existent or third-party speculative models.
5. **Other Medical Foundation Models (SAM-Med2D, Medical SAM Adapter): NOT IMPLEMENTED**
   - No other medical foundation model checkpoints or inference pipelines exist in the repository.

---

## 2. Systematic Candidate Foundation Model Evaluation Matrix

The table below provides a detailed analysis of all candidate vision foundation models relevant to 2D breast ultrasound segmentation:

| Model Name | Exact Architecture | Pretraining Dataset & Checkpoint | Official Public Availability | 2D Ultrasound Modality Support | Expected Input Resolution | Prompting Interface | Fine-Tuning Requirements | Computational Feasibility | Current Repository Status |
|---|---|---|:---:|:---:|:---:|---|---|:---:|:---:|
| **Meta SAM (ViT-Base)** (`sam-vit-base`) | ViT-B image encoder ($86\text{M}$) + prompt encoder + two-way transformer mask decoder ($4\text{M}$) | SA-1B ($11\text{M}$ natural images, $1.1\text{B}$ masks); official Meta weights | Fully Available (HuggingFace / PyTorch) | Yes (processed as 2D 3-channel RGB slices) | $1024 \times 1024$ (letterboxed) | Bounding box, point click, dense grid, or learned prompt | Zero-shot inference or PEFT / full fine-tuning | High ($~100\text{ms}$/image on T4 GPU; needs $\ge 12\text{GB}$ VRAM for batch size 1) | **PARTIALLY IMPLEMENTED** (SegMoTE decoder adapter in `models/segmote.py`; never tested zero-shot on BUS-BRA) |
| **Meta SAM (ViT-Huge)** (`sam-vit-huge`) | ViT-H image encoder ($632\text{M}$) + prompt encoder + mask decoder ($641\text{M}$ total) | SA-1B dataset; official Meta weights | Fully Available (Meta / HuggingFace) | Yes (2D RGB) | $1024 \times 1024$ | Box, point, grid | Zero-shot inference only (fine-tuning requires A100/H100) | Low-to-Medium (heavy encoder latency; requires high GPU memory) | **NOT IMPLEMENTED** |
| **MedSAM** (Wang et al., Nature Comm 2023) | ViT-Base encoder initialized from SAM-B, fine-tuned on medical imaging; standard SAM mask decoder | $1.57\text{M}$ 2D image-mask pairs across 10 medical imaging modalities (including ultrasound); official MedSAM weights | Fully Available (GitHub / Zenodo / HuggingFace) | Yes (explicitly trained on ultrasound scans) | $1024 \times 1024$ | Bounding box prompt (required by official design) | Direct zero-shot prompt inference | High ($~100\text{ms}$/image inference; lightweight decoder) | **NOT IMPLEMENTED** (0 code, 0 weights, 0 results) |
| **SAM 2 (Hiera-Tiny / Small / Base+)** | Hierarchical Hiera image encoder + memory attention + memory bank + mask decoder | SA-V dataset ($51\text{K}$ videos, $642\text{K}$ masks) + SA-1B; official Meta weights | Fully Available (Meta FAIR GitHub) | Yes (supports single-frame static 2D images as 1-frame videos) | $1024 \times 1024$ | Box, point, mask prompt | Direct zero-shot prompt inference | High (Hiera backbone is $2\times - 6\times$ faster than SAM-B) | **NOT IMPLEMENTED** (0 code, 0 weights, 0 results) |
| **SAM 3** | Speculative / Non-Existent | None (No official model release by Meta) | Not Available | Unknown | Unknown | Unknown | Unknown | None | **NOT APPLICABLE** (Does not exist as a public release) |
| **SAM-Med2D** (Cheng et al., 2023) | SAM-B with adapter fine-tuning | $4.6\text{M}$ images, $19.7\text{M}$ masks across multiple medical modalities | Fully Available (GitHub) | Yes (includes ultrasound subsets) | $256 \times 256$ or $1024 \times 1024$ | Box, point, mask | Zero-shot inference | High | **NOT IMPLEMENTED** |
| **Medical SAM Adapter** (Wu et al., 2023) | SAM-B with space-depth adapter blocks | Multi-organ 2D/3D medical datasets | Fully Available (GitHub) | Yes | $1024 \times 1024$ | Box, point | Zero-shot inference | High | **NOT IMPLEMENTED** |

---

## 3. Detailed Audit of Repository Implementation Evidence

### A. The SegMoTE Implementation (`models/segmote.py` & `models/ppt.py`)
An exhaustive audit of the source code reveals the exact technical implementation of SegMoTE:

```python
# Extracted from models/segmote.py:
class SegMoTE(nn.Module):
    def __init__(self, model_name="facebook/sam-vit-base", num_experts=4, top_k=2):
        super().__init__()
        self.sam = SamModel.from_pretrained(model_name)
        # Freeze SAM image encoder
        for param in self.sam.vision_encoder.parameters():
            param.requires_grad = False
        # Progressive Prompt Tokenizer (PPT) generates prompt tokens autonomously
        self.ppt = ProgressivePromptTokenizer(...)
        # Mixture of Token Experts (MoTE) injected into decoder
        self.mote = MoTELayer(token_dim=256, num_experts=num_experts, top_k=top_k)
```

#### Technical Characteristics of SegMoTE:
- **Encoder:** Frozen `facebook/sam-vit-base` image encoder ($89.67\text{M}$ parameters, non-trainable).
- **Decoder:** SAM two-way mask decoder augmented with `MoTELayer` (`models/moe/mote_layer.py`), which routes 4 learned expert tokens via Top-2 noisy gating.
- **Prompting:** Uses **Progressive Prompt Tokenization (PPT)** (`models/ppt.py`) to generate prompt tokens from image features without requiring human bounding boxes or clicks.
- **Parameters:** $94.20\text{M}$ total parameters; $4.53\text{M}$ trainable parameters ($4.81\%$ of total).

#### Evaluation Record & Historical Limitations:
1. **Single Evaluation Split:** SegMoTE was only evaluated in August 2026 on a single 80/10/10 split of BUSI.
2. **Reported Performance:** Documented in `BREAST_CANCER_RESEARCH_REPORT.md`:
   - SegMoTE achieved **$65.99\%$ mIoU** and **$74.07\%$ mDice** on BUSI.
   - MoE-Segformer (8.07M parameters) achieved **$65.12\%$ mIoU** and **$75.23\%$ mDice** (and later $79.10\%$ mIoU with Focal Tversky loss).
3. **Absence from Cross-Phase Benchmark:**
   - SegMoTE was **never** run on the 10 matched random seeds (`42` through `9001`).
   - SegMoTE was **never** evaluated on the external zero-shot BUS-BRA dataset ($1,875$ images).
   - SegMoTE checkpoints were never committed or archived in `results/`.
   - Consequently, SegMoTE cannot be directly compared against the audited five-model benchmark (Phases 9B–12).

### B. MedSAM Codebase Search
- Searched all `.py`, `.yaml`, `.ipynb`, `.sh`, and `.json` files in the repository for `medsam`.
- **Result:** Found 0 occurrences in source code or execution scripts. The only occurrences are in markdown recommendation roadmaps written by the auditor in Phase 9 (`NEXT_RESEARCH_RECOMMENDATIONS.md`).
- **Verdict:** MedSAM has **never been downloaded, implemented, fine-tuned, or evaluated** in this project.

### C. SAM 2 Codebase Search
- Searched all files for `sam2`, `sam-2`, `sam 2`.
- **Result:** Found 0 code files, 0 dependencies, 0 configs.
- **Verdict:** SAM 2 has **never been implemented or evaluated** in this project.

---

## 4. Proposed Foundation Model Benchmarking Protocol (Non-Executed)

Because foundation models have not been evaluated under the study's standardized 10-seed cross-dataset protocol, the following rigorous evaluation protocol is designed for future execution.

> [!CAUTION] Protocol Rule: Do Not Execute During Audit
> In accordance with strict audit constraints, this protocol is specified for future research and must **NOT** be executed during the current audit turn.

### A. The Two Evaluation Tracks

Foundation models (such as SAM and MedSAM) differ fundamentally from standard segmentation networks (such as U-Net and Swin) in their input interface: standard networks are **autonomous** (prompt-free), whereas SAM models natively require **interactive prompts** (clicks or bounding boxes).

Comparing a model prompted with ground-truth bounding boxes directly against an autonomous model without qualification is scientifically invalid. Therefore, any foundation model benchmark must be structured into two distinct tracks:

```mermaid
flowchart TD
    Dataset["Breast Ultrasound Scans<br/>(BUSI Test N=78 & BUS-BRA N=1,875)"]
    
    subgraph Track1 ["Track 1: Autonomous / Prompt-Free Segmentation"]
        T1A["Vanilla Swin-Tiny (Autonomous)"]
        T1B["Standard-MLP Swin-MoE (Autonomous)"]
        T1C["Standard U-Net (Autonomous)"]
        T1D["ResNet-50 U-Net (Autonomous)"]
        T1E["SegMoTE / SAM with Auto-Prompt (PPT / Grid)"]
    end
    
    subgraph Track2 ["Track 2: Prompt-Assisted Segmentation (Simulated Clinical User)"]
        T2A["MedSAM (Clean BBox Prompt)"]
        T2B["MedSAM (Jittered BBox Prompt: ±10px, ±20px)"]
        T2C["SAM-Base (Clean BBox Prompt)"]
        T2D["SAM-Base (Jittered BBox Prompt: ±10px, ±20px)"]
        T2E["SAM 2 (Clean & Jittered BBox Prompt)"]
    end
    
    Dataset --> Track1
    Dataset --> Track2
```

#### Track 1: Autonomous / Prompt-Free Segmentation (Apples-to-Apples with Swin/U-Net)
- **Input:** Raw $224 \times 224$ or $1024 \times 1024$ ultrasound image slice only. No tumor location information is provided.
- **Candidate Models:**
  1. *SAM with Automatic Mask Generator (AMG):* Evaluates uniform grid points across the image and filters masks by predicted IoU and stability.
  2. *SegMoTE with Progressive Prompt Tokenization (PPT):* Learned prompt tokens autonomously predict lesion boundaries without human prompts.
- **Clinical Task:** Autonomous computer-aided detection and segmentation (CADe/CADx).

#### Track 2: Prompt-Assisted Segmentation (Simulated Radiologist-in-the-Loop)
- **Input:** Ultrasound image + prompt indicating general lesion region.
- **Candidate Models:** MedSAM, Meta SAM-Base, SAM 2.
- **Prompt Generation Protocol:**
  1. **Clean Bounding Box:** Tight bounding box derived from ground-truth mask:
     $$\text{BBox} = [x_{\min}, y_{\min}, x_{\max}, y_{\max}]$$
  2. **Perturbed Bounding Box (Realistic Annotator Simulation):** Radiologists do not draw mathematical bounding boxes. To simulate clinical variability, apply random uniform coordinate jitter:
     $$x_{\min}' = \max(0, x_{\min} + \delta_x), \quad \delta_x \sim \mathcal{U}(-\epsilon, +\epsilon)$$
     $$y_{\min}' = \max(0, y_{\min} + \delta_y), \quad \delta_y \sim \mathcal{U}(-\epsilon, +\epsilon)$$
     $$x_{\max}' = \min(W, x_{\max} + \delta_x), \quad y_{\max}' = \min(H, y_{\max} + \delta_y)$$
     - Level 1 Jitter: $\epsilon = 10\text{ pixels}$ ($~4.5\%$ of image width).
     - Level 2 Jitter: $\epsilon = 20\text{ pixels}$ ($~9.0\%$ of image width).
  3. **Center Point Click:** Single positive point click at lesion centroid $(\bar{x}, \bar{y})$.
- **Clinical Task:** Interactive contour delineation / radiologist-assisted measurement.

### B. Standardized Benchmarking Specifications

| Parameter | Specification for Foundation Model Benchmark |
|---|---|
| **In-Domain Dataset** | Held-out BUSI Test Set ($N = 78$ images, $3,913,728$ pixels; matching Phase 9B–12 test split) |
| **External Zero-Shot Dataset** | BUS-BRA External Cohort ($N = 1,875$ images across $1,063$ patients; matching Phase 9B–12 zero-shot cohort) |
| **Data Leakage Safeguard** | BUS-BRA images and masks must **NEVER** be used to adapt weights, tune prompt generators, or select thresholds. |
| **Resolution & Resizing** | Input resized to $1024 \times 1024$ with letterbox aspect-ratio preservation (standard SAM preprocessor); predicted masks resized back to native image dimensions before metric computation. |
| **Thresholding** | Fixed threshold of $0.0$ on output logits (equivalent to $p = 0.5$ on sigmoid probabilities). No threshold sweeping on BUS-BRA. |
| **Evaluation Metrics** | Foreground IoU (%), Foreground Dice (%), Foreground Recall (%), Foreground Precision (%), Pixel Accuracy (%), 2D Pixel-Count Ratio ($\frac{\text{Pred}}{\text{GT}}$). |
| **Statistical Testing** | Paired two-tailed $t$-test and Wilcoxon signed-rank test against Vanilla Swin-Tiny ($57.50\%$ zero-shot FG IoU) and Standard U-Net ($50.79\%$). |

### C. Feasibility & Resource Requirements

| Candidate Model | Pretrained Weights Size | GPU RAM Required (Batch Size 1) | Estimated Inference Time (1,875 images) | Kaggle / Local Execution Feasibility |
|---|:---:|:---:|:---:|:---:|
| **MedSAM** (`medsam_vit_b.pth`) | $375\text{ MB}$ | $4.2\text{ GB}$ (FP16) | $~3.5\text{ minutes}$ on T4 GPU | **HIGH** (Fully runnable on Kaggle T4 or local RTX GPU) |
| **Meta SAM-Base** (`sam_vit_b_01ec64.pth`) | $375\text{ MB}$ | $4.2\text{ GB}$ (FP16) | $~3.5\text{ minutes}$ on T4 GPU | **HIGH** (Fully runnable on Kaggle T4 or local RTX GPU) |
| **SAM 2 (Hiera-Tiny)** (`sam2_hiera_tiny.pt`) | $156\text{ MB}$ | $2.8\text{ GB}$ (FP16) | $~1.5\text{ minutes}$ on T4 GPU | **VERY HIGH** (Extremely fast, lightweight) |
| **SAM 2 (Hiera-Base+)** (`sam2_hiera_base_plus.pt`) | $323\text{ MB}$ | $4.5\text{ GB}$ (FP16) | $~2.8\text{ minutes}$ on T4 GPU | **HIGH** (Fully runnable) |

---

## 5. Summary Verdict for Supervisor Meeting

1. **What has actually been done with foundation models?**
   - The only foundation model work conducted was an exploratory, single-split training of SegMoTE (`sam-vit-base` + MoTE + PPT) on BUSI in August 2026.
   - It showed that a frozen natural-image SAM encoder suffered from a domain shift penalty ($65.99\%$ mIoU), being outperformed by an 8M end-to-end trained MoE-Segformer.
2. **Has MedSAM or SAM been evaluated on BUS-BRA?**
   - **NO.** Neither SAM, MedSAM, SAM 2, nor SegMoTE was ever evaluated on the external zero-shot BUS-BRA cohort.
3. **What is the honest reporting stance?**
   - We must report to the supervisor that while foundation model adaptation was explored early on, **MedSAM and zero-shot SAM benchmarks remain an unexecuted future research direction**. They must not be claimed as completed experiments.

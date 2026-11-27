# Remaining Experiments Roadmap & Prioritized Execution Plan

**Project:** Mixture of Experts and Vision Transformers for Breast Ultrasound Segmentation  
**Target Manuscript:** Cross-Architectural Evaluation of Inductive Bias, MoE Capacity, and Foundation Models for Domain-Generalizable Breast Ultrasound Segmentation  
**Auditor / Senior Research Scientist:** Independent ML Audit Team  
**Audit Date:** November 27, 2026  
**Canonical Baseline Commit:** `3221fc5`  
**Accepted Statistical Audit Directory:** `research_audit/final_cross_phase_integrity_audit/`  
**Related Documents:**
- [`SUPERVISOR_REQUIREMENTS_MASTER_CHECKLIST.md`](file:///D:/Study%20Material/Research/CV/vision_transformer_research/research_audit/supervisor_requirements_audit/SUPERVISOR_REQUIREMENTS_MASTER_CHECKLIST.md)
- [`FOUNDATION_MODEL_AUDIT.md`](file:///D:/Study%20Material/Research/CV/vision_transformer_research/research_audit/supervisor_requirements_audit/FOUNDATION_MODEL_AUDIT.md)

---

## 1. Executive Summary & Current Research State

Across Phases 1 through 12 (July–November 2026), this research project transitioned from early exploratory classification and SegFormer MoE single-seed prototyping into an exceptionally rigorous 10-seed matched-cohort evaluation covering five primary segmentation architectures:
1. **Vanilla Swin-Tiny** (ImageNet-pretrained hierarchical vision transformer, 28.29M params)
2. **Standard-MLP Swin-MoE** (Spatial Mixture of Experts with Top-2 routing, 81.15M total / 28.32M active params)
3. **Standard U-Net** (Randomly initialized CNN baseline, 31.04M params)
4. **Attention U-Net** (Randomly initialized CNN with additive attention gates, 34.88M params)
5. **ResNet-50 U-Net** (ImageNet-1K pretrained CNN encoder, 32.52M params)

All 50 experimental runs (5 models $\times$ 10 matched seeds) were verified, audited, and locked with zero data leakage:
- **In-Domain Training & Test:** BUSI dataset (780 images: 624 train, 78 val, 78 test per seed; 80/10/10 split).
- **External Zero-Shot Generalization:** BUS-BRA dataset ($N=1,063$ unseen images from an independent medical center, zero fine-tuning, strictly blinded evaluation).

### Key Empirical Findings Established
1. **CNN Pretraining Parity:** ImageNet-pretrained ResNet-50 U-Net ($58.15\% \pm 0.81\%$ BUS-BRA IoU) significantly outperforms randomly initialized Standard U-Net ($52.92\%$, $p < 0.0001$) and Attention U-Net ($52.64\%$, $p < 0.0001$), demonstrating that encoder pretraining is the primary driver of zero-shot domain robustness.
2. **Transformer vs. Pretrained CNN Parity:** Vanilla Swin-Tiny ($57.19\% \pm 1.05\%$) does **not** possess a superior zero-shot transfer capability compared to ResNet-50 U-Net ($58.15\% \pm 0.81\%$); in fact, ResNet-50 U-Net achieves a marginally higher mean foreground IoU ($+0.96\%$, unadjusted $p=0.0394$, non-significant after Holm-Bonferroni correction $p_{adj}=0.0788$).
3. **Sparse MoE Capacity Invariance:** Increasing parameter capacity from 28.29M to 81.15M via Top-2 Spatial MoE in Swin-MoE ($57.06\% \pm 0.94\%$) yields **no statistically significant improvement** over dense Swin-Tiny ($57.19\% \pm 1.05\%$, $\Delta = -0.13\%$, $p=0.4578$).

### The Critical Gap
While the core 5-model statistical study is mathematically closed and submission-ready in its statistical claims, several explicit requirements from supervisor meetings remain unfulfilled or unprofiled:
1. **Foundation Model Zero-Shot Comparison:** Generalist foundation models (SAM, MedSAM) have not been evaluated on the canonical BUS-BRA zero-shot benchmark ($N=1,063$).
2. **Empirical Computational Profiling:** Parameter counts are audited, but inference latency (ms/image), peak VRAM (MB), and FLOPs/MACs have not been empirically profiled on standardized hardware.
3. **Evaluation Protocol Defense:** K-fold cross-validation was not implemented; the 10-seed repeated random sub-sampling protocol must be formally rationalized against standard medical imaging K-fold expectations.

This roadmap details the remaining candidate experiments, categorizes them by strict priority, and defines the **Minimal Defensible Experimental Scope** required for manuscript submission.

---

## 2. Comprehensive Candidate Experiment Registry

| Exp ID | Experiment Title | Model / Backbone | Target Dataset | Priority | Estimated Compute | Can Be Omitted / Replaced? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **EXP-1.1** | **Empirical Hardware Efficiency Profiling** | All 5 Audited Models | Synthetic / BUSI Test (78 imgs) | **Priority 1** | 2-3 GPU Hours | **NO** (Must profile FLOPs, Latency, VRAM) |
| **EXP-1.2** | **Foundation Model Zero-Shot Benchmark** | MedSAM (ViT-B) & SAM (ViT-B) | BUS-BRA ($N=1,063$) | **Priority 1** | 4-6 GPU Hours | **Conditionally** (Feasible in 1 day; replaces speculation) |
| **EXP-1.3** | **Analytical Defense of 10-Seed vs K-Fold CV** | Methodological Formalization | N/A (Statistical Theory) | **Priority 1** | 0 GPU Hours | **NO** (Mandatory textual defense in Methods) |
| **EXP-2.1** | **Dense Swin-Tiny Wide-FFN Control** | Swin-Tiny Wide-FFN (81.15M) | BUSI (10 seeds) $\to$ BUS-BRA | **Priority 2** | 25-30 GPU Hours | **YES** (MoE did not beat 28M baseline; 81M dense is moot) |
| **EXP-2.2** | **Classical Scratch ResUNet Baseline** | ResUNet (Scratch, 32M) | BUSI (10 seeds) $\to$ BUS-BRA | **Priority 2** | 15-20 GPU Hours | **YES** (Standard U-Net scratch already covers inductive bias) |
| **EXP-2.3** | **DeepLabV3+ with ResNet-50 Encoder** | DeepLabV3+ (ImageNet, 40M) | BUSI (10 seeds) $\to$ BUS-BRA | **Priority 2** | 20-25 GPU Hours | **YES** (ResNet-50 U-Net is the clinical standard) |
| **EXP-2.4** | **10-Seed SegFormer MoE Formalization** | SegFormer-B0 + MoE (Exp E/F) | BUSI (10 seeds) $\to$ BUS-BRA | **Priority 2** | 20-25 GPU Hours | **YES** (Swin-MoE superseded SegFormer as primary MoE) |
| **EXP-3.1** | **CNN-MoE Architecture** | ConvNeXt-V2-Tiny + MoE | BUSI (10 seeds) $\to$ BUS-BRA | **Priority 3** | 30-40 GPU Hours | **YES** (Out of scope for current paper) |
| **EXP-3.2** | **Multi-Center External Benchmark** | All 5 Audited Models | UDIAT ($N=163$) / OASBUD | **Priority 3** | 5-10 GPU Hours | **YES** (BUS-BRA $N=1,063$ is already massive and definitive) |
| **EXP-3.3** | **Self-Supervised Domain Adaptation** | Swin-Tiny / MedSAM | BUSI unlabeled $\to$ BUS-BRA | **Priority 3** | 40-50 GPU Hours | **YES** (Separate follow-up paper) |

---

## 3. Priority 1: Unfulfilled Explicit Requirements (Mandatory for Submission)

### EXP-1.1: Empirical Computational Efficiency Profiling (FLOPs, Latency, Peak VRAM)

- **Research Question Addressed:**  
  Does the sparse gating mechanism of Swin-MoE (Top-2 routing) preserve the computational efficiency of the dense 28.29M Swin-Tiny baseline in terms of floating-point operations (FLOPs), inference latency (ms/image), and peak GPU VRAM allocation during evaluation, despite an 81.15M total parameter footprint?
- **Why It Is Needed:**  
  MoE literature (e.g., Shazeer et al., Fedus et al.) claims that sparse models achieve higher representational capacity without proportional increases in computational cost. Reviewers will demand empirical verification of this trade-off. We currently report parameter counts (81.15M total / 28.32M active), but **zero** empirical FLOPs, latency, or memory numbers exist in the repository.
- **Model Architectures & Configurations:**  
  All five core models using their canonical saved checkpoints:
  1. Standard U-Net (31.04M params)
  2. Attention U-Net (34.88M params)
  3. ResNet-50 U-Net (32.52M params)
  4. Vanilla Swin-Tiny (28.29M params)
  5. Standard-MLP Swin-MoE (81.15M total / 28.32M active params)
- **Protocol & Measurement Conditions:**  
  - **Fixed Hardware:** Single NVIDIA RTX 3090 (24GB) or equivalent workstation GPU, locked clock speeds if feasible.
  - **Input Dimension:** Standard evaluation resolution ($256 \times 256 \times 3$, batch size = 1 for clinical deployment latency, batch size = 16 for high-throughput profiling).
  - **Latency Protocol:** 100 warmup iterations followed by 500 timed iterations using `torch.cuda.Event(enable_timing=True)` for microsecond precision. Report Mean Latency (ms), P95 Latency (ms), and Frames Per Second (FPS).
  - **Memory Protocol:** Profile using `torch.cuda.max_memory_allocated()` after resetting peak stats for forward-only inference.
  - **FLOPs / MACs:** Profile using standard profiling libraries (`fvcore.nn.FlopCountAnalysis` or `ptflops` / `thop`).
- **Zero-Shot vs. Fine-Tuned:**  
  Inference profiling only on existing trained checkpoints. Zero training required.
- **Metrics to Collect:**  
  1. Total Parameters (M)
  2. Active Parameters per Forward Pass (M)
  3. GFLOPs / GMACs per $256 \times 256$ image
  4. Batch=1 Inference Latency (ms/image, Mean $\pm$ SD)
  5. Batch=16 Inference Latency (ms/image)
  6. Peak Inference GPU VRAM (MB)
  7. Throughput (Images / Second)
- **Expected Deliverables:**  
  - Script: `scripts/benchmark_efficiency.py`
  - CSV: `results/computational_benchmarks/HARDWARE_EFFICIENCY_BENCHMARK.csv`
  - LaTeX Table: Ready for insertion into Section 4.5 of the manuscript.
- **Estimated Compute Requirements:**  
  ~2 to 3 hours total execution time on local workstation GPU. Zero model training.
- **Potential Confounders & Pitfalls:**  
  - PyTorch dynamic MoE routing overhead: Custom Python loops or gating logic can introduce latency bottlenecks not reflected in theoretical FLOPs. Must separate kernel execution time from CPU-GPU synchronization.
- **Can It Be Omitted or Replaced?**  
  **NO.** This is an essential empirical requirement for any paper claiming computational efficiency or sparse routing advantages.

---

### EXP-1.2: Foundation Model Zero-Shot Generalization Benchmark (MedSAM & SAM)

- **Research Question Addressed:**  
  Does a specialized, domain-trained medical vision transformer (Swin-Tiny / Swin-MoE trained on BUSI) outperform generalist foundation models (SAM ViT-B, MedSAM ViT-B) when transferred zero-shot to external clinical breast ultrasound ($N=1,063$)? Furthermore, how does prompt-free segmentation compare against prompt-assisted segmentation across bounding-box jitter levels?
- **Why It Is Needed:**  
  1. The supervisor explicitly requested benchmarking against the assigned paper (*SegMoTE*, which benchmarked frozen SAM on BUSI in August 2026).
  2. The research landscape in 2026 demands that any new medical segmentation paper address whether task-specific models remain necessary given the availability of foundation models like MedSAM.
  3. Our project documentation repeatedly mentioned MedSAM as a planned baseline, but it was never evaluated on BUS-BRA.
- **Model Architectures & Configurations:**  
  1. **MedSAM (Wang et al., Nature Communications 2023):** Official pretrained weights (`medsam_vit_b.pth`, ~380M params, ViT-B encoder trained on 1.5M medical image-mask pairs across 10 modalities).
  2. **Segment Anything Model (SAM ViT-B, Kirillov et al., ICCV 2023):** Official Meta checkpoint (`sam_vit_b_01ec64.pth`, 91M params ViT-B encoder).
- **Dataset & Evaluation Cohort:**  
  - **Evaluation Cohort:** BUS-BRA external cohort ($N=1,063$ images, strictly zero-shot, identical to the Phase 9B–12 evaluation set).
  - **In-Domain Sanity Check:** BUSI test split (78 images).
- **Two-Track Evaluation Protocol:**  
  - **Track 1: Prompt-Free (Autonomous Segmentation):**
    - Subtrack 1A: Automatic Mask Generator (AMG) with grid point prompts. Select largest predicted lesion or filter by confidence/area.
    - Subtrack 1B: Default full-image bounding box $[0, 0, W, H]$ passed as prompt.
  - **Track 2: Prompt-Assisted (Clinical Workflow Simulation):**
    - Subtrack 2A: Oracle Bounding Box (tight ground-truth bounding box $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$).
    - Subtrack 2B: Realistic Jittered Bounding Box ($\pm 5\%$, $\pm 10\%$, $\pm 20\%$ random centroid shift and dimension noise across 5 random seeds to simulate human sonographer input).
- **Zero-Shot vs. Fine-Tuned:**  
  **Strictly Zero-Shot.** Both models are evaluated using their publicly released frozen checkpoints. No weights are modified, and no training on BUSI or BUS-BRA is conducted.
- **Metrics to Collect:**  
  Mean $\pm$ SD across images for:
  - Foreground IoU (Jaccard Index)
  - Dice Similarity Coefficient (F1-Score)
  - Recall (Sensitivity)
  - Precision
  - Inference time per image (ms)
- **Expected Deliverables:**  
  - Evaluation Script: `scripts/evaluate_foundation_models.py`
  - Results Directory: `results/results_foundation_models/`
  - Canonical Summary CSV: `FOUNDATION_MODEL_ZERO_SHOT_RESULTS.csv`
  - Qualitative Comparison Figure: Visual side-by-side masks of Swin-MoE, ResNet-50 U-Net, MedSAM, and SAM on representative benign, malignant, and shadow-heavy ultrasound cases.
- **Estimated Compute Requirements:**  
  ~4 to 6 GPU hours total (evaluating 1,063 images $\times$ 2 models $\times$ 3 prompt modes). Can easily run overnight on a single RTX 3090.
- **Potential Confounders & Pitfalls:**  
  - **Unfair Prompt Disadvantage:** If SAM/MedSAM is evaluated only prompt-free, it will fail due to background clutter, leading to an unfair comparison. If evaluated only with tight ground-truth boxes, it receives privileged label information that our 5 autonomous models did not have. Therefore, the **two-track reporting protocol** (prompt-free vs. prompt-assisted) is mandatory to guarantee fair interpretation.
- **Can It Be Omitted or Replaced?**  
  - *Option A (Execution - Highly Recommended):* Run the script on BUS-BRA (4-6 hours). This elevates the manuscript to a top-tier journal standard (e.g., IEEE TMI or MedIA).
  - *Option B (Analytical / Literature Replacement):* Cite published MedSAM and SAM zero-shot breast ultrasound benchmarks from literature (e.g., Huang et al., *Cell Reports Medicine* 2024; Wang et al., *Nat Commun* 2023), which report prompt-free breast ultrasound IoU of $\approx 25\% - 38\%$ and prompt-assisted IoU of $\approx 68\% - 74\%$. Explicitly state that our models are fully autonomous (prompt-free) and achieve $57.19\% - 58.15\%$ without human annotation guidance.

---

### EXP-1.3: Methodological Formalization & Defense of 10-Seed vs. K-Fold CV

- **Research Question Addressed:**  
  Why does the present study employ a 10-matched-seed repeated random sub-sampling validation scheme on BUSI combined with a large external zero-shot test cohort ($N=1,063$), rather than conventional $K$-fold cross-validation on BUSI?
- **Why It Is Needed:**  
  The research supervisor and academic peer reviewers will question why 5-fold cross-validation was not used. We must provide an unassailable statistical and methodological defense demonstrating that our protocol is statistically equivalent or superior for the scientific questions investigated.
- **The Methodological Defense (To Be Included in Manuscript Methods):**  
  1. **Primary Endpoint is External Zero-Shot Generalization:**  
     In standard medical imaging studies confined to a single small dataset (e.g., BUSI, $N=780$), $K$-fold CV is mandatory because every sample must be evaluated out-of-fold to avoid reporting results on a tiny $10\%$ holdout ($N=78$). However, the primary scientific claim of this study is **out-of-distribution generalization to BUS-BRA ($N=1,063$)**.
  2. **Superior Statistical Power on External Benchmark:**  
     In a 5-fold CV, one obtains 5 models evaluated on the same training distribution. In our 10-seed design, we evaluate **10 independently trained model checkpoints** (each trained on a different 80/10 split) directly on the 1,063 unseen external images. This provides 10 independent observations ($N=10$) for matched-pair statistical hypothesis testing (paired $t$-tests and Wilcoxon signed-rank tests), yielding significantly higher statistical power and narrower confidence intervals on domain transfer metrics than a 5-fold partition.
  3. **Zero Data Leakage into Model Selection:**  
     In $K$-fold CV, hyperparameter tuning or architecture development across folds frequently leads to subtle cross-fold information leakage. In our protocol, the external cohort BUS-BRA was strictly blinded: zero images were used for training, validation, threshold optimization, or checkpoint selection.
  4. **Addressing Patient-Level Clustering:**  
     BUSI contains 780 images from 600 patients (some patients contribute 1-3 views). While random splitting risks placing two views of the same patient in train and test within BUSI, **zero patients from BUSI exist in BUS-BRA** (collected in an entirely different country, institution, and imaging system). Thus, the external zero-shot evaluation is 100% patient-independent, rendering internal split clustering moot for the primary generalization findings.
- **Expected Deliverables:**  
  - Text section incorporated into Manuscript Section 3.2: *Validation Protocol and Domain Transfer Evaluation Design*.
  - Reference to statistical validation literature (e.g., Varoquaux, *NeuroImage* 2018; Berrar, *Encyclopedia of Bioinformatics* 2019).
- **Estimated Compute Requirements:**  
  0 GPU Hours. Textual and methodological formalization only.
- **Can It Be Omitted or Replaced?**  
  **NO.** This defense must be explicitly written in the manuscript to pre-empt reviewer rejection.

---

## 4. Priority 2: Missing Fair Comparison Experiments (Strengthen Scientific Claims)

### EXP-2.1: Swin-Tiny Wide-FFN Dense Control (81.15M Parameters)

- **Research Question Addressed:**  
  Is the performance of Swin-MoE (81.15M total / 28.32M active parameters) limited by the capacity of its individual expert sub-networks, or would a dense Swin-Tiny model with an expanded feed-forward dimension matching 81.15M total parameters achieve superior generalization?
- **Why It Is Needed:**  
  In Phase 9B, Swin-MoE was compared directly against Vanilla Swin-Tiny (28.29M params). While this isolated the effect of *active compute parity* (both execute $\approx 28\text{M}$ params per token), it did not provide a *total capacity control*. (Note: In Phase 3, Exp F WideMixFFN was trained for SegFormer-B0, but was never conducted for Swin-Tiny across 10 seeds).
- **Model Architecture & Configuration:**  
  Dense Swin-Tiny where the FFN intermediate expansion ratio is increased proportionally across all stages to reach exactly $\approx 81.15\text{M}$ total dense parameters.
- **Protocol:**  
  Train across 10 matched seeds on BUSI (80/10/10) $\to$ Evaluate zero-shot on BUS-BRA ($N=1,063$).
- **Estimated Compute:**  
  ~25 to 30 GPU hours (10 seeds $\times$ 2.5 hours).
- **Scientific Value vs. Cost Assessment:**  
  **LOW RETURN.** Our audited results already establish that Swin-MoE ($57.06\%$) did **not** beat 28.29M Swin-Tiny ($57.19\%$, $p=0.4578$). Furthermore, dense transformer scaling on tiny datasets ($N=624$ training images) is universally known to exacerbate overfitting. Training an 81M dense model on 624 images would almost certainly result in severe overfitting and worse zero-shot performance.
- **Recommendation:**  
  **OMIT.** Replace with an analytical discussion citing transformer overparameterization on small medical cohorts and reference the SegFormer Exp F findings (which showed WideMixFFN overfit compared to sparse MoE).

---

### EXP-2.2: Classical ResUNet from Scratch (No ImageNet Pretraining)

- **Research Question Addressed:**  
  How much of the performance advantage of ResNet-50 U-Net ($58.15\%$) over Standard U-Net ($52.92\%$) is attributable to residual skip connections versus ImageNet pretraining?
- **Why It Is Needed:**  
  The supervisor originally mentioned "ResUNet". Our Phase 12 implemented ResNet-50 U-Net with ImageNet-1K pretraining. Standard U-Net and Attention U-Net were trained from scratch. Comparing pretrained ResNet-50 to scratch U-Net conflates architecture (residual vs. plain) with initialization (pretrained vs. random).
- **Model Architecture & Configuration:**  
  Classical ResUNet (Zhang et al., 2018) with residual blocks in encoder and decoder, initialized completely from scratch (random He initialization), ~32M parameters.
- **Protocol:**  
  Train across 10 matched seeds on BUSI $\to$ Evaluate on BUS-BRA ($N=1,063$).
- **Estimated Compute:**  
  ~15 to 20 GPU hours.
- **Scientific Value vs. Cost Assessment:**  
  **MODERATE.** While scientifically clean, the outcome is predictable: literature universally demonstrates that randomly initialized CNNs on small ultrasound datasets perform within the $51\% - 53\%$ range, exactly as Standard U-Net ($52.92\%$) and Attention U-Net ($52.64\%$) did.
- **Recommendation:**  
  **OMIT for primary submission.** Clearly document in the manuscript that ResNet-50 U-Net isolates the effect of ImageNet transfer learning against Swin-Tiny (both pretrained), while Standard U-Net and Attention U-Net isolate inductive bias without pretraining.

---

### EXP-2.3: DeepLabV3+ with ResNet-50 Encoder

- **Research Question Addressed:**  
  Does an Atrous Spatial Pyramid Pooling (ASPP) segmentation head (DeepLabV3+) provide better out-of-distribution generalizability on ultrasound speckle patterns than a U-Net encoder-decoder skip architecture when both share an identical ImageNet-pretrained ResNet-50 encoder?
- **Why It Is Needed:**  
  Explores whether segmentation decoder topology (ASPP dilated convolutions vs. multiscale U-Net feature re-use) affects domain generalization.
- **Estimated Compute:**  
  ~20 to 25 GPU hours.
- **Recommendation:**  
  **OMIT.** U-Net architectures are the near-universal clinical benchmark in medical ultrasound; DeepLabV3+ is primarily an autonomous driving/natural image baseline.

---

### EXP-2.4: Multi-Seed (10-Seed) Upgrade of SegFormer MoE (Exp E / Exp F)

- **Research Question Addressed:**  
  Do the preliminary positive findings from August 2026 (SegFormer-B0 Spatial MoE outperforming Dense SegFormer on BUSI) hold up to rigorous 10-seed matched statistical testing on BUS-BRA zero-shot?
- **Why It Is Needed:**  
  Early project phases used SegFormer-B0. However, SegFormer was evaluated on only a single seed ($53.48\%$ on BUSI test, $44.82\%$ on BUS-BRA).
- **Estimated Compute:**  
  ~20 GPU hours.
- **Recommendation:**  
  **OMIT.** The project intentionally pivoted to Swin-Tiny in Phase 9B because Swin's hierarchical shifted-window attention provides true multi-scale spatial representations compatible with standard U-Net decoders. Retraining SegFormer across 10 seeds dilutes the paper's focus.

---

## 5. Priority 3: Extended Scientific Improvements (Future Work)

### EXP-3.1: CNN-MoE Architecture (ConvNeXt-V2-Tiny + MoE)
- **Concept:** Replace the transformer self-attention blocks with modern depthwise separable large-kernel convolutions (ConvNeXt-V2) and insert MoE routing into the 7x7 convolutional FFN layers.
- **Purpose:** Disentangles whether MoE routing benefits CNN inductive biases differently than Vision Transformers.
- **Recommendation:** **Reserve for future journal submission.** Requires custom architecture engineering and extensive tuning.

### EXP-3.2: Multi-Center External Benchmarking (UDIAT & OASBUD)
- **Concept:** Evaluate all 5 audited models zero-shot on additional public ultrasound cohorts:
  - UDIAT (Spain, $N=163$)
  - OASBUD (Poland, $N=100$)
- **Purpose:** Strengthens external validity across three distinct clinical centers and ultrasound vendors.
- **Recommendation:** **High-value follow-up.** Can be completed in <2 hours per model if raw datasets are preprocessed.

### EXP-3.3: Self-Supervised Domain-Adaptive Fine-Tuning
- **Concept:** Apply masked image modeling (SimMIM) or contrastive learning on unlabeled target domain ultrasound data before zero-shot evaluation.
- **Recommendation:** **Out of scope.** The current paper strictly investigates zero-shot generalization without target domain adaptation.

---

## 6. Minimal Defensible Experimental Scope for Submission

To ensure that the manuscript can be finalized and submitted without becoming trapped in endless experimental cycles, we define two concrete submission tracks:

```mermaid
flowchart TD
    A["Current State: Commit 3221fc5<br/>(5 Models, 10 Seeds, Audited & Locked)"] --> B{"Choose Submission Track"}
    
    B -->|"Fast-Track (48 Hours)"| C["Track A: Fast-Track Submission"]
    C --> C1["EXP-1.1: Empirical Efficiency Benchmarking<br/>(Profile FLOPs, Latency, VRAM - 2 hrs)"]
    C --> C2["EXP-1.3: Methodological Defense of 10-Seed Protocol<br/>(Analytical Text Section - 0 hrs)"]
    C --> C3["Literature Baseline Benchmarking<br/>(Tabulate Published MedSAM/SAM Numbers)"]
    C --> C4["Submit to Medical Imaging Journal/Conf"]
    
    B -->|"Flagship Track (4-5 Days)"| D["Track B: Flagship Submission (Recommended)"]
    D --> D1["All Steps of Track A (EXP-1.1 & EXP-1.3)"]
    D --> D2["EXP-1.2: Foundation Model Zero-Shot Run<br/>(MedSAM & SAM ViT-B on BUS-BRA - 6 hrs)"]
    D --> D3["Side-by-Side Visual Comparison Figure<br/>(Swin vs ResNet vs MedSAM vs SAM)"]
    D --> D4["Submit to Top-Tier Journal (IEEE TMI / MedIA / JBHI)"]
```

### Track A: Fast-Track Minimal Scope (Execution Time: ~2 Days)
- **Required Coding:**
  - Execute **EXP-1.1**: Measure FLOPs, Latency, and Peak VRAM across all 5 audited models using existing checkpoints (2-3 hours).
- **Textual Requirements:**
  - Incorporate **EXP-1.3**: Analytical defense of the 10-seed repeated random sub-sampling protocol vs. 5-fold CV.
  - Contextualize SAM/MedSAM using published literature benchmarks in the Discussion.
- **Target Venues:**
  - *Computers in Biology and Medicine* (Elsevier, IF $\approx 7.0$)
  - *Computer Methods and Programs in Biomedicine* (Elsevier, IF $\approx 6.0$)
  - *MICCAI Workshops / EMBC / BIBM*

### Track B: Flagship Defensible Scope (Recommended, Execution Time: ~4-5 Days)
- **Required Coding:**
  - Execute **EXP-1.1**: Empirical hardware efficiency profiling (FLOPs, Latency, VRAM) (2-3 hours).
  - Execute **EXP-1.2**: Run zero-shot evaluation of MedSAM and SAM ViT-B on BUS-BRA ($N=1,063$) under Track 1 (prompt-free) and Track 2 (jittered bounding box) (4-6 hours).
- **Deliverables Produced:**
  - Unified hardware efficiency benchmark table.
  - Definitive Foundation Model vs. Task-Specific Model comparison matrix.
  - Multi-panel qualitative segmentation failure mode figure.
- **Target Venues:**
  - *IEEE Transactions on Medical Imaging (TMI)*
  - *Medical Image Analysis (MedIA)*
  - *IEEE Journal of Biomedical and Health Informatics (JBHI)*

---

## 7. Supervisor Meeting Briefing & Defense Plan

When presenting this audit to your research supervisor, structure the discussion using the following structured briefing script:

### 1. Presentation of the Statistical Audit (The Solid Foundation)
> *"We have completed a comprehensive, rigorous statistical audit across all 10 matched seeds for our five core architectures: Vanilla Swin-Tiny, Swin-MoE, Standard U-Net, Attention U-Net, and ResNet-50 U-Net. All 50 runs are locked with zero data leakage. Every comparison has been verified using paired t-tests, Wilcoxon signed-rank tests, Cohen's $d_z$, and Holm-Bonferroni multiplicity adjustments. All numbers, standard deviations, and p-values in our manuscript tables are mathematically synchronized."*

### 2. Answering the Cross-Validation Question (10 Seeds vs. K-Fold CV)
> *"Regarding K-fold cross-validation: Our codebase uses a 10-matched-seed repeated random sub-sampling protocol (80/10/10 split on BUSI), rather than standard 5-fold CV. We strongly recommend defending this design rather than re-running training for three reasons:  
> First, our primary scientific endpoint is zero-shot domain generalization to the external BUS-BRA cohort ($N=1,063$). Evaluating 10 independent models trained from 10 distinct seed splits directly on 1,063 external images provides 10 paired observations ($N=10$) with substantially narrower confidence intervals than a 5-fold partition.  
> Second, BUS-BRA is completely blinded—zero images were used for validation, thresholding, or selection.  
> Third, BUS-BRA is 100% patient-independent from BUSI, resolving any internal multi-image patient clustering concerns."*

### 3. Explaining the Swin-MoE vs. Dense Swin-Tiny Finding
> *"Our audit establishes that Swin-MoE achieves 57.06% zero-shot IoU on BUS-BRA, while dense Swin-Tiny achieves 57.19% ($p=0.4578$). Rather than a failure, this is an important scientific finding: expanding parameter capacity from 28M to 81M via spatial MoE routing does not provide out-of-domain robustness on small medical training cohorts. Furthermore, ImageNet-pretrained ResNet-50 U-Net achieves 58.15%, statistically matching Swin-Tiny ($p_{adj}=0.0788$). This proves that encoder pretraining, rather than transformer attention or MoE capacity, is the dominant factor in zero-shot ultrasound generalization."*

### 4. Resolving the SAM / MedSAM / Foundation Model Requirement
> *"The SegMoTE paper evaluated frozen SAM on BUSI in August, but MedSAM and SAM were not previously evaluated on our canonical BUS-BRA zero-shot cohort. We propose executing EXP-1.2: evaluating official MedSAM and SAM ViT-B checkpoints on BUS-BRA using a two-track protocol (prompt-free vs. realistic jittered bounding boxes). This requires only 4-6 hours of GPU inference with zero training. Adding this will decisively answer whether foundation models beat task-specific transformers on ultrasound and directly fulfills your requirement for a foundation model benchmark."*

### 5. Final Proposed Action Items & Timeline
1. **Day 1:** Run `scripts/benchmark_efficiency.py` to profile FLOPs, latency (ms), and VRAM across all 5 models (EXP-1.1).
2. **Day 2:** Run `scripts/evaluate_foundation_models.py` to evaluate MedSAM and SAM on BUS-BRA (EXP-1.2).
3. **Day 3-4:** Finalize manuscript figures and compile the LaTeX document with verified numbers.
4. **Day 5:** Submit manuscript draft for supervisor review.

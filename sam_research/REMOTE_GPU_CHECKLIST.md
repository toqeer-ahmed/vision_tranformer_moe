# Breast ultrasound study · Remote GPU checklist

**Research question**  
Does a SAM model improve a Swin-T segmentation when its only prompt comes from Swin's own prediction? Does that improvement transfer to other cohorts without increasing false alarms on normal scans?

[Open the notebook](../notebooks/Remote_GPU_SAM_Refinement.ipynb) · [Original SAM protocol](reports/SAM_EXPERIMENTAL_PROTOCOL.md) · [Historical v2.1 results](../results/protocol_v2_1/PROTOCOL_V2_1_RESULTS.md) · [v2.1 limitations](../protocol_v3_plan/PROTOCOL_V2_1_ADDENDUM.md)

A checked item records work already completed or a feature implemented here. A GPU run only counts once its full output has been verified. Keep your own copy of the checklist with the run records.

## 1. Start on the remote machine

- [ ] Select a private Linux environment with Git, internet access and an NVIDIA GPU. Use Jupyter or VS Code with Python 3.10, 3.11 or 3.12, CUDA-enabled PyTorch 2.6+ and matching torchvision. Check the allocation with `nvidia-smi`.
- [ ] Use a dedicated kernel because setup installs packages. Allow about 25 GiB of free persistent storage as an initial estimate. Set `BASE` if the home directory is temporary or too small.
- [ ] Read the dataset and checkpoint terms below. Confirm that local storage and private sharing of derived metrics are permitted.
- [ ] Open the current notebook and select **Run All**. An individual copy can clone the project. In an existing checkout, update the code before launching. No dataset uploads are needed.
- [ ] Keep `MODE="full"` and `SWIN_RUNS=None` for the default study. The runner downloads data and weights, trains five Swin models, tests their predictions and verifies the ZIP. If testing the environment first, choose `MODE="smoke"`, then switch back to full. The smoke scores have no research value.

A fresh checkout is also possible from a terminal.

```bash
git clone --depth 1 --branch main https://github.com/toqeer-ahmed/vision_tranformer_moe.git
cd vision_tranformer_moe
git rev-parse HEAD
nvidia-smi
```

The runner uses one GPU. Use the scheduler's existing device allocation where available. If the notebook disconnects, check that the original process has stopped before resuming. Run All again using the same settings. A matching run reuses the archive cache, model weights, completed folds and finished inference tasks. An incomplete unit restarts. For a long session, the notebook prints a command that can also be run in a persistent terminal after setup.

**Storage and recovery**

- Keep the default output directory outside the public checkout. Keep `~/breast_us/public_archives`, weights, original IDs, generated masks and private review files on the server.
- A standalone notebook reuses an existing checkout under `BASE` without replacing it. For an intentionally different run, choose a new `OUTPUT`. Do not edit `plan.json` to force reuse.
- To rerun offline, prepare dependencies and caches first, then disable INSTALL and DOWNLOAD_PUBLIC. Use `MODE="check"` for offline unit tests inside a prepared checkout.
- Historical recovery is a separate experiment. Set SWIN_RUNS only if all five trusted `fold0_seed42` through `fold4_seed42` folders include `best_model.pth` and `config_resolved.yaml`. Retain run_metadata.json and old per-image CSVs for extra checks. This path uses frozen BUSI v1 with known near copies. Metadata-free checkpoints have unverified provenance.

## 2. Data and integrity

| Cohort | Scans scored | Role | Scoring rule |
|---|---:|---|---|
| [BUSI](https://doi.org/10.1016/j.dib.2019.104863) | 780 | Source and internal test | Merge all 798 masks by image. Each scan has one out-of-fold prediction. Patient identifiers are unavailable. |
| [BUS-BRA](https://zenodo.org/records/8231412) | 1,875 | Previously inspected external benchmark | Group by 1,064 case IDs. All images have lesions. |
| [BrEaST](https://www.cancerimagingarchive.net/collection/breast-lesions-usg/) | 256 | External lesion assessment | One scan per patient. Use 252 tumor masks and four normal scans. Exclude annotations of other structures. |
| [BUS-UCLM v3](https://data.mendeley.com/datasets/7fvgj4jsp7/3) | 670 | External lesion and false-alarm assessment | Retain 260 lesion and 410 normal scans from 37 patients. Combine the red and green mask classes. |

- [x] Verify selected release files with SHA-256. The [downloader](public_data.py) reads only required members of public archives and ignores repackaged class folders. Public mirrors are used if needed. A mismatched release stops the job.
- [x] Record the BUS-UCLM exclusion **before scoring**. In a release of 683 scans from 38 patients, the 13 scans of one patient differ in size from their supplied masks. Exclude the entire study, four lesion and nine normal scans. An unknown crop offset makes direct resizing unreliable. Log the counts in manifest.json.
- [x] Separate automated BUSI grouping from the original v1 folds. The [fixed index](configs/busi_screened_folds.json) uses zero-based positions in the sorted, file-list-verified release. The [screen](public_split.py) joins pairs when the 64-bit difference hash distance is at most six **or** grayscale correlation at 64 × 64 is at least 0.98. Connected components stay together across training, validation and test partitions.
- [x] Record 207 flagged BUSI pairs, 606 groups including singletons and eight groups with mixed labels. Use five outer and eight inner splits with seed 2026 to construct the fixed index. Each test fold contains 156 scans. The labels remain unchanged.
- [x] Screen BUSI against each external cohort before fitting. The checked releases had zero exact grayscale matches. Two BUS-UCLM scans triggered similarity flags. Their two patients are included in the main analysis and omitted together in a separate sensitivity analysis. Similarity alone cannot prove duplication.
- [ ] Have two reviewers examine the local candidate pairs and mixed-label groups without seeing model outputs. Document decisions, uncertainties and any future split correction. Do not claim patient separation for BUSI.

**Source acknowledgments for the manuscript**

- Al-Dhabyani et al., *Dataset of breast ultrasound images*, [Data in Brief](https://doi.org/10.1016/j.dib.2019.104863). [Public archive mirror](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset).
- Gómez-Flores, Gregorio-Calas and Pereira, *BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems*, [Medical Physics](https://doi.org/10.1002/mp.16812). Cite the study as required by the [release](https://doi.org/10.5281/zenodo.8231412).
- Pawłowska, A., Ćwierz-Pieńkowska, A., Domalik, A., Jaguś, D., Kasprzak, P., Matkowski, R., Fura, Ł., Nowicki, A., & Zolek, N. (2024). *A Curated Benchmark Dataset for Ultrasound Based Breast Lesion Analysis (Breast-Lesions-USG)* (Version 1) [dataset]. The Cancer Imaging Archive. [10.7937/9WKK-Q141](https://doi.org/10.7937/9WKK-Q141). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [dataset article](https://doi.org/10.1038/s41597-024-02984-z) and TCIA usage policy. The loader converts tumor masks to binary labels.
- Vallez et al., [BUS-UCLM v3](https://doi.org/10.17632/7fvgj4jsp7.3), [Scientific Data](https://doi.org/10.1038/s41597-025-04562-3). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Record the mask conversion and study exclusion described above.

## 3. Comparisons to complete

| Method | Default | Evidence to save |
|---|---|---|
| [Swin-T](https://huggingface.co/microsoft/swin-tiny-patch4-window7-224) | Yes | Mask before refinement, fold and selected epoch |
| Rectangle and ellipse | Yes | Geometry-only controls using exactly the same predicted boxes |
| [SAM ViT-H](https://github.com/facebookresearch/segment-anything) | Yes | Predicted-box and assisted scores |
| [MedSAM ViT-B](https://zenodo.org/records/10689643) | Yes | Predicted-box and assisted scores. The mirror matches the publisher checkpoint checksum. |
| [SAM 2.1 Hiera Large](https://github.com/facebookresearch/sam2) | Yes | Predicted-box and assisted scores |
| [SAM 3](https://huggingface.co/facebook/sam3) | Optional | Requires separately authorized `sam3.pt` under WEIGHTS and adding `sam3` to MODELS. Unrun arms remain marked unavailable. |

- [ ] Verify five Swin fits at seed 42, with BUSI validation lesion Dice selecting each checkpoint. Each training run has a 50-epoch limit and patience 10. A seeded single-worker augmentation stream is used. Independent bitwise repeatability still needs testing.
- [ ] Check that prompts use predicted components of at least 16 pixels with 5% padding on each side. Preserve failures to find a lesion. The model never chooses masks by the best agreement with ground truth in this comparison.
- [ ] Evaluate each external image with all five generators. Compare SAM to Swin, the filled rectangle and ellipse. Review both helpful and harmful changes.
- [ ] Keep oracle prompts from known lesion masks separate. `RUN_ORACLE=True` uses 0/5/10/20% margins. Normals have no oracle box, so their assisted performance has no diagnostic interpretation. `RUN_AUTOMATIC=False` disables an additional, slower prompt-free experiment. Predicted-box refinement already runs automatically.
- [ ] Check foundation-model training exposure to all cohorts and record any unknowns. Describe the external tests as transfer without local fine-tuning. An independent test of model pretraining exposure requires additional evidence.

## 4. Verify and return one ZIP

- [ ] Confirm all **3,581 distinct dataset rows** and the selected methods appear in the full run. Repeated predictions of a scan are dependent.
- [ ] Read RESULTS.md, then comparison.csv. A positive Dice change means higher overlap than Swin. For false-positive rates, lower is better. Report both any-pixel and greater-than-1%-area false alarms.
- [ ] Verify the printed archive location. Send only **`~/breast_us/public_comparison/full_retrained/RETURN_full_retrained.zip`** privately under the default settings. The historical recovery option changes the suffix to recovered. Keep the alias key private. Pseudonymous scores still deserve restricted handling.

| File in ZIP | Purpose |
|---|---|
| RESULTS.md and comparison.csv | Readable table and numeric comparisons by cohort. Average all folds of each image first. Patient-weighted columns average each patient's images next. |
| sensitivity_overlap_excluded.csv | Repeat the comparison after removing flagged patients, when present. |
| training_history.csv | Fresh training only. Numeric training and validation curves with a check that the earliest maximum validation lesion Dice selected the checkpoint. |
| scores.csv and paired_changes.csv | Per-fold scores in fractions, changes in percentage points, improved / tied / harmed counts, precision, recall, IoU, HD95 in native pixels and undefined counts. |
| paired_*.csv | Pseudonymous image and case keys with per-image metrics and confusion counts. |
| primary_exp3_vs_generator.json | Legacy BUS-BRA analysis. The four original Holm slots remain fixed. Missing arms contribute 1 for adjustment only. Treat this file as exploratory. |
| exp1_*.csv and exp2_*.csv | Separate optional assisted and prompt-free results. |
| manifest.json, timing.csv and checksums.json | Release and weight hashes, screen and exclusions, run plan, provenance, task durations, peak allocated memory and archive integrity. |

## 5. Before journal submission

- [x] Retain v2.1, the supervised CNN comparisons and the earlier MoE result as historical evidence with known limitations.
- [ ] Agree on the primary contrast, endpoint, meaningful effect size, sample-size justification and multiplicity plan before inspecting new scores. Record protocol changes and identify exploratory analyses.
- [ ] Report the paired patient-level change with its interval on each external cohort. The 5,000 patient resamples condition on these fitted models and exclude groups with fewer than ten patients from interval reporting. They do not account for retraining variability. Compare the full and sensitivity tables.
- [ ] Replicate with independent seeds and a competitive second generator such as 2D nnU-Net. A benefit specific to weak boxes would limit the claim. Profile latency, memory and error modes by lesion size and device.
- [ ] Complete BUS-BRA → BUSI training with patient-grouped source splits as a separate experiment. Keep normal targets visible. Confirm the required SAM 3 variant with the supervisor.
- [ ] If claiming an encoder effect, match the decoder and pretraining across Swin and a CNN. A Swin versus U-Net score gap alone cannot identify the cause.
- [ ] Review comparable literature and clinical relevance, complete the CLAIM checklist and document external cohorts, patient grouping, licensing and model exposure. One run alone cannot establish journal readiness.

# Breast ultrasound segmentation | Remote GPU checklist

**Next experiment** — Does SAM improve a Swin mask on the same external image when it receives only Swin's predicted box?

[Open the Linux notebook](../notebooks/Remote_GPU_SAM_Refinement.ipynb) · [SAM study protocol](reports/SAM_EXPERIMENTAL_PROTOCOL.md) · [v2.1 results](../results/protocol_v2_1/PROTOCOL_V2_1_RESULTS.md) · [v2.1 corrections](../protocol_v3_plan/PROTOCOL_V2_1_ADDENDUM.md)

Checked boxes below mean a record or implementation is present in this repository. Only check an experimental box after saving the actual outputs. Keep a private copy to track progress.

## 1. Evidence already available

- [x] Historical BUSI → BUS-BRA benchmark of five supervised models, five folds, seed 42.
- [x] Record limitations of the split, augmentation, statistical tests and architecture comparisons.
- [x] Compute ground-truth rectangle and ellipse references for BUSI and BUS-BRA.
- [x] Pilot SAM and SAM 2.1 on 20 BUSI and 20 BUS-BRA images. The old oracle-selection upper-bound CSVs are superseded.
- [x] Implement the predicted-box workflow with separate smoke/full runs and outcome checks.
- [ ] Run on the remote GPU and archive the first complete paired comparison. Code alone does not count.

## 2. Before connecting to the GPU

- [ ] Clone the repository on the server or update a clean checkout. Record the revision.
- [ ] Use a dedicated Linux Jupyter or VS Code kernel with Python 3.11 or 3.12, CUDA PyTorch 2.6+ and matching torchvision. The notebook checks these before installing additional dependencies. Use Git and internet access on first setup or pre-stage packages and weights.
- [ ] Choose a private, persistent output directory. Plan for roughly 25 GiB of free space initially and monitor actual use. Keep images, weights and predictions out of the public checkout.
- [ ] Put the original BUSI scan tree in `~/breast_us/Dataset_BUSI_with_GT` or change `BUSI`. Expect 780 images and 798 masks. Keep secondary masks.
- [ ] Put one unpacked BUS-BRA release in `~/breast_us/BUS-BRA` or change `BUSBRA`. Include `bus_data.csv`, `bus_*` images and `mask_*` masks. Expect 1,875 images and 1,064 cases.
- [ ] Check the five original Swin folders in Kaggle's saved notebook Output. The metrics ZIP excluded weights. Choose one path below.

```bash
git clone https://github.com/toqeer-ahmed/vision_tranformer_moe.git
cd vision_tranformer_moe
git rev-parse HEAD
nvidia-smi
python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())'
```

| Swin availability | First notebook cell | What happens |
|---|---|---|
| Missing or uncertain | `SWIN_RUNS = None` | Trains all five replacement folds. Never mixes recovered and replacement weights. |
| Five originals | `SWIN_RUNS = Path("/private/path/swin_vanilla")` | Requires each `fold0_seed42` through `fold4_seed42` with `config_resolved.yaml` and `best_model.pth`. |
| Offline replacement | Set `SWIN_INIT` to the local pretrained Swin-T directory | Use the same Microsoft Swin-T backbone, config and weights. Set `DOWNLOAD_PUBLIC = False` and `INSTALL = False` with a prebuilt environment. |

For recovery, also copy `run_metadata.json`, `busi_test_per_image.csv` and `busbra_per_image.csv` wherever available. Check training commit, best epoch, split and per-image differences in the manifest. Without provenance, label the source unverified. Investigate any numerical disagreement before claiming reproduction. Use only known, trusted checkpoints.

## 3. Declare model availability before viewing the results

| Arm | Setup | Full predicted-box execution |
|---|---|---|
| SAM ViT-H | Default. Public checkpoint verified against the pilot SHA-256 | [ ] |
| SAM 2.1 Hiera Large | Default. Public checkpoint verified against the pilot SHA-256 | [ ] |
| MedSAM ViT-B | Get [official weights](https://github.com/bowang-lab/MedSAM), place `medsam_vit_b.pth` in WEIGHTS and add `medsam_vit_b` to MODELS | [ ] |
| SAM 3 image model | Obtain [authorized access](https://huggingface.co/facebook/sam3), store `sam3.pt` locally and add `sam3` to MODELS | [ ] |

- [ ] Check licenses and possible training overlap for each model and dataset. Record unknown exposure.
- [ ] If pre-staging default weights use `sam_vit_h_4b8939.pth` and `sam2.1_hiera_large.pt` under WEIGHTS.
- [ ] Keep the four primary statistical slots fixed. Mark inaccessible arms as unrun. Never select models by observed Dice.
- [ ] Choose optional side experiments up front. `RUN_ORACLE=True` tests ground-truth boxes with 0/5/10/20% margins. `RUN_AUTOMATIC=True` adds slower automatic-mask R1 for SAM and SAM 2.1 and text prompts for SAM 3 if enabled. MedSAM is box-only. Automatic R1 is off by default.

## 4. Run and verify

- [ ] Open `notebooks/Remote_GPU_SAM_Refinement.ipynb`. Set paths and select the remote kernel.
- [ ] Set `MODE="smoke"` and Run All. Confirm CUDA, tests, selected weights, split check, every task and final ZIP. Smoke uses one minibatch per replacement fold, 15 BUSI and 5 BUS-BRA evaluation images. It produces no primary test.
- [ ] Set `MODE="full"` and Run All. If packages are installed, set `INSTALL=False`. Smoke checkpoints are in a separate directory.
- [ ] Keep the session alive. A persistent terminal can run the printed command from the repo using the same environment. After a disconnect, check whether the original process still runs before restarting. Use one writer per output path.
- [ ] On restart, use identical settings, inputs, packages and code. Completed generator folds and inference tasks resume. An interrupted training fold restarts from its beginning. Do not combine different plans in one output directory.
- [ ] Check all 780 BUSI images once out of fold and all 1,875 BUS-BRA images for each of five generators. Treat BUSI identifiers as image IDs only.
- [ ] Check each selected arm against the original mask, box fill and ellipse using the same predicted components (minimum area 16 pixels, 5% margin per side). Keep missed lesions, empty predictions and false prompts on normals.
- [ ] For BUS-BRA, save paired Dice differences and patient-cluster intervals, folds with the same sign and Holm results. Missing arms contribute p=1 to adjustment only. Intervals condition on these trained generators. Repeated views and repeated fold predictions are not independent patients.
- [ ] Report image-level and case-weighted results separately. Include worse, improved and unchanged counts, IoU ≥ 0.5, precision, recall, HD95 with undefined counts, normal false positives at both thresholds, elapsed time and peak allocated GPU memory. HD95 is in native pixels.
- [ ] Review the final return archive locally. Send only `RETURN_full_retrained.zip` or `RETURN_full_recovered.zip` privately when data-use terms permit. Never send source images, masks, weights, raw run logs, the alias key or credentials. Pseudonymous records are still sensitive.

## 5. Reading the return archive

| File | Meaning |
|---|---|
| `manifest.json` | Run scope, model list, omitted arms, code and weight hashes, environment and generator provenance |
| `scores.csv` | Original and predicted-box results. Metric fractions are on a 0–1 scale. BUSI uses combined out-of-fold predictions. BUS-BRA has five rows per method. |
| `paired_changes.csv` | Model minus reference, in percentage points, plus counts of improved, worse and tied lesion images |
| `primary_exp3_vs_generator.json` | Full runs only. Primary per-image effect and interval in fractions, resampling cases across folds, with the four planned slots. Equivalence relies on the protocol’s proposed margin. |
| `paired_*.csv` | Pseudonymous per-image scores and confusion counts for reanalysis. Aliases are specific to a run directory. |
| `timing.csv` | Per inference task, excluding model setup. Generator timings are in the manifest. |
| `exp1_*.csv` and `exp2_*.csv` | Optional assisted and automatic results. Never combine assisted and unassisted methods into one ranking. |

## 6. Remaining supervisor and paper work

These items require additional data, review or experiments beyond this notebook. The first run uses frozen BUSI v1. Its known near-duplicates and the repeated inspection of BUS-BRA limit interpretation.

- [ ] Two independent reviewers resolve the 51 review-band pairs and examine eight mixed-class groups. Freeze a new split without consulting model scores. [Split plan](../protocol_v3_plan/DUPLICATE_GROUPING_AND_SPLIT_PLAN.md)
- [ ] Demonstrate repeatability on the same stack and run matched seeds under the revised protocol. Separate split effects from seed effects.
- [ ] Complete BUS-BRA → BUSI with source splits grouped by patient. Report normal-image false positives separately.
- [ ] Test a competitive second generator such as 2D nnU-Net. Establish whether any refinement advantage survives a stronger baseline.
- [ ] If pursuing the architecture question, match decoder and pretraining across Swin-T and ConvNeXt-T in a separate 2 × 2 study.
- [ ] Freeze a new independent evaluation, clinically motivated effect threshold, analysis and exclusions before reviewing new results. Check BrEaST and BUS-UCLM availability and overlap first.
- [ ] Review boundary failures, device shifts, small lesions, computational cost and harmful refinements. Compare with recent papers under compatible protocols.
- [ ] Update the supervisor report, novelty assessment, repository README and CLAIM reporting checklist. Retain prior negative results and describe all deviations.

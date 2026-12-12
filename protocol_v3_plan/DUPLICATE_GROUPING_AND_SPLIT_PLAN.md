# Duplicate grouping and BUSI split plan (Protocol v3, Task 2)

Date: 2026-12-12. Status: **proposal and pre-use report**.

The frozen v1 split (`splits/busi_5fold_v1.json`) is **not modified**. No v3 split file has been written to `splits/`. The fold table in §5 is a **draft** that shows feasibility; it is not frozen.

Labels: **[V]** verified fact (repository, local data, or a script in `evidence/`); **[R]** recommendation; **[H]** hypothesis.

**Grouping uses only image content and the dataset's own labels and masks. No model prediction, test metric or BUS-BRA result is used anywhere in this procedure.** One disclosure: the threshold rule (dHash ≤ 6 or correlation ≥ 0.98) was first applied in the v2.1 audit. There, the leaked test images' Dice was computed *after* the rule had been defined by visual inspection of candidate pairs. That number played no part in choosing the rule, and it plays none here.

Evidence (all in `protocol_v3_plan/evidence/`):
- `scripts/proposed_grouping.py` (run with `python -I`; it reads the local BUSI copy and the v1 split);
- `split/grouping_console_output.txt`;
- `split/proposed_groups.csv`, `proposed_edges.csv`, `proposed_group_assignment.csv`;
- `split/visual_review_band.csv`, `grouped_pair_mask_agreement.csv`;
- contact sheets `split/new_groups_0–3.png` and `split/review_band_top24.png`. These are **kept locally and not committed**, because BUSI redistribution permission is not established (`LICENCE_REVIEW.md`, `evidence/split/README.md`).

---

## 1. What is wrong with split v1 (verified)

- **[V] v1 rule and size.** v1 grouped images at dHash (8 × 8) Hamming ≤ 2: 104 groups, 229 images, largest 4, 8 class-mixed groups. Every group is kept within one partition in every fold.
- **[V] Leakage under the stricter rule.** Under dHash ≤ 6 or 32 × 32 thumbnail correlation ≥ 0.98, **89 of 780 test images (11.4%)** have a near-duplicate in the same fold's train or val set. Per fold: 21 / 15 / 24 / 19 / 10. The 60 closest ungrouped pairs were confirmed visually as the same scan (v2.1 audit, D1).
- **[V] Published evidence agrees.** A letter by Pawłowska, Karwat and Żołek (*Data in Brief* 48, 2023) reports duplicated images in BUSI, mask discrepancies between duplicates, and the same lesion appearing in both the benign and malignant folders. A search summary gives "155 images … 19%"; a second passage quotes 235 duplicated cases. I could not open the full text: PMC served a bot check. Read the letter and its supplementary duplicate list (Mendeley Data, `k8t3gnx9h6`) before citing exact counts.
- **[V] BUSI has no patient identifiers.** The local release has only `benign/`, `malignant/` and `normal/` folders with numbered files and masks. The dataset article states 780 images from 600 women, but no image-to-patient map is distributed. **True patient-level grouping is therefore impossible for BUSI.** Visual "same lesion / same exam" grouping is the best available proxy.

---

## 2. Proposed rule applied to the local BUSI copy (pre-review results)

**[V]** The rule is dHash Hamming ≤ 6 OR grayscale 32 × 32 thumbnail Pearson correlation ≥ 0.98, combined by union-find over all 303,810 pairs.

| Quantity | v1 (Hamming ≤ 2) | Proposed rule |
|---|---|---|
| Edges (pairs admitted) | — | 214 (182 by both criteria, 21 by Hamming only, 11 by correlation only) |
| Groups with more than one image | 104 | **143** |
| Images inside such groups | 229 | **322** (179 redundant copies beyond one per group) |
| Largest group | 4 | 7 (0.9% of the data; the existing `max_group_fraction` guard of 2% passes) |
| Group-size histogram | — | 2: 117, 3: 19, 4: 6, 7: 1 |
| Independent units (groups + singletons) | — | 601 |
| Class-mixed groups | 8 | 8 |
| Groups new or changed relative to v1 | — | 44 |

**[V] Chaining check.** One group, g10 (7 benign images: 61, 94, 108, 114, 116, 119, 122), is held together by chaining. Its worst internal pair has Hamming 17 and correlation 0.857. No other group has an internal Hamming above 10.

**[V] Preliminary visual screen** (by the assistant, from the contact sheets; **not** the formal verification in §4):
- All 44 new or changed groups look like the same scan or the same exam region.
- g10 looks like one exam sequence of the same breast region.
- Several groups carry identical caliper marks or text overlays, e.g. g339 malignant (14)/(114)/(123) and g133 benign (229)/(259)/(280).

### 2.1 The rule alone under-groups

**[V]** 51 ungrouped pairs fall in a review band: dHash ≤ 10 or correlation ≥ 0.95. They involve 61 images and link 52 proposed groups. The 24 closest, in `review_band_top24.png`, include:
- **One malignant series:** malignant (3), (4), (5), (6), (7), (8), (9) appear to show one lesion. The rule splits them into {4, 5} and {6, 7, 8, 9} and leaves (3) alone, because their pairwise correlations are 0.957–0.979.
- **The same cyst:** benign (435) appears to show the same cyst as mixed group {benign (433), malignant (145)}.
- **One series:** malignant (39) / (40) / (42).
- **The same scan with calipers:** benign (141) / (64), and benign (237) / (264).
- **Uncertain pairs:** malignant (177) / (72), (31) / (79), (85) / (86), (144) / (25). These may be different views from one patient.

**[R] Conclusion: a fixed threshold is not enough.** The visual review in §4 is a required step, not an optional check.

### 2.2 Mask consistency inside groups (ground truth only)

**[V]** Of the 214 grouped pairs:
- only 1 pair has identical native dimensions; duplicates are usually re-cropped or rescaled copies;
- 156 pairs have both members annotated. After resizing the second mask to the first image's size, median mask IoU is 0.837, and 23 pairs have IoU < 0.5;
- examples of the same frame with disjoint masks: benign (236) / (247), with areas 80,548 vs 3,916 px; benign (114) / (116); benign (201) / (302);
- 2 pairs have one empty and one non-empty mask. These are the normal/benign conflicts in §3.

**[H] Some low IoUs may be alignment artefacts** of resizing cropped copies, not annotation disagreement. Treat this as a data-quality flag, not as a corrected label.

---

## 3. The eight class-mixed groups (explicit handling)

**[V] Membership** under the proposed rule:

| Group | Members | Conflict type |
|---|---|---|
| g32 | benign (131), benign (42), malignant (51) | benign / malignant |
| g64 | benign (164), benign (85), malignant (52) | benign / malignant |
| g181 | benign (333), malignant (77) | benign / malignant |
| g250 | benign (399), malignant (93) | benign / malignant |
| g258 | benign (406), malignant (94) | benign / malignant |
| g276 | benign (433), malignant (145); review band also links benign (435) | benign / malignant |
| g154 | benign (269), normal (1) | **normal / benign**: lesion mask 8,237 px vs empty mask |
| g280 | benign (437), normal (34) | **normal / benign**: lesion mask 1,757 px vs empty mask |

That is 18 images, or 19 if benign (435) is merged.

### Handling

**[R]**
1. **Grouping.** All members of a mixed group stay in one group, so the same partition in every fold. No exceptions.
2. **No relabelling.** Neither I nor the project team can adjudicate class labels without a radiologist. Labels and masks stay as distributed.
3. **Benign / malignant conflicts (6 groups).** These do not change the binary segmentation target, which comes from the masks. They matter only for class stratification and for any pathology subgroup analysis. Pathology subgroup results on BUSI must exclude these 6 groups or report them separately.
4. **Normal / benign conflicts (2 groups).** These *do* contradict the binary target: the same scan has an empty mask in one copy and a lesion mask in the other.
   - **Primary analysis:** keep both images. This preserves comparability with prior BUSI work.
   - **Pre-registered sensitivity S-a:** remove normal (1) and normal (34) from training and from the normal-image false-positive endpoint.
   - **Pre-registered sensitivity S-b:** remove all images of all 8 mixed groups from training and evaluation.
5. **Stratification.** `StratifiedGroupKFold` stratifies on per-image class labels, so mixed groups are allowed. Report each fold's class counts.

---

## 4. Visual verification protocol (to be done by people, before any fold is generated)

**[R]**
1. **Candidate set:**
   - every group formed by the rule (143);
   - every review-band pair (51; dHash ≤ 10 or correlation ≥ 0.95, not already grouped);
   - every pair named in the published duplicate list (Pawłowska et al. 2023 supplementary file), once downloaded with permission and checked against the local file names.
2. **Raters.** Two people rate independently, for example the student and the supervisor or a colleague. They see contact sheets only: no fold assignments and no model outputs. Each group or pair is rated as one of:
   - (a) same image / same scan;
   - (b) same lesion, different frame or view;
   - (c) different lesion, plausibly the same patient or exam;
   - (d) unrelated.
3. **Decision rules,** chosen to err towards preventing leakage:
   - **Merge** a review-band pair if *either* rater chooses (a), (b) or (c).
   - **Split** a rule-formed group only if *both* raters choose (d) for the edge that joins it. The g10 chain is the main candidate.
   - Record every decision in `split_v2_visual_review.csv`: ids, rater, rating, final decision. Report Cohen's κ.
4. **No other inputs.** No grouping decision may use model predictions, BUSI test metrics or BUS-BRA data.

---

## 5. Draft fold assignment (feasibility only, before visual review)

**[V]** This uses the same algorithm as `protocol_v2.splits.make_folds`: `StratifiedGroupKFold`, 5 outer folds, validation = 1/8 of the pool. It was run on the pre-review proposed groups with seed 2027:

| Fold | Train / Val / Test | Test classes (benign / malignant / normal) | Test images with a rule-neighbour in train/val | Val images with a rule-neighbour in train |
|---|---|---|---|---|
| 0 | 545 / 79 / 156 | 85 / 46 / 25 | 0 | 0 |
| 1 | 535 / 90 / 155 | 93 / 37 / 25 | 0 | 0 |
| 2 | 540 / 78 / 162 | 92 / 42 / 28 | 0 | 0 |
| 3 | 541 / 80 / 159 | 88 / 43 / 28 | 0 | 0 |
| 4 | 559 / 73 / 148 | 79 / 42 / 27 | 0 | 0 |

**[V] The stricter grouping still gives balanced folds,** with zero leakage under the rule. The final folds will differ after the review merges.

---

## 6. Steps to produce and freeze split v2

**[R]**
1. Finish the visual review (§4) and commit `split_v2_visual_review.csv`.
2. Add a split builder in the new package (`protocol_v3/splits.py`). It reuses `protocol_v2.splits` functions and adds:
   - the correlation criterion;
   - the reviewed merge and split list;
   - format version 2, with new fields: `grouping_rule`, `review_file_sha256`, `n_review_merges`, `n_review_splits`, `mixed_groups`, `label_conflict_ids`.
3. Fix the seed **before** generating. Recommendation: 2027. Generate once; do not regenerate to "improve" balance.
4. Generate `splits/busi_5fold_v2.json` and an automatic report, `SPLIT_V2_REPORT.md`. The report covers:
   - group statistics and the size histogram;
   - each fold's sizes and class counts;
   - leakage checks under the rule and under the review merges;
   - S-a and S-b membership lists.
5. Commit the split file and report **before** any v3 training. Every run records `split_sha256`. Keep v1 in the repository; v2.1 results stay tied to v1.

---

## 7. Patient and scan grouping on the external datasets

- **[V] BUS-BRA has patient identifiers.** `bus_data.csv` contains `ID`, `Case` (patient), `Pathology`, `BIRADS` and `Device`. It also has columns `HOB`, `K5B`, `K10B`, `HOP`, `K5P` and `K10P`, which look like predefined hold-out and k-fold partitions; check their meaning in the BUS-BRA paper. The data are 1,875 images from 1,064 patients.
- **[R] BUS-BRA inference.** All BUS-BRA confidence intervals use a cluster bootstrap over `Case`, not over images. If BUS-BRA is ever used for training or tuning, which v3 does not do, it must be split by `Case`.
- **[R] BUS-UCLM** (if added): 683 images from 38 patients (Mendeley Data v3). Recover the patient ID from file names or metadata before use. With 38 patients, patient-clustered CIs will be wide.
- **[R] BrEaST** (if added): 256 images from 256 patients, so the image is the patient.

---

## 8. Limitations that remain after v3 grouping

- **[H] Some same-patient leakage may remain.** Different lesions from one patient can look dissimilar and escape both the rule and the visual review. BUSI provides no means to detect them.
- **[V] Label and mask inconsistencies remain** (§2.2, §3). They are disclosed and handled only through the pre-registered sensitivity analyses.

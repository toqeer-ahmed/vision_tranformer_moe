# BUSI licence review for repository redistribution

Date: 2026-12-12. Scope: whether BUSI images, or thumbnails and contact sheets made from them, may be placed in this **public** GitHub repository. This is a record of what the sources say. It is not legal advice.

**Conclusion: NOT APPROVED FOR PUBLIC REDISTRIBUTION.** No source that could be read grants permission to redistribute the BUSI images or image-derived thumbnails. Until the dataset owners' terms are read and permit it, no BUSI pixel data (images, masks, thumbnails, contact sheets) is committed.

---

## Sources checked

| # | Source | What it says | Applies to | Status |
|---|---|---|---|---|
| 1 | The article: Al-Dhabyani W, Gomaa M, Khaled H, Fahmy A. *Dataset of breast ultrasound images.* Data in Brief 28:104863 (2020). doi [10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863); full text at [PMC6906728](https://pmc.ncbi.nlm.nih.gov/articles/PMC6906728/) | Copyright block: "This is an open access article under the CC BY license", © 2019 The Authors. The Specifications table gives the data location as the Cairo University page in row 2, and has no licence row for the data. Acknowledges Baheya Hospital for permission "to obtain and use medical images for this research work". Ethics note: patient data kept confidential | **The article text.** The page does not say that the images carry the CC BY licence | Read in full (2026-12-12) |
| 2 | The original distribution page named in the article: [scholar.cu.edu.eg/?q=afahmy/pages/dataset](https://scholar.cu.edu.eg/?q=afahmy/pages/dataset) | Unknown | The dataset | **Not read.** An automated fetch was blocked by a "Security check" reCAPTCHA. The check was not bypassed |
| 3 | Kaggle mirror: [aryashah2k/breast-ultrasound-images-dataset](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset) | Only the page title was returned; the licence field was not visible | A third-party re-upload | **Not read** |
| 4 | Hugging Face card that re-hosts the Kaggle mirror: [ShivamRaisharma/breastcancer](https://huggingface.co/datasets/ShivamRaisharma/breastcancer) | Search snippet: the card states the licence as CC0 1.0 and credits the Kaggle uploader | A second-hand re-upload | Snippet only |
| 5 | Local copy: `datasets/extracted_busi/` | No licence, README or terms file is present. For contrast, BUS-BRA ships a `LICENSE.txt` | — | Checked locally |

## Why the sources do not settle it

- **An open-access article is not an open dataset.** CC BY on a Data in Brief article covers the article. Neither the article nor any page read here states a licence for the images.
- **A mirror's licence is not the owners' licence.** The CC0 label (source 4) was set by a re-uploader and is reported second-hand. A re-uploader cannot grant rights they do not hold. Using that label here would treat a third party's assertion as the dataset owners' terms.
- **The images are patient data from a hospital.** Source 1 describes the hospital's permission as being for "this research work". It does not say whether that permission extends to onward redistribution by others.
- **Thumbnails are derived copies.** Downscaling, crops and contact sheets still reproduce the image content, so they are treated like the original images.

## What is and is not committed

- **Not committed:** `evidence/split/new_groups_0.png`, `new_groups_1.png`, `new_groups_2.png`, `new_groups_3.png` and `review_band_top24.png`. These are contact sheets of BUSI images. They are kept locally and listed in `evidence/split/.gitignore`. See `evidence/split/README.md`.
- **Committed:** non-pixel metadata only:
  - file names, class labels and group IDs;
  - dHash Hamming distances and thumbnail correlations between pairs;
  - mask areas and mask IoU between pairs;
  - the split assignment.

  These are not images and cannot be turned back into images. The repository already has this kind of metadata at commit `c3cff75` (for example `splits/busi_5fold_v1.json` and `results/protocol_v2_1/audit_scripts/ungrouped_near_duplicate_candidates.csv`).

## What would change the conclusion

Any one of the following:
1. The original distribution page, read by a person in a browser, states a licence that permits redistribution of the images or derivatives.
2. Written permission from the dataset authors (corresponding author per the article) for this use.
3. A licence file shipped inside the official download archive.

Until then, contact sheets can be shown to the supervisor and raters privately, from the local copy.

**Related, not reviewed here.** BUS-BRA ships its own `LICENSE.txt`. It has not been reviewed for image redistribution. No BUS-BRA images are in the commit.

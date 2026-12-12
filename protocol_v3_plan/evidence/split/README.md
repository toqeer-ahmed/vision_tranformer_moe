# Split evidence: what is in the repository and what is local only

## In the repository (non-pixel metadata)

| File | Contents |
|---|---|
| `proposed_groups.csv` | One row per proposed duplicate group: members, classes, mixed-class flag, max Hamming distance, minimum correlation, v1 groups spanned |
| `proposed_edges.csv` | 214 linked pairs: dHash Hamming distance, thumbnail correlation, which criterion linked them, whether v1 already grouped them |
| `proposed_group_assignment.csv` | All 780 images: class, proposed group, v1 group |
| `visual_review_band.csv` | 51 ungrouped pairs in the review band (dHash ≤ 10 or correlation ≥ 0.95) |
| `grouped_pair_mask_agreement.csv` | For each linked pair: whether native sizes match, mask areas, mask IoU after resizing |
| `grouping_console_output.txt` | Console output of `../scripts/proposed_grouping.py` |

## Kept locally, not committed

Five contact sheets made from BUSI images:
- `new_groups_0.png` to `new_groups_3.png`, the 44 new or changed groups;
- `review_band_top24.png`, the 24 closest review-band pairs.

They are listed in `.gitignore` in this folder.

They are excluded because permission to redistribute BUSI images, or thumbnails made from them, has not been established. See `../../LICENCE_REVIEW.md`. They are kept unchanged on the machine where the planning work was done. The plan text in `DUPLICATE_GROUPING_AND_SPLIT_PLAN.md` describes what they show.

No script in this repository generates these five sheets. They can be rebuilt from a local BUSI copy using the pair and group lists above. `../scripts/proposed_grouping.py` writes its own, differently named sheets (`sheets/groups_*.png`) to its output folder, and those must not be committed either.

Visual review for split v2 uses these sheets privately, from the local dataset copy.

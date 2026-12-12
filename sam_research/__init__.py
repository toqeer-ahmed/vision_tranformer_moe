"""SAM-family evaluation for breast-ultrasound lesion segmentation (BUSI, BUS-BRA).

Re-uses protocol v2 for data discovery, mask handling, per-image metrics, splits and
provenance; adds prompts, foundation-model adapters, extended metrics and reporting.
Nothing in protocol_v2/ or in existing results is modified.
"""

import os as _os

_os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")   # protocol_v2 imports albumentations; no network check

SAM_RESEARCH_VERSION = "0.1.0"

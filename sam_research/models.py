"""Thin adapters around the OFFICIAL implementations of SAM, MedSAM, SAM 2.1 and SAM 3.

Every adapter exposes the same interface so that prompting, post-processing and evaluation
are shared:

    m.set_image(image)            # H x W x 3 uint8 RGB, native resolution; embeds once
    m.predict_box(box) -> mask    # one XYXY box in original pixels -> bool H x W
    m.candidates() -> list        # automatic candidates [{"segmentation", "score", ...}]
    m.text_instances(prompt)      # SAM 3 only: [{"segmentation", "score"}]

Imports of the third-party packages are lazy, so unit tests run without them. API details
were checked against the official repositories (see SAM_MODEL_AVAILABILITY_AND_FEASIBILITY.md):

* SAM:     segment_anything.SamPredictor / SamAutomaticMaskGenerator; box XYXY original px.
* MedSAM:  SAM ViT-B weights; MedSAM_Inference.py preprocessing reproduced exactly
           (1024x1024 bicubic resize, per-image min-max to [0,1], no mean/std,
           box scaled to 1024, sigmoid > 0.5 on the 256x256 logits upsampled to H x W).
* SAM 2.1: sam2.build_sam.build_sam2 + SAM2ImagePredictor; box XYXY original px
           (normalize_coords=True divides by the original size internally).
* SAM 3:   sam3.model_builder.build_sam3_image_model + Sam3Processor; box prompt given
           as normalised [cx, cy, w, h]; outputs masks [N,1,H,W], scores [N].
           SAM 3.1 has no image API in the repository (video multiplex only).
"""

from typing import Dict, List, Optional

import numpy as np

from sam_research.prompts import to_norm_cxcywh, to_scaled


class SegModel:
    name = "base"
    supports = frozenset()

    def __init__(self, cfg: Dict, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.hw = None

    def set_image(self, image: np.ndarray) -> None:
        raise NotImplementedError

    def predict_box(self, box) -> np.ndarray:
        raise NotImplementedError(f"{self.name} has no box-prompt mode")

    def candidates(self) -> List[Dict]:
        raise NotImplementedError(f"{self.name} has no automatic mode")

    def text_instances(self, prompt: str) -> List[Dict]:
        raise NotImplementedError(f"{self.name} has no text-prompt mode")

    def info(self) -> Dict:
        return {"name": self.name, "variant": self.cfg.get("variant"), "checkpoint": self.cfg.get("checkpoint"),
                "checkpoint_source": self.cfg.get("checkpoint_url"), "supports": sorted(self.supports)}


class SAMv1(SegModel):
    name = "sam"
    supports = frozenset({"box", "auto"})

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)
        from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry
        self.model = sam_model_registry[cfg["variant"]](checkpoint=cfg["checkpoint"]).to(device).eval()
        self.predictor = SamPredictor(self.model)
        self.amg = SamAutomaticMaskGenerator(self.model, **cfg.get("amg", {}))
        self._image = None

    def set_image(self, image):
        self.hw = image.shape[:2]
        self._image = image
        self.predictor.set_image(image, image_format="RGB")

    def predict_box(self, box):
        masks, _, _ = self.predictor.predict(box=np.asarray(box, dtype=np.float32), multimask_output=False)
        return masks[0].astype(bool)

    def candidates(self):
        out = self.amg.generate(self._image)
        return [{"segmentation": c["segmentation"].astype(bool), "score": float(c["predicted_iou"]) * float(c["stability_score"]),
                 "predicted_iou": float(c["predicted_iou"]), "stability_score": float(c["stability_score"])} for c in out]


class MedSAM(SegModel):
    name = "medsam"
    supports = frozenset({"box"})

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)
        import torch
        from segment_anything import sam_model_registry
        self.torch = torch
        # The archived MedSAM tensors carry CUDA device tags. Remap first so the
        # GPU allocation follows the selected device, even on single-GPU jobs.
        model = sam_model_registry["vit_b"](checkpoint=None)
        weights = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        self.model = model.to(device).eval()
        self.embed = None

    @staticmethod
    def preprocess(image: np.ndarray) -> np.ndarray:
        """Exactly MedSAM_Inference.py: bicubic 1024x1024 (anti-aliased, uint8), min-max to [0,1]."""
        from skimage import transform
        img = transform.resize(image, (1024, 1024), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        img = (img - img.min()) / np.clip(img.max() - img.min(), a_min=1e-8, a_max=None)
        return img.astype(np.float32)

    def set_image(self, image):
        t = self.torch
        self.hw = image.shape[:2]
        x = t.tensor(self.preprocess(image)).permute(2, 0, 1).unsqueeze(0).to(self.device)
        with t.no_grad():
            self.embed = self.model.image_encoder(x)

    def predict_box(self, box):
        t = self.torch
        import torch.nn.functional as F
        b = t.as_tensor(np.array([to_scaled(box, self.hw, 1024)], dtype=np.float32), device=self.device)[:, None, :]
        with t.no_grad():
            sparse, dense = self.model.prompt_encoder(points=None, boxes=b, masks=None)
            logits, _ = self.model.mask_decoder(image_embeddings=self.embed,
                                                image_pe=self.model.prompt_encoder.get_dense_pe(),
                                                sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                                multimask_output=False)
            prob = F.interpolate(t.sigmoid(logits), size=self.hw, mode="bilinear", align_corners=False)
        return (prob[0, 0] > 0.5).cpu().numpy()


class SAM2(SegModel):
    name = "sam2.1"
    supports = frozenset({"box", "auto"})

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        self.model = build_sam2(cfg["model_cfg"], cfg["checkpoint"], device=device)
        self.predictor = SAM2ImagePredictor(self.model)
        self.amg = SAM2AutomaticMaskGenerator(self.model, **cfg.get("amg", {}))
        self._image = None

    def set_image(self, image):
        self.hw = image.shape[:2]
        self._image = image
        self.predictor.set_image(image)

    def predict_box(self, box):
        masks, _, _ = self.predictor.predict(box=np.asarray(box, dtype=np.float32), multimask_output=False)
        return masks[0].astype(bool)

    def candidates(self):
        out = self.amg.generate(self._image)
        return [{"segmentation": c["segmentation"].astype(bool), "score": float(c["predicted_iou"]) * float(c["stability_score"]),
                 "predicted_iou": float(c["predicted_iou"]), "stability_score": float(c["stability_score"])} for c in out]


class SAM3(SegModel):
    """SAM 3 image model. The processor is run with a LOW internal threshold so that every
    instance score is recorded; the model-native 0.5 threshold is applied afterwards."""
    name = "sam3"
    supports = frozenset({"box", "text"})
    NATIVE_THRESHOLD = 0.5

    def __init__(self, cfg, device="cuda"):
        super().__init__(cfg, device)
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        kw = {"device": device}
        if cfg.get("checkpoint"):
            kw.update(checkpoint_path=cfg["checkpoint"], load_from_HF=False)
        self.model = build_sam3_image_model(**kw)
        self.processor = Sam3Processor(self.model, device=device,
                                       confidence_threshold=float(cfg.get("record_threshold", 0.05)))
        self.state = None

    def set_image(self, image):
        from PIL import Image
        self.hw = image.shape[:2]
        self.state = self.processor.set_image(Image.fromarray(image))   # PIL: safest input type

    def _instances(self) -> List[Dict]:
        masks, scores = self.state.get("masks"), self.state.get("scores")
        if masks is None or len(scores) == 0:
            return []
        m = masks[:, 0].cpu().numpy().astype(bool)
        s = scores.float().cpu().numpy()
        return [{"segmentation": m[i], "score": float(s[i])} for i in range(len(s))]

    def box_instances(self, box) -> List[Dict]:
        self.processor.reset_all_prompts(self.state)
        self.state = self.processor.add_geometric_prompt(box=list(to_norm_cxcywh(box, self.hw)), label=True,
                                                         state=self.state)
        return self._instances()

    def predict_box(self, box):
        inst = self.box_instances(box)
        best = max(inst, key=lambda d: d["score"]) if inst else None
        if best is None or best["score"] <= self.NATIVE_THRESHOLD:
            return np.zeros(self.hw, bool)
        return best["segmentation"]

    def text_instances(self, prompt):
        self.processor.reset_all_prompts(self.state)
        self.state = self.processor.set_text_prompt(prompt=prompt, state=self.state)
        return self._instances()


class BoxFill(SegModel):
    """Non-learned reference: the prompt box itself (shape="box") or the ellipse inscribed
    in it (shape="ellipse"). Answers "how much does a SAM model add beyond the box?"."""
    name = "boxfill"
    supports = frozenset({"box"})

    def __init__(self, cfg, device="cpu"):
        super().__init__(cfg, device)
        self.shape = cfg.get("shape", "box")
        self.name = cfg.get("name", "boxfill")

    def set_image(self, image):
        self.hw = image.shape[:2]

    def predict_box(self, box):
        h, w = self.hw
        x0, y0, x1, y1 = box
        if self.shape == "box":
            m = np.zeros((h, w), bool)
            m[int(np.floor(y0)):int(np.ceil(y1)), int(np.floor(x0)):int(np.ceil(x1))] = True
            return m
        yy, xx = np.mgrid[0:h, 0:w]
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / 2, 0.5), max((y1 - y0) / 2, 0.5)
        return ((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2 <= 1.0


REGISTRY = {"boxfill": BoxFill, "sam": SAMv1, "medsam": MedSAM, "sam2.1": SAM2, "sam3": SAM3}


def build(cfg: Dict, device: str = "cuda") -> SegModel:
    family = cfg["family"]
    if family not in REGISTRY:
        raise KeyError(f"unknown model family {family}; choose from {sorted(REGISTRY)}")
    return REGISTRY[family](cfg, device)

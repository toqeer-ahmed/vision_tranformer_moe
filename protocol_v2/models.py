"""Model factory for protocol v2. Every model gets a 2-class head (background, lesion)."""

from typing import Dict, Tuple

import torch.nn as nn

from protocol_v2.data import NUM_CLASSES

ARCHITECTURES = ("swin_vanilla", "swin_standard_moe", "unet", "attention_unet", "resnet50_unet")


def build_model(model_cfg: Dict, moe_cfg: Dict = None, logger=None) -> nn.Module:
    arch = model_cfg["architecture"]
    if model_cfg.get("num_classes", NUM_CLASSES) != NUM_CLASSES:
        raise ValueError(f"Protocol v2 is binary: num_classes must be {NUM_CLASSES}")

    if arch in ("swin_vanilla", "swin_standard_moe"):
        from models.swin import SwinSegmentation, replace_swin_ffn_with_standard_moe
        model = SwinSegmentation(
            model_name=model_cfg.get("backbone", "microsoft/swin-tiny-patch4-window7-224"),
            num_classes=NUM_CLASSES,
            pretrained=model_cfg.get("pretrained", True),
        )
        if arch == "swin_standard_moe":
            if not moe_cfg:
                raise ValueError("swin_standard_moe needs a 'moe' config section")
            n = replace_swin_ffn_with_standard_moe(model, moe_cfg, logger)
            if logger:
                logger.info(f"Replaced {n} Swin FFN blocks with Standard-MLP MoE layers")
        return model

    if arch == "unet":
        from models.unet import UNet
        return UNet(in_channels=3, num_classes=NUM_CLASSES,
                    base_channels=model_cfg.get("base_channels", 64),
                    bilinear=model_cfg.get("bilinear", False))

    if arch == "attention_unet":
        from models.attention_unet import AttentionUNet
        return AttentionUNet(in_channels=3, num_classes=NUM_CLASSES,
                             base_channels=model_cfg.get("base_channels", 64),
                             bilinear=model_cfg.get("bilinear", False))

    if arch == "resnet50_unet":
        from models.resnet50_unet import ResNet50UNet
        return ResNet50UNet(num_classes=NUM_CLASSES,
                            pretrained=model_cfg.get("pretrained", True),
                            weights=model_cfg.get("weights", "IMAGENET1K_V1"),
                            freeze_encoder=model_cfg.get("freeze_encoder", False),
                            freeze_bn=model_cfg.get("freeze_bn", False),
                            use_transpose_conv=model_cfg.get("use_transpose_conv", False))

    raise ValueError(f"Unknown architecture '{arch}'. Choose from {ARCHITECTURES}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

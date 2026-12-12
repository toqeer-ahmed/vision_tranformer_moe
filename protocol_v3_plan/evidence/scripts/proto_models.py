"""CPU-only prototype of the Protocol v3 decoder-matched controls.
Random init, random input: shapes, parameter counts, saved-activation bytes. No data, no training.
Usage (from repo root): python <this> <repo_root>
"""
import sys, json
sys.path.insert(0, sys.argv[1])
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import resnet50, convnext_tiny
from transformers import SwinConfig, SwinModel
from models.swin import SwinSegmentation, replace_swin_ffn_with_standard_moe
from models.resnet50_unet import ResNet50UNet, DecoderBlock
from models.unet import UNet
from models.attention_unet import AttentionUNet

torch.manual_seed(0)
CFG = SwinConfig(image_size=224, patch_size=4, num_channels=3, embed_dim=96, depths=[2, 2, 6, 2],
                 num_heads=[3, 6, 12, 24], window_size=7)
NC = 2

def swin_head(cin):
    # exact copy of SwinSegmentation.decode_head, only in_channels varies
    return nn.Sequential(nn.Conv2d(cin, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
                         nn.Dropout(0.1), nn.Conv2d(256, NC, 1))

class SwinSeg(nn.Module):           # SwinSegmentation without download (same graph)
    def __init__(self):
        super().__init__()
        self.backbone = SwinModel(CFG, add_pooling_layer=False)
        self.decode_head = swin_head(768)
    def forward(self, x):
        h = self.backbone(pixel_values=x).last_hidden_state
        B, L, C = h.shape; s = int(L ** .5)
        return F.interpolate(self.decode_head(h.transpose(1, 2).reshape(B, C, s, s)), size=x.shape[-2:],
                             mode="bilinear", align_corners=False)

class ResNet50SingleScale(nn.Module):   # Control A
    def __init__(self, project_to=None):
        super().__init__()
        r = resnet50(weights=None)
        self.encoder = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.proj = None
        cin = 2048
        if project_to:
            self.proj = nn.Sequential(nn.Conv2d(2048, project_to, 1, bias=False), nn.BatchNorm2d(project_to))
            cin = project_to
        self.decode_head = swin_head(cin)
    def forward(self, x):
        f = self.encoder(x)
        if self.proj is not None: f = self.proj(f)
        return F.interpolate(self.decode_head(f), size=x.shape[-2:], mode="bilinear", align_corners=False)

class SwinSkipUNet(nn.Module):          # Control B
    def __init__(self):
        super().__init__()
        self.backbone = SwinModel(CFG, add_pooling_layer=False)
        self.stage_norms = nn.ModuleList([nn.LayerNorm(c) for c in (96, 192, 384)])  # new; stage4 uses backbone.layernorm
        self.dec1 = DecoderBlock(768, 384, 256); self.dec2 = DecoderBlock(256, 192, 128)
        self.dec3 = DecoderBlock(128, 96, 64);   self.dec4 = DecoderBlock(64, 0, 32)
        self.dec5 = DecoderBlock(32, 0, 16);     self.head = nn.Conv2d(16, NC, 1)
    def features(self, x):
        emb, dims = self.backbone.embeddings(x)
        out = self.backbone.encoder(emb, dims, output_hidden_states=True,
                                    output_hidden_states_before_downsampling=True, return_dict=True)
        hs = out.reshaped_hidden_states[1:5]          # stage1..4 before patch merging, (B,C,H,W)
        feats = []
        for k, h in enumerate(hs):
            norm = self.stage_norms[k] if k < 3 else self.backbone.layernorm
            feats.append(norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous())
        return feats, out
    def forward(self, x):
        (s1, s2, s3, s4), _ = self.features(x)
        d = self.dec1(s4, s3); d = self.dec2(d, s2); d = self.dec3(d, s1); d = self.dec4(d); d = self.dec5(d)
        return self.head(d)

class ConvNeXtSingleScale(nn.Module):   # optional A-prime
    def __init__(self):
        super().__init__(); self.encoder = convnext_tiny(weights=None).features; self.decode_head = swin_head(768)
    def forward(self, x):
        return F.interpolate(self.decode_head(self.encoder(x)), size=x.shape[-2:], mode="bilinear", align_corners=False)

class ConvNeXtSkipUNet(nn.Module):      # optional B-prime partner
    def __init__(self):
        super().__init__(); self.f = convnext_tiny(weights=None).features
        self.dec1 = DecoderBlock(768, 384, 256); self.dec2 = DecoderBlock(256, 192, 128)
        self.dec3 = DecoderBlock(128, 96, 64);   self.dec4 = DecoderBlock(64, 0, 32)
        self.dec5 = DecoderBlock(32, 0, 16);     self.head = nn.Conv2d(16, NC, 1)
    def forward(self, x):
        feats = []; h = x
        for i, m in enumerate(self.f):
            h = m(h)
            if i in (1, 3, 5, 7): feats.append(h)
        s1, s2, s3, s4 = feats
        d = self.dec1(s4, s3); d = self.dec2(d, s2); d = self.dec3(d, s1); d = self.dec4(d); d = self.dec5(d)
        return self.head(d)

def nparams(m): return sum(p.numel() for p in m.parameters())

def saved_bytes(m, bs=4):
    """Bytes of tensors autograd saves in one training-mode forward (fp32) = activation memory proxy."""
    m.train(); tot = [0]; seen = set()
    def pack(t):
        k = (t.data_ptr(), t.numel(), t.dtype)
        if k not in seen and t.device.type == "cpu":
            seen.add(k); tot[0] += t.numel() * t.element_size()
        return t
    x = torch.randn(bs, 3, 224, 224)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = m(x)
    return tot[0], tuple(y.shape)

rows = {}
moe = SwinSeg(); replace_swin_ffn_with_standard_moe(moe, {"num_experts": 4, "top_k": 2, "noisy_gating": True, "warm_init": False})
models = {
    "swin_vanilla (existing)": SwinSeg(),
    "swin_standard_moe (existing)": moe,
    "resnet50_unet (existing)": ResNet50UNet(num_classes=NC, pretrained=False),
    "unet (existing)": UNet(3, NC, 64), "attention_unet (existing)": AttentionUNet(3, NC, 64),
    "A: resnet50_single_scale": ResNet50SingleScale(),
    "A-proj768: resnet50_single_scale + 1x1 proj": ResNet50SingleScale(project_to=768),
    "B: swin_skip_unet": SwinSkipUNet(),
    "A': convnext_t_single_scale": ConvNeXtSingleScale(),
    "B': convnext_t_skip_unet": ConvNeXtSkipUNet(),
}
import gc
for name, m in models.items():
    b, shp = saved_bytes(m); b *= 4; gc.collect()
    parts = {}
    for sub in ("backbone", "encoder", "f", "decode_head", "proj"):
        if hasattr(m, sub) and getattr(m, sub) is not None: parts[sub] = nparams(getattr(m, sub))
    rows[name] = {"params": nparams(m), "parts": parts, "out": shp, "saved_fp32_GB_bs16": round(b / 2**30, 2)}
    print(f"{name:45s} {nparams(m):>12,d}  out(bs4) {shp}  saved-acts fp32 bs16 {b/2**30:.2f} GB  {parts}")

# shape checks for B, and equivalence of stage-4 feature with SwinSegmentation's head input
b = models["B: swin_skip_unet"].eval(); x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    feats, _ = b.features(x)
    lhs = b.backbone(pixel_values=x).last_hidden_state.transpose(1, 2).reshape(2, 768, 7, 7)
print("B stage shapes:", [tuple(f.shape) for f in feats])
print("B stage-4 feature == SwinModel last_hidden_state (max abs diff):", float((feats[3] - lhs).abs().max()))
# ResNet stage shapes
r = models["resnet50_unet (existing)"].eval()
with torch.no_grad():
    e0 = r.relu(r.bn1(r.conv1(x))); e1 = r.layer1(r.maxpool(e0)); e2 = r.layer2(e1); e3 = r.layer3(e2); e4 = r.layer4(e3)
print("ResNet50 stage shapes:", [tuple(t.shape) for t in (e0, e1, e2, e3, e4)])
# non-square / non-224 input sanity
for name in ("A: resnet50_single_scale", "B: swin_skip_unet"):
    with torch.no_grad():
        print(name, "224x224 ->", tuple(models[name].eval()(torch.randn(1, 3, 224, 224)).shape))
# real SwinSegmentation decoder params as in repo, for reference
print("decode_head params swin(768):", nparams(swin_head(768)), " resnet(2048):", nparams(swin_head(2048)))
json.dump(rows, open(sys.argv[2], "w"), indent=1, default=str)

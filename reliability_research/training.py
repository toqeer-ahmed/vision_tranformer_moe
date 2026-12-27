"""Fresh source-only training; no external samples passed to optimizer or checkpoint choice."""
import gc
import hashlib
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, BatchSampler, RandomSampler
from PIL import Image
from torchvision import models

from protocol_v2 import train
from protocol_v2.data import TrainDataset, get_transforms, load_image, load_mask_union
from protocol_v2.evaluate import make_eval_loader
from sam_research.evaluation import image_record
from confidence_research.policy import confidence
from confidence_research.worker import digest, dump, csv_out


class DeepLab(nn.Module):
    """Torchvision DeepLabV3, ImageNet ResNet-50 encoder; not DeepLabV3+ or nnU-Net."""
    def __init__(self, weight=None):
        super().__init__()
        self.net = models.segmentation.deeplabv3_resnet50(weights=None, weights_backbone=None,
                                                        num_classes=2, aux_loss=False)
        if weight is not None:
            state = torch.load(weight, map_location="cpu", weights_only=True)
            # IntermediateLayerGetter excludes fc; backbone dilation changes strides, not weights.
            result = self.net.backbone.load_state_dict(
                {k: v for k, v in state.items() if not k.startswith("fc.")}, strict=True)
            assert not result.missing_keys and not result.unexpected_keys

    def forward(self, x):
        return self.net(x)["out"]


def make_model(name, init, pretrained=True):
    if name == "presence":
        model = models.resnet18(weights=None)
        if pretrained:
            model.load_state_dict(torch.load(init, map_location="cpu", weights_only=True))
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model
    if name == "deeplabv3":
        return DeepLab(init if pretrained else None)
    if name == "swin_vanilla":
        return train.build_model(dict(architecture=name, backbone=str(init), pretrained=pretrained))
    if name == "resnet50_unet":
        return train.build_model(dict(architecture=name, weights=str(init), pretrained=pretrained))
    raise ValueError(name)


class PresenceDataset(Dataset):
    def __init__(self, samples, tf):
        self.samples = list(samples)
        self.tf = tf
        self.labels = []
        for s in self.samples:
            with Image.open(s.image_path) as im:
                shape = (im.height, im.width)
            self.labels.append(float(load_mask_union(s.mask_paths, shape).any()))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        # Label is annotated lesion presence, not whether augmentation cropped it.
        # Classifier uses only resize, flip and intensity shifts (no random crop/warp).
        return self.tf(image=load_image(self.samples[i].image_path))["image"], torch.tensor(self.labels[i])


def presence_transforms(seed):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from protocol_v2.data import IMAGENET_MEAN, IMAGENET_STD
    tf = A.Compose([A.Resize(224, 224), A.HorizontalFlip(p=.5),
                    A.ColorJitter(brightness=.2, contrast=.2, saturation=.2, p=.3),
                    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])
    tf.set_random_seed(seed)
    return tf


def batch_indices(dataset, batch, seed):
    # Do not drop any examples, and do not pass a singleton to DeepLab ASPP BatchNorm.
    class NonSingleton(BatchSampler):
        def __iter__(self):
            chunks = iter(super().__iter__())
            pending = next(chunks, None)
            if pending is None:
                return
            for c in chunks:
                if len(c) == 1:
                    pending += c
                else:
                    yield pending
                    pending = c
            yield pending
    return NonSingleton(RandomSampler(dataset, generator=torch.Generator().manual_seed(seed)),
                        batch, drop_last=False)


def state_hash(model):
    h = hashlib.sha256()
    for key, val in sorted(model.state_dict().items()):
        h.update(key.encode())
        h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.inference_mode()
def segment_predictions(model, samples, batch, amp=True):
    model.eval()
    for data in make_eval_loader(samples, 224, batch, 0):
        with torch.autocast("cuda", enabled=amp):
            logits = model(data["image"].cuda(non_blocking=True))
        for i, gt in enumerate(data["mask"]):
            up = F.interpolate(logits[i:i+1].float(), size=gt.shape, mode="bilinear", align_corners=False)
            raw = (up.argmax(1)[0] == 1).cpu().numpy()
            prob = up.softmax(1)[0, 1].cpu().numpy()
            yield data["id"][i], gt > 0, raw, confidence(prob, raw)


@torch.inference_mode()
def presence_logits(model, samples, batch):
    model.eval()
    result = {}
    for data in make_eval_loader(samples, 224, batch, 0):
        z = model(data["image"].cuda()).flatten().float().cpu().numpy()
        result.update(zip(data["id"], map(float, z)))
    return result


def train_model(folder, name, init, parts, seed, epochs, patience, batch, smoke, repeat=False):
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder/"complete.json"
    ckpt = folder/"best.pt"
    if marker.exists():
        import json
        meta = json.loads(marker.read_text())
        for file in ("best.pt", "history.csv"):
            if digest(folder/file) != meta["files"][file]:
                raise RuntimeError("Damaged checkpoint/history: "+str(folder))
        return meta
    train.set_seed(seed)
    # Some CUDA operations may lack deterministic backward kernels. Warn and
    # record them; a repeated smoke test is an empirical gate, not a proof.
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = make_model(name, init).cuda()
    classifier = name == "presence"
    if classifier:
        ds = PresenceDataset(parts["train"], presence_transforms(seed))
        if len(set(ds.labels)) != 2:
            raise ValueError("Classifier source must contain normal and lesion scans")
        criterion = nn.BCEWithLogitsLoss()
    else:
        tf, _ = get_transforms(224)
        tf.set_random_seed(seed)
        ds = TrainDataset(parts["train"], tf)
        # Strong CNN comparator uses same optimization objective as Swin/ResNet U-Net.
        criterion = train.build_loss("focal_tversky").cuda()
    loader = DataLoader(ds, batch_sampler=batch_indices(ds, batch, seed), num_workers=0, pin_memory=True)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    val = parts["val"]
    if classifier:
        val_ds = PresenceDataset(val, get_transforms(224)[1])
        labels = np.asarray(val_ds.labels, float)
        if len(set(labels)) != 2:
            raise ValueError("Classifier validation requires both classes")
    best, best_epoch, bad = -float("inf"), 0, 0
    rows = []
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        for e in range(1, (1 if smoke else epochs)+1):
            model.train()
            loss_sum = n = 0
            for x, y in loader:
                x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                optim.zero_grad(set_to_none=True)
                with torch.autocast("cuda"):
                    logits = model(x)
                    loss = criterion(logits.flatten(), y.float()) if classifier else criterion(logits, y)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                n += len(x)
                loss_sum += loss.item()*len(x)
                if smoke:
                    break
            schedule.step()
            if classifier:
                z = presence_logits(model, val, batch)
                za = np.array([z[s.sample_id] for s in val])
                score = -float(np.mean(np.logaddexp(0., za)-labels*za))
            else:
                d = [image_record(raw, gt, False)["dice"] for _, gt, raw, _ in segment_predictions(model, val, batch) if gt.any()]
                if not d:
                    raise ValueError("No lesion in validation fold")
                score = float(np.mean(d))
            if not np.isfinite(score):
                raise FloatingPointError("Non-finite validation score")
            if score > best:
                best, best_epoch, bad = score, e, 0
                temp = ckpt.with_suffix(".tmp")
                torch.save(model.state_dict(), temp)
                temp.replace(ckpt)
            else:
                bad += 1
            rows.append(dict(epoch=e, training_loss=loss_sum/n, selection_score=score, selected=int(best_epoch==e)))
            print(folder.name, name, "epoch", e, "loss", round(loss_sum/n,4), "val", round(score,4), flush=True)
            if bad >= patience:
                break
    csv_out(folder/"history.csv", rows)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    meta = dict(name=name, seed=seed, best_epoch=best_epoch, best_score=best,
                selection=("negative_validation_BCE" if classifier else "native_validation_lesion_dice"),
                parameters=sum(p.numel() for p in model.parameters()), epochs=len(rows), smoke=smoke,
                seconds=time.perf_counter()-start, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                tensor_sha256=state_hash(model), deterministic_warn_only=True,
                deterministic_warnings=sorted({str(w.message).split(" (Triggered internally")[0][:500] for w in caught
                                                if "determin" in str(w.message).lower()}),
                files={f:digest(folder/f) for f in ("best.pt","history.csv")})
    dump(marker, meta)
    del model, optim, scaler, criterion, loader
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def load_trained(name, init, folder):
    m = make_model(name, init, pretrained=False)
    m.load_state_dict(torch.load(folder/"best.pt", map_location="cpu", weights_only=True))
    return m.cuda().eval()

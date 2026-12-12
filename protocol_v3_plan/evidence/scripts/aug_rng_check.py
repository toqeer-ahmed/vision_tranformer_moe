"""CPU check of augmentation randomness in protocol_v2 (no training, synthetic image).
Uses protocol_v2.data.get_transforms and the same DataLoader seeding as protocol_v2.train.
argv: repo_root"""
import sys, hashlib, random
sys.path.insert(0, sys.argv[1])
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from protocol_v2.data import get_transforms
from protocol_v2.train import set_seed, _worker_init

rng = np.random.default_rng(0)
IMG = (rng.random((300, 400, 3)) * 255).astype(np.uint8)
MSK = np.zeros((300, 400), np.uint8); MSK[100:200, 150:250] = 1

def first(b): return b[0]

class DS(Dataset):
    def __init__(self, tf): self.tf = tf
    def __len__(self): return 8
    def __getitem__(self, i):
        out = self.tf(image=IMG, mask=MSK)
        h = hashlib.md5(out["image"].numpy().tobytes()).hexdigest()[:8]
        wi = torch.utils.data.get_worker_info()
        return i, (wi.id if wi else -1), h

def run(seed, workers=2, epochs=2):
    set_seed(seed)
    tf, _ = get_transforms(224)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(DS(tf), batch_size=1, shuffle=True, num_workers=workers, worker_init_fn=_worker_init,
                    generator=g, collate_fn=first)
    return [[(i, w, h) for i, w, h in dl] for _ in range(epochs)]

if __name__ == "__main__":
    a = run(42); b = run(42)
    print("run A epoch1:", a[0]); print("run B epoch1:", b[0])
    print("same seed, two runs -> identical augmentation hashes:", [x[2] for x in a[0]] == [x[2] for x in b[0]])
    print("same image order in both runs:", [x[0] for x in a[0]] == [x[0] for x in b[0]])
    for name, r in (("A", a),):
        e1 = r[0]
        w0 = [h for _, w, h in e1 if w == 0]; w1 = [h for _, w, h in e1 if w == 1]
        print(f"run {name}: worker0 hash sequence == worker1 hash sequence:", w0 == w1)
        print(f"run {name}: epoch1 hash multiset == epoch2 hash multiset:", sorted(x[2] for x in r[0]) == sorted(x[2] for x in r[1]))
    print("epoch2 A:", a[1])

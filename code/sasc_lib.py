"""SASC-D-26-00971, revision 2: shared code for the patient-grouped 5-fold experiment.

Everything the notebook needs is here: data and metadata encoding (fitted on training patients only),
the hybrid ConvNeXt-ViT model and its single-backbone baselines, training/evaluation with saved
predictions, the U-Net and lesion enhancement, ABC and random search with an equal evaluation budget,
Grad-CAM for both backbones, and the statistics (patient-clustered bootstrap, factorial effects,
validation-selected thresholds).
"""
import glob, json, math, os, random, re, time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ======================================================================================
# Reproducibility
# ======================================================================================
def seed_all(seed: int = 42, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# ======================================================================================
# Metadata encoding: fitted on the training patients of each fold only
# ======================================================================================
META_CAT = ["sex", "anatom_site_general_challenge"]


@dataclass
class MetaEncoder:
    age_min: float
    age_max: float
    age_median: float
    cats: Dict[str, List[str]]

    @staticmethod
    def fit(df_train: pd.DataFrame) -> "MetaEncoder":
        age = pd.to_numeric(df_train["age_approx"], errors="coerce")
        cats = {c: sorted(df_train[c].dropna().astype(str).unique().tolist()) for c in META_CAT}
        return MetaEncoder(float(age.min()), float(age.max()), float(age.median()), cats)

    @property
    def dim(self):
        return 1 + sum(len(v) for v in self.cats.values())

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        age = pd.to_numeric(df["age_approx"], errors="coerce").fillna(self.age_median).values.astype(np.float32)
        rng = max(self.age_max - self.age_min, 1e-6)
        cols = [((age - self.age_min) / rng)[:, None]]
        for c in META_CAT:
            v = df[c].astype(str).values
            cols.append(np.stack([(v == k).astype(np.float32) for k in self.cats[c]], 1))
        return np.concatenate(cols, 1).astype(np.float32)


# ======================================================================================
# Dataset (images were resized once to 224 x 224; enhanced images live in a parallel folder)
# ======================================================================================
def build_transforms(train: bool):
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    norm = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    if train:
        return A.Compose([A.Resize(224, 224), A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                          A.Rotate(limit=15, p=0.5, border_mode=0),
                          A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02, p=0.5),
                          A.CoarseDropout(max_holes=8, max_height=16, max_width=16, p=0.3), norm, ToTensorV2()])
    return A.Compose([A.Resize(224, 224), norm, ToTensorV2()])


class LesionDS(Dataset):
    def __init__(self, df, img_dir, meta: np.ndarray, train: bool):
        self.files = df["image"].tolist(); self.y = df["target"].values.astype(np.float32)
        self.img_dir, self.meta, self.tf = img_dir, meta, build_transforms(train)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import cv2
        im = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, self.files[i])), cv2.COLOR_BGR2RGB)
        return self.tf(image=im)["image"], torch.from_numpy(self.meta[i]), torch.tensor(self.y[i])


def make_loader(ds, batch, shuffle, seed, workers=2):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      worker_init_fn=worker_init, generator=g, drop_last=False)


# ======================================================================================
# Models: hybrid ConvNeXt-ViT (optional metadata) and the two single-backbone baselines
# ======================================================================================
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scaling = base, r, alpha / max(1, r)
        self.A = nn.Parameter(torch.zeros(r, base.in_features)); self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.scaling * ((x @ self.A.t()) @ self.B.t())


def apply_lora(vit: nn.Module, r: int, alpha: float) -> int:
    n = 0
    for name, mod in list(vit.named_modules()):
        if name.endswith("attn.qkv") and isinstance(mod, nn.Linear):
            parent = vit
            for p in name.split(".")[:-1]:
                parent = getattr(parent, p)
            setattr(parent, "qkv", LoRALinear(mod, r, alpha)); n += 1
    return n


CONVNEXT = "convnext_tiny.fb_in22k_ft_in1k"
VIT = "vit_base_patch16_224.augreg_in21k_ft_in1k"


class Classifier(nn.Module):
    """backbones: 'hybrid' | 'convnext' | 'vit'; meta_dim = 0 -> no metadata branch."""

    def __init__(self, backbones="hybrid", meta_dim=0, dropout=0.2, lora_r=8, lora_alpha=8.0, pretrained=True):
        super().__init__()
        import timm
        self.backbones, self.meta_dim = backbones, meta_dim
        dim = 0
        self.convnext = self.vit = None
        if backbones in ("hybrid", "convnext"):
            self.convnext = timm.create_model(CONVNEXT, pretrained=pretrained, num_classes=0, global_pool="avg")
            dim += self.convnext.num_features
        if backbones in ("hybrid", "vit"):
            self.vit = timm.create_model(VIT, pretrained=pretrained, num_classes=0)
            self.lora_layers = apply_lora(self.vit, int(lora_r), float(lora_alpha)) if int(lora_r) > 0 else 0
            dim += self.vit.num_features
        self.meta = None
        if meta_dim > 0:
            self.meta = nn.Sequential(nn.Linear(meta_dim, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                                      nn.Dropout(dropout), nn.Linear(128, 64), nn.ReLU(inplace=True))
            dim += 64
        self.head = nn.Sequential(nn.Linear(dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, 1))

    def features(self, x, m):
        f = {}
        if self.convnext is not None:
            f["convnext"] = self.convnext(x)
        if self.vit is not None:
            f["vit"] = self.vit(x)
        if self.meta is not None:
            f["meta"] = self.meta(m)
        return f

    def forward(self, x, m, zero: Optional[str] = None):
        f = self.features(x, m)
        if zero is not None and zero in f:          # branch ablation at test time
            f[zero] = torch.zeros_like(f[zero])
        return self.head(torch.cat(list(f.values()), 1)).squeeze(1)


# ======================================================================================
# Training and evaluation
# ======================================================================================
@dataclass
class RunConfig:
    name: str
    backbones: str = "hybrid"
    use_meta: bool = False
    images: str = "img224"          # or imgseg224
    lr: float = 1e-5
    dropout: float = 0.2
    lora_r: int = 8
    lora_alpha: float = 8.0
    epochs: int = 5
    batch: int = 16
    weight_decay: float = 1e-4
    seed: int = 42
    amp: bool = True


def predict(model, loader, device, zero=None, amp=True):
    model.eval(); out = []
    with torch.no_grad():
        for x, m, _ in loader:
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
                out.append(torch.sigmoid(model(x.to(device), m.to(device), zero=zero).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_run(cfg: RunConfig, df_tr, df_va, df_te, cache_dir, out_dir, extra_eval: Optional[Dict[str, pd.DataFrame]] = None,
              pretrained=True, workers=2, hook=None):
    """Train one model, keep the epoch with the lowest validation loss, save predictions for
    validation, test and any extra evaluation sets. `hook(model, ctx)` runs after training (Grad-CAM etc.)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(cfg.seed)
    t0 = time.time()
    enc = MetaEncoder.fit(df_tr)
    meta = lambda d: enc.transform(d) if cfg.use_meta else np.zeros((len(d), 1), np.float32)
    img_dir = os.path.join(cache_dir, cfg.images)
    dl_tr = make_loader(LesionDS(df_tr, img_dir, meta(df_tr), True), cfg.batch, True, cfg.seed, workers)
    dl_va = make_loader(LesionDS(df_va, img_dir, meta(df_va), False), 32, False, cfg.seed, workers)
    model = Classifier(cfg.backbones, enc.dim if cfg.use_meta else 0, cfg.dropout, cfg.lora_r, cfg.lora_alpha, pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device == "cuda")
    hist, best, best_state = [], float("inf"), None
    for ep in range(cfg.epochs):
        model.train(); tl, n = 0.0, 0
        for x, m, y in dl_tr:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.amp and device == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(x, m).float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); n += len(y)
        pv = predict(model, dl_va, device, amp=cfg.amp)
        vl = float(F.binary_cross_entropy(torch.tensor(pv).clamp(1e-7, 1 - 1e-7), torch.tensor(df_va["target"].values, dtype=torch.float32)))
        hist.append({"epoch": ep + 1, "train_loss": tl / max(n, 1), "val_loss": vl})
        if vl < best:
            best, best_state = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    os.makedirs(out_dir, exist_ok=True)
    sets = {"val": df_va, "test": df_te, **(extra_eval or {})}
    for nm, d in sets.items():
        if len(d) == 0:
            continue
        dl = make_loader(LesionDS(d, img_dir, meta(d), False), 32, False, cfg.seed, workers)
        p = pd.DataFrame({"image": d["image"].values, "patient_id": d["patient_id"].values,
                          "y_true": d["target"].values.astype(int), "y_prob": predict(model, dl, device, amp=cfg.amp)})
        p.to_csv(os.path.join(out_dir, f"{nm}_predictions.csv"), index=False)
    # branch ablation on the test set (zero one branch's features)
    abl = {}
    if (cfg.backbones == "hybrid" or cfg.use_meta) and len(df_te) and df_te["target"].nunique() == 2:
        dl_te = make_loader(LesionDS(df_te, img_dir, meta(df_te), False), 32, False, cfg.seed, workers)
        from sklearn.metrics import roc_auc_score
        y = df_te["target"].values
        base = roc_auc_score(y, predict(model, dl_te, device, amp=cfg.amp))
        abl["full"] = base
        for br in ["convnext", "vit", "meta"]:
            if (br == "meta" and cfg.use_meta) or (br != "meta" and cfg.backbones == "hybrid"):
                abl[f"without_{br}"] = roc_auc_score(y, predict(model, dl_te, device, zero=br, amp=cfg.amp))
    info = {"config": asdict(cfg), "history": hist, "best_epoch": int(np.argmin([h["val_loss"] for h in hist]) + 1),
            "minutes": (time.time() - t0) / 60, "n_train": len(df_tr), "n_val": len(df_va), "n_test": len(df_te),
            "trainable_params": int(sum(p.numel() for p in params)), "total_params": int(sum(p.numel() for p in model.parameters())),
            "meta_encoder": asdict(enc) if cfg.use_meta else None, "branch_ablation_test_auroc": abl,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "torch": torch.__version__}
    if hook is not None:
        info["hook"] = hook(model, dict(cfg=cfg, enc=enc, img_dir=img_dir, df_te=df_te, out_dir=out_dir, device=device, meta=meta))
    save_json(info, os.path.join(out_dir, "run_info.json"))
    del model; torch.cuda.empty_cache()
    return info


# ======================================================================================
# Hyperparameter search: ABC and random search with the same number of objective evaluations
# ======================================================================================
SPACE = {"lr": ("log", 1e-6, 3e-4), "dropout": ("lin", 0.0, 0.5), "lora_r": ("choice", [0, 4, 8]), "lora_alpha": ("lin", 4.0, 16.0)}


def _sample(rng):
    p = {}
    for k, (kind, *a) in SPACE.items():
        if kind == "log":
            p[k] = float(10 ** rng.uniform(math.log10(a[0]), math.log10(a[1])))
        elif kind == "lin":
            p[k] = float(rng.uniform(a[0], a[1]))
        else:
            p[k] = float(rng.choice(a[0]))
    return p


def _clip(k, v):
    kind, *a = SPACE[k]
    if kind == "choice":
        return float(min(a[0], key=lambda c: abs(c - v)))
    return float(min(max(v, a[0]), a[1]))


class CountedObjective:
    def __init__(self, fn, budget):
        self.fn, self.budget, self.log, self.t0 = fn, budget, [], time.time()

    def __call__(self, p):
        if len(self.log) >= self.budget:
            raise StopIteration
        t = time.time(); s = float(self.fn(p))
        self.log.append({"eval": len(self.log) + 1, "params": p, "score": s, "seconds": time.time() - t})
        return s

    @property
    def best(self):
        b = min(self.log, key=lambda r: r["score"]); return b["params"], b["score"]


def abc_search(obj: CountedObjective, pop=4, limit=3, seed=42):
    """Standard ABC (employed, onlooker, scout phases); stops when the evaluation budget is used."""
    rng = random.Random(seed); keys = list(SPACE)
    try:
        X = [_sample(rng) for _ in range(pop)]; J = [obj(x) for x in X]; trials = [0] * pop

        def neighbour(i):
            k = rng.choice([j for j in range(pop) if j != i])
            return {key: _clip(key, X[i][key] + rng.uniform(-1, 1) * (X[i][key] - X[k][key])) for key in keys}

        while True:
            for i in range(pop):                                   # employed bees
                c = neighbour(i); jc = obj(c)
                if jc < J[i]: X[i], J[i], trials[i] = c, jc, 0
                else: trials[i] += 1
            fit = np.array([1 / (1 + j) for j in J]); prob = fit / fit.sum()
            for _ in range(pop):                                   # onlooker bees
                i = int(rng.choices(range(pop), weights=prob)[0]); c = neighbour(i); jc = obj(c)
                if jc < J[i]: X[i], J[i], trials[i] = c, jc, 0
                else: trials[i] += 1
            for i in range(pop):                                   # scouts
                if trials[i] > limit:
                    X[i] = _sample(rng); J[i] = obj(X[i]); trials[i] = 0
    except StopIteration:
        pass
    return obj.best


def random_search(obj: CountedObjective, seed=42):
    rng = random.Random(seed + 1)
    try:
        while True:
            obj(_sample(rng))
    except StopIteration:
        pass
    return obj.best


# ======================================================================================
# U-Net (ISIC 2018 Task 1) and segmentation-guided lesion enhancement
# ======================================================================================
def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ch=(32, 64, 128, 256, 512)):
        super().__init__()
        self.down = nn.ModuleList(); c_in = 3
        for c in ch:
            self.down.append(_block(c_in, c)); c_in = c
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(len(ch) - 1, 0, -1)])
        self.dec = nn.ModuleList([_block(ch[i - 1] * 2, ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < len(self.down) - 1:
                skips.append(x); x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x); x = dec(torch.cat([x, skips.pop()], 1))
        return self.out(x)


def dice_iou(pred, gt, eps=1e-7):
    inter = (pred * gt).sum(); s = pred.sum() + gt.sum()
    return float((2 * inter + eps) / (s + eps)), float((inter + eps) / (s - inter + eps))


def _read_mask(path, size):
    import cv2
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)


def _read_img(path, size):
    import cv2
    im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)


MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def _to_tensor(im):
    return torch.from_numpy(((im.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))


class SegDS(Dataset):
    def __init__(self, pairs, size=224, train=False):
        self.pairs, self.size, self.train = pairs, size, train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        _, ip, mp = self.pairs[i]
        im, m = _read_img(ip, self.size), _read_mask(mp, self.size)
        if self.train:
            if random.random() < 0.5: im, m = im[:, ::-1], m[:, ::-1]
            if random.random() < 0.5: im, m = im[::-1], m[::-1]
            k = random.randint(0, 3); im, m = np.rot90(im, k), np.rot90(m, k)
        return _to_tensor(np.ascontiguousarray(im)), torch.from_numpy(np.ascontiguousarray(m))[None]


def seg_loss(logits, m, eps=1.0):
    p = torch.sigmoid(logits)
    dice = (2 * (p * m).sum((1, 2, 3)) + eps) / (p.sum((1, 2, 3)) + m.sum((1, 2, 3)) + eps)
    return (1 - dice).mean() + F.binary_cross_entropy_with_logits(logits, m)


def eval_seg(net, pairs, device, size=224, batch=16):
    net.eval(); d, j = [], []
    dl = DataLoader(SegDS(pairs, size), batch_size=batch, num_workers=2)
    with torch.no_grad():
        for x, m in dl:
            p = (torch.sigmoid(net(x.to(device))) > 0.5).float().cpu().numpy()
            for a, b in zip(p, m.numpy()):
                di, io = dice_iou(a, b); d.append(di); j.append(io)
    return float(np.mean(d)), float(np.mean(j)), d, j


def train_unet(pairs, out_dir, seed=42, epochs=30, batch=16):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seed_all(seed, deterministic=False)
    rng = np.random.RandomState(seed); idx = rng.permutation(len(pairs))
    n_va = n_te = int(round(0.1 * len(pairs)))
    te, va, tr = [pairs[i] for i in idx[:n_te]], [pairs[i] for i in idx[n_te:n_te + n_va]], [pairs[i] for i in idx[n_te + n_va:]]
    net = UNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    dl = DataLoader(SegDS(tr, train=True), batch_size=batch, shuffle=True, num_workers=2, worker_init_fn=worker_init)
    best, state, hist = -1, None, []
    for ep in range(epochs):
        net.train(); tl = 0
        for x, m in dl:
            x, m = x.to(device), m.to(device); opt.zero_grad()
            loss = seg_loss(net(x), m); loss.backward(); opt.step(); tl += loss.item() * len(x)
        sch.step(); vd, vj, _, _ = eval_seg(net, va, device)
        hist.append({"epoch": ep + 1, "train_loss": tl / len(tr), "val_dice": vd, "val_iou": vj})
        if vd > best:
            best, state = vd, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    td, tj, tdl, tjl = eval_seg(net, te, device)
    res = {"n_pairs": len(pairs), "split_train_val_test": [len(tr), len(va), len(te)], "params_M": sum(p.numel() for p in net.parameters()) / 1e6,
           "best_val_dice": best, "best_epoch": int(np.argmax([h["val_dice"] for h in hist]) + 1),
           "test_dice": td, "test_iou": tj, "test_dice_sd": float(np.std(tdl)), "test_iou_sd": float(np.std(tjl)),
           "test_dice_p10": float(np.percentile(tdl, 10)), "test_fraction_dice_below_0.7": float(np.mean(np.array(tdl) < 0.7)),
           "history": hist, "test_ids": [p[0] for p in te]}
    save_json(res, os.path.join(out_dir, "segmentation_metrics.json"))
    torch.save(state, os.path.join(out_dir, "unet.pt"))
    return net, res


def predict_masks(net, imgs448: np.ndarray, device):
    net.eval()
    x = torch.stack([_to_tensor(cv2_resize(im, 224)) for im in imgs448]).to(device)
    with torch.no_grad():
        p = torch.sigmoid(net(x)).cpu().numpy()[:, 0]
    return p


def cv2_resize(im, s, nearest=False):
    import cv2
    return cv2.resize(im, (s, s), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)


def enhance_one(im448: np.ndarray, prob224: np.ndarray, margin=0.075):
    """Largest connected component of the 0.5-thresholded mask, box enlarged by 7.5% per side, crop,
    resize to 224, soft focus x * (0.5 + 0.5 M). Returns (image224, mask224 or None, lesion_found)."""
    import cv2
    m = (cv2.resize(prob224, (448, 448), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return cv2_resize(im448, 224), None, False
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])); m = (lab == k).astype(np.uint8)
    x, y, w, h = stats[k, :4]
    x0, y0 = max(0, int(x - margin * w)), max(0, int(y - margin * h))
    x1, y1 = min(448, int(x + w + margin * w)), min(448, int(y + h + margin * h))
    crop, mc = cv2_resize(im448[y0:y1, x0:x1], 224), cv2_resize(m[y0:y1, x0:x1].astype(np.float32), 224, nearest=True)
    out = (crop.astype(np.float32) * (0.5 + 0.5 * mc[..., None])).clip(0, 255).astype(np.uint8)
    return out, mc, True


def enhance_folder(net, files, src448, dst224, batch=32, examples_path=None):
    import cv2
    device = next(net.parameters()).device
    os.makedirs(dst224, exist_ok=True); found = 0; area = []; ex = []
    for b in range(0, len(files), batch):
        chunk = [f for f in files[b:b + batch]]
        todo = [f for f in chunk if not os.path.exists(os.path.join(dst224, f))]
        if not todo:
            continue
        ims = [cv2.cvtColor(cv2.imread(os.path.join(src448, f)), cv2.COLOR_BGR2RGB) for f in todo]
        probs = predict_masks(net, ims, device)
        for f, im, p in zip(todo, ims, probs):
            out, mc, ok = enhance_one(im, p); found += ok
            area.append(float((p > 0.5).mean()))
            cv2.imwrite(os.path.join(dst224, f), cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            if examples_path and len(ex) < 6 and ok:
                ex.append((im, p, out))
    if examples_path and ex:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(ex), 3, figsize=(7.5, 2.5 * len(ex)))
        for r, (im, p, out) in enumerate(ex):
            for c, (img, t) in enumerate([(im, "image"), (p > 0.5, "predicted mask"), (out, "enhanced")]):
                ax[r, c].imshow(img, cmap="gray" if c == 1 else None); ax[r, c].axis("off")
                if r == 0: ax[0, c].set_title(t)
        plt.tight_layout(); plt.savefig(examples_path, dpi=150); plt.close()
    return {"processed": len(area), "lesion_found": int(found), "mean_mask_fraction": float(np.mean(area)) if area else None}


# ======================================================================================
# Locating ISIC 2018 Task 1 and PH2 image/mask pairs anywhere under /kaggle/input
# ======================================================================================
def _is_binary_png(path):
    import cv2
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        return False
    m = cv2.resize(m, (64, 64), interpolation=cv2.INTER_NEAREST)
    return len(np.unique(m)) <= 3


def find_isic2018_pairs(root="/kaggle/input"):
    imgs, masks = {}, {}
    for p in glob.glob(os.path.join(root, "**", "ISIC_*"), recursive=True):
        if "siim-isic" in p.lower() or "2020" in p:
            continue
        m = re.search(r"(ISIC_\d{7})", os.path.basename(p))
        if not m:
            continue
        key, low = m.group(1), p.lower()
        if low.endswith(".jpg"):
            imgs.setdefault(key, p)
        elif low.endswith(".png") and ("segmentation" in low or "mask" in low or "groundtruth" in low or "gt" in os.path.dirname(low)):
            masks.setdefault(key, p)
    pairs = [(k, imgs[k], masks[k]) for k in sorted(set(imgs) & set(masks))]
    if len(pairs) < 2000:      # fallback: any binary png sharing an id with a jpg
        for p in glob.glob(os.path.join(root, "**", "ISIC_*.png"), recursive=True):
            k = re.search(r"(ISIC_\d{7})", p)
            if k and k.group(1) in imgs and k.group(1) not in masks and _is_binary_png(p):
                masks[k.group(1)] = p
        pairs = [(k, imgs[k], masks[k]) for k in sorted(set(imgs) & set(masks))]
    return pairs


def find_ph2_pairs(root="/kaggle/input"):
    imgs, masks = {}, {}
    for p in glob.glob(os.path.join(root, "**", "*IMD*"), recursive=True):
        if os.path.isdir(p):
            continue
        m = re.search(r"(IMD\d{3})", p)
        if not m:
            continue
        low = p.lower(); k = m.group(1)
        if "lesion" in low:
            masks.setdefault(k, p)
        elif "roi" in low:
            continue
        elif "dermoscopic" in low or re.search(r"imd\d{3}\.(bmp|jpg|png)$", low):
            imgs.setdefault(k, p)
    return [(k, imgs[k], masks[k]) for k in sorted(set(imgs) & set(masks))]


# ======================================================================================
# Grad-CAM for the ConvNeXt branch (last stage) and the ViT branch (last block, patch tokens)
# ======================================================================================
class GradCAM:
    def __init__(self, model, branch):
        self.model, self.branch, self.act, self.grad = model, branch, None, None
        layer = model.convnext.stages[-1] if branch == "convnext" else model.vit.blocks[-1].norm1
        self.h1 = layer.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        self.h2 = layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, x, m):
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logit = self.model(x, m); logit.sum().backward()
        a, g = self.act.detach().float(), self.grad.detach().float()
        if self.branch == "vit":            # (B, 1+196, C) -> (B, C, 14, 14)
            a, g = a[:, -196:], g[:, -196:]
            s = int(math.sqrt(a.shape[1])); a = a.transpose(1, 2).reshape(a.shape[0], -1, s, s); g = g.transpose(1, 2).reshape_as(a)
        w = g.mean((2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mn, mx = cam.flatten(1).min(1)[0][:, None, None], cam.flatten(1).max(1)[0][:, None, None]
        return ((cam - mn) / (mx - mn + 1e-8)).cpu().numpy(), torch.sigmoid(logit.detach()).cpu().numpy()

    def close(self):
        self.h1.remove(); self.h2.remove()


def cam_scores(cam, mask):
    """energy inside the mask (share of total activation) and pointing game (maximum inside the mask)."""
    e = float((cam * mask).sum() / (cam.sum() + 1e-8))
    iy, ix = np.unravel_index(np.argmax(cam), cam.shape)
    return e, float(mask[iy, ix] > 0)


# ======================================================================================
# Statistics on pooled out-of-fold predictions
# ======================================================================================
def auc_fast(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s)


def cluster_bootstrap(df, fn, B=2000, seed=42):
    """df has columns patient_id plus whatever fn needs; resample patients with replacement."""
    rng = np.random.default_rng(seed)
    groups = df.groupby("patient_id").indices; keys = np.array(list(groups.keys()))
    idx_lists = [groups[k] for k in keys]; out = []
    for _ in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        idx = np.concatenate([idx_lists[i] for i in pick])
        d = df.iloc[idx]
        if d["y_true"].nunique() < 2:
            continue
        out.append(fn(d))
    return np.array(out)


def ci(a, alpha=0.05):
    return float(np.percentile(a, 100 * alpha / 2)), float(np.percentile(a, 100 * (1 - alpha / 2)))


def boot_p(diffs):
    """two-sided bootstrap p for H0: difference = 0 (percentile method)."""
    d = np.asarray(diffs); p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(min(1.0, max(p, 1 / len(d))))


def threshold_for(y, s, rule, target=None):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, s)
    if rule == "youden":
        return float(thr[np.argmax(tpr - fpr)])
    if rule == "spec":           # smallest threshold reaching specificity >= target
        ok = np.where(1 - fpr >= target)[0]; return float(thr[ok[-1]])
    if rule == "sens":           # largest threshold reaching sensitivity >= target
        ok = np.where(tpr >= target)[0]; return float(thr[ok[0]])
    raise ValueError(rule)


def op_metrics(y, s, t, prevalence=None):
    p = s >= t; tp = int((p & (y == 1)).sum()); fn = int((~p & (y == 1)).sum())
    tn = int((~p & (y == 0)).sum()); fp = int((p & (y == 0)).sum())
    sen = tp / max(tp + fn, 1); spe = tn / max(tn + fp, 1); ppv = tp / max(tp + fp, 1)
    out = {"threshold": t, "TP": tp, "FN": fn, "TN": tn, "FP": fp, "sensitivity": sen, "specificity": spe, "PPV": ppv}
    if prevalence is not None:
        den = sen * prevalence + (1 - spe) * (1 - prevalence)
        out[f"PPV_at_prev_{prevalence}"] = sen * prevalence / den if den > 0 else float("nan")
    return out

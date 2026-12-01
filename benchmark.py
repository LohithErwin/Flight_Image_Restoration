import os, time, random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import segmentation_models_pytorch as smp

REPO_ID   = "DEEL-AI/LARD_V2"
N_TRAIN   = 2000
N_VAL     = 300
N_TEST    = 300
IMG_SIZE  = 256
SEG_EPOCHS = 10
BATCH     = 16
SEED      = 42

RAW_DIR = Path("/tmp/lard_raw")
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("output")
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

TOKEN = os.environ.get("HF_TOKEN")
try:
    from kaggle_secrets import UserSecretsClient
    TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass


api = HfApi(token=TOKEN)
repo_files = api.list_repo_files(REPO_ID, repo_type="dataset")
repo_set = set(repo_files)
csv_files = [f for f in repo_files if f.endswith(".csv")]
image_by_name = {os.path.basename(f): f for f in repo_files
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))}
print(f"{len(repo_files)} files in repo, {len(csv_files)} CSV label files")

snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=["*.csv"],
                  local_dir=RAW_DIR, token=TOKEN)

tables = []
for f in csv_files:
    t = pd.read_csv(RAW_DIR / f, sep=";")
    t["split"] = "test" if "test" in f.lower() else "train"
    tables.append(t)
meta = pd.concat(tables, ignore_index=True)
print("Columns in the CSV files:", list(meta.columns))

path_col    = "image"
airport_col = "airport"
corner_cols = ["x_TL", "y_TL", "x_TR", "y_TR", "x_BR", "y_BR", "x_BL", "y_BL"]

meta = meta.dropna(subset=corner_cols)

def find_in_repo(p):
    p = str(p).replace("\\", "/").lstrip("./")
    if p in repo_set:
        return p
    if "images/" + p in repo_set:
        return "images/" + p
    return image_by_name.get(os.path.basename(p))

meta["repo_path"] = meta[path_col].map(find_in_repo)
meta = meta.dropna(subset=["repo_path"])

train_pool = meta[meta["split"] == "train"]
test_pool  = meta[meta["split"] == "test"]
airports = sorted(train_pool[airport_col].unique())
random.shuffle(airports)
val_airports = set(airports[:max(1, len(airports) // 7)])
val_pool   = train_pool[train_pool[airport_col].isin(val_airports)]
train_pool = train_pool[~train_pool[airport_col].isin(val_airports)]

def pick(pool, n):
    return pool.sample(n=min(n, len(pool)), random_state=SEED)

train_rows, val_rows, test_rows = pick(train_pool, N_TRAIN), pick(val_pool, N_VAL), pick(test_pool, N_TEST)
print(f"Selected: train {len(train_rows)}, val {len(val_rows)}, test {len(test_rows)}")

def download(repo_path):
    try:
        return hf_hub_download(REPO_ID, repo_path, repo_type="dataset", local_dir=RAW_DIR, token=TOKEN)
    except Exception as e:
        print("Download failed:", repo_path, e)
        return None

all_paths = pd.concat([train_rows, val_rows, test_rows])["repo_path"].unique().tolist()
with ThreadPoolExecutor(16) as pool:
    local_files = list(tqdm(pool.map(download, all_paths), total=len(all_paths), desc="Downloading"))
local_path = dict(zip(all_paths, local_files))


def load_image_and_mask(row):
    file = local_path.get(row["repo_path"])
    img = cv2.imread(file) if file else None
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    pts = np.array([[row[corner_cols[i]], row[corner_cols[i + 1]]] for i in range(0, 8, 2)], np.float32)
    pts[:, 0] *= IMG_SIZE / w
    pts[:, 1] *= IMG_SIZE / h

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    hull = cv2.convexHull(pts.round().astype(np.int32))
    cv2.fillPoly(mask, [hull], 1)
    if mask.sum() == 0:
        return None
    return img, mask

def build_set(rows, name):
    imgs, masks = [], []
    for _, row in tqdm(rows.iterrows(), total=len(rows), desc=f"Preparing {name}"):
        out = load_image_and_mask(row)
        if out is not None:
            imgs.append(out[0]); masks.append(out[1])
    return np.stack(imgs), np.stack(masks)

X_train, M_train = build_set(train_rows, "train")
X_val,   M_val   = build_set(val_rows, "val")
X_test,  M_test  = build_set(test_rows, "test")
print("Shapes:", X_train.shape, X_val.shape, X_test.shape)


def add_fog(img, rng):
    h = img.shape[0]
    distance = np.linspace(1.0, 0.2, h)[:, None, None]
    thickness = rng.uniform(1.5, 3.0)
    visibility = np.exp(-thickness * distance)
    fog_color = rng.uniform(0.75, 0.95)
    return img * visibility + fog_color * (1 - visibility)

def add_rain(img, rng):
    h, w = img.shape[:2]
    drops = (rng.random((h, w)) < rng.uniform(0.004, 0.01)).astype(np.float32)
    length = int(rng.integers(7, 17)) | 1
    kernel = np.zeros((length, length), np.float32)
    kernel[:, length // 2] = 1
    angle = rng.uniform(-20, 20)
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, M, (length, length))
    kernel /= max(kernel.sum(), 1e-6)
    streaks = cv2.filter2D(drops, -1, kernel)
    streaks = np.clip(streaks / (streaks.max() + 1e-6) * 2, 0, 1) * 0.8
    out = img * 0.85 + 0.1
    return out + streaks[..., None] * (1 - out)

def add_lowlight(img, rng):
    dark = (img ** 2.2) * rng.uniform(0.05, 0.2)
    noisy = dark + rng.normal(0, 0.01, img.shape)
    return np.clip(noisy, 0, 1) ** (1 / 2.2)

WEATHER = {"fog": add_fog, "rain": add_rain, "lowlight": add_lowlight}
TYPES = list(WEATHER)

def degrade(img_u8, kind, rng):
    x = img_u8.astype(np.float32) / 255.0
    y = WEATHER[kind](x, rng)
    return (np.clip(y, 0, 1) * 255).round().astype(np.uint8)

test_deg = {}
for k, kind in enumerate(TYPES):
    rng = np.random.default_rng(SEED + k)
    test_deg[kind] = np.stack([degrade(im, kind, rng) for im in X_test])

rng = np.random.default_rng(SEED + 100)
X_val_deg = np.stack([degrade(im, TYPES[i % 3], rng) for i, im in enumerate(X_val)])


def to_tensor(imgs_u8):
    return torch.from_numpy(imgs_u8).permute(0, 3, 1, 2).float() / 255.0

def mask_tensor(masks):
    return torch.from_numpy(masks).float()[:, None]

class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = smp.Unet("resnet34", encoder_weights="imagenet", classes=1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

@torch.no_grad()
def iou_scores(images_u8, masks, restorer=None):
    seg.eval()
    scores = []
    for i in range(0, len(images_u8), BATCH):
        x = to_tensor(images_u8[i:i + BATCH]).to(DEVICE)
        y = mask_tensor(masks[i:i + BATCH]).to(DEVICE)
        if restorer is not None:
            x = restorer(x)
        pred = (seg(x) > 0).float()
        inter = (pred * y).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) - inter
        scores.append(((inter + 1e-7) / (union + 1e-7)).cpu().numpy())
    return np.concatenate(scores)

seg = Segmenter().to(DEVICE)
optimizer = torch.optim.AdamW(seg.parameters(), lr=3e-4)
bce_loss  = nn.BCEWithLogitsLoss()
dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

best_iou = -1
for epoch in range(SEG_EPOCHS):
    seg.train()
    order = np.random.permutation(len(X_train))
    losses = []
    for i in tqdm(range(0, len(order) - BATCH + 1, BATCH), desc=f"Segmenter epoch {epoch + 1}", leave=False):
        idx = order[i:i + BATCH]
        x, y = to_tensor(X_train[idx]), mask_tensor(M_train[idx])
        if random.random() < 0.5:
            x, y = x.flip(3), y.flip(3)
        x, y = x.to(DEVICE), y.to(DEVICE)

        logits = seg(x)
        loss = bce_loss(logits, y) + dice_loss(logits, y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        losses.append(loss.item())

    val_iou = iou_scores(X_val, M_val).mean()
    print(f"Segmenter epoch {epoch + 1}: loss {np.mean(losses):.4f}  val IoU {val_iou:.4f}")
    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(seg.state_dict(), OUT_DIR / "segmenter.pt")

seg.load_state_dict(torch.load(OUT_DIR / "segmenter.pt", map_location=DEVICE))
seg.eval()
for p in seg.parameters():
    p.requires_grad_(False)
print(f"Best clean val IoU: {best_iou:.4f}")


def conv_block(c_in, c_out):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(inplace=True))

class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2, self.enc3 = conv_block(3, 32), conv_block(32, 64), conv_block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.up2, self.dec2 = nn.ConvTranspose2d(128, 64, 2, stride=2), conv_block(128, 64)
        self.up1, self.dec1 = nn.ConvTranspose2d(64, 32, 2, stride=2), conv_block(64, 32)
        self.out = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return (x + self.out(d1)).clamp(0, 1)


BENCH_EPOCHS = 10
BENCH_BATCH  = 8
LR           = 3e-4
TASK_WEIGHT  = 0.1

METHODS = ["none", "classical", "dncnn", "unet", "nafnet", "restormer", "taskaware"]

def seed_everything(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def dehaze(img):
    x = img.astype(np.float32) / 255.0
    kernel = np.ones((15, 15), np.uint8)
    dark = cv2.erode(x.min(axis=2), kernel)
    brightest = np.argsort(dark.ravel())[-max(1, dark.size // 1000):]
    A = x.reshape(-1, 3)[brightest].mean(axis=0)
    t = 1 - 0.95 * cv2.erode((x / A).min(axis=2), kernel)
    t = cv2.GaussianBlur(t, (0, 0), 5)
    t = np.clip(t, 0.1, 1)[..., None]
    J = (x - A) / t + A
    return (np.clip(J, 0, 1) * 255).astype(np.uint8)

def clahe(img, clip=2.0):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def derain(img):
    return clahe(cv2.medianBlur(img, 5), 1.5)

def brighten(img):
    x = img.astype(np.float32) / 255.0
    gamma = np.clip(np.log(0.45) / np.log(max(x.mean(), 1e-3)), 0.2, 1.0)
    y = (np.clip(x ** gamma, 0, 1) * 255).astype(np.uint8)
    y = cv2.fastNlMeansDenoisingColored(y, None, 10, 10, 7, 21)
    return clahe(y, 1.5)

def classical_restore(img, kind):
    if kind == "fog":
        return dehaze(img)
    if kind == "rain":
        return derain(img)
    if kind == "lowlight":
        return brighten(img)
    return img


class DnCNN(nn.Module):
    def __init__(self, depth=12, ch=64):
        super().__init__()
        layers = [nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(ch, 3, 3, padding=1)]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return (x - self.body(x)).clamp(0, 1)

def simple_gate(x):
    a, b = x.chunk(2, dim=1)
    return a * b

class NAFBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm1 = nn.GroupNorm(1, c)
        self.expand = nn.Conv2d(c, 2 * c, 1)
        self.depthwise = nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c)
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(c, c, 1))
        self.project = nn.Conv2d(c, c, 1)
        self.norm2 = nn.GroupNorm(1, c)
        self.ffn_in = nn.Conv2d(c, 2 * c, 1)
        self.ffn_out = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        y = simple_gate(self.depthwise(self.expand(self.norm1(x))))
        y = y * self.attention(y)
        x = x + self.project(y) * self.beta
        y = simple_gate(self.ffn_in(self.norm2(x)))
        return x + self.ffn_out(y) * self.gamma

class NAFNet(nn.Module):
    def __init__(self, w=32):
        super().__init__()
        self.intro = nn.Conv2d(3, w, 3, padding=1)
        self.enc1, self.down1 = NAFBlock(w), nn.Conv2d(w, 2 * w, 2, stride=2)
        self.enc2, self.down2 = NAFBlock(2 * w), nn.Conv2d(2 * w, 4 * w, 2, stride=2)
        self.middle = nn.Sequential(NAFBlock(4 * w), NAFBlock(4 * w))
        self.up2 = nn.Sequential(nn.Conv2d(4 * w, 8 * w, 1), nn.PixelShuffle(2))
        self.dec2 = NAFBlock(2 * w)
        self.up1 = nn.Sequential(nn.Conv2d(2 * w, 4 * w, 1), nn.PixelShuffle(2))
        self.dec1 = NAFBlock(w)
        self.ending = nn.Conv2d(w, 3, 3, padding=1)

    def forward(self, x):
        e1 = self.enc1(self.intro(x))
        e2 = self.enc2(self.down1(e1))
        m = self.middle(self.down2(e2))
        d2 = self.dec2(self.up2(m) + e2)
        d1 = self.dec1(self.up1(d2) + e1)
        return (x + self.ending(d1)).clamp(0, 1)

class ChannelAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, 3 * dim, 1)
        self.qkv_dw = nn.Conv2d(3 * dim, 3 * dim, 3, padding=1, groups=3 * dim)
        self.project = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        q, k, v = [t.reshape(b, self.heads, c // self.heads, h * w) for t in (q, k, v)]
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1) * self.temperature).softmax(dim=-1)
        return self.project((attn @ v).reshape(b, c, h, w))

class GatedFeedForward(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.inp = nn.Conv2d(dim, 4 * dim, 1)
        self.dw = nn.Conv2d(4 * dim, 4 * dim, 3, padding=1, groups=4 * dim)
        self.out = nn.Conv2d(2 * dim, dim, 1)

    def forward(self, x):
        a, b = self.dw(self.inp(x)).chunk(2, dim=1)
        return self.out(F.gelu(a) * b)

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1, self.attn = nn.GroupNorm(1, dim), ChannelAttention(dim, heads)
        self.norm2, self.ffn = nn.GroupNorm(1, dim), GatedFeedForward(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))

class RestormerLite(nn.Module):
    def __init__(self, d=24):
        super().__init__()
        down = lambda c: nn.Sequential(nn.Conv2d(c, c // 2, 3, padding=1), nn.PixelUnshuffle(2))
        up   = lambda c: nn.Sequential(nn.Conv2d(c, c * 2, 3, padding=1), nn.PixelShuffle(2))
        self.embed = nn.Conv2d(3, d, 3, padding=1)
        self.enc1, self.down1 = TransformerBlock(d, 1), down(d)
        self.enc2, self.down2 = TransformerBlock(2 * d, 2), down(2 * d)
        self.middle = nn.Sequential(TransformerBlock(4 * d, 4), TransformerBlock(4 * d, 4))
        self.up2, self.reduce2 = up(4 * d), nn.Conv2d(4 * d, 2 * d, 1)
        self.dec2 = TransformerBlock(2 * d, 2)
        self.up1 = up(2 * d)
        self.dec1 = TransformerBlock(2 * d, 1)
        self.out = nn.Conv2d(2 * d, 3, 3, padding=1)

    def forward(self, x):
        e1 = self.enc1(self.embed(x))
        e2 = self.enc2(self.down1(e1))
        m = self.middle(self.down2(e2))
        d2 = self.dec2(self.reduce2(torch.cat([self.up2(m), e2], dim=1)))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return (x + self.out(d1)).clamp(0, 1)

def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_restorer(name, model, task_aware=False):
    seed_everything(SEED)
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    rng = np.random.default_rng(SEED + 300)
    best_iou, path = -1, OUT_DIR / f"bench_{name}.pt"

    for epoch in range(BENCH_EPOCHS):
        model.train()
        order = np.random.permutation(len(X_train))
        losses = []
        for i in tqdm(range(0, len(order) - BENCH_BATCH + 1, BENCH_BATCH), desc=f"{name} epoch {epoch + 1}", leave=False):
            idx = order[i:i + BENCH_BATCH]
            clean = X_train[idx]
            bad = np.stack([degrade(im, random.choice(TYPES), rng) for im in clean])
            x, y = to_tensor(bad).to(DEVICE), to_tensor(clean).to(DEVICE)

            restored = model(x)
            loss = F.l1_loss(restored, y)
            if task_aware:
                m = mask_tensor(M_train[idx]).to(DEVICE)
                logits = seg(restored)
                loss = loss + TASK_WEIGHT * (bce_loss(logits, m) + dice_loss(logits, m))

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        val_iou = iou_scores(X_val_deg, M_val, model).mean()
        print(f"  {name} epoch {epoch + 1}: loss {np.mean(losses):.4f}  val IoU {val_iou:.4f}")
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), path)

    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model


networks = {
    "dncnn":     (DnCNN(),         False),
    "unet":      (SmallUNet(),     False),
    "nafnet":    (NAFNet(),        False),
    "restormer": (RestormerLite(), False),
    "taskaware": (SmallUNet(),     True),
}
for name, (net, _) in networks.items():
    print(f"{name:10s} {count_params(net) / 1e6:.2f} M parameters")

trained = {}
for name, (net, task_aware) in networks.items():
    print(f"\nTraining {name} ...")
    t0 = time.time()
    trained[name] = train_restorer(name, net, task_aware)
    print(f"{name} done in {(time.time() - t0) / 60:.1f} min")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def run_network(model, images_u8):
    out = []
    for i in range(0, len(images_u8), 16):
        r = model(to_tensor(images_u8[i:i + 16]).to(DEVICE))
        out.append((r.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8))
    return np.concatenate(out)

def restore(method, images_u8, kind):
    if method == "none":
        return images_u8
    if method == "classical":
        return np.stack([classical_restore(im, kind) for im in images_u8])
    return run_network(trained[method], images_u8)

def mean_psnr(a, b):
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
    return float(np.mean(10 * np.log10(255 ** 2 / np.maximum(mse, 1e-10))))

conditions = {"clean": X_test, **test_deg}
rows = []
for method in METHODS:
    for cond, images in conditions.items():
        t0 = time.time()
        restored = restore(method, images, cond)
        ms = (time.time() - t0) / len(images) * 1000
        rows.append({"method": method, "condition": cond,
                     "iou": iou_scores(restored, M_test).mean(),
                     "psnr": mean_psnr(restored, X_test),
                     "ms_per_image": ms})
    print(f"evaluated {method}")

results = pd.DataFrame(rows)
results.to_csv(OUT_DIR / "benchmark_all.csv", index=False)


iou_table = results.pivot(index="method", columns="condition", values="iou").reindex(METHODS)
iou_table = iou_table[["clean"] + TYPES]
iou_table["bad_weather_avg"] = iou_table[TYPES].mean(axis=1)
iou_table["gain_vs_none"] = iou_table["bad_weather_avg"] - iou_table.loc["none", "bad_weather_avg"]

bad = results[results["condition"] != "clean"]
iou_table["psnr_bad_weather"] = bad.groupby("method")["psnr"].mean()
iou_table["ms_per_image"] = bad.groupby("method")["ms_per_image"].mean()
iou_table["params_M"] = [count_params(trained[m]) / 1e6 if m in trained else 0.0 for m in iou_table.index]

iou_table.to_csv(OUT_DIR / "benchmark_summary.csv")
print("\nBENCHMARK RESULTS (IoU: higher is better)")
print(iou_table.round(3).to_string())
best = iou_table["bad_weather_avg"].drop("none").idxmax()
print(f"\nBest method on bad weather: {best}  "
      f"(IoU {iou_table.loc['none', 'bad_weather_avg']:.3f} -> {iou_table.loc[best, 'bad_weather_avg']:.3f})")
print("Note: 'classical' is told the weather type; the learned methods are not.")


colors = {"none": "#8c8c8c", "classical": "#257de0", "dncnn": "#f47230", "unet": "#00b894",
          "nafnet": "#f2a600", "restormer": "#ee7fac", "taskaware": "#6a4ce2"}

groups = ["clean"] + TYPES + ["bad_weather_avg"]
x = np.arange(len(groups))
width = 0.8 / len(METHODS)
plt.figure(figsize=(12, 4.5))
for i, m in enumerate(METHODS):
    plt.bar(x + (i - len(METHODS) / 2 + 0.5) * width, iou_table.loc[m, groups], width, label=m, color=colors[m])
plt.xticks(x, groups); plt.ylabel("Runway IoU"); plt.ylim(0, 1)
plt.title("Runway IoU after each restoration method")
plt.legend(ncol=4, fontsize=9); plt.tight_layout()
plt.savefig(OUT_DIR / "benchmark_iou.png", dpi=120); plt.show()

plt.figure(figsize=(7, 5))
for m in METHODS:
    px, py = iou_table.loc[m, "psnr_bad_weather"], iou_table.loc[m, "bad_weather_avg"]
    plt.scatter(px, py, s=90, color=colors[m])
    plt.annotate(m, (px, py), xytext=(6, 4), textcoords="offset points")
plt.xlabel("PSNR vs clean image (dB)  ->  looks closer to clean")
plt.ylabel("Runway IoU  ->  better segmentation")
plt.title("Image quality vs task performance (bad-weather average)")
plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(OUT_DIR / "benchmark_psnr_vs_iou.png", dpi=120); plt.show()

fig, axes = plt.subplots(len(TYPES), len(METHODS), figsize=(2.6 * len(METHODS), 3.3 * len(TYPES)))
with torch.no_grad():
    for r, kind in enumerate(TYPES):
        for c, m in enumerate(METHODS):
            img = restore(m, test_deg[kind][:1], kind)
            runway = (seg(to_tensor(img).to(DEVICE)) > 0)[0, 0].cpu().numpy()
            show = img[0].copy()
            show[runway] = (0.5 * show[runway] + [0, 127, 0]).astype(np.uint8)
            score = iou_scores(img, M_test[:1])[0]
            axes[r, c].imshow(show); axes[r, c].axis("off")
            axes[r, c].set_title(f"{kind} | {m}\nIoU {score:.2f}", fontsize=9)
plt.suptitle("Same test image, every method (green = predicted runway)")
plt.tight_layout(); plt.savefig(OUT_DIR / "benchmark_examples.png", dpi=100); plt.show()

print("Saved:", "benchmark_all.csv, benchmark_summary.csv, benchmark_*.png, bench_*.pt  in", OUT_DIR)
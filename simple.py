import os, random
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
SEG_EPOCHS     = 10
RESTORE_EPOCHS = 10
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
# try:
#     from kaggle_secrets import UserSecretsClient
#     TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
# except Exception:
#     pass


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

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, i in zip(axes, range(4)):
    show = X_train[i].copy()
    show[M_train[i] == 1] = (0.5 * show[M_train[i] == 1] + [0, 127, 0]).astype(np.uint8)
    ax.imshow(show); ax.axis("off")
plt.suptitle("Check: green area should cover the runway")
plt.savefig(OUT_DIR / "check_masks.png"); plt.show()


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

fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(X_test[0]); axes[0].set_title("clean")
for ax, kind in zip(axes[1:], TYPES):
    ax.imshow(test_deg[kind][0]); ax.set_title(kind)
for ax in axes:
    ax.axis("off")
plt.savefig(OUT_DIR / "weather_examples.png"); plt.show()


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

restorer = SmallUNet().to(DEVICE)
optimizer = torch.optim.AdamW(restorer.parameters(), lr=3e-4)
train_rng = np.random.default_rng(SEED + 200)

best_iou = -1
for epoch in range(RESTORE_EPOCHS):
    restorer.train()
    order = np.random.permutation(len(X_train))
    losses = []
    for i in tqdm(range(0, len(order) - BATCH + 1, BATCH), desc=f"Restorer epoch {epoch + 1}", leave=False):
        clean = X_train[order[i:i + BATCH]]
        bad = np.stack([degrade(im, random.choice(TYPES), train_rng) for im in clean])
        x, y = to_tensor(bad).to(DEVICE), to_tensor(clean).to(DEVICE)

        loss = F.l1_loss(restorer(x), y)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        losses.append(loss.item())

    restorer.eval()
    val_iou = iou_scores(X_val_deg, M_val, restorer).mean()
    print(f"Restorer epoch {epoch + 1}: L1 loss {np.mean(losses):.4f}  val IoU after restoring {val_iou:.4f}")
    if val_iou > best_iou:
        best_iou = val_iou
        torch.save(restorer.state_dict(), OUT_DIR / "restorer.pt")

restorer.load_state_dict(torch.load(OUT_DIR / "restorer.pt", map_location=DEVICE))
restorer.eval()


rows = [{"condition": "clean",
         "IoU_no_restoration": iou_scores(X_test, M_test).mean(),
         "IoU_with_restorer":  iou_scores(X_test, M_test, restorer).mean()}]
for kind in TYPES:
    rows.append({"condition": kind,
                 "IoU_no_restoration": iou_scores(test_deg[kind], M_test).mean(),
                 "IoU_with_restorer":  iou_scores(test_deg[kind], M_test, restorer).mean()})
results = pd.DataFrame(rows)
results["improvement"] = results["IoU_with_restorer"] - results["IoU_no_restoration"]
results.to_csv(OUT_DIR / "results.csv", index=False)
print("\nFINAL RESULTS (IoU, higher is better)")
print(results.round(3).to_string(index=False))

x = np.arange(len(results))
plt.figure(figsize=(8, 4))
plt.bar(x - 0.2, results["IoU_no_restoration"], 0.4, label="no restoration", color="#8c8c8c")
plt.bar(x + 0.2, results["IoU_with_restorer"], 0.4, label="with restorer", color="#00b894")
plt.xticks(x, results["condition"]); plt.ylabel("Runway IoU"); plt.ylim(0, 1)
plt.title("Runway segmentation: before vs after restoration"); plt.legend()
plt.tight_layout(); plt.savefig(OUT_DIR / "results_bar.png"); plt.show()

with torch.no_grad():
    fig, axes = plt.subplots(len(TYPES), 5, figsize=(17, 3.5 * len(TYPES)))
    for row_ax, kind in zip(axes, TYPES):
        bad = to_tensor(test_deg[kind][:1]).to(DEVICE)
        fixed = restorer(bad)
        pred_before = (seg(bad) > 0)[0, 0].cpu().numpy()
        pred_after  = (seg(fixed) > 0)[0, 0].cpu().numpy()
        pics = [test_deg[kind][0], fixed[0].permute(1, 2, 0).cpu().numpy(), M_test[0], pred_before, pred_after]
        titles = [kind, "restored", "true runway", "prediction (no restoration)", "prediction (restored)"]
        for ax, pic, title in zip(row_ax, pics, titles):
            ax.imshow(pic, cmap="gray" if pic.ndim == 2 else None)
            ax.set_title(title, fontsize=9); ax.axis("off")
    plt.tight_layout(); plt.savefig(OUT_DIR / "results_examples.png"); plt.show()

print("Saved to", OUT_DIR, ": segmenter.pt, restorer.pt, results.csv, *.png")
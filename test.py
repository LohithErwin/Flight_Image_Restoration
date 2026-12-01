import glob, random
from pathlib import Path

import numpy as np
import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

IMAGE_PATH = None
IMG_SIZE   = 256
MODEL_DIR  = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("output")
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


class Segmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = smp.Unet("resnet34", encoder_weights=None, classes=1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)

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
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(-20, 20), 1.0)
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

def degrade(img_u8, kind, rng):
    x = img_u8.astype(np.float32) / 255.0
    return (np.clip(WEATHER[kind](x, rng), 0, 1) * 255).round().astype(np.uint8)


def to_tensor(img_u8):
    return torch.from_numpy(img_u8).permute(2, 0, 1).float()[None].to(DEVICE) / 255.0

def to_image(t):
    return (t[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

def psnr(a, b):
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)

def show_runway(img_u8, runway):
    out = img_u8.copy()
    out[runway] = (0.5 * out[runway] + [0, 127, 0]).astype(np.uint8)
    return out


seg = Segmenter().to(DEVICE)
seg.load_state_dict(torch.load(MODEL_DIR / "segmenter.pt", map_location=DEVICE))
seg.eval()

restorer = SmallUNet().to(DEVICE)
restorer.load_state_dict(torch.load(MODEL_DIR / "restorer.pt", map_location=DEVICE))
restorer.eval()
print("Models loaded from", MODEL_DIR)


if IMAGE_PATH is None:
    candidates = glob.glob("/tmp/lard_raw/**/*.jpg", recursive=True) + \
                 glob.glob("/tmp/lard_raw/**/*.png", recursive=True)
    assert candidates, "No downloaded images found - set IMAGE_PATH to an image file"
    IMAGE_PATH = random.choice(candidates)
print("Sample image:", IMAGE_PATH)

clean = cv2.cvtColor(cv2.imread(str(IMAGE_PATH)), cv2.COLOR_BGR2RGB)
clean = cv2.resize(clean, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


rng = np.random.default_rng()
fig, axes = plt.subplots(3, 5, figsize=(20, 12))

print(f"\n{'weather':10s} {'PSNR bad':>9s} {'PSNR restored':>14s} {'runway px before':>17s} {'after':>6s} {'clean':>6s}")
with torch.no_grad():
    runway_clean = (seg(to_tensor(clean)) > 0)[0, 0].cpu().numpy()

    for row, kind in enumerate(WEATHER):
        bad = degrade(clean, kind, rng)
        restored = to_image(restorer(to_tensor(bad)))
        runway_before = (seg(to_tensor(bad)) > 0)[0, 0].cpu().numpy()
        runway_after  = (seg(to_tensor(restored)) > 0)[0, 0].cpu().numpy()

        p_bad, p_restored = psnr(bad, clean), psnr(restored, clean)
        print(f"{kind:10s} {p_bad:8.2f}dB {p_restored:12.2f}dB "
              f"{runway_before.sum():17d} {runway_after.sum():6d} {runway_clean.sum():6d}")

        pictures = [clean, bad, restored, show_runway(bad, runway_before), show_runway(restored, runway_after)]
        titles = ["clean (original)",
                  f"{kind}  |  PSNR {p_bad:.1f} dB",
                  f"restored  |  PSNR {p_restored:.1f} dB",
                  "runway found WITHOUT restoring",
                  "runway found AFTER restoring"]
        for ax, pic, title in zip(axes[row], pictures, titles):
            ax.imshow(pic); ax.set_title(title, fontsize=11); ax.axis("off")

plt.suptitle("Green = where the segmenter thinks the runway is", fontsize=14)
plt.tight_layout()
plt.savefig(MODEL_DIR / "test_demo.png")
plt.show()

print("\nHow to read this:")
print(" - PSNR restored should be HIGHER than PSNR bad -> the restorer moved the image closer to clean")
print(" - 'runway px after' should be closer to 'clean' than 'before' -> segmentation recovered")
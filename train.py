"""
Road Recognition for Autonomous Vehicles
Polygon Segmentation using U-Net Architecture
Dataset: CARLA Synthetic / Custom Road Dataset via COCO-style annotations
"""

import os
import json
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image, ImageDraw
import requests
import zipfile
from pathlib import Path
import random
import math
from sklearn.metrics import jaccard_score
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────
CONFIG = {
    "image_size": (256, 256),
    "batch_size": 8,
    "num_epochs": 30,
    "learning_rate": 1e-3,
    "num_classes": 6,   # road, lane, sidewalk, vehicle, background, sky
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "data/road_dataset",
    "model_save_path": "models/road_segmentation_unet.pth",
    "results_dir": "results",
}

# Color map for classes
CLASS_COLORS = {
    0: (70,  130, 180),  # sky        – steel blue
    1: (128, 64,  128),  # road       – purple
    2: (244, 35,  232),  # sidewalk   – pink
    3: (107, 142,  35),  # vegetation – olive
    4: (0,   0,   142),  # vehicle    – dark blue
    5: (220, 220,   0),  # lane mark  – yellow
}
CLASS_NAMES = ["sky", "road", "sidewalk", "vegetation", "vehicle", "lane_marking"]

os.makedirs(CONFIG["data_dir"], exist_ok=True)
os.makedirs(CONFIG["results_dir"], exist_ok=True)
os.makedirs("models", exist_ok=True)


# ─────────────────────────────────────────────
#  SYNTHETIC DATASET GENERATOR
#  (Generates realistic road scenes with polygon annotations)
# ─────────────────────────────────────────────
class RoadSceneGenerator:
    """Generates synthetic road scenes with ground-truth polygon segmentation masks."""

    def __init__(self, output_dir: str, num_images: int = 500, img_size=(256, 256)):
        self.output_dir = Path(output_dir)
        self.num_images = num_images
        self.W, self.H = img_size
        self.annotations = []
        (self.output_dir / "images").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "masks").mkdir(parents=True, exist_ok=True)

    def _draw_gradient_sky(self, draw, horizon_y):
        for y in range(horizon_y):
            t = y / horizon_y
            r = int(135 + 70 * (1 - t))
            g = int(206 + 40 * (1 - t))
            b = int(235 + 20 * (1 - t))
            draw.line([(0, y), (self.W, y)], fill=(r, g, b))

    def _perspective_road(self, vp_x, vp_y):
        """Returns road polygon vertices with perspective."""
        bl = (0, self.H)
        br = (self.W, self.H)
        tl = (vp_x - random.randint(8, 20), vp_y + random.randint(2, 8))
        tr = (vp_x + random.randint(8, 20), vp_y + random.randint(2, 8))
        return [bl, br, tr, tl]

    def generate(self):
        coco = {
            "images": [], "annotations": [], "categories": [
                {"id": i, "name": n} for i, n in enumerate(CLASS_NAMES)
            ]
        }
        ann_id = 0

        for idx in range(self.num_images):
            img = Image.new("RGB", (self.W, self.H))
            mask = Image.new("L", (self.W, self.H), 0)  # default = sky (0)

            draw_img = ImageDraw.Draw(img)
            draw_mask = ImageDraw.Draw(mask)

            horizon_y = int(self.H * random.uniform(0.35, 0.55))
            vp_x = int(self.W * random.uniform(0.35, 0.65))
            vp_y = horizon_y

            # Sky
            self._draw_gradient_sky(draw_img, horizon_y + 5)
            draw_mask.rectangle([0, 0, self.W, horizon_y + 5], fill=0)

            # Road surface
            road_poly = self._perspective_road(vp_x, vp_y)
            road_color = (random.randint(60, 90), random.randint(60, 90), random.randint(60, 90))
            draw_img.polygon(road_poly, fill=road_color)
            draw_mask.polygon(road_poly, fill=1)

            # Sidewalks
            sw_left = [(0, self.H), (int(self.W * 0.15), self.H),
                       (vp_x - 25, vp_y + 4), (0, vp_y + 4)]
            sw_right = [(self.W, self.H), (int(self.W * 0.85), self.H),
                        (vp_x + 25, vp_y + 4), (self.W, vp_y + 4)]
            sw_color = (200, 180, 160)
            for sw in [sw_left, sw_right]:
                draw_img.polygon(sw, fill=sw_color)
                draw_mask.polygon(sw, fill=2)

            # Vegetation strips
            veg_color = (random.randint(40, 80), random.randint(100, 140), random.randint(20, 60))
            veg_l = [(0, horizon_y + 5), (int(self.W * 0.18), horizon_y + 5),
                     (int(self.W * 0.18), self.H * 0.72), (0, self.H * 0.72)]
            veg_r = [(self.W, horizon_y + 5), (int(self.W * 0.82), horizon_y + 5),
                     (int(self.W * 0.82), self.H * 0.72), (self.W, self.H * 0.72)]
            for veg in [veg_l, veg_r]:
                draw_img.polygon(veg, fill=veg_color)
                draw_mask.polygon(veg, fill=3)

            # Lane markings (dashed)
            num_dashes = random.randint(4, 8)
            for d in range(num_dashes):
                t1 = d / num_dashes
                t2 = (d + 0.5) / num_dashes
                y1 = int(vp_y + t1 * (self.H - vp_y))
                y2 = int(vp_y + t2 * (self.H - vp_y))
                cx1 = int(vp_x + (t1 - 0.5) * 5)
                cx2 = int(vp_x + (t2 - 0.5) * 5)
                w1, w2 = max(2, int(t1 * 8)), max(2, int(t2 * 8))
                dash_poly = [(cx1 - w1, y1), (cx1 + w1, y1),
                             (cx2 + w2, y2), (cx2 - w2, y2)]
                draw_img.polygon(dash_poly, fill=(255, 255, 200))
                draw_mask.polygon(dash_poly, fill=5)

            # Vehicles (random placement)
            for _ in range(random.randint(0, 3)):
                vt = random.uniform(0.1, 0.7)
                vy = int(vp_y + vt * (self.H - vp_y))
                vw = int(30 * vt + 5)
                vh = int(20 * vt + 5)
                vcx = int(vp_x + random.choice([-1, 1]) * random.randint(5, 30) * vt)
                veh_poly = [(vcx - vw, vy), (vcx + vw, vy),
                            (vcx + vw, vy - vh), (vcx - vw, vy - vh)]
                veh_color = tuple(random.randint(50, 220) for _ in range(3))
                draw_img.polygon(veh_poly, fill=veh_color)
                draw_mask.polygon(veh_poly, fill=4)

            # Add noise
            img_arr = np.array(img).astype(np.float32)
            noise = np.random.normal(0, random.uniform(2, 8), img_arr.shape)
            img_arr = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
            img = Image.fromarray(img_arr)

            # Save
            img_fname = f"road_{idx:05d}.jpg"
            mask_fname = f"road_{idx:05d}.png"
            img.save(self.output_dir / "images" / img_fname, quality=92)
            mask.save(self.output_dir / "masks" / mask_fname)

            # COCO annotation
            coco["images"].append({"id": idx, "file_name": img_fname,
                                   "width": self.W, "height": self.H})

            # Extract polygons per class from mask
            mask_arr = np.array(mask)
            for cls_id in range(len(CLASS_NAMES)):
                binary = (mask_arr == cls_id).astype(np.uint8) * 255
                contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if cv2.contourArea(cnt) < 50:
                        continue
                    epsilon = 0.02 * cv2.arcLength(cnt, True)
                    approx = cv2.approxPolyDP(cnt, epsilon, True)
                    seg = approx.flatten().tolist()
                    if len(seg) >= 6:
                        x, y, w, h = cv2.boundingRect(cnt)
                        coco["annotations"].append({
                            "id": ann_id, "image_id": idx, "category_id": cls_id,
                            "segmentation": [seg], "area": float(cv2.contourArea(cnt)),
                            "bbox": [x, y, w, h], "iscrowd": 0
                        })
                        ann_id += 1

            if (idx + 1) % 50 == 0:
                print(f"  Generated {idx + 1}/{self.num_images} images")

        with open(self.output_dir / "annotations.json", "w") as f:
            json.dump(coco, f)
        print(f"✓ Dataset saved to {self.output_dir}  ({self.num_images} images, {ann_id} polygon annotations)")
        return str(self.output_dir)


# ─────────────────────────────────────────────
#  PYTORCH DATASET
# ─────────────────────────────────────────────
class RoadDataset(Dataset):
    def __init__(self, data_dir, split="train", img_size=(256, 256), augment=True):
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.augment = augment and split == "train"
        self.images = sorted((self.data_dir / "images").glob("*.jpg"))
        n = len(self.images)
        cut = int(0.8 * n)
        self.images = self.images[:cut] if split == "train" else self.images[cut:]

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.data_dir / "masks" / (img_path.stem + ".png")

        img = Image.open(img_path).convert("RGB").resize(self.img_size)
        mask = Image.open(mask_path).resize(self.img_size, Image.NEAREST)

        if self.augment and random.random() > 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)

        if self.augment and random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            img = transforms.functional.adjust_brightness(img, factor)

        img_t = self.transform(img)
        mask_t = torch.from_numpy(np.array(mask)).long()
        mask_t = torch.clamp(mask_t, 0, CONFIG["num_classes"] - 1)
        return img_t, mask_t


# ─────────────────────────────────────────────
#  U-NET ARCHITECTURE
# ─────────────────────────────────────────────
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=6, features=[64, 128, 256, 512]):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)
        self.decoders = nn.ModuleList()
        self.upsamples = nn.ModuleList()

        # Encoder
        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            ch = f

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder
        for f in reversed(features):
            self.upsamples.append(nn.ConvTranspose2d(f * 2, f, 2, 2))
            self.decoders.append(DoubleConv(f * 2, f))

        self.final = nn.Conv2d(features[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        skips = skips[::-1]
        for i, (up, dec) in enumerate(zip(self.upsamples, self.decoders)):
            x = up(x)
            s = skips[i]
            if x.shape != s.shape:
                x = nn.functional.interpolate(x, size=s.shape[2:])
            x = torch.cat([s, x], dim=1)
            x = dec(x)
        return self.final(x)


# ─────────────────────────────────────────────
#  LOSS: Dice + CrossEntropy
# ─────────────────────────────────────────────
class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        target_oh = torch.zeros_like(pred)
        target_oh.scatter_(1, target.unsqueeze(1), 1)
        intersection = (pred * target_oh).sum(dim=(2, 3))
        dice = (2 * intersection + self.smooth) / (pred.sum(dim=(2, 3)) + target_oh.sum(dim=(2, 3)) + self.smooth)
        return 1 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss()

    def forward(self, pred, target):
        return self.ce(pred, target) + self.dice(pred, target)


# ─────────────────────────────────────────────
#  METRICS
# ─────────────────────────────────────────────
def compute_iou(pred_mask, true_mask, num_classes):
    ious = []
    pred_flat = pred_mask.flatten()
    true_flat = true_mask.flatten()
    for c in range(num_classes):
        pred_c = (pred_flat == c)
        true_c = (true_flat == c)
        inter = (pred_c & true_c).sum()
        union = (pred_c | true_c).sum()
        if union == 0:
            continue
        ious.append(inter / union)
    return np.mean(ious) if ious else 0.0


# ─────────────────────────────────────────────
#  TRAINING LOOP
# ─────────────────────────────────────────────
def train():
    device = torch.device(CONFIG["device"])
    print(f"\n{'='*55}")
    print("  ROAD SEGMENTATION — U-Net Training")
    print(f"{'='*55}")
    print(f"  Device : {device}")
    print(f"  Classes: {CONFIG['num_classes']}  |  Epochs: {CONFIG['num_epochs']}")

    # ── Dataset ──
    data_path = CONFIG["data_dir"]
    if not (Path(data_path) / "images").exists() or \
       len(list((Path(data_path) / "images").glob("*.jpg"))) < 10:
        print("\n[1/4] Generating synthetic dataset …")
        gen = RoadSceneGenerator(data_path, num_images=400, img_size=CONFIG["image_size"])
        gen.generate()
    else:
        print(f"\n[1/4] Dataset found: {len(list((Path(data_path)/'images').glob('*.jpg')))} images")

    print("[2/4] Loading datasets …")
    train_ds = RoadDataset(data_path, "train", CONFIG["image_size"])
    val_ds   = RoadDataset(data_path, "val",   CONFIG["image_size"], augment=False)
    train_dl = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True,  num_workers=0)
    val_dl   = DataLoader(val_ds,   batch_size=CONFIG["batch_size"], shuffle=False, num_workers=0)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")

    # ── Model ──
    print("[3/4] Building U-Net …")
    model = UNet(in_channels=3, num_classes=CONFIG["num_classes"]).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {total_params:,}")

    criterion = CombinedLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["num_epochs"])

    history = {"train_loss": [], "val_loss": [], "val_iou": []}
    best_iou = 0.0

    print("[4/4] Training …\n")
    for epoch in range(1, CONFIG["num_epochs"] + 1):
        # Train
        model.train()
        t_loss = 0.0
        for imgs, masks in train_dl:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, masks)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item()

        # Validate
        model.eval()
        v_loss, v_iou = 0.0, 0.0
        with torch.no_grad():
            for imgs, masks in val_dl:
                imgs, masks = imgs.to(device), masks.to(device)
                out = model(imgs)
                v_loss += criterion(out, masks).item()
                pred = out.argmax(dim=1).cpu().numpy()
                true = masks.cpu().numpy()
                v_iou += compute_iou(pred, true, CONFIG["num_classes"])

        t_loss /= len(train_dl)
        v_loss /= len(val_dl)
        v_iou  /= len(val_dl)
        scheduler.step()

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["val_iou"].append(v_iou)

        if v_iou > best_iou:
            best_iou = v_iou
            torch.save(model.state_dict(), CONFIG["model_save_path"])
            star = "★"
        else:
            star = " "

        print(f"  Epoch {epoch:3d}/{CONFIG['num_epochs']} {star} | "
              f"Loss: {t_loss:.4f} → {v_loss:.4f} | mIoU: {v_iou:.4f}")

    # ── Save training curves ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(history["train_loss"], label="Train Loss", color="#e74c3c")
    ax1.plot(history["val_loss"],   label="Val Loss",   color="#3498db")
    ax1.set_title("Loss Curves"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(history["val_iou"], label="Val mIoU", color="#2ecc71")
    ax2.set_title("Validation mIoU"); ax2.legend(); ax2.grid(alpha=0.3)
    ax2.axhline(best_iou, color="#e67e22", linestyle="--", label=f"Best: {best_iou:.4f}")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(f"{CONFIG['results_dir']}/training_curves.png", dpi=150)
    plt.close()

    # ── Save sample predictions ──
    visualize_predictions(model, val_dl, device)

    print(f"\n{'='*55}")
    print(f"  Training complete!  Best mIoU: {best_iou:.4f}")
    print(f"  Model saved: {CONFIG['model_save_path']}")
    print(f"{'='*55}\n")
    return history


def visualize_predictions(model, val_dl, device, n=4):
    model.eval()
    imgs, masks = next(iter(val_dl))
    with torch.no_grad():
        preds = model(imgs.to(device)).argmax(dim=1).cpu().numpy()

    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n))
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])

    for i in range(n):
        img_np = imgs[i].permute(1, 2, 0).numpy()
        img_np = np.clip(img_np * std + mean, 0, 1)

        def colorize(mask_arr):
            h, w = mask_arr.shape
            out = np.zeros((h, w, 3), dtype=np.uint8)
            for cls_id, color in CLASS_COLORS.items():
                out[mask_arr == cls_id] = color
            return out

        axes[i, 0].imshow(img_np); axes[i, 0].set_title("Input Image")
        axes[i, 1].imshow(colorize(masks[i].numpy())); axes[i, 1].set_title("Ground Truth")
        axes[i, 2].imshow(colorize(preds[i])); axes[i, 2].set_title("Prediction")
        for ax in axes[i]: ax.axis("off")

    patches = [mpatches.Patch(color=[c/255 for c in col], label=CLASS_NAMES[i])
               for i, col in CLASS_COLORS.items()]
    fig.legend(handles=patches, loc="lower center", ncol=6, fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{CONFIG['results_dir']}/sample_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Visualizations saved to {CONFIG['results_dir']}/")


if __name__ == "__main__":
    train()

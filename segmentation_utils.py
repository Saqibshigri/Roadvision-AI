 
import os, io, json, base64, random, math, time
import numpy as np
import cv2
from PIL import Image, ImageDraw
from pathlib import Path

CLASS_COLORS = {
    0: (70,  130, 180),   # sky
    1: (128, 64,  128),   # road
    2: (244, 35,  232),   # sidewalk
    3: (107, 142,  35),   # vegetation
    4: (0,   0,   142),   # vehicle
    5: (220, 220,   0),   # lane_marking
}
CLASS_NAMES = ["sky", "road", "sidewalk", "vegetation", "vehicle", "lane_marking"]


class SyntheticSceneGenerator:
    """Generate single road scene and return image + segmentation mask."""

    def __init__(self, W=512, H=256):
        self.W, self.H = W, H

    def generate(self):
        img  = Image.new("RGB", (self.W, self.H))
        mask = Image.new("L",   (self.W, self.H), 0)
        draw_img  = ImageDraw.Draw(img)
        draw_mask = ImageDraw.Draw(mask)

        horizon_y = int(self.H * random.uniform(0.38, 0.52))
        vp_x      = int(self.W * random.uniform(0.38, 0.62))

        # Sky gradient
        for y in range(horizon_y + 6):
            t = y / (horizon_y + 6)
            r = int(135 + 70 * (1 - t))
            g = int(206 + 40 * (1 - t))
            b = int(235 + 20 * (1 - t))
            draw_img.line([(0, y), (self.W, y)], fill=(r, g, b))
        draw_mask.rectangle([0, 0, self.W, horizon_y + 6], fill=0)

        # Road
        road_poly = [
            (0, self.H), (self.W, self.H),
            (vp_x + 18, horizon_y + 4), (vp_x - 18, horizon_y + 4)
        ]
        shade = random.randint(60, 85)
        draw_img.polygon(road_poly, fill=(shade, shade, shade + 3))
        draw_mask.polygon(road_poly, fill=1)

        # Sidewalks
        for side, sign in [("left", -1), ("right", 1)]:
            if sign == -1:
                sw = [(0, self.H), (int(self.W*0.14), self.H),
                      (vp_x - 22, horizon_y + 4), (0, horizon_y + 4)]
            else:
                sw = [(self.W, self.H), (int(self.W*0.86), self.H),
                      (vp_x + 22, horizon_y + 4), (self.W, horizon_y + 4)]
            draw_img.polygon(sw, fill=(195, 175, 155))
            draw_mask.polygon(sw, fill=2)

        # Vegetation
        for left in [True, False]:
            if left:
                veg = [(0, horizon_y + 6), (int(self.W * 0.16), horizon_y + 6),
                       (int(self.W * 0.16), self.H * 0.70), (0, self.H * 0.70)]
            else:
                veg = [(self.W, horizon_y + 6), (int(self.W * 0.84), horizon_y + 6),
                       (int(self.W * 0.84), self.H * 0.70), (self.W, self.H * 0.70)]
            vg = (random.randint(45, 80), random.randint(100, 140), random.randint(20, 55))
            draw_img.polygon(veg, fill=vg)
            draw_mask.polygon(veg, fill=3)

        # Lane dashes
        for d in range(random.randint(4, 8)):
            n = 8
            t1, t2 = d/n, (d+0.45)/n
            y1 = int(horizon_y + t1 * (self.H - horizon_y))
            y2 = int(horizon_y + t2 * (self.H - horizon_y))
            cx1 = int(vp_x + (t1-0.5)*4)
            cx2 = int(vp_x + (t2-0.5)*4)
            w1, w2 = max(2, int(t1*10)), max(2, int(t2*10))
            dp = [(cx1-w1,y1),(cx1+w1,y1),(cx2+w2,y2),(cx2-w2,y2)]
            draw_img.polygon(dp, fill=(255, 255, 190))
            draw_mask.polygon(dp, fill=5)

        # Vehicles
        for _ in range(random.randint(0, 3)):
            vt = random.uniform(0.12, 0.7)
            vy = int(horizon_y + vt * (self.H - horizon_y))
            vw = int(28 * vt + 6)
            vh = int(18 * vt + 5)
            vcx = int(vp_x + random.choice([-1,1]) * random.randint(10, 35) * vt)
            veh_col = tuple(random.randint(50, 210) for _ in range(3))
            vp_pts = [(vcx-vw,vy),(vcx+vw,vy),(vcx+vw,vy-vh),(vcx-vw,vy-vh)]
            draw_img.polygon(vp_pts, fill=veh_col)
            draw_mask.polygon(vp_pts, fill=4)

        # Noise
        arr = np.array(img).astype(np.float32)
        arr += np.random.normal(0, random.uniform(3, 9), arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

        return np.array(img), np.array(mask)


def extract_polygons(mask_np, cls_id, simplify_eps=0.025):
    binary = (mask_np == cls_id).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 100:
            continue
        eps = simplify_eps * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True)
        pts = approx.reshape(-1, 2).tolist()
        if len(pts) >= 3:
            polygons.append({"points": pts, "area": float(area)})
    return polygons


def colorize_mask(mask_np):
    h, w = mask_np.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in CLASS_COLORS.items():
        out[mask_np == cls_id] = color
    return out


def segment_image(img_bytes):
    """
    Segment a road image.
    Uses U-Net if torch available, else traditional CV heuristic fallback.
    """
    t0 = time.time()

    # Decode
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_cv is None:
        raise ValueError("Could not decode image")
    img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    H, W = img_cv.shape[:2]

    # ── Try PyTorch U-Net ──
    try:
        import torch
        from train import UNet, CONFIG, TRANSFORM
        device = torch.device("cpu")
        model = UNet(3, CONFIG["num_classes"]).to(device)
        mp = Path("models/road_segmentation_unet.pth")
        if mp.exists():
            model.load_state_dict(torch.load(str(mp), map_location=device))
        model.eval()

        from torchvision import transforms
        from PIL import Image as PILImage
        pil = PILImage.fromarray(img_cv).resize(CONFIG["image_size"])
        t = TRANSFORM(pil).unsqueeze(0)
        with torch.no_grad():
            out = model(t)
            mask_small = out.argmax(dim=1).squeeze(0).numpy().astype(np.uint8)
        mask = cv2.resize(mask_small, (W, H), interpolation=cv2.INTER_NEAREST)
        method = "unet"
    except Exception:
        # ── Heuristic CV fallback ──
        mask = heuristic_segment(img_cv)
        method = "heuristic"

    elapsed = (time.time() - t0) * 1000

    color_mask = colorize_mask(mask)
    overlay = cv2.addWeighted(img_cv, 0.45, color_mask, 0.55, 0)

    def to_b64(arr, fmt="JPEG"):
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format=fmt)
        return base64.b64encode(buf.getvalue()).decode()

    classes = {}
    for cls_id, cls_name in enumerate(CLASS_NAMES):
        polys = extract_polygons(mask, cls_id)
        if polys:
            classes[cls_name] = {
                "class_id": cls_id,
                "color": list(CLASS_COLORS[cls_id]),
                "polygons": polys,
                "pixel_count": int((mask == cls_id).sum()),
                "coverage_pct": float((mask == cls_id).mean() * 100),
            }

    return {
        "success": True,
        "inference_ms": round(elapsed, 1),
        "method": method,
        "image_size": [W, H],
        "classes": classes,
        "overlay_image": to_b64(overlay),
        "mask_image": to_b64(color_mask, "PNG"),
        "original_image": to_b64(img_cv),
        "model_loaded": method == "unet",
    }


def heuristic_segment(img_rgb):
    """
    Rule-based road segmentation using color + position heuristics.
    Reasonable approximation when U-Net is not available.
    """
    H, W = img_rgb.shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Sky — upper region, blue-ish
    sky_zone = np.zeros((H, W), bool)
    sky_zone[:int(H * 0.5), :] = True
    blue_mask = (hsv[:,:,0] > 90) & (hsv[:,:,0] < 140) & (hsv[:,:,1] > 30)
    mask[sky_zone & blue_mask] = 0
    mask[sky_zone & ~blue_mask] = 0

    # Road — lower trapezoid, gray tones
    pts = np.array([[0,H],[W,H],[int(W*0.7),int(H*0.45)],[int(W*0.3),int(H*0.45)]])
    road_zone = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(road_zone, [pts], 1)
    gray_road = (img_rgb[:,:,0] > 55) & (img_rgb[:,:,0] < 130) & \
                (np.abs(img_rgb[:,:,0].astype(int) - img_rgb[:,:,1].astype(int)) < 20)
    mask[road_zone.astype(bool) & gray_road] = 1

    # Lane markings — bright, within road zone
    bright = gray > 180
    mask[road_zone.astype(bool) & bright] = 5

    # Sidewalks — lower sides, lighter gray
    lside = np.zeros((H, W), bool)
    lside[int(H*0.45):, :int(W*0.15)] = True
    rside = np.zeros((H, W), bool)
    rside[int(H*0.45):, int(W*0.85):] = True
    beige = (img_rgb[:,:,0] > 150) & (img_rgb[:,:,1] > 140) & (img_rgb[:,:,2] > 120)
    mask[(lside | rside) & beige] = 2

    # Vegetation — green-ish, sides
    green = (hsv[:,:,0] > 35) & (hsv[:,:,0] < 90) & (hsv[:,:,1] > 40) & (hsv[:,:,2] > 30)
    veg_zone = np.zeros((H, W), bool)
    veg_zone[int(H*0.35):int(H*0.75), :int(W*0.2)] = True
    veg_zone[int(H*0.35):int(H*0.75), int(W*0.8):] = True
    mask[veg_zone & green] = 3

    # Smooth with morphological ops
    kernel = np.ones((5, 5), np.uint8)
    for cls_id in range(6):
        m = (mask == cls_id).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        mask[m.astype(bool)] = cls_id

    return mask


def generate_dataset(output_dir="data/road_dataset", n=400, img_size=(256, 256)):
    """Generate full dataset with COCO polygon annotations."""
    out = Path(output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    gen = SyntheticSceneGenerator(W=img_size[0], H=img_size[1])
    coco = {
        "images": [], "annotations": [],
        "categories": [{"id": i, "name": nm} for i, nm in enumerate(CLASS_NAMES)]
    }
    ann_id = 0

    for i in range(n):
        img_arr, mask_arr = gen.generate()
        fname_img  = f"road_{i:05d}.jpg"
        fname_mask = f"road_{i:05d}.png"

        Image.fromarray(img_arr).save(out / "images" / fname_img, quality=92)
        Image.fromarray(mask_arr).save(out / "masks"  / fname_mask)

        coco["images"].append({"id": i, "file_name": fname_img,
                                "width": img_size[0], "height": img_size[1]})

        for cls_id in range(len(CLASS_NAMES)):
            polys = extract_polygons(mask_arr, cls_id)
            for poly in polys:
                seg = [pt for xy in poly["points"] for pt in xy]
                if len(seg) >= 6:
                    pts_arr = np.array(poly["points"])
                    x,y = pts_arr[:,0].min(), pts_arr[:,1].min()
                    w,h = pts_arr[:,0].max()-x, pts_arr[:,1].max()-y
                    coco["annotations"].append({
                        "id": ann_id, "image_id": i, "category_id": cls_id,
                        "segmentation": [seg], "area": poly["area"],
                        "bbox": [int(x),int(y),int(w),int(h)], "iscrowd": 0
                    })
                    ann_id += 1

        if (i+1) % 50 == 0:
            print(f"  {i+1}/{n} images generated …")

    with open(out / "annotations.json", "w") as f:
        json.dump(coco, f)

    print(f"✓ Dataset: {n} images, {ann_id} polygon annotations → {output_dir}")
    return str(out)


if __name__ == "__main__":
    print("Generating road dataset …")
    generate_dataset(n=50)   # quick test: 50 images
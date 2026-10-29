"""Cut full-body pedestrian sprites (RGBA) out of the Penn-Fudan pedestrian dataset.

    python -I -m abotn_evaluator.crowd.make_sprites \
        --src data/pedestrian_raw/PennFudanPed --out data/pedestrian_sprites

Each sprite is the instance mask of one walking person, cropped to its box. Only
people that are fully visible (mask away from the image border), large enough and
not overlapped by another annotated person are kept. Alpha is the mask eroded by
one pixel and feathered, so the silhouette has no halo of background pixels.
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np


def extract(src, out, min_height=200, margin=3, max_overlap=0.03):
    os.makedirs(out, exist_ok=True)
    kept = []
    for img_path in sorted(glob.glob(os.path.join(src, "PNGImages", "*.png"))):
        name = os.path.splitext(os.path.basename(img_path))[0]
        mask_path = os.path.join(src, "PedMasks", f"{name}_mask.png")
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        masks = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if img is None or masks is None:
            continue
        H, W = masks.shape
        for pid in np.unique(masks):
            if pid == 0:
                continue
            m = masks == pid
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            h, w = y1 - y0, x1 - x0
            if h < min_height or not (1.8 <= h / w <= 4.5):
                continue
            if y0 < margin or x0 < margin or y1 > H - margin or x1 > W - margin:
                continue
            others = (masks[y0:y1, x0:x1] > 0) & ~m[y0:y1, x0:x1]
            if others.sum() > max_overlap * h * w:
                continue
            fill = m[y0:y1, x0:x1].mean()
            if not 0.35 <= fill <= 0.8:
                continue

            pad = 4
            y0p, y1p, x0p, x1p = max(0, y0 - pad), min(H, y1 + pad), max(0, x0 - pad), min(W, x1 + pad)
            crop = img[y0p:y1p, x0p:x1p]
            alpha = m[y0p:y1p, x0p:x1p].astype(np.uint8) * 255
            alpha = cv2.erode(alpha, np.ones((3, 3), np.uint8))
            alpha = cv2.GaussianBlur(alpha, (5, 5), 1.0)
            rgba = np.dstack([crop, alpha])

            sprite_name = f"{name}_{pid}.png"
            cv2.imwrite(os.path.join(out, sprite_name), rgba)
            kept.append({"file": sprite_name, "source": os.path.basename(img_path), "height_px": int(h)})

    with open(os.path.join(out, "sprites.json"), "w") as f:
        json.dump({"source": "Penn-Fudan Pedestrian Database", "sprites": kept}, f, indent=1)
    return kept


def montage(out, path, cell=(80, 200), cols=16):
    files = sorted(f for f in os.listdir(out) if f.endswith(".png"))
    rows = (len(files) + cols - 1) // cols
    canvas = np.full((rows * cell[1], cols * cell[0], 3), 127, np.uint8)
    for i, f in enumerate(files):
        rgba = cv2.imread(os.path.join(out, f), cv2.IMREAD_UNCHANGED)
        s = min(cell[0] / rgba.shape[1], cell[1] / rgba.shape[0])
        rgba = cv2.resize(rgba, (max(1, int(rgba.shape[1] * s)), max(1, int(rgba.shape[0] * s))), interpolation=cv2.INTER_AREA)
        a = rgba[..., 3:] / 255.0
        r, c = divmod(i, cols)
        y, x = r * cell[1] + cell[1] - rgba.shape[0], c * cell[0]
        roi = canvas[y:y + rgba.shape[0], x:x + rgba.shape[1]]
        roi[:] = (rgba[..., :3] * a + roi * (1 - a)).astype(np.uint8)
    cv2.imwrite(path, canvas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-height", type=int, default=200)
    args = ap.parse_args()
    kept = extract(args.src, args.out, min_height=args.min_height)
    montage(args.out, os.path.join(os.path.dirname(os.path.abspath(args.out)), "pedestrian_sprites_montage.jpg"))
    print(f"kept {len(kept)} sprites -> {args.out}")

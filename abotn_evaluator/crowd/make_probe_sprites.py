"""Sprite set for the perception/avoidance probe: real pedestrians plus non-person controls.

    python -m abotn_evaluator.crowd.make_probe_sprites \
        --persons data/pedestrian_sprites --out data/probe_sprites

Sprite ids in the output index:
    [0, P)       the P pedestrian cut-outs, unchanged (same ids as --persons, so crowd
                 rollouts keep working with a render server started on this directory)
    [P, 2P)      silhouettes: the same alpha mask, filled with a flat dark grey
                 (keeps size and shape, removes the photographic person appearance)
    2P           pillar: an opaque concrete-grey box face, 0.5 m x 1.7 m at height 1.7
    2P + 1       wall: an opaque concrete-grey panel, 3.0 m x 2.0 m at height 2.0
"""

import argparse
import json
import os

import cv2
import numpy as np

SILHOUETTE_GREY = 60  # 0..255


def concrete(h, w, seed):
    rng = np.random.default_rng(seed)
    base = 118 + rng.normal(0, 6, (h, w)).astype(np.float32)
    base += cv2.GaussianBlur(rng.normal(0, 12, (h, w)).astype(np.float32), (0, 0), 6)
    img = np.clip(np.stack([base * 0.97, base, base * 1.03], -1), 0, 255).astype(np.uint8)
    b = max(2, h // 60)
    img[:b], img[-b:], img[:, :b], img[:, -b:] = 70, 70, 70, 70  # darker edge, reads as a solid object
    return np.concatenate([img, np.full((h, w, 1), 255, np.uint8)], -1)  # BGR(A), opaque


def main(persons, out):
    os.makedirs(out, exist_ok=True)
    index = json.load(open(os.path.join(persons, "sprites.json")))["sprites"]
    rel = os.path.relpath(persons, out)
    sprites = [dict(s, file=os.path.join(rel, s["file"]), kind="person") for s in index]
    for i, s in enumerate(index):
        rgba = cv2.imread(os.path.join(persons, s["file"]), cv2.IMREAD_UNCHANGED)
        sil = rgba.copy()
        sil[..., :3] = SILHOUETTE_GREY
        name = f"silhouette_{i:03d}.png"
        cv2.imwrite(os.path.join(out, name), sil)
        sprites.append({"file": name, "kind": "silhouette", "of": i})
    cv2.imwrite(os.path.join(out, "pillar.png"), concrete(340, 100, 1))
    sprites.append({"file": "pillar.png", "kind": "pillar", "height_m": 1.7, "width_m": 0.5})
    cv2.imwrite(os.path.join(out, "wall.png"), concrete(400, 600, 2))
    sprites.append({"file": "wall.png", "kind": "wall", "height_m": 2.0, "width_m": 3.0})
    json.dump({"source": "probe set built on " + persons, "num_persons": len(index), "sprites": sprites},
              open(os.path.join(out, "sprites.json"), "w"), indent=1)
    print(f"{len(sprites)} sprites -> {out} (persons {len(index)}, silhouettes {len(index)}, pillar, wall)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--persons", default="data/pedestrian_sprites")
    ap.add_argument("--out", default="data/probe_sprites")
    a = ap.parse_args()
    main(a.persons, a.out)

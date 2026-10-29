"""Image-level validity of the probe poses: python -m abotn_evaluator.crowd.probe_visibility outputs/crowd_probe

Some probe poses come from moments where the robot stood inside or against scene geometry,
so the 3DGS render near the camera is a blur of floaters and an inserted object is hidden.
For every record in ``<root>/shard*.jsonl`` this re-renders the current front frame without
an object and with each object of the probe, and writes ``<root>/visibility.jsonl``:
    sharpness   variance of the Laplacian of the clean frame (low = degenerate render)
    visible     per object condition, the share of image pixels the object changed
                (max channel difference > DIFF / 255 against the clean frame); an object that
                is occluded by scene geometry or buried in floaters changes ~0 pixels
``probe_analyze`` uses it, when present, to drop poses where the object is not visible.
"""

import glob
import json
import os
import sys

import cv2
import numpy as np

from abotn_evaluator.crowd.probe import OBJECTS, ROOT, SCENE, make_pose
from abotn_evaluator.crowd.sim import WalkableMap
from abotn_evaluator.render_client import CameraConfig, GaussianRenderer
from abotn_evaluator.scene import GaussianScene

DIFF = 8  # low, so that a dark silhouette on a dark background still counts as in view


def main(root, render_url="http://127.0.0.1:7036/render_gs"):
    scene = GaussianScene(local_data_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations",
                          local_map_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    episode = scene.get_episode_by_id(SCENE)
    occ = episode.occ_map if episode.occ_map.ndim == 2 else episode.occ_map[..., 0]
    wmap = WalkableMap(occ, episode.meta_data, episode.height_map, num_goals=2)
    renderer = GaussianRenderer(render_url=render_url, camera_config=CameraConfig(), num_views=1)
    render = lambda pose, actors: np.asarray(renderer.render_at_pose(pose, SCENE, actors=actors)[0].convert("RGB"))

    out = open(os.path.join(root, "visibility.jsonl"), "w")
    for f in sorted(glob.glob(os.path.join(root, "shard*.jsonl"))):
        shard = int(os.path.basename(f)[len("shard"):-len(".jsonl")])
        for j, line in enumerate(open(f)):
            r = json.loads(line)
            pose, _ = make_pose(*r["pose_xy_yaw"], episode)
            clean = render(pose, None)
            gray = cv2.cvtColor(clean, cv2.COLOR_RGB2GRAY)
            rec = {"shard": shard, "pose": j, "seed": r["seed"], "task": r["task"], "step": r["step"],
                   "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()), "visible": {}}
            for key, v in r["conditions"].items():
                if "@" not in key:
                    continue
                kind = key.split("@")[0]
                xy = np.array(v["obj_world_xy"])
                gz = float(wmap.ground_z(xy[None])[0])
                img = render(pose, [[float(xy[0]), float(xy[1]), gz, OBJECTS[kind][0], int(v["sprite_id"])]])
                diff = np.abs(img.astype(int) - clean.astype(int)).max(-1)
                rec["visible"][key] = float((diff > DIFF).mean())
            out.write(json.dumps(rec) + "\n"); out.flush()
            print(f"[vis] s{shard} {j} {r['task']} t={r['step']} sharp={rec['sharpness']:.0f} "
                  + " ".join(f"{k}={v:.3f}" for k, v in rec["visible"].items()), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

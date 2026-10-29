"""Crowd-free copy of an exported split: every frame rendered again at the same pose without the people.

    python -m abotn_evaluator.crowd.nocrowd --root outputs/rush_dataset/pilot --split test
    python utils/citywalker.py ... --data-path <root>/citywalker_test_nocrowd.jsonl --output-dir <root>/baseline_test_nocrowd
    python -m abotn_evaluator.crowd.open_loop_eval --root <root> --pred <root>/baseline_test/pred_*.jsonl \
        --control <root>/baseline_test_nocrowd/pred_*.jsonl

The control keeps everything else of a sample (the waypoint history, which the expert walked
around the people, and the goal), so a policy that reads the crowd from the images responds less
on it, and one that copies the history responds the same.

Writes <root>/nocrowd/<scene>/<episode>/NNN.jpg and <root>/citywalker_<split>_nocrowd.jsonl.
Episodes without people ("original") keep their frames.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np

ROOT = "/project/khanhnt/SocialNav"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--render-url", default="http://127.0.0.1:7036/render_gs")
    ap.add_argument("--data-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations")
    ap.add_argument("--map-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    args = ap.parse_args()

    from abotn_evaluator.crowd.probe import make_pose
    from abotn_evaluator.render_client import CameraConfig, GaussianRenderer
    from abotn_evaluator.scene import GaussianScene

    root = os.path.abspath(args.root)
    items = [json.loads(line) for line in open(os.path.join(root, f"citywalker_{args.split}.jsonl"))]
    need = defaultdict(set)  # (scene, episode) -> frame paths
    for it in items:
        if it["tags"]["condition"] != "original":
            need[(it["tags"]["scene"], it["tags"]["episode"])].update(it["images"])

    scene = GaussianScene(local_data_path=args.data_dir, local_map_path=args.map_dir)
    renderer = GaussianRenderer(render_url=args.render_url, camera_config=CameraConfig(), num_views=1)
    remap, episode = {}, {}
    for sid, ep_name in sorted(need):  # scene by scene: the server holds one scene per GPU
        if sid not in episode:
            episode[sid] = scene.get_episode_by_id(sid)
        ep = np.load(os.path.join(root, "episodes", sid, ep_name, "episode.npz"))
        out_dir = os.path.join(root, "nocrowd", sid, ep_name)
        os.makedirs(out_dir, exist_ok=True)
        for src in sorted(need[(sid, ep_name)]):
            name = os.path.basename(src)
            dst = os.path.join(out_dir, name)
            if not os.path.exists(dst):
                t = int(os.path.splitext(name)[0])
                pose, _ = make_pose(ep["xy"][t, 0], ep["xy"][t, 1], ep["yaw"][t], episode[sid])
                renderer.render_at_pose(pose, sid, actors=None)[0].convert("RGB").save(dst, quality=92)
            remap[src] = dst
        print(f"[nocrowd] {sid}/{ep_name}: {len(need[(sid, ep_name)])} frames", flush=True)

    path = os.path.join(root, f"citywalker_{args.split}_nocrowd.jsonl")
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps({**it, "images": [remap.get(p, p) for p in it["images"]]}) + "\n")
    print(f"-> {path} ({len(remap)} frames rendered or reused)")


if __name__ == "__main__":
    main()

"""A/B of the expert's "patience" on a generated dataset: python -m abotn_evaluator.crowd.patience_ab --root outputs/rush_dataset/pilot

Replays every crowded episode of ``<root>/episodes`` without rendering (datagen is deterministic
per scene, split and index), once with patience off and once with ``datagen.PATIENCE_STEPS``,
and writes one line per (episode, setting) to ``<root>/patience_ab.jsonl``: outcome, speed,
stops, fallbacks, closest person and contacts by kind. ``pilot_*`` keep the generated episode's
own outcome, so the patience-off replay can be checked against it.
"""

import argparse
import glob
import json
import os
from multiprocessing import Pool

ROOT = "/project/khanhnt/SocialNav"


def job(args):
    scene_id, jobs, data_dir, map_dir, sprite_dir = args
    from abotn_evaluator.crowd import datagen
    from abotn_evaluator.scene import GaussianScene

    scene = GaussianScene(local_data_path=data_dir, local_map_path=map_dir)
    ctx = datagen.SceneContext(scene, scene_id)
    out = []
    for split, idx, pilot in jobs:
        pool = datagen.sprite_pool(split, sprite_dir)
        for pat in [0.0, datagen.PATIENCE_STEPS]:
            s = datagen.run_episode(ctx, None, None, split, idx, pool, patience=pat)
            o = s["outcome"]
            out.append({"scene": scene_id, "split": split, "idx": idx, "patience": pat, "density": s["recipe"]["density"],
                        "condition": s["recipe"]["condition"], "pilot_reason": pilot["reason"], "pilot_steps": pilot["steps"],
                        **{k: o[k] for k in ["reason", "success", "steps", "speed", "stop_fraction", "fallback_fraction", "min_person_dist"]},
                        **{f"c_{k}": v for k, v in o["contacts"].items()}})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", help="default: <root>/patience_ab.jsonl")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--data-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations")
    ap.add_argument("--map-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    ap.add_argument("--sprite-dir", default=f"{ROOT}/data/pedestrian_sprites")
    args = ap.parse_args()
    out = args.out or os.path.join(args.root, "patience_ab.jsonl")

    by_scene = {}
    for p in sorted(glob.glob(f"{args.root}/episodes/*/*/episode.json")):
        s = json.load(open(p))
        if s["recipe"]["condition"] == "original":
            continue
        by_scene.setdefault(s["scene"], []).append((s["split"], s["index"], s["outcome"]))
    tasks = []
    for sc, jobs in by_scene.items():  # chunks of 3 episodes per process
        for i in range(0, len(jobs), 3):
            tasks.append((sc, jobs[i:i + 3], args.data_dir, args.map_dir, args.sprite_dir))
    with Pool(min(args.workers, len(tasks))) as pool, open(out, "w") as f:
        for res in pool.imap_unordered(job, tasks):
            for r in res:
                f.write(json.dumps(r) + "\n")
                f.flush()
    print("->", out)


if __name__ == "__main__":
    main()

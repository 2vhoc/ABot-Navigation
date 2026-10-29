"""Quality report of a generated rush-hour dataset (datagen.py + export.py).

    python -m abotn_evaluator.crowd.qc --root outputs/rush_dataset/pilot --split train \
        [--videos 3] [--loader-check checkpoints/SocialNav-Qwen2.5-VL-SAFE-GRPO]

Prints and writes <root>/qc_<split>.json:
    episodes   outcome by crowd condition and density: success, speed, stops, expert
               fallbacks, contacts per episode by kind (frontal = a person seen in front;
               beside_or_behind / unseen = people who walk into the robot, which never
               gives way here), static clearance
    labels     expert plans checked against the benchmark's kinematics and the true crowd:
               step lengths (<= 1 m), clearance to obstacles at every waypoint, distance
               from each waypoint k to every person seen in the last 5 frames at t + k + 1,
               re-planning jitter (plan(t)[1:] vs plan(t + 1)[:-1])
    samples    the counts export.py wrote
--videos k     front camera with the plan (orange) and the crowd-free plan (dashed white),
               next to a top-down view, for the k episodes with most people in view
               (<root>/qc_videos/<scene>_<episode>.mp4)
--loader-check builds src/dataset/sft_dataset.SupervisedDataset on sft_<split>.jsonl with
               the checkpoint's processor and decodes a few samples
"""

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

from abotn_evaluator.crowd.evaluator import COLLISION_DIST
from abotn_evaluator.crowd.expert import HORIZON, ROBOT_CLEARANCE, SAFE_DIST, HISTORY, to_model
from abotn_evaluator.crowd.sim import SUBSTEPS

ROOT = "/project/khanhnt/SocialNav"
DENSITY_BINS = [(0.0, 0.10), (0.10, 0.175), (0.175, 0.26)]


def load_episodes(root, split):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "episodes", "*", f"{split}_*"))):
        p = os.path.join(d, "episode.json")
        if os.path.exists(p):
            s = json.load(open(p))
            if s.get("status") == "ok":
                s["dir"] = d
                out.append(s)
    return out


def group_name(s):
    r = s["recipe"]
    if r["condition"] != "rush":
        return r["condition"]
    for lo, hi in DENSITY_BINS:
        if lo <= r["density"] < hi:
            return f"rush {lo:.2f}-{hi:.2f}"
    return "rush"


def episode_table(eps):
    groups = {}
    for s in eps:
        groups.setdefault(group_name(s), []).append(s)
        groups.setdefault("all", []).append(s)
    for s in eps:  # speed and stops over the executed steps, without the final jump onto the goal
        xy = np.load(os.path.join(s["dir"], "episode.npz"))["xy"]
        steps = np.linalg.norm(np.diff(xy[:-1], axis=0), axis=1)
        if len(steps):
            s["outcome"]["speed"], s["outcome"]["stop_fraction"] = float(steps.mean()), float(np.mean(steps < 0.05))
    table = {}
    for name, ss in sorted(groups.items()):
        o = [s["outcome"] for s in ss]
        table[name] = {
            "episodes": len(ss),
            "people": float(np.mean([s["recipe"]["num_people"] for s in ss])),
            "success": float(np.mean([x["success"] for x in o])),
            "reasons": {k: sum(x["reason"] == k for x in o) for k in ["arrived", "stuck", "max_steps"]},
            "speed": float(np.mean([x["speed"] for x in o])),
            "stop_fraction": float(np.mean([x["stop_fraction"] for x in o])),
            "fallback_fraction": float(np.mean([x["fallback_fraction"] for x in o])),
            "contacts_per_episode": {k: float(np.mean([x["contacts"][k] for x in o]))
                                     for k in ["frontal", "beside_or_behind", "unseen"]},
            "min_static_clearance": float(np.min([x["min_static_clearance"] for x in o])),
            "people_in_view": float(np.mean([x["people_in_view_mean"] for x in o])),
            "steps": int(np.sum([x["steps"] for x in o])),
        }
    return table


def label_checks(eps, rmaps):
    step_len, jitter, wall, person, person_frontal = [], [], [], [], []
    for s in eps:
        ep = np.load(os.path.join(s["dir"], "episode.npz"))
        xy, plan, vis = ep["xy"], ep["plan"], ep["vis"]
        T = len(plan)
        pts = np.concatenate([xy[:T, None], plan], axis=1)  # (T, 6, 2)
        step_len.append(np.linalg.norm(np.diff(pts, axis=1), axis=2).ravel())
        if T > 1:
            jitter.append(np.linalg.norm(plan[:-1, 1:] - plan[1:, :-1], axis=2).mean(1))
        rmap = rmaps.get(s["scene"])
        if rmap is not None:
            wall.append(rmap.clearance(plan.reshape(-1, 2)))
        cp = os.path.join(s["dir"], "crowd.npz")
        if os.path.exists(cp) and vis.size:
            traj = np.load(cp)["traj"]
            for t in range(T):
                known = vis[max(0, t - HISTORY + 1):t + 1].any(0)
                if not known.any():
                    continue
                rows = [min((t + k + 1) * SUBSTEPS, len(traj) - 1) for k in range(HORIZON)]
                d = np.linalg.norm(traj[rows][:, known] - plan[t][:, None], axis=2)  # (5, n_known)
                person.append(d.min(1))
                ahead = to_model(traj[t * SUBSTEPS][known], *xy[t], ep["yaw"][t])[:, 1] > 0.3
                if ahead.any():
                    person_frontal.append(d[:, ahead].min(1))
    step_len, jitter = np.concatenate(step_len), np.concatenate(jitter) if jitter else np.zeros(1)
    out = {
        "waypoint_step_m": {"max": float(step_len.max()), "mean": float(step_len.mean()),
                            "over_1m": int((step_len > 1.0 + 1e-3).sum())},
        "replan_jitter_m": {"mean": float(jitter.mean()), "p95": float(np.percentile(jitter, 95))},
    }
    if wall:
        wall = np.concatenate(wall)
        out["waypoint_clearance_m"] = {"min": float(wall.min()), "below_robot_clearance": int((wall < ROBOT_CLEARANCE - 1e-6).sum()),
                                       "p5": float(np.percentile(wall, 5))}
    if person:
        person, person_frontal = np.array(person), np.array(person_frontal).reshape(-1, HORIZON)
        # Per waypoint k (1..5 s ahead): the expert guarantees SAFE_DIST to seen people for the
        # first HARD_SECONDS only, later waypoints are soft costs and re-planned every step.
        out["plan_to_seen_people_m"] = {
            "samples": len(person), "median_by_waypoint": np.median(person, 0).round(3).tolist(),
            "below_contact_by_waypoint": np.mean(person < COLLISION_DIST, 0).round(4).tolist(),
            "below_safe_by_waypoint": np.mean(person < SAFE_DIST, 0).round(4).tolist(),
            "ahead_below_contact_by_waypoint": np.mean(person_frontal < COLLISION_DIST, 0).round(4).tolist(),
        }
    return out


def make_video(s, ctx, out_path):
    from abotn_evaluator.crowd.case_study import PLAN, TopDown, encode, hud, project_plan

    ep = np.load(os.path.join(s["dir"], "episode.npz"))
    cp = os.path.join(s["dir"], "crowd.npz")
    traj = np.load(cp)["traj"] if os.path.exists(cp) else None
    xy, yaw, plan, free, goal = ep["xy"], ep["yaw"], ep["plan"], ep["free_plan"], ep["goal"]
    track = np.concatenate([xy, yaw[:, None]], 1)
    top = TopDown(ctx.rmap, ctx.occ)
    gt, _ = ctx.rmap.path_from(xy[0], goal)  # crowd-free shortest path, the "GT path" of the legend
    gt = np.vstack([xy[:1], goal[None]]) if gt is None else gt
    frames = []
    for t in range(len(plan)):
        img = cv2.imread(os.path.join(s["dir"], "frames", f"{t:03d}.jpg"))
        wp, wf = to_model(plan[t], *track[t]), to_model(free[t], *track[t])
        project_plan(img, wf, track[t], ctx.rmap, (255, 255, 255), dashed=True)
        project_plan(img, wp, track[t], ctx.rmap, PLAN)
        people = traj[t * SUBSTEPS] if traj is not None else None
        contact = ep["step_min"][t] < COLLISION_DIST
        r = s["recipe"]
        density = "" if r["density"] is None else f"{r['density']:.2f}/m2 "
        hud(img, [(f"{r['condition']} {density}step {t}  goal {np.linalg.norm(goal - xy[t]):.1f} m  in view {ep['num_in_view'][t]}", (255, 255, 255)),
                  (f"fallback {['-', 'closest_safe', 'stay'][ep['fallback'][t]]}  perturbed {bool(ep['noise'][t])}  "
                   f"overlap {bool(ep['overlap_in_view'][t])}", (255, 255, 255))],
            "CONTACT in this step" if contact else None)
        td = top.draw(gt, track, t, people, [(wp, PLAN, False), (wf, (255, 255, 255), True)], contact)
        frames.append(np.concatenate([img, td], 1))
    encode(frames, out_path)


def import_sft_dataset():
    """src.dataset.sft_dataset and src.params.DataArguments without running src/dataset/__init__.py
    and the rest of src/params.py, which need the training-only packages (trl, deepspeed)."""
    import ast
    import types
    from dataclasses import dataclass, field
    from typing import Optional

    sys.path[:0] = [ROOT]
    tree = ast.parse(open(os.path.join(ROOT, "src", "params.py")).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DataArguments")
    ns = {"dataclass": dataclass, "field": field, "Optional": Optional}
    exec(compile(ast.Module([cls], []), "src/params.py", "exec"), ns)
    params = types.ModuleType("src.params")
    params.DataArguments = ns["DataArguments"]
    pkg = types.ModuleType("src.dataset")
    pkg.__path__ = [os.path.join(ROOT, "src", "dataset")]
    sys.modules.update({"src.params": params, "src.dataset": pkg})
    from src.dataset import sft_dataset
    return sft_dataset, params.DataArguments


def loader_check(root, split, checkpoint, n=4):
    from transformers import AutoProcessor

    sft_dataset, DataArguments = import_sft_dataset()
    processor = AutoProcessor.from_pretrained(checkpoint)
    args = DataArguments(data_path=os.path.join(root, f"sft_{split}.jsonl"), image_folder=root)
    ds = sft_dataset.SupervisedDataset(args.data_path, processor, args, model_id=checkpoint)
    DataCollatorForSupervisedDataset = sft_dataset.DataCollatorForSupervisedDataset
    idx = np.linspace(0, len(ds) - 1, n).astype(int)
    items = [ds[int(i)] for i in idx]
    batch = DataCollatorForSupervisedDataset(processor.tokenizer.pad_token_id)(items)
    image_pad = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return {
        "records": len(ds),
        "input_ids": list(batch["input_ids"].shape),
        "image_tokens_per_sample": [int((it["input_ids"] == image_pad).sum()) for it in items],
        "image_grid_thw": [list(map(int, g)) for g in batch["image_grid_thw"][:HISTORY]],
        "input_waypoints": list(batch["input_waypoints"].shape),
        "gt_waypoints": list(batch["gt_waypoints"].shape),
        "train_branch": [it.get("train_branch") for it in items],
        "batch_keys": sorted(batch.keys()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--videos", type=int, default=0)
    ap.add_argument("--loader-check", default="", help="checkpoint directory (processor)")
    args = ap.parse_args()

    eps = load_episodes(args.root, args.split)
    report = {"split": args.split, "episodes": episode_table(eps)}

    from abotn_evaluator.crowd.datagen import SceneContext
    from abotn_evaluator.scene import GaussianScene

    scene = GaussianScene(local_data_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations",
                          local_map_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    ctxs = {sid: SceneContext(scene, sid) for sid in sorted({s["scene"] for s in eps})}
    report["labels"] = label_checks(eps, {k: c.rmap for k, c in ctxs.items()})
    sp = os.path.join(args.root, f"export_{args.split}.json")
    if os.path.exists(sp):
        report["samples"] = json.load(open(sp))
    if args.loader_check:
        report["loader"] = loader_check(os.path.abspath(args.root), args.split, args.loader_check)
    if args.videos:
        os.makedirs(os.path.join(args.root, "qc_videos"), exist_ok=True)
        busy = sorted(eps, key=lambda s: -s["outcome"]["people_in_view_mean"])[:args.videos]
        report["videos"] = []
        for s in busy:
            path = os.path.join(args.root, "qc_videos", f"{s['scene']}_{os.path.basename(s['dir'])}.mp4")
            make_video(s, ctxs[s["scene"]], path)
            report["videos"].append(path)
    with open(os.path.join(args.root, f"qc_{args.split}.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

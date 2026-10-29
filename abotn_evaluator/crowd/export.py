"""Turn generated episodes (datagen.py) into SocialNav training and evaluation files.

    python -m abotn_evaluator.crowd.export --root outputs/rush_dataset/pilot --split train

One sample per executed step t, as the policy sees it at deployment (utils/abotn_agent.py):
    images           frames t-4..t, the oldest repeated while fewer than 5 exist
    input_waypoints  positions at those frames, then the goal, in the robot frame at t
                     ([right, front], metres / step_scale)
    gt_waypoints     the expert's 5-waypoint plan at t, same frame
    arrive           1 on the step that reaches the goal

Writes into --root:
    sft_<split>.jsonl         LLaVA-style records for src/train/train_sft.py (--data_path, with
                              --image_folder <root>); extra metadata keys are ignored there.
                              --absolute-paths: image paths the loader opens as they are, so the
                              file can be concatenated with other data that has its own image_folder
    citywalker_<split>.jsonl  the same samples for utils/citywalker.py (absolute image paths,
                              categories as its TEST_CATEGORIES)
    export_<split>.json       counts per tag

Samples are dropped when a person in view stands closer than COLLISION_DIST in any of the 5
frames (the sprite fills the image from inside the robot: never seen in reality) and when
the expert had no statically valid move ("stay" fallback). Episodes the expert did not finish
(stuck, out of steps: it was boxed in by people who never give way) are left out unless
--keep-failed. --interaction-repeat k writes the
samples where the crowd changed the plan k times in the SFT file (not in the eval file).

Categories (CityWalker's names, defined here for crowds):
    crowd                   >= 5 people in view within 10 m
    person_close_by         a person in view within 2 m
    turn                    the plan turns > 30 deg (direction of its last waypoint)
    action_target_mismatch  plan direction > 45 deg off the goal direction
    crossing                a person in view within 6 m walks across the robot's heading
                            (> 0.5 m/s, |cos| < 0.5); CityWalker's crossing is a street crossing
    other                   none of the above
"""

import argparse
import ast
import glob
import json
import os
from collections import Counter

import numpy as np

from abotn_evaluator.crowd.evaluator import COLLISION_DIST
from abotn_evaluator.crowd.expert import HISTORY, to_model
from abotn_evaluator.crowd.sim import SUBSTEPS

ROOT = "/project/khanhnt/SocialNav"
CATEGORIES = ["crowd", "person_close_by", "turn", "action_target_mismatch", "crossing", "other"]
INTERACTION_ADE, INTERACTION_DV = 0.3, 0.25  # m


def load_prompt(path=f"{ROOT}/utils/abotn_agent.py"):
    """PROMPT of the deployment agent, read without importing it (that pulls in the model)."""
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PROMPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"no PROMPT in {path}")


def angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1))))


def episode_samples(ep_dir, root, keep_overlap=False, keep_failed=False):
    summary = json.load(open(os.path.join(ep_dir, "episode.json")))
    if summary.get("status") != "ok":
        return
    if not keep_failed and not summary["outcome"]["success"]:
        yield None, f"episode_{summary['outcome']['reason']}"
        return
    ep = np.load(os.path.join(ep_dir, "episode.npz"))
    crowd_path = os.path.join(ep_dir, "crowd.npz")
    traj = np.load(crowd_path)["traj"] if os.path.exists(crowd_path) else None
    xy, yaw, plan, free, goal = ep["xy"], ep["yaw"], ep["plan"], ep["free_plan"], ep["goal"]
    T = len(plan)
    vis = ep["vis"]
    rec = summary["recipe"]
    arrived = summary["outcome"]["success"]

    for t in range(T):
        idx = [max(0, t - HISTORY + 1 + k) for k in range(HISTORY)]
        if not keep_overlap and ep["overlap_in_view"][idx].any():
            yield None, "overlap"
            continue
        if ep["fallback"][t] == 2:
            yield None, "stay"
            continue
        x, y, th = xy[t, 0], xy[t, 1], yaw[t]
        hist = to_model(xy[idx], x, y, th)
        target = to_model(goal[None], x, y, th)[0]
        gt = to_model(plan[t], x, y, th)
        gt_free = to_model(free[t], x, y, th)

        n_vis, close, crossing, crowd = int(vis[t].sum()) if vis.size else 0, False, False, False
        min_vis = None
        if traj is not None and n_vis:
            pos = traj[t * SUBSTEPS][vis[t]]
            a, b = (t - 1, t) if t else (0, 1)
            vel = traj[b * SUBSTEPS][vis[t]] - traj[a * SUBSTEPS][vis[t]]  # m per 1 s step
            rel = to_model(pos, x, y, th)
            d = np.linalg.norm(rel, axis=1)
            min_vis = float(d.min())
            close = bool(min_vis < 2.0)
            crowd = int((d < 10).sum()) >= 5
            heading = np.array([np.cos(th), np.sin(th)])
            speed = np.linalg.norm(vel, axis=1)
            cos = (vel @ heading) / (speed + 1e-9)
            crossing = bool(np.any((d < 6) & (speed > 0.5) & (np.abs(cos) < 0.5)))
        direction = gt[-1] if np.linalg.norm(gt[-1]) > 0.3 else gt[np.argmax(np.linalg.norm(gt, axis=1))]
        moving = np.linalg.norm(direction) > 0.3
        turn = moving and angle_deg(direction, [0, 1]) > 30
        mismatch = moving and np.linalg.norm(target) > 0.5 and angle_deg(direction, target) > 45
        cats = [int(crowd), int(close), int(turn), int(mismatch), int(crossing)]
        cats.append(int(not any(cats)))

        ade = float(np.linalg.norm(gt - gt_free, axis=1).mean())
        dv = abs(float(np.linalg.norm(gt[0])) - float(np.linalg.norm(gt_free[0])))
        last = arrived and t == T - 1
        rel_frames = [os.path.relpath(os.path.join(ep_dir, "frames", f"{k:03d}.jpg"), root) for k in idx]
        yield {
            "frames": rel_frames,
            "input_waypoints": np.vstack([hist, target[None]]),
            "gt_waypoints": gt,
            "arrive": [int(last)],
            "categories": cats,
            "tags": {
                "scene": summary["scene"], "episode": os.path.basename(ep_dir), "step": t,
                "condition": rec["condition"], "density": rec["density"], "start_type": rec["start_type"],
                "goal_dist": float(np.linalg.norm(target)), "num_in_view": n_vis,
                "min_dist_in_view": min_vis, "interaction": bool(ade > INTERACTION_ADE or dv > INTERACTION_DV),
                "crowd_free_ade": ade, "fallback": int(ep["fallback"][t]),
                "perturbed_recently": bool(ep["noise"][max(0, t - 2):t].any()),
                "next_step_min_person_dist": float(ep["step_min"][t]),
            },
        }, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True, help="datagen --out directory")
    ap.add_argument("--split", required=True)
    ap.add_argument("--step-scale", type=float, default=1.0)
    ap.add_argument("--interaction-repeat", type=int, default=1)
    ap.add_argument("--keep-overlap", action="store_true")
    ap.add_argument("--keep-failed", action="store_true")
    ap.add_argument("--absolute-paths", action="store_true")
    args = ap.parse_args()

    prompt = load_prompt()
    root = os.path.abspath(args.root)
    eps = sorted(d for d in glob.glob(os.path.join(root, "episodes", "*", f"{args.split}_*"))
                 if os.path.exists(os.path.join(d, "episode.json")))
    counts, n_sft, n_eval = Counter(), 0, 0
    with open(os.path.join(root, f"sft_{args.split}.jsonl"), "w") as f_sft, \
            open(os.path.join(root, f"citywalker_{args.split}.jsonl"), "w") as f_eval:
        for ep_dir in eps:
            counts["episodes"] += 1
            for s, status in episode_samples(ep_dir, root, args.keep_overlap, args.keep_failed):
                counts[f"samples_{status}"] += 1
                if s is None:
                    continue
                tags = s["tags"]
                for c, v in zip(CATEGORIES, s["categories"]):
                    counts[f"cat_{c}"] += v
                counts[f"condition_{tags['condition']}"] += 1
                counts["interaction"] += tags["interaction"]
                counts["arrive"] += s["arrive"][0]
                counts["fallback_closest_safe"] += tags["fallback"] == 1
                wp_in = (s["input_waypoints"] / args.step_scale).round(4).tolist()
                wp_gt = (s["gt_waypoints"] / args.step_scale).round(4).tolist()
                uid = f"{tags['scene']}/{tags['episode']}/{tags['step']:03d}"
                record = {
                    "id": uid,
                    "image": [os.path.join(root, p) for p in s["frames"]] if args.absolute_paths else s["frames"],
                    "conversations": [
                        {"from": "human", "value": "<image>" * len(s["frames"]) + prompt},
                        {"from": "gpt", "value": ""},
                    ],
                    "metadata": {"input_waypoints": wp_in, "gt_waypoints": wp_gt, "arrive": s["arrive"],
                                 "train_branch": "fm", "step_scale": args.step_scale,
                                 "categories": s["categories"], **tags},
                }
                line = json.dumps(record) + "\n"
                for _ in range(args.interaction_repeat if tags["interaction"] else 1):
                    f_sft.write(line)
                    n_sft += 1
                f_eval.write(json.dumps({
                    "id": uid,
                    "images": [os.path.join(root, p) for p in s["frames"]],
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "gt_waypoints": wp_gt, "input_waypoints": wp_in,
                         "step_scale": args.step_scale, "arrive": s["arrive"], "categories": s["categories"]},
                    ],
                    "tags": tags,
                }) + "\n")
                n_eval += 1
    stats = {"split": args.split, "sft_records": n_sft, "eval_records": n_eval, **dict(sorted(counts.items()))}
    with open(os.path.join(root, f"export_{args.split}.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

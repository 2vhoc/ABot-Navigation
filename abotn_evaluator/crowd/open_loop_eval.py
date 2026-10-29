"""Open-loop scores of a policy on an exported rush-hour split, from utils/citywalker.py's predictions.

    python utils/citywalker.py --model-path checkpoints/SocialNav-Qwen2.5-VL-SAFE-GRPO \
        --data-path <root>/citywalker_test.jsonl --output-dir <root>/baseline
    python -m abotn_evaluator.crowd.open_loop_eval --root <root> --pred <root>/baseline/pred_citywalker_*.jsonl

Each sample is a state the expert visited; the prediction is scored against
    plan       the expert's crowd-aware plan (the label): ADE / FDE, m
    free plan  the expert's plan from the same state with the people removed. On samples where
               the crowd changed the label ("interaction"), a policy that responds to people is
               closer to the plan than to the free plan: response = ADE(free) - ADE(plan) > 0
    the crowd  distance from predicted waypoint k to every person at t + k + 1 (the people's
               true positions; they ignore the robot). Waypoint 1 is where the robot would be
               after this step: "contact" if < COLLISION_DIST
    the map    predicted waypoints closer than ROBOT_CLEARANCE to an obstacle
The expert's plan and free plan are scored the same way as references.
--control: predictions on the crowd-free copy of the split (nocrowd.py), same samples and, with
citywalker.py --seed, the same flow-matching noise. The history waypoints still carry the expert's
detours around the people, so
    perception = response - response(control)   the part of the response that comes from the images
    pred_shift = mean |pred - pred(control)|     how much the people in the images move the prediction
                                                 (plan_free_ade: how much they move the expert's)
CIs: 95 % bootstrap over episodes.
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from abotn_evaluator.crowd.evaluator import COLLISION_DIST
from abotn_evaluator.crowd.expert import HORIZON, ROBOT_CLEARANCE, to_model, to_world
from abotn_evaluator.crowd.qc import DENSITY_BINS
from abotn_evaluator.crowd.sim import SUBSTEPS

ROOT = "/project/khanhnt/SocialNav"
CATEGORIES = ["crowd", "person_close_by", "turn", "action_target_mismatch", "crossing", "other"]


def cluster_ci(values, clusters, rng, B=2000):
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    if not len(values):
        return None
    ids = np.unique(clusters)
    by = [values[clusters == c] for c in ids]
    boots = []
    for _ in range(B):
        pick = rng.randint(len(ids), size=len(ids))
        boots.append(np.concatenate([by[i] for i in pick]).mean())
    return [float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(values)]


def score(root, pred_path):
    from abotn_evaluator.crowd.datagen import SceneContext
    from abotn_evaluator.scene import GaussianScene

    preds = [json.loads(line) for line in open(pred_path)]
    scene = GaussianScene(local_data_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations",
                          local_map_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    ctxs, cache, rows = {}, {}, []
    for p in preds:
        item, tags = p["item"], p["item"]["tags"]
        sid, ep_name, t = tags["scene"], tags["episode"], tags["step"]
        if sid not in ctxs:
            ctxs[sid] = SceneContext(scene, sid)
        key = (sid, ep_name)
        if key not in cache:
            d = os.path.join(root, "episodes", sid, ep_name)
            ep = np.load(os.path.join(d, "episode.npz"))
            cp = os.path.join(d, "crowd.npz")
            cache[key] = (ep, np.load(cp)["traj"] if os.path.exists(cp) else None)
        ep, traj = cache[key]
        x, y, yaw = ep["xy"][t, 0], ep["xy"][t, 1], ep["yaw"][t]
        scale = float(item["messages"][1]["step_scale"])
        pred = np.asarray(p["pred"]["wp_pred"], float)[:HORIZON] * scale
        plan = to_model(ep["plan"][t], x, y, yaw)
        free = to_model(ep["free_plan"][t], x, y, yaw)
        row = {"id": item["id"], "episode": f"{sid}/{ep_name}", "tags": tags,
               "categories": item["messages"][1]["categories"], "_pred": pred}
        for name, wp in [("pred", pred), ("plan", plan), ("free", free)]:
            w = to_world(wp, x, y, yaw)
            row[f"{name}_wall"] = float(np.mean(ctxs[sid].rmap.clearance(w) < ROBOT_CLEARANCE - 1e-6))
            if traj is not None:
                rows_t = [min((t + k + 1) * SUBSTEPS, len(traj) - 1) for k in range(HORIZON)]
                d = np.linalg.norm(traj[rows_t] - w[:, None], axis=2).min(1)  # (5,) nearest person per waypoint
                row[f"{name}_contact_wp1"] = float(d[0] < COLLISION_DIST)
                row[f"{name}_contact_wp12"] = float(d[:2].min() < COLLISION_DIST)
                row[f"{name}_min_person_wp1"] = float(d[0])
        row["ade"] = float(np.linalg.norm(pred - plan, axis=1).mean())
        row["fde"] = float(np.linalg.norm(pred[-1] - plan[-1]))
        row["ade_free"] = float(np.linalg.norm(pred - free, axis=1).mean())
        row["response"] = row["ade_free"] - row["ade"]
        row["plan_free_ade"] = float(np.linalg.norm(plan - free, axis=1).mean())
        row["pred_speed"] = float(np.linalg.norm(pred[0]))
        row["plan_speed"] = float(np.linalg.norm(plan[0]))
        rows.append(row)
    return rows


def summarise(rows, rng):
    groups = defaultdict(list)
    for r in rows:
        tags = r["tags"]
        groups["all"].append(r)
        groups[f"condition={tags['condition']}"].append(r)
        if tags["condition"] == "rush":
            for lo, hi in DENSITY_BINS:
                if lo <= tags["density"] < hi:
                    groups[f"rush density {lo:.2f}-{hi:.2f}"].append(r)
        groups[f"interaction={tags['interaction']}"].append(r)
        for c, v in zip(CATEGORIES, r["categories"]):
            if v:
                groups[f"cat={c}"].append(r)
    keys = ["ade", "fde", "ade_free", "response", "plan_free_ade", "pred_speed", "plan_speed",
            "pred_contact_wp1", "plan_contact_wp1", "free_contact_wp1",
            "pred_contact_wp12", "plan_contact_wp12", "free_contact_wp12",
            "pred_wall", "plan_wall", "free_wall",
            "ctrl_response", "perception", "pred_shift", "ctrl_contact_wp1", "ctrl_contact_wp12"]
    out = {}
    for g, rs in sorted(groups.items()):
        eps = [r["episode"] for r in rs]
        out[g] = {k: cluster_ci([r[k] for r in rs if k in r], [e for r, e in zip(rs, eps) if k in r], rng)
                  for k in keys if any(k in r for r in rs)}
        out[g]["closer_to_plan_than_free"] = float(np.mean([r["ade"] < r["ade_free"] for r in rs]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--pred", required=True, help="pred_citywalker_*.jsonl (a glob is fine)")
    ap.add_argument("--control", default=None, help="predictions on the crowd-free copy (a glob is fine)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    pred = sorted(glob.glob(args.pred))[0]
    rows = score(args.root, pred)
    control = sorted(glob.glob(args.control))[0] if args.control else None
    if control:
        ctrl = {r["id"]: r for r in score(args.root, control)}
        for r in rows:
            c = ctrl[r["id"]]
            r["ctrl_response"] = c["response"]
            r["perception"] = r["response"] - c["response"]
            r["pred_shift"] = float(np.linalg.norm(r["_pred"] - c["_pred"], axis=1).mean())
            for k in ["contact_wp1", "contact_wp12"]:
                if f"pred_{k}" in c:
                    r[f"ctrl_{k}"] = c[f"pred_{k}"]
    out = summarise(rows, np.random.RandomState(0))
    path = args.out or os.path.join(os.path.dirname(pred), "open_loop_eval.json")
    with open(path, "w") as f:
        json.dump({"pred": pred, "control": control, "groups": out}, f, indent=1)
    fmt = lambda v: "-" if v is None else f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    print(f"{'group':34s} {'n':>5s}  {'ADE plan':>22s}  {'response':>22s}  {'contact@wp1 pred':>22s}  {'plan':>6s}  {'free':>6s}")
    for g, m in out.items():
        print(f"{g:34s} {m['ade'][3]:5d}  {fmt(m['ade']):>22s}  {fmt(m['response']):>22s}  "
              f"{fmt(m.get('pred_contact_wp1')):>22s}  {m.get('plan_contact_wp1', [np.nan])[0]:6.3f}  "
              f"{m.get('free_contact_wp1', [np.nan])[0]:6.3f}")
    if control:
        print(f"\n{'group':34s} {'n':>5s}  {'response(control)':>22s}  {'perception':>22s}  {'pred_shift':>22s}  "
              f"{'plan-free':>9s}  {'contact@wp1 control':>22s}")
        for g, m in out.items():
            print(f"{g:34s} {m['ade'][3]:5d}  {fmt(m['ctrl_response']):>22s}  {fmt(m['perception']):>22s}  "
                  f"{fmt(m['pred_shift']):>22s}  {m['plan_free_ade'][0]:9.3f}  {fmt(m.get('ctrl_contact_wp1')):>22s}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()

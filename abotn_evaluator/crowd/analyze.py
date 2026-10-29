"""Compare crowd conditions over tasks and seeds: python -m abotn_evaluator.crowd.analyze outputs/crowd_eval

Collects every ``result.json`` below ``root`` (layout ``.../<condition>/<timestamp>/<episode>/<task>/``),
groups them by (condition, base seed) from ``result["crowd"]`` and keeps the latest run of each
group. Prints, per condition, the mean over tasks x seeds with a 95% confidence interval from a
two-stage bootstrap (tasks resampled, then seeds within each task), the mean of each seed, and
paired differences against ``original``. Also replays each seed's ``original`` robot path through
the same seed's crowd ("crowd-blind" counterfactual) to test whether the policy reacts to people.
Writes ``<root>/comparison.json``.
"""

import glob
import json
import os
import sys

import numpy as np

from abotn_evaluator.crowd.evaluator import BRUSH_DIST, COLLISION_DIST
from abotn_evaluator.crowd.sim import SUBSTEPS

ORDER = ["original", "normal", "rush"]
B = 10000
ALPHA = 0.05

METRICS = {
    # name: (getter on result.json, kind)
    "SR": lambda r, m: float(r["success"]),
    "SR_new": lambda r, m: float(bool(m.get("success_new"))),
    "SPL_new": lambda r, m: float(m.get("spl_new") or 0.0),
    "SR_social": lambda r, m: float(bool(m.get("success_social"))),
    "static_collisions/task": lambda r, m: float(m.get("path_collision_count", 0)),
    "human_collisions/task": lambda r, m: float(m.get("human_collision_count", 0)),
    "tasks_with_human_collision": lambda r, m: float(m.get("human_collision_count", 0) > 0),
    "human_brushes/task": lambda r, m: float(m.get("human_brush_count", 0)),
    "intrusion_ratio(<1.2m)": lambda r, m: float(m.get("human_intrusion_ratio", 0.0)),
    "people_in_view_mean": lambda r, m: float(m.get("people_in_view_mean", 0.0)),
    "steps": lambda r, m: float(r["steps"]),
    "travel/shortest": lambda r, m: r["travel_length"] / max(r["shortest_path_length"], 1e-6),
    "final_dist": lambda r, m: float(r["distance_to_goal"]),
    "stop_count/task": lambda r, m: float(m.get("stop_count", 0)),
    "heading_change_deg": lambda r, m: float(m.get("heading_change_mean", 0.0)),
    "gt_deviation_m": lambda r, m: float(m.get("gt_deviation_mean", 0.0)),
}


def base_seed(r):
    c = r.get("crowd") or {}
    if "base_seed" in c:
        return int(c["base_seed"])
    return int(c.get("seed", 0)) // 1000


def load(root):
    """{(condition, seed): {task_id: (result, task_dir)}}, latest run per group."""
    groups = {}
    for f in glob.glob(os.path.join(root, "**", "result.json"), recursive=True):
        r = json.load(open(f))
        if "task_id" not in r or not r.get("crowd"):
            continue
        key = (r["crowd"]["condition"], base_seed(r))
        stamp = f.split(os.sep)[-4]
        groups.setdefault(key, {}).setdefault(stamp, {})[r["task_id"]] = (r, os.path.dirname(f))
    return {k: v[sorted(v)[-1]] for k, v in groups.items()}


def matrix(runs, cond, seeds, tasks, fn):
    """(tasks, seeds) array of fn(result, metrics); NaN where a run is missing."""
    out = np.full((len(tasks), len(seeds)), np.nan)
    for j, s in enumerate(seeds):
        for i, t in enumerate(tasks):
            item = runs.get((cond, s), {}).get(t)
            if item is not None:
                r = item[0]
                out[i, j] = fn(r, r.get("metrics") or {})
    return out


def bootstrap(num, den=None, rng=None):
    """Two-stage bootstrap of mean(num) (or sum(num)/sum(den)) over a (tasks, seeds) array."""
    rng = rng or np.random.default_rng(0)
    T, S = num.shape
    it = rng.integers(T, size=(B, T))[..., None]
    js = rng.integers(S, size=(B, T, S))
    n = num[it, js]
    if den is None:
        est, boot = np.nanmean(num), np.nanmean(n, axis=(1, 2))
    else:
        d = den[it, js]
        est, boot = np.nansum(num) / np.nansum(den), np.nansum(n, axis=(1, 2)) / np.nansum(d, axis=(1, 2))
    lo, hi = np.nanpercentile(boot, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
    return float(est), float(lo), float(hi)


def step_min(xy, traj):
    """Per robot step, min distance to any person over the sub-steps (as in the evaluator)."""
    out = []
    a = np.linspace(0, 1, SUBSTEPS + 1)[:, None]
    for t in range(len(xy) - 1):
        k0 = t * SUBSTEPS
        if k0 + SUBSTEPS >= len(traj):
            break
        robot = xy[t] * (1 - a) + xy[t + 1] * a
        out.append(np.linalg.norm(traj[k0:k0 + SUBSTEPS + 1] - robot[:, None], axis=2).min())
    return np.array(out)


def counterfactual(runs, cond, seeds, tasks):
    """Collisions/brushes per step: actual path vs the same seed's original (crowd-blind) path."""
    shape = (len(tasks), len(seeds))
    acc = {k: np.full(shape, np.nan) for k in ["coll_act", "coll_blind", "brush_act", "brush_blind", "n_act", "n_blind"]}
    for j, s in enumerate(seeds):
        for i, t in enumerate(tasks):
            act = runs.get((cond, s), {}).get(t)
            org = runs.get(("original", s), {}).get(t)
            if act is None or org is None:
                continue
            crowd_file = os.path.join(act[1], "crowd.npz")
            if not os.path.exists(crowd_file):
                continue
            crowd = np.load(crowd_file)["traj"]
            for tag, d in [("act", act[1]), ("blind", org[1])]:
                v = step_min(np.load(os.path.join(d, "robot_xy_yaw.npy"))[:, :2], crowd)
                acc[f"coll_{tag}"][i, j] = np.sum(v < COLLISION_DIST)
                acc[f"brush_{tag}"][i, j] = np.sum(v < BRUSH_DIST)
                acc[f"n_{tag}"][i, j] = len(v)
    return acc


def fmt(e):
    return f"{e[0]:7.3f} [{e[1]:6.3f}, {e[2]:6.3f}]"


def main(root):
    runs = load(root)
    conds = [c for c in ORDER if any(k[0] == c for k in runs)]
    seeds = sorted({k[1] for k in runs})
    tasks = sorted({t for v in runs.values() for t in v}, key=lambda s: int(s.split("_")[-1]))
    print(f"seeds={seeds} tasks={len(tasks)} runs=" + ", ".join(f"{c}/s{s}:{len(v)}" for (c, s), v in sorted(runs.items())))
    rng = np.random.default_rng(0)

    summary, per_seed, diffs = {}, {}, {}
    print(f"\nmean over tasks x seeds, 95% CI (two-stage bootstrap, B={B})")
    print(f"{'metric':28s}" + "".join(f"{c:>27s}" for c in conds))
    for name, fn in METRICS.items():
        cells = []
        for c in conds:
            M = matrix(runs, c, seeds, tasks, fn)
            e = bootstrap(M, rng=rng)
            summary.setdefault(c, {})[name] = {"mean": e[0], "ci95": [e[1], e[2]]}
            per_seed.setdefault(c, {})[name] = [float(np.nanmean(M[:, j])) for j in range(len(seeds))]
            cells.append(f"{fmt(e):>27s}")
        print(f"{name:28s}" + "".join(cells))

    print("\nper-seed means (seed order " + str(seeds) + ")")
    for name in ["SR_new", "SPL_new", "SR_social", "human_collisions/task", "static_collisions/task", "steps"]:
        print(f"{name:28s}" + "".join(f"{'/'.join(f'{v:.2f}' for v in per_seed[c][name]):>27s}" for c in conds))

    if "original" in conds:
        print("\npaired difference vs original (same task, same seed), 95% CI")
        for c in conds:
            if c == "original":
                continue
            for name in ["SR_new", "SPL_new", "SR_social", "human_collisions/task", "static_collisions/task",
                         "steps", "travel/shortest", "stop_count/task", "gt_deviation_m"]:
                fn = METRICS[name]
                D = matrix(runs, c, seeds, tasks, fn) - matrix(runs, "original", seeds, tasks, fn)
                e = bootstrap(D, rng=rng)
                diffs.setdefault(c, {})[name] = {"mean": e[0], "ci95": [e[1], e[2]]}
                print(f"  {c:7s} {name:26s} {fmt(e)}")

    cf = {}
    if "original" in conds:
        print("\ncrowd-blind counterfactual: original path of the same seed replayed through the crowd")
        for c in conds:
            if c == "original":
                continue
            a = counterfactual(runs, c, seeds, tasks)
            act = bootstrap(a["coll_act"], a["n_act"], rng=rng)
            blind = bootstrap(a["coll_blind"], a["n_blind"], rng=rng)
            # Relative reduction 1 - (act rate / blind rate), bootstrapped with shared indices.
            T, S = a["coll_act"].shape
            it = rng.integers(T, size=(B, T))[..., None]
            js = rng.integers(S, size=(B, T, S))
            s = lambda k: np.nansum(a[k][it, js], axis=(1, 2))
            red_boot = 1 - (s("coll_act") / s("n_act")) / np.maximum(s("coll_blind") / s("n_blind"), 1e-9)
            red = 1 - act[0] / max(blind[0], 1e-9)
            red_ci = np.nanpercentile(red_boot, [2.5, 97.5])
            cf[c] = {"collisions_per_step_actual": act, "collisions_per_step_blind": blind,
                     "relative_reduction": [float(red), float(red_ci[0]), float(red_ci[1])],
                     "events_actual": float(np.nansum(a["coll_act"])), "events_blind": float(np.nansum(a["coll_blind"]))}
            print(f"  {c:7s} collisions/step actual {fmt(act)}   blind {fmt(blind)}   "
                  f"reduction {red:6.1%} [{red_ci[0]:6.1%}, {red_ci[1]:6.1%}]   "
                  f"events {int(np.nansum(a['coll_act']))} vs {int(np.nansum(a['coll_blind']))}")

    per_task = {}
    print("\nper task (mean over seeds): success_new / human_collisions / steps")
    print(f"{'task':10s}" + "".join(f"{c:>22s}" for c in conds))
    for i, t in enumerate(tasks):
        cells, per_task[t] = [], {}
        for c in conds:
            sn = matrix(runs, c, seeds, [t], METRICS["SR_new"])[0]
            hc = matrix(runs, c, seeds, [t], METRICS["human_collisions/task"])[0]
            st = matrix(runs, c, seeds, [t], METRICS["steps"])[0]
            per_task[t][c] = {"success_new": sn.tolist(), "human_collisions": hc.tolist(), "steps": st.tolist()}
            cells.append(f"{np.nanmean(sn):8.2f} {np.nanmean(hc):6.1f} {np.nanmean(st):6.1f}")
        print(f"{t:10s}" + "".join(cells))

    out = {"seeds": seeds, "tasks": tasks, "bootstrap": {"B": B, "alpha": ALPHA, "scheme": "tasks then seeds"},
           "summary": summary, "per_seed": per_seed, "diff_vs_original": diffs,
           "counterfactual": cf, "per_task": per_task}
    json.dump(out, open(os.path.join(root, "comparison.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

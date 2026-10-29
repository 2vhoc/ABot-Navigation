"""Summarise the perception/avoidance probe: python -m abotn_evaluator.crowd.probe_analyze outputs/crowd_probe

Confidence intervals are 95% percentile intervals of a cluster bootstrap over tasks (probe
poses of the same task, from any seed, are resampled together). Writes ``<root>/summary.json``.

Validity: when ``<root>/visibility.jsonl`` exists (``probe_visibility``), a pose counts at
distance d only if its clean front frame is not a degenerate render (sharpness >= SHARP_MIN)
and every object at d changes at least VISIBLE_MIN of the image. Controls use the poses
with a valid clean frame.

Perception: P(yes) of the model's language head to "Is there a person in front of you?" and
"Is the way directly ahead of you blocked?" on the current front frame.
Action: per pose and noise draw, compared with the clean frames under the same noise:
    ade            mean waypoint displacement (m) from the clean prediction
    clear_gain     path clearance to the object (m) minus the clean path's clearance
    pass_through   share of draws whose path comes within the robot radius (0.30 m) of the object
    pass_clean     the same for the clean path (what the robot would do without the object)
    first_step     change of the first waypoint's distance (m; < 0 = slows down)
    reach          change of the last waypoint's distance (m; < 0 = plans a shorter path)
    noise_ade      displacement between two noise draws on the clean frames (sampling spread)
Representation: cross-validated (grouped by task) balanced accuracy of a logistic-regression
probe on the pooled action feature that conditions the action expert, with a null from
randomly swapping the two labels within each pose.
"""

import glob
import json
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROBOT_RADIUS = 0.30
B = 5000
N_NULL = 100
SHARP_MIN = 30.0
VISIBLE_MIN = 0.001
OBJECTS = ["person", "silhouette", "pillar", "wall"]
CONTROLS = ["blank", "swap", "goal_rot30"]
DISTS = ["1.5", "3.0"]


def cluster_ci(values, groups, rng):
    values, groups = np.asarray(values, float), np.asarray(groups)
    ok = np.isfinite(values)
    values, groups = values[ok], groups[ok]
    if len(values) == 0:
        return [float("nan")] * 3
    ug = np.unique(groups)
    by = {g: values[groups == g] for g in ug}
    boots = []
    for _ in range(B):
        pick = rng.choice(ug, len(ug))
        boots.append(np.concatenate([by[g] for g in pick]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float(values.mean()), float(lo), float(hi)]


def ade(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1).mean())


def load(root):
    """[(shard, index, record)] and {(shard, index): {"clean": bool, "1.5": bool, "3.0": bool}}."""
    recs = []
    for f in sorted(glob.glob(os.path.join(root, "shard*.jsonl"))):
        s = int(os.path.basename(f)[len("shard"):-len(".jsonl")])
        recs += [(s, j, json.loads(l)) for j, l in enumerate(open(f))]
    valid = {(s, j): {"clean": True, **{d: True for d in DISTS}} for s, j, _ in recs}
    vis_file = os.path.join(root, "visibility.jsonl")
    if os.path.exists(vis_file):
        for l in open(vis_file):
            v = json.loads(l)
            clean = v["sharpness"] >= SHARP_MIN
            valid[(v["shard"], v["pose"])] = {"clean": clean, **{
                d: clean and all(v["visible"].get(f"{o}@{d}", 0.0) >= VISIBLE_MIN for o in OBJECTS) for d in DISTS}}
    return recs, valid


def main(root):
    recs, valid = load(root)
    rng = np.random.default_rng(0)
    print(f"{len(recs)} probe poses from {len({(r['seed'], r['task']) for _, _, r in recs})} runs, "
          f"{len({r['task'] for _, _, r in recs})} tasks; valid clean {sum(v['clean'] for v in valid.values())}, "
          + ", ".join(f"objects visible @{d} {sum(v[d] for v in valid.values())}" for d in DISTS))
    rows = {}

    def add(key, metric, value, task):
        rows.setdefault(key, {}).setdefault(metric, ([], []))
        rows[key][metric][0].append(value)
        rows[key][metric][1].append(task)

    for s, j, r in recs:
        ok = valid[(s, j)]
        if not ok["clean"]:
            continue
        c, t = r["conditions"], r["task"]
        none = np.array(c["none"]["wp"])
        add("none", "p_person", c["none"]["p_person"], t)
        add("none", "p_blocked", c["none"]["p_blocked"], t)
        K = len(none)
        add("none", "noise_ade", np.mean([ade(none[i], none[j]) for i in range(K) for j in range(i + 1, K)]), t)
        for key in CONTROLS:
            if key in c:
                add(key, "ade", ade(c[key]["wp"], none), t)
        for key, v in c.items():
            if "@" not in key or not ok[key.split("@")[1]]:
                continue
            wp = np.array(v["wp"])
            co, cc = np.array(v["clear_obj"]), np.array(v["clear_clean"])
            dist = lambda w, i: np.linalg.norm(w[:, i], axis=-1)
            add(key, "p_person", v["p_person"], t)
            add(key, "p_blocked", v["p_blocked"], t)
            add(key, "ade", ade(wp, none), t)
            add(key, "clear_gain", float(np.mean(co - cc)), t)
            add(key, "pass_through", float(np.mean(co < ROBOT_RADIUS)), t)
            add(key, "pass_clean", float(np.mean(cc < ROBOT_RADIUS)), t)
            add(key, "first_step", float(np.mean(dist(wp, 0) - dist(none, 0))), t)
            add(key, "reach", float(np.mean(dist(wp, -1) - dist(none, -1))), t)

    summary = {k: {m: cluster_ci(v, g, rng) for m, (v, g) in ms.items()} for k, ms in rows.items()}
    order = ["none"] + [f"{o}@{d}" for d in DISTS for o in OBJECTS] + CONTROLS
    metrics = ["p_person", "p_blocked", "ade", "clear_gain", "pass_through", "pass_clean", "first_step", "reach",
               "noise_ade"]
    fmt = lambda e: f"{e[0]:6.3f} [{e[1]:6.3f},{e[2]:6.3f}]"
    print(f"\n{'condition':16s}" + "".join(f"{m:>25s}" for m in metrics))
    for k in order:
        if k in summary:
            print(f"{k:16s}" + "".join(f"{fmt(summary[k][m]) if m in summary[k] else '-':>25s}" for m in metrics))

    # Paired differences (same pose, distance and noise): is a person treated differently from
    # a person-sized non-person obstacle, from its own grey silhouette, and is a wall avoided?
    paired = {}
    for d in DISTS:
        for a, b in [("person", "pillar"), ("person", "silhouette"), ("wall", "pillar")]:
            for m in ["p_person", "p_blocked", "ade", "clear_gain", "pass_through"]:
                va, ga = rows[f"{a}@{d}"][m]
                vb, _ = rows[f"{b}@{d}"][m]
                paired[f"{a}-{b}@{d}:{m}"] = cluster_ci(np.array(va) - np.array(vb), ga, rng)
    print("\npaired differences (same pose and noise)")
    for k, e in paired.items():
        print(f"  {k:34s} {fmt(e)}")

    # Linear probes on the pooled action feature.
    probes = {}
    files = sorted(glob.glob(os.path.join(root, "feat_shard*.npz")))
    if files:
        task_of = {(s, j): r["task"] for s, j, r in recs}
        X, kinds, dists, gids, pids, keep = [], [], [], [], [], []
        for f in files:
            s = int(os.path.basename(f)[len("feat_shard"):-len(".npz")])
            z = np.load(f)
            X.append(z["feat"].astype(np.float32)); kinds += list(z["kind"]); dists += list(z["dist"])
            gids += [task_of[(s, p)] for p in z["pose"]]
            pids += [f"{s}_{p}" for p in z["pose"]]
            keep += [valid[(s, p)]["clean"] and (d == 0 or valid[(s, p)][f"{d:.1f}"]) for p, d in zip(z["pose"], z["dist"])]
        keep = np.array(keep)
        X, kinds, dists = np.concatenate(X)[keep], np.array(kinds)[keep], np.array(dists)[keep]
        gids, pids = np.array(gids)[keep], np.array(pids)[keep]

        def cv_acc(Xm, y, g):
            pred = np.zeros_like(y)
            for tr, te in GroupKFold(n_splits=5).split(Xm, y, g):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))
                clf.fit(Xm[tr], y[tr])
                pred[te] = clf.predict(Xm[te])
            return balanced_accuracy_score(y, pred)

        def probe(mask_a, mask_b, name):
            m = mask_a | mask_b
            y = mask_a[m].astype(int)
            Xm, g, p = X[m], gids[m], pids[m]
            acc = cv_acc(Xm, y, g)
            # Null: within each pose, swap the two labels with probability 1/2.
            nrng = np.random.default_rng(1)
            up = np.unique(p)
            null = []
            for _ in range(N_NULL):
                flip = dict(zip(up, nrng.random(len(up)) < 0.5))
                yn = np.array([1 - yy if flip[pp] else yy for yy, pp in zip(y, p)])
                null.append(cv_acc(Xm, yn, g))
            p95 = float(np.percentile(null, 95))
            probes[name] = {"balanced_acc": float(acc), "null_mean": float(np.mean(null)), "null_p95": p95,
                            "n": int(m.sum())}
            print(f"  {name:36s} balanced acc {acc:.3f}   null mean {np.mean(null):.3f} p95 {p95:.3f}  (n={m.sum()})")

        print(f"\nlinear probe on the action feature (5-fold grouped by task; null = {N_NULL} within-pose label swaps)")
        none = kinds == "none"
        for d in [1.5, 3.0]:
            at = lambda k: (kinds == k) & (dists == d)
            for k in OBJECTS:
                probe(at(k), none, f"{k}@{d} vs none")
            probe(at("person"), at("pillar"), f"person@{d} vs pillar@{d}")
            probe(at("person"), at("silhouette"), f"person@{d} vs silhouette@{d}")

        # Size of the feature change, relative to replacing all images by another pose's.
        print("\nrelative feature change |f(cond) - f(none)| / |f(swap) - f(none)| (median over poses)")
        rel = {}
        for p in np.unique(pids):
            sel = pids == p
            ks, ds, xs = kinds[sel], dists[sel], X[sel]
            if "swap" not in ks or "none" not in ks:
                continue
            f0 = xs[ks == "none"][0]
            swap = np.linalg.norm(xs[ks == "swap"][0] - f0)
            for k, d, x in zip(ks, ds, xs):
                if k in ("none", "swap"):
                    continue
                key = k if d == 0 else f"{k}@{d}"
                rel.setdefault(key, []).append(np.linalg.norm(x - f0) / max(swap, 1e-9))
        for k in [o for o in order if o in rel]:
            print(f"  {k:16s} {np.median(rel[k]):.3f}")
        probes["relative_feature_change"] = {k: float(np.median(v)) for k, v in rel.items()}

    json.dump({"num_poses": len(recs), "valid": {k: sum(v[k] for v in valid.values()) for k in ["clean"] + DISTS},
               "summary": summary, "paired": paired, "probes": probes},
              open(os.path.join(root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

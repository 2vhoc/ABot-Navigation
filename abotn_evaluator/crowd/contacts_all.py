"""Where do the human contacts of the closed-loop runs come from? python -m abotn_evaluator.crowd.contacts_all outputs/crowd_eval_v2

For every contact step of every crowded run below ``root`` (``case_study.contacts``): was the
person in the front camera's view (>= 1 m away) in one of the frames the policy saw before,
and did they walk the robot's way, the opposite way, or across. The share of contacts with a
person seen before has a 95% interval from a cluster bootstrap over runs (task x seed).
Needs ``crowd.npz`` and ``robot_xy_yaw.npy`` next to each ``result.json``.
"""

import argparse
import glob
import json
import os
from types import SimpleNamespace

import numpy as np

from abotn_evaluator.crowd.case_study import contacts
from abotn_evaluator.crowd.sim import CrowdRollout


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", nargs="?", default="outputs/crowd_eval_v2")
    ap.add_argument("--boot", type=int, default=5000)
    args = ap.parse_args()

    rows = {}
    for f in glob.glob(f"{args.root}/seed*/*/*/*/traj_*/result.json"):
        r = json.load(open(f))
        c = r["crowd"]["condition"]
        if c == "original":
            continue
        d = os.path.dirname(f)
        z = np.load(f"{d}/crowd.npz")
        run = SimpleNamespace(result=r, track=np.load(f"{d}/robot_xy_yaw.npy"),
                              crowd=CrowdRollout(**{k: z[k] for k in ["traj", "z", "height", "sprite", "group"]}))
        for ct in contacts(run):
            rows.setdefault(c, []).append((r["task_id"], r["crowd"]["base_seed"], ct))

    rng = np.random.default_rng(0)
    for c, v in rows.items():
        seen = np.array([ct["seen_before"] for _, _, ct in v])
        mot = [ct["motion"] for _, _, ct in v]
        runs = np.array([f"{t}_{s}" for t, s, _ in v])
        ur = np.unique(runs)
        boots = [np.concatenate([seen[runs == g] for g in rng.choice(ur, len(ur))]).mean() for _ in range(args.boot)]
        print(f"{c}: {len(v)} contact steps; person seen in front camera (>=1 m) in the 4 frames before: "
              f"{seen.mean():.2f} [{np.percentile(boots, 2.5):.2f}, {np.percentile(boots, 97.5):.2f}]")
        for m in ["same way", "opposite", "crossing"]:
            sel = np.array([x == m for x in mot])
            print(f"   {m:9s} {sel.mean():.2f}  of which seen before {seen[sel].mean() if sel.any() else float('nan'):.2f}")


if __name__ == "__main__":
    main()

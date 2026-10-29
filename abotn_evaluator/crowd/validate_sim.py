"""Offline realism check of the crowd simulator (no rendering): python -m abotn_evaluator.crowd.validate_sim [--tasks 15]

The crowds of the benchmark scene, built exactly as the evaluator builds them (tasks x 3 seeds
per condition), measured against pedestrian data: density, walking speed over a 1 s window
(Weidmann 1993: 1.34 +- 0.26 m/s free flow), nearest-neighbour distance, interpenetration of
bodies, positions inside obstacles, stuck people and turn rates. The last lines compare the
heading changes with the v1 crowds stored in ``--v1-runs``. Output of the v2 run:
outputs/crowd_eval_v2/validate_sim.txt.
"""

import argparse
import glob
import time

import cv2
import numpy as np

from abotn_evaluator.crowd.sim import CONDITIONS, SUBSTEPS, WalkableMap, simulate
from abotn_evaluator.point_goal.evaluator import PointGoalEvaluator
from abotn_evaluator.scene import GaussianScene

ROOT = "/project/khanhnt/SocialNav"


def turn_1s(traj):
    """Heading change per 1 s step of people moving > 0.5 m/s (deg)."""
    p = traj[::SUBSTEPS]
    v = np.diff(p, axis=0)
    s = np.linalg.norm(v, axis=2)
    hd = np.arctan2(v[..., 1], v[..., 0])
    mv = (s[1:] > 0.5) & (s[:-1] > 0.5)
    return np.degrees(np.abs((np.diff(hd, axis=0) + np.pi) % (2 * np.pi) - np.pi)[mv])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tasks", type=int, default=15)
    ap.add_argument("--scene", default="20260227170203")
    ap.add_argument("--v1-runs", default=f"{ROOT}/outputs/crowd_eval")
    ap.add_argument("--data-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations")
    ap.add_argument("--map-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    args = ap.parse_args()

    scene = GaussianScene(local_data_path=args.data_dir, local_map_path=args.map_dir)
    ep = scene.get_episode_by_id(args.scene)
    raw = ep.occ_map if ep.occ_map.ndim == 2 else cv2.cvtColor(ep.occ_map, cv2.COLOR_BGR2GRAY)
    raw = raw.copy()
    wmap = WalkableMap(raw, ep.meta_data, ep.height_map)
    print(f"walkable area {wmap.area:.0f} m2")
    tasks = sorted(ep.tasks, key=lambda t: int(t.task_id.split("_")[-1]))[:args.tasks]
    dt = 1.0 / SUBSTEPS

    def rollouts(cond):
        for seed in range(3):
            for task in tasks:
                pp = PointGoalEvaluator._build_pointgoal_path(task)
                idx = int(task.task_id.split("_")[-1])
                yield simulate(wmap, CONDITIONS[cond], num_steps=102, seed=seed * 1000 + idx,
                               robot_start_xy=np.array([pp[0]["x"], pp[0]["y"]]), num_sprites=248)

    for cond in ["normal", "rush"]:
        acc = {k: [] for k in ["N", "v1", "jump", "in_obs", "overlap_any", "pairs_strangers", "pairs_group",
                               "nn", "stuck", "turn", "turn_fast"]}
        t0 = time.time()
        for roll in rollouts(cond):
            traj, grp = roll.traj, roll.group
            T, N, _ = traj.shape
            acc["N"].append(N)
            acc["v1"].append((np.linalg.norm(traj[SUBSTEPS:] - traj[:-SUBSTEPS], axis=2) / (SUBSTEPS * dt)).ravel())
            acc["jump"].append(np.linalg.norm(np.diff(traj, axis=0), axis=2).max())
            pxy = np.stack(wmap.world_to_px(traj.reshape(-1, 2)), 1).astype(int)
            acc["in_obs"].append((raw[pxy[:, 1].clip(0, raw.shape[0] - 1), pxy[:, 0].clip(0, raw.shape[1] - 1)] < 128).mean())
            d = np.linalg.norm(traj[:, :, None] - traj[:, None], axis=3) + np.eye(N)[None] * 1e9
            nn = d.min(2)
            acc["nn"].append(nn.ravel())
            acc["overlap_any"].append((nn < 0.5).mean())
            lead = np.where(grp >= 0, grp, np.arange(N))
            same = lead[:, None] == lead[None]
            iu = np.triu_indices(N, 1)
            dd, sg = d[:, iu[0], iu[1]], same[iu]
            acc["pairs_strangers"].append((dd[:, ~sg] < 0.45).sum() / T)
            acc["pairs_group"].append((dd[:, sg] < 0.45).sum() / T)
            win = 10 * SUBSTEPS
            acc["stuck"].append((np.linalg.norm(traj[win:] - traj[:-win], axis=2) < 0.5).mean())
            vel = np.diff(traj, axis=0)
            v = np.linalg.norm(vel, axis=2) / dt
            hd = np.arctan2(vel[..., 1], vel[..., 0])
            dhd = np.abs((np.diff(hd, axis=0) + np.pi) % (2 * np.pi) - np.pi) / dt
            acc["turn"].append(dhd[(v[1:] > 0.3) & (v[:-1] > 0.3)])
            acc["turn_fast"].append(dhd[(v[1:] > 0.8) & (v[:-1] > 0.8)])
        v1, nn, turn, tf = (np.concatenate(acc[k]) for k in ["v1", "nn", "turn", "turn_fast"])
        n = np.mean(acc["N"])
        print(f"\n=== {cond}: {len(acc['N'])} rollouts in {time.time() - t0:.0f}s, people {n:.1f} -> "
              f"{n / wmap.area:.3f} /m2 ({wmap.area / n:.1f} m2/p)")
        print(f"  speed 1 s window mean {v1.mean():.2f} median {np.median(v1):.2f} p10 {np.percentile(v1, 10):.2f} "
              f"p90 {np.percentile(v1, 90):.2f}; > 2 m/s {np.mean(v1 > 2):.4f}")
        print(f"  max jump per 0.25 s {np.max(acc['jump']):.2f} m; samples inside raw obstacles {np.mean(acc['in_obs']):.4f}")
        print(f"  nn median {np.median(nn):.2f} p5 {np.percentile(nn, 5):.2f}; samples with nn < 0.5 m {np.mean(acc['overlap_any']):.4f}")
        print(f"  overlapping pairs (< 0.45 m, i.e. > 5 cm interpenetration) per instant: strangers "
              f"{np.mean(acc['pairs_strangers']):.3f}, same group {np.mean(acc['pairs_group']):.3f}")
        print(f"  stuck {np.mean(acc['stuck']):.3f}; turn rate median {np.degrees(np.median(turn)):.1f} "
              f"p95 {np.degrees(np.percentile(turn, 95)):.1f} deg/s")
        print(f"  turn rate while walking > 0.8 m/s: median {np.degrees(np.median(tf)):.1f} "
              f"p95 {np.degrees(np.percentile(tf, 95)):.1f} deg/s")

    for cond in ["normal", "rush"]:
        files = glob.glob(f"{args.v1_runs}/**/{cond}/**/crowd.npz", recursive=True)
        if not files:
            continue
        old = np.concatenate([turn_1s(np.load(f)["traj"]) for f in files])
        new = np.concatenate([turn_1s(r.traj) for r in rollouts(cond)])
        print(f"{cond}: heading change per 1 s step (moving > 0.5 m/s) median/p95: old sim "
              f"{np.median(old):.1f}/{np.percentile(old, 95):.1f} deg, new sim {np.median(new):.1f}/{np.percentile(new, 95):.1f} deg")


if __name__ == "__main__":
    main()

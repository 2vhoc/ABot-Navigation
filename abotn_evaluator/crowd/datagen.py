"""Generate rush-hour point-goal demonstrations in the ABotN 3DGS scenes.

    python -m abotn_evaluator.crowd.datagen --out outputs/rush_dataset/pilot --split train \
        --scenes 20260212163520,cross3 --episodes 12 --render-url http://127.0.0.1:7036/render_gs

Needs the render server started with a sprite set whose ids 0-247 are the pedestrians
(``--sprite_dir data/pedestrian_sprites`` or ``data/probe_sprites``) and the scenes'
3DGS models under its ``--scenes_root``.

An episode is one start-goal pair in one scene with one crowd of pedestrians that do not
react to the robot (sim.py, seeded by the episode), driven closed loop by the expert
(expert.py) under the benchmark's kinematics. At every 1 s step: render the front camera
with the people of that step, plan 5 waypoints (and, for analysis only, the plan from the
same state without people), move to the first waypoint and turn along the second.

Episode recipe, drawn from the episode seed:
    route    start and goal >= 0.6 m from obstacles, path length 10-25 m (35 %), 25-45 m
             (40 %) or 45-70 m (25 %); the benchmark's tasks are 5-50 m
    start    standard (70 %): heading along the path, N(0, 10 deg); recovery (20 %, as the
             SocialNav paper, App. A.1.2): 0.5-1.5 m beside the path, heading 45-90 deg off
             it; reversed (10 %): 120-180 deg off
    crowd    none (10 %), normal (10 %), rush (80 %) at U(0.05, 0.25) people/m^2 (HCM walkway
             LOS A to B), 75 % commuters along the main axis, 30 % in groups of 2-3. The crowd
             is simulated on the part of the map within 20 m of the route. Denser crowds are
             left out: people here never give way, and at 0.30 /m^2 the expert has no safe
             candidate on 10-20 % of the steps and ~6 frontal contacts per episode.
    noise    in 30 % of the episodes the executed step is perturbed (DART, Laskey et al.,
             2017): N(0, 0.15 m) sideways and N(0, 8 deg) in heading, if that stays clear of
             obstacles and people; the label is always the expert's plan from the state reached
    sprites  drawn from the split's pool: pedestrian ids are split by source photo, so the
             test split's people never appear in training

Scenes: TEST_SCENES are held out (the benchmark scene of the crowd study, another capture of
the same session, one park, one crossing); the 11 others are for training.

Writes ``<out>/episodes/<scene>/<episode>/``:
    frames/NNN.jpg   front camera at step NNN, 720x640
    episode.npz      per step: pose, plan and crowd-free plan (world xy), people in view,
                     closest person over the executed step, fallbacks, perturbation
    crowd.npz        the crowd rollout (CrowdRollout.save)
    episode.json     recipe and outcome
Episodes already written are skipped: a run can be resumed, or split over workers with
--worker/--num-workers (scenes are dealt out, so a render server keeps one scene loaded).
"""

import argparse
import json
import os
import time
import zlib

import cv2
import numpy as np

from abotn_evaluator.crowd.evaluator import COLLISION_DIST
from abotn_evaluator.crowd.expert import (
    ARRIVE_DIST, HISTORY, HORIZON, ROBOT_CLEARANCE, SAFE_DIST, Expert, RobotMap, in_view, next_yaw,
    people_state, to_model,
)
from abotn_evaluator.crowd.sim import CONDITIONS, SIM_VERSION, SUBSTEPS, CrowdConfig, WalkableMap, simulate

EXPERT_VERSION = 2  # 2: arrival as the benchmark (a planned waypoint within ARRIVE_DIST)
ROOT = "/project/khanhnt/SocialNav"
TEST_SCENES = ("20260227170203", "20260227165628", "park2", "cross2")
SPLIT_SEED = {"train": 0, "val": 1, "test": 2}
ROUTE_BUCKETS = [((10, 25), 0.35), ((25, 45), 0.40), ((45, 70), 0.25)]
CROWD_MARGIN = 20.0  # m around the route
CULL_RANGE, CULL_ANGLE = 40.0, np.radians(85)  # people sent to the renderer
NOISE_POS, NOISE_YAW = 0.15, np.radians(8)
RUSH_MAX_DENSITY = 0.25
# Patience against the freezing robot problem (Trautman & Krause, 2010): after k consecutive
# steps with < STALL_PROGRESS m of progress along the geodesic, the personal-space weight is
# divided by 1 + k / PATIENCE_STEPS (down to PATIENCE_MIN of it). The hard distance to the
# people the robot has seen is kept, so it squeezes through a dense flow instead of waiting
# for a gap that people who never give way will not open.
# Off by default: on the 59 crowded pilot episodes it fixed 1 stuck episode, made 2 others stuck
# and added frontal contacts (0.038 -> 0.041 per step); the recipe records the setting.
PATIENCE_STEPS, PATIENCE_MIN, STALL_PROGRESS = 3.0, 0.2, 0.3


# -- splits -------------------------------------------------------------------

def scene_split(scenes_root):
    scenes = sorted(os.listdir(scenes_root))
    return {"train": [s for s in scenes if s not in TEST_SCENES], "test": [s for s in scenes if s in TEST_SCENES]}


def sprite_pool(split, sprite_dir):
    """Pedestrian sprite ids of a split: test = ids whose source photo hashes to 0 mod 5."""
    sprites = json.load(open(os.path.join(sprite_dir, "sprites.json")))["sprites"]
    test = np.array([zlib.crc32(s["source"].encode()) % 5 == 0 for s in sprites])
    ids = np.arange(len(sprites))
    return ids[test] if split == "test" else ids[~test]


def episode_seed(split, scene, idx):
    return (SPLIT_SEED[split] * 1_000_003 + zlib.crc32(scene.encode()) % 100_000 * 1000 + idx) % (2 ** 31)


# -- recipe -------------------------------------------------------------------

def crop_map(rmap, occ, height, pts, margin):
    """Occupancy, height map and meta of the map region around `pts` (for the crowd)."""
    px, py = rmap.world_to_px(np.asarray(pts))
    H, W = occ.shape
    m = margin / rmap.mpp_x
    c0, c1 = int(max(0, px.min() - m)), int(min(W, px.max() + m + 1))
    r0, r1 = int(max(0, py.min() - m)), int(min(H, py.max() + m + 1))
    meta = dict(rmap.meta)
    x0, y0 = rmap.px_to_world(c0, r0)
    meta.update(TOP_LEFT_X=float(x0), TOP_LEFT_Y=float(y0),
                TOP_RIGHT_X=float(x0 + rmap.sx * (c1 - c0) * rmap.mpp_x),
                BOTTOM_LEFT_Y=float(y0 + rmap.sy * (r1 - r0) * rmap.mpp_y),
                COORDINATE_RANGE_X=(c1 - c0) * rmap.mpp_x, COORDINATE_RANGE_Y=(r1 - r0) * rmap.mpp_y,
                IMAGE_WIDTH=c1 - c0, IMAGE_HEIGHT=r1 - r0)
    return occ[r0:r1, c0:c1], None if height is None else height[r0:r1, c0:c1], meta


def segment_clear(rmap, a, b, clearance=ROBOT_CLEARANCE):
    n = max(2, int(np.linalg.norm(np.subtract(b, a)) / 0.05) + 1)
    pts = np.linspace(a, b, n)
    return bool(rmap.clearance(pts).min() >= clearance)


def sample_recipe(rmap, rng):
    """Start, goal, start heading and route; None if this draw fails."""
    good = np.nonzero(rmap.clearance(rmap.node_xy) >= 0.6)[0]
    lo, hi = ROUTE_BUCKETS[rng.choice(len(ROUTE_BUCKETS), p=[p for _, p in ROUTE_BUCKETS])][0]
    start = rmap.node_xy[rng.choice(good)]
    dist = rmap.dijkstra_from(start)
    cand = good[(dist[good] >= lo) & (dist[good] <= hi)]
    if not len(cand):
        return None
    goal = rmap.node_xy[rng.choice(cand)]
    route, _ = rmap.path_from(start, goal)
    if route is None:
        return None
    length = float(np.sum(np.linalg.norm(np.diff(route, axis=0), axis=1)))
    if length < lo * 0.8:
        return None
    # Path direction at the start: towards the route point ~2 m ahead.
    ahead = route[min(np.searchsorted(np.r_[0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))], 2.0), len(route) - 1)]
    path_yaw = float(np.arctan2(*(ahead - start)[::-1]))

    u = rng.rand()
    kind = "standard" if u < 0.7 else "recovery" if u < 0.9 else "reversed"
    xy, yaw = start.copy(), path_yaw + rng.normal(0, np.radians(10))
    if kind == "recovery":
        side = rng.choice([-1.0, 1.0])
        normal = np.array([-np.sin(path_yaw), np.cos(path_yaw)]) * side  # left of the path for side = +1
        off = start + rng.uniform(0.5, 1.5) * normal
        if rmap.clearance(off[None])[0] >= 0.6 and segment_clear(rmap, start, off):
            xy = off
        else:
            kind = "recovery_heading"  # no room beside the path: misaligned heading only
        yaw = path_yaw + rng.choice([-1.0, 1.0]) * np.radians(rng.uniform(45, 90))
    elif kind == "reversed":
        yaw = path_yaw + rng.choice([-1.0, 1.0]) * np.radians(rng.uniform(120, 180))
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    return {"start": xy, "route_start": start, "goal": goal, "yaw": yaw, "path_yaw": path_yaw,
            "start_type": kind, "route": route, "route_length": length}


def sample_crowd(rng):
    u = rng.rand()
    if u < 0.1:
        return "original", None
    if u < 0.2:
        return "normal", CONDITIONS["normal"]
    return "rush", CrowdConfig(density=float(rng.uniform(0.05, RUSH_MAX_DENSITY)), speed_mean=1.34, speed_std=0.26,
                               commuter_frac=0.75, group_frac=0.3)


# -- one episode --------------------------------------------------------------

class SceneContext:
    def __init__(self, scene, scene_id):
        from abotn_evaluator.crowd.probe import make_pose  # noqa: F401  (pulls in torch; only here)
        self.scene_id = scene_id
        self.episode = scene.get_episode_by_id(scene_id)
        occ = self.episode.occ_map
        self.occ = occ if occ.ndim == 2 else cv2.cvtColor(occ, cv2.COLOR_BGR2GRAY)
        self.height = self.episode.height_map
        if self.height is not None and self.height.shape[:2] != self.occ.shape:
            self.height = cv2.resize(self.height, self.occ.shape[::-1], interpolation=cv2.INTER_NEAREST)
        self.rmap = RobotMap(self.occ, self.episode.meta_data, self.height)
        self.expert = Expert(self.rmap)


def run_episode(ctx, renderer, out_dir, split, idx, pool, save_crowd=True, patience=0.0):
    """One episode. renderer None: no frames; out_dir None: nothing written, no crowd-free plan
    (to replay an episode's recipe with another expert setting). patience: PATIENCE_STEPS, 0 off."""
    from abotn_evaluator.crowd.probe import make_pose

    seed = episode_seed(split, ctx.scene_id, idx)
    rng = np.random.RandomState(seed)
    rmap, expert = ctx.rmap, ctx.expert
    for _ in range(50):
        recipe = sample_recipe(rmap, rng)
        if recipe is not None:
            break
    else:
        return {"status": "no_route", "seed": seed}
    goal = recipe["goal"]
    field = rmap.field(rmap.dijkstra_from(goal))
    condition, cfg = sample_crowd(rng)
    noisy = bool(rng.rand() < 0.3)
    max_steps = int(min(200, 2.5 * recipe["route_length"] + 20))

    crowd, crowd_area, coverage = None, 0.0, 0.0
    if cfg is not None:
        occ_c, h_c, meta_c = crop_map(rmap, ctx.occ, ctx.height, np.vstack([recipe["route"], recipe["start"]]), CROWD_MARGIN)
        wmap = WalkableMap(occ_c, meta_c, h_c, seed=seed)
        crowd = simulate(wmap, cfg, num_steps=max_steps + 2, seed=seed, robot_start_xy=recipe["start"],
                         num_sprites=len(pool))
        crowd.sprite = pool[crowd.sprite]
        crowd_area = wmap.area
        near = np.linalg.norm(recipe["route"][:, None] - wmap.node_xy[None], axis=2).min(1) < 1.0 \
            if len(recipe["route"]) * len(wmap.node_xy) < 5e7 else np.ones(len(recipe["route"]), bool)
        coverage = float(near.mean())
    N = 0 if crowd is None else crowd.num_people

    if out_dir:
        os.makedirs(os.path.join(out_dir, "frames"), exist_ok=True)
    x, y = recipe["start"]
    yaw, v0 = recipe["yaw"], 0.0
    prev = prev_free = None
    log = {k: [] for k in ["xy", "yaw", "plan", "free_plan", "fallback", "num_safe", "min_hard", "noise",
                           "step_min", "now_min", "overlap_in_view", "num_in_view", "num_known", "people_weight"]}
    vis_hist, contacts = [], []
    t_render = t_plan = 0.0
    c2g_hist = [float(rmap.cost_to_go(field, np.array([[x, y]]))[0])]
    stall = 0
    reason = "max_steps"
    for t in range(max_steps):
        people_now = crowd.positions(t) if crowd is not None else np.zeros((0, 2))
        vis = in_view(people_now, x, y, yaw) if N else np.zeros(0, bool)
        vis_hist.append(vis)
        known = np.any(vis_hist[-HISTORY:], axis=0) if N else vis
        d_now = np.linalg.norm(people_now - [x, y], axis=1) if N else np.zeros(0)

        if renderer is not None:
            pose, _ = make_pose(x, y, yaw, ctx.episode)
            actors = None
            if N:
                rel = to_model(people_now, x, y, yaw)
                keep = (np.linalg.norm(rel, axis=1) < CULL_RANGE) & (np.abs(np.arctan2(rel[:, 0], rel[:, 1])) < CULL_ANGLE)
                actors = [a for a, k in zip(crowd.actors_at(t), keep) if k]
            a = time.time()
            img = renderer.render_at_pose(pose, ctx.scene_id, actors=actors)[0].convert("RGB")
            t_render += time.time() - a
            img.save(os.path.join(out_dir, "frames", f"{t:03d}.jpg"), quality=92)

        a = time.time()
        people = people_state(crowd.traj, t, known) if N else None
        w_people = expert.w["people"] * (max(PATIENCE_MIN, 1.0 / (1.0 + stall / patience)) if patience else 1.0)
        plan, info = expert.plan(x, y, yaw, v0, field, goal, people, prev, people_weight=w_people)
        free = expert.plan(x, y, yaw, v0, field, goal, None, prev_free)[0] if out_dir else plan
        t_plan += time.time() - a

        p1, p2 = plan[0].copy(), plan[1]
        new_yaw = next_yaw(plan[0], plan[1], yaw)
        perturbed = False
        if noisy and np.linalg.norm(p1 - [x, y]) > 0.1:
            h = np.arctan2(p1[1] - y, p1[0] - x)
            q = p1 + rng.normal(0, NOISE_POS) * np.array([-np.sin(h), np.cos(h)])
            qyaw = new_yaw + rng.normal(0, NOISE_YAW)
            ok = segment_clear(rmap, [x, y], q)
            if ok and N:
                aa = np.linspace(0, 1, SUBSTEPS + 1)[:, None]
                rob = np.array([x, y]) * (1 - aa) + q * aa
                seg = crowd.traj[t * SUBSTEPS:(t + 1) * SUBSTEPS + 1]
                ok = np.linalg.norm(seg - rob[:, None], axis=2).min() >= SAFE_DIST or \
                    np.linalg.norm(seg - (np.array([x, y]) * (1 - aa) + p1 * aa)[:, None], axis=2).min() < SAFE_DIST
            if ok:
                p1, new_yaw, perturbed = q, float(np.arctan2(np.sin(qyaw), np.cos(qyaw))), True

        step_min = np.inf
        if N:
            aa = np.linspace(0, 1, SUBSTEPS + 1)[:, None]
            rob = np.array([x, y]) * (1 - aa) + p1 * aa
            d = np.linalg.norm(crowd.traj[t * SUBSTEPS:(t + 1) * SUBSTEPS + 1] - rob[:, None], axis=2).min(0)
            step_min = float(d.min())
            rel = to_model(people_now, x, y, yaw)
            for j in np.nonzero(d < COLLISION_DIST)[0]:
                kind = "unseen" if not known[j] else "beside_or_behind" if rel[j, 1] < 0.3 else "frontal"
                contacts.append({"step": t, "person": int(j), "dist": float(d[j]), "kind": kind,
                                 "seen_frames": int(sum(v[j] for v in vis_hist[-HISTORY:]))})

        log["xy"].append([x, y]); log["yaw"].append(yaw)
        log["plan"].append(plan); log["free_plan"].append(free)
        log["fallback"].append({None: 0, "closest_safe": 1, "stay": 2}[info["fallback"]])
        log["num_safe"].append(info.get("num_safe", -1)); log["min_hard"].append(min(info.get("min_hard_dist", 99.0), 99.0))
        log["noise"].append(perturbed); log["step_min"].append(min(step_min, 99.0))
        log["now_min"].append(float(d_now.min()) if N else 99.0)
        log["overlap_in_view"].append(bool(N and np.any(vis & (d_now < COLLISION_DIST))))
        log["num_in_view"].append(int(vis.sum())); log["num_known"].append(int(known.sum()))
        log["people_weight"].append(w_people)

        # As the benchmark: the robot goes to the first waypoint within ARRIVE_DIST of the goal and stops.
        near = np.nonzero(np.linalg.norm(plan - goal, axis=1) < ARRIVE_DIST)[0]
        if len(near):
            x, y, reason = float(plan[near[0], 0]), float(plan[near[0], 1]), "arrived"
            break
        v0 = float(np.linalg.norm(p1 - [x, y]))
        x, y, yaw, prev, prev_free = float(p1[0]), float(p1[1]), new_yaw, plan, free
        c2g_hist.append(float(rmap.cost_to_go(field, np.array([[x, y]]))[0]))
        stall = stall + 1 if c2g_hist[-2] - c2g_hist[-1] < STALL_PROGRESS else 0
        if t >= 40 and c2g_hist[-41] - c2g_hist[-1] < 1.0:
            reason = "stuck"
            break
    T = len(log["xy"])
    log["xy"].append([x, y]); log["yaw"].append(yaw)  # final pose (no frame)

    arr = {k: np.asarray(v) for k, v in log.items()}
    arr["vis"] = np.array(vis_hist) if N else np.zeros((T, 0), bool)
    if out_dir:
        np.savez_compressed(os.path.join(out_dir, "episode.npz"), goal=goal, **arr)
        if save_crowd and crowd is not None:
            crowd.save(os.path.join(out_dir, "crowd.npz"))
    steps = np.linalg.norm(np.diff(arr["xy"][:-1] if reason == "arrived" else arr["xy"], axis=0), axis=1)  # not the jump onto the goal
    kinds = [c["kind"] for c in contacts]
    summary = {
        "status": "ok", "scene": ctx.scene_id, "split": split, "index": idx, "seed": seed,
        "versions": {"sim": SIM_VERSION, "expert": EXPERT_VERSION},
        "recipe": {
            "start": [float(v) for v in recipe["start"]], "goal": [float(v) for v in goal],
            "start_yaw": recipe["yaw"], "path_yaw": recipe["path_yaw"], "start_type": recipe["start_type"],
            "route_length": recipe["route_length"], "condition": condition,
            "density": None if cfg is None else cfg.density, "num_people": N, "crowd_area": crowd_area,
            "route_coverage": coverage, "noise": noisy, "max_steps": max_steps, "patience": patience,
        },
        "outcome": {
            "reason": reason, "success": reason == "arrived", "steps": T,
            "path_length": float(steps.sum()), "speed": float(steps.mean()) if T else 0.0,
            "stop_fraction": float(np.mean(steps < 0.05)) if T else 0.0,
            "fallback_fraction": float(np.mean(arr["fallback"] > 0)) if T else 0.0,
            "perturbed_steps": int(arr["noise"].sum()),
            "min_static_clearance": float(rmap.clearance(arr["xy"]).min()),
            "contacts": {k: kinds.count(k) for k in ["frontal", "beside_or_behind", "unseen"]},
            "min_person_dist": float(arr["step_min"].min()) if N and T else None,
            "overlap_frames": int(arr["overlap_in_view"].sum()),
            "people_in_view_mean": float(arr["num_in_view"].mean()) if T else 0.0,
        },
        "contacts": contacts,
        "timing": {"render_s": t_render, "plan_s": t_plan},
    }
    if out_dir:
        with open(os.path.join(out_dir, "episode.json"), "w") as f:
            json.dump(summary, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=list(SPLIT_SEED), required=True)
    ap.add_argument("--scenes", default="", help="comma-separated; default: all scenes of the split")
    ap.add_argument("--episodes", type=int, default=10, help="per scene")
    ap.add_argument("--first-episode", type=int, default=0)
    ap.add_argument("--render-url", default="http://127.0.0.1:7036/render_gs")
    ap.add_argument("--data-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations")
    ap.add_argument("--map-dir", default=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    ap.add_argument("--sprite-dir", default=f"{ROOT}/data/pedestrian_sprites")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--no-crowd-file", action="store_true", help="do not save crowd.npz (QC videos need it)")
    args = ap.parse_args()

    from abotn_evaluator.render_client import CameraConfig, GaussianRenderer
    from abotn_evaluator.scene import GaussianScene

    splits = scene_split(args.map_dir)
    scenes = args.scenes.split(",") if args.scenes else splits["test" if args.split == "test" else "train"]
    bad = [s for s in scenes if (s in TEST_SCENES) != (args.split == "test")]
    if bad:
        raise SystemExit(f"scenes {bad} belong to the other split (TEST_SCENES = {TEST_SCENES})")
    scenes = scenes[args.worker::args.num_workers]
    pool = sprite_pool("test" if args.split == "test" else "train", args.sprite_dir)
    print(f"[datagen] split={args.split} scenes={scenes} episodes/scene={args.episodes} sprites={len(pool)}", flush=True)

    scene = GaussianScene(local_data_path=args.data_dir, local_map_path=args.map_dir)
    renderer = GaussianRenderer(render_url=args.render_url, camera_config=CameraConfig(), num_views=1)
    os.makedirs(args.out, exist_ok=True)
    for scene_id in scenes:
        ctx = None
        for idx in range(args.first_episode, args.first_episode + args.episodes):
            ep_dir = os.path.join(args.out, "episodes", scene_id, f"{args.split}_{idx:05d}")
            if os.path.exists(os.path.join(ep_dir, "episode.json")):
                continue
            if ctx is None:
                ctx = SceneContext(scene, scene_id)
            a = time.time()
            s = run_episode(ctx, renderer, ep_dir, args.split, idx, pool, save_crowd=not args.no_crowd_file)
            if s["status"] != "ok":
                print(f"[datagen] {scene_id} {idx}: {s['status']}", flush=True)
                continue
            o, r = s["outcome"], s["recipe"]
            density = "" if r["density"] is None else f" {r['density']:.2f}"
            print(f"[datagen] {scene_id} {idx}: {r['condition']}{density}"
                  f" N={r['num_people']} {r['start_type']} len={r['route_length']:.0f} m -> {o['reason']} in {o['steps']} steps,"
                  f" speed {o['speed']:.2f}, contacts {o['contacts']}, {time.time() - a:.0f} s"
                  f" (render {s['timing']['render_s']:.0f}, plan {s['timing']['plan_s']:.0f})", flush=True)


if __name__ == "__main__":
    main()

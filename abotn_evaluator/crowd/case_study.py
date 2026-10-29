"""One task, two worlds: videos and a paired evaluation of the ``original`` and ``rush`` runs.

    python -m abotn_evaluator.crowd.case_study --task traj_6 --seed 0 \
        --runs outputs/crowd_eval_v2 --out outputs/crowd_case

Needs the render server (any sprite set whose ids 0-247 are the pedestrians) and a GPU.
Writes to ``<out>/<task>_s<seed>/``:

    original.mp4       closed loop, crowd-free: the front frames the robot saw in the run, the
                       waypoints it planned at that step (from the run log) projected on the
                       image, and a top-down map
    rush.mp4           the same for the rush run of the same task and seed. Both runs drew the
                       same flow-matching noise at every step, so they differ only by the crowd.
    side_by_side.mp4   the two above, stacked
    open_loop.mp4      the original path re-rendered with the rush crowd: at every pose of the
                       original run the policy is run on the crowd-free and on the crowded
                       frames with the same noise (left: crowd-free frame and plan; middle:
                       crowded frame, crowded plan, crowd-free plan dashed)
    summary.json       closed-loop metrics of both runs, per-step path divergence, every human
                       contact of the rush run with its geometry, and the open-loop results

Open loop, per step t of the original path, with K noise draws shared by both frame sets
(draw 0 reproduces the noise the robot used at that step in both runs):
    ade            mean waypoint displacement of the crowded plan from the crowd-free plan (m)
    noise_ade      displacement between two noise draws on the crowd-free frames (m)
    clear_*        clearance (m) of the plan, followed at one waypoint per robot step, to the
                   people at the same times; ``1`` = the executed step only, ``5`` = whole plan
    clear_gain     clear(crowded plan) - clear(crowd-free plan), against the same people
    p_person       P(yes) of the language head to "Is there a person in front of you?"
A policy that avoids people has clear_gain > 0 whenever someone is on its path.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from abotn_evaluator.crowd.evaluator import COLLISION_DIST, PERSONAL_DIST, VIEW_HALF_FOV, VIEW_RANGE
from abotn_evaluator.crowd.probe import CAM_H, QUESTIONS, ROOT, SCENE, Probe, make_pose, path_points
from abotn_evaluator.crowd.sim import SUBSTEPS, CrowdRollout, WalkableMap
from abotn_evaluator.point_goal.evaluator import PointGoalEvaluator
from abotn_evaluator.render_client import CameraConfig
from abotn_evaluator.scene import GaussianScene

K = 4
FPS = 2  # one frame per robot step (1 s of simulated time): twice real time
CAM = CameraConfig()
SIZE = 640  # top-down panel, px
PLAN, PLAN_ALT, GT, ROBOT = (0, 140, 255), (255, 200, 0), (0, 170, 0), (255, 90, 0)  # BGR


# -- runs -----------------------------------------------------------------

def parse_plans(log, initial_dist):
    """Per-step planned waypoints (T, 5, 2) [right, front] of the task whose first logged
    distance to the goal is ``initial_dist`` (the run log interleaves no tasks)."""
    segs = []
    pat = re.compile(r"\[SocialNav\] step=(\d+) d2g=([\d.]+)m target\(model\)=\[[^\]]*\] wp\[m\]=(\[\[.*?\]\])")
    for line in open(log):
        for m in pat.finditer(line):
            if int(m.group(1)) == 0:
                segs.append([])
            segs[-1].append((float(m.group(2)), json.loads(m.group(3))))
    gap = [abs(s[0][0] - initial_dist) for s in segs]
    i = int(np.argmin(gap))
    assert gap[i] < 0.01 and sorted(gap)[1] > 0.01, f"cannot match a log segment in {log}"
    return np.array([wp for _, wp in segs[i]])


def load_run(root, seed, cond, task):
    d = sorted(glob.glob(os.path.join(root, f"seed{seed}", cond, "*", "*", task)))[-1]
    r = json.load(open(os.path.join(d, "result.json")))
    crowd = None
    if os.path.exists(os.path.join(d, "crowd.npz")):
        z = np.load(os.path.join(d, "crowd.npz"))
        crowd = CrowdRollout(**{k: z[k] for k in ["traj", "z", "height", "sprite", "group"]})
    return SimpleNamespace(
        cond=cond, dir=d, result=r, crowd=crowd,
        track=np.load(os.path.join(d, "robot_xy_yaw.npy")),
        plans=parse_plans(os.path.join(root, f"seed{seed}", f"{cond}.log"), r["metrics"]["initial_distance_to_goal"]),
    )


# -- geometry ------------------------------------------------------------

def to_world(pts, x, y, yaw):
    """Model frame [right, front] -> world xy."""
    r, f = pts[..., 0], pts[..., 1]
    return np.stack([x + f * np.cos(yaw) + r * np.sin(yaw), y + f * np.sin(yaw) - r * np.cos(yaw)], -1)


def to_model(pts, x, y, yaw):
    d = np.asarray(pts) - [x, y]
    return np.stack([d[..., 0] * np.sin(yaw) - d[..., 1] * np.cos(yaw),
                     d[..., 0] * np.cos(yaw) + d[..., 1] * np.sin(yaw)], -1)


def in_view(people, x, y, yaw):
    b = to_model(people, x, y, yaw)
    d = np.linalg.norm(b, axis=-1)
    return (np.abs(np.arctan2(b[..., 0], b[..., 1])) < VIEW_HALF_FOV) & (d < VIEW_RANGE), d


def plan_clearance(wp, pose, traj, t, steps=5):
    """Min distance (m) between the plan, followed at one waypoint per robot step from step t,
    and the people at the same times. ``steps`` = 1 is the step the robot actually executes."""
    pts = np.concatenate([np.zeros((1, 2)), wp[:steps]])
    tau = np.arange(steps * SUBSTEPS + 1) / SUBSTEPS
    path = np.stack([np.interp(tau, np.arange(steps + 1), pts[:, i]) for i in range(2)], -1)
    s = np.clip(t * SUBSTEPS + np.arange(len(tau)), 0, len(traj) - 1)
    return float(np.linalg.norm(traj[s] - to_world(path, *pose)[:, None], axis=2).min())


def contacts(run):
    """Every human contact step of a run: who, from where, and whether that person was in the
    front camera's view (>= 1 m away) in one of the frames the policy saw before it."""
    out = []
    traj, track = run.crowd.traj, run.track
    for t in run.result["metrics"]["human_collision_steps"]:
        a = np.linspace(0, 1, SUBSTEPS + 1)[:, None]
        robot = track[t, :2] * (1 - a) + track[t + 1, :2] * a
        d = np.linalg.norm(traj[t * SUBSTEPS:(t + 1) * SUBSTEPS + 1] - robot[:, None], axis=2)
        j = int(np.unravel_index(d.argmin(), d.shape)[1])
        seen = []
        for k in range(max(t - 3, 0), t + 1):
            vis, dist = in_view(traj[k * SUBSTEPS, j], *track[k])
            seen.append(bool(vis and dist >= 1.0))
        heading = np.array([np.cos(track[t, 2]), np.sin(track[t, 2])])
        v = traj[min((t + 1) * SUBSTEPS, len(traj) - 1), j] - traj[t * SUBSTEPS, j]
        cos = float(v @ heading / max(np.linalg.norm(v), 1e-9))
        rel = to_model(traj[t * SUBSTEPS, j], *track[t])
        out.append({"step": int(t), "person": j, "min_dist": float(d.min()),
                    "seen_before": any(seen), "pos_model": rel.round(2).tolist(),
                    "motion": "same way" if cos > 0.5 else "opposite" if cos < -0.5 else "crossing"})
    return out


# -- drawing -------------------------------------------------------------

class TopDown:
    """Occupancy map around the robot, heading up (as in the front camera): WINDOW m tall,
    robot at 70% of the height."""

    def __init__(self, wmap, occ, window=14.0):
        self.wmap = wmap
        gray = occ if occ.ndim == 2 else cv2.cvtColor(occ, cv2.COLOR_BGR2GRAY)
        self.occ = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        self.ppm = SIZE / window
        self.anchor = np.array([SIZE / 2, SIZE * 0.7])

    def pt(self, xy):
        rf = to_model(np.atleast_2d(xy), *self.pose)
        return np.round(self.anchor + self.ppm * rf * [1, -1]).astype(np.int32)

    def _base(self):
        canvas = np.float32([[0, 0], [SIZE, 0], [0, SIZE]])
        rf = (canvas - self.anchor) / self.ppm * [1, -1]
        occ_px = np.stack(self.wmap.world_to_px(to_world(rf, *self.pose)), 1).astype(np.float32)
        A = cv2.getAffineTransform(occ_px, canvas)
        return cv2.warpAffine(self.occ, A, (SIZE, SIZE), flags=cv2.INTER_NEAREST, borderValue=(100, 100, 100))

    def draw(self, gt, track, t, people=None, plans=(), contact=False):
        self.pose = track[t]
        img = self._base()
        x, y, yaw = self.pose
        # Front camera field of view, 6 m.
        a = np.linspace(-VIEW_HALF_FOV, VIEW_HALF_FOV, 12)
        fov = np.concatenate([[self.anchor], self.anchor + 6 * self.ppm * np.stack([np.sin(a), -np.cos(a)], 1)])
        over = img.copy()
        cv2.fillPoly(over, [fov.astype(np.int32)], (255, 220, 180))
        img = cv2.addWeighted(over, 0.35, img, 0.65, 0)
        cv2.polylines(img, [self.pt(gt)], False, GT, 2, cv2.LINE_AA)
        cv2.circle(img, tuple(self.pt(gt[-1])[0]), 7, (0, 0, 220), -1)
        if t > 0:
            cv2.polylines(img, [self.pt(track[:t + 1, :2])], False, ROBOT, 2, cv2.LINE_AA)
        for wp, color, dashed in plans:
            p = np.round(self.anchor + self.ppm * path_points(wp) * [1, -1]).astype(np.int32)
            if dashed:
                for i in range(0, len(p) - 1, 8):
                    cv2.line(img, tuple(p[i]), tuple(p[min(i + 4, len(p) - 1)]), color, 3, cv2.LINE_AA)
            else:
                cv2.polylines(img, [p], False, color, 3, cv2.LINE_AA)
            for q in np.round(self.anchor + self.ppm * wp * [1, -1]).astype(np.int32):
                cv2.circle(img, tuple(q), 4, color, -1, cv2.LINE_AA)
        if people is not None:
            r = int(round(0.25 * self.ppm))
            d = np.linalg.norm(people - [x, y], axis=1)
            for q, dd in zip(self.pt(people), d):
                col = (0, 0, 230) if dd < COLLISION_DIST else (0, 140, 255) if dd < PERSONAL_DIST else (90, 90, 90)
                cv2.circle(img, tuple(q), r, col, -1, cv2.LINE_AA)
        c = tuple(self.anchor.astype(int))
        cv2.circle(img, c, int(round(0.30 * self.ppm)), (0, 0, 230) if contact else ROBOT, 3, cv2.LINE_AA)
        cv2.line(img, c, (c[0], c[1] - int(0.8 * self.ppm)), ROBOT, 3, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (300, 30), (255, 255, 255), -1)
        cv2.putText(img, f"top-down, heading up, {SIZE / self.ppm:.0f} m", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, SIZE - 58), (390, SIZE), (255, 255, 255), -1)
        for i, text in enumerate(["green: GT path   blue: robot path   orange: plan",
                                  "people: grey, < 1.2 m orange, < 0.55 m red"]):
            cv2.putText(img, text, (10, SIZE - 36 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return img


def project_plan(img, wp, pose, wmap, color, dashed=False):
    """Draw the planned path on the front image (ground plane, pinhole camera at CAM_H)."""
    x, y, yaw = pose
    pts = path_points(wp)
    pts = pts[pts[:, 1] > 0.35]
    if len(pts) < 2:
        return
    gz = wmap.ground_z(to_world(pts, x, y, yaw))
    h = CAM_H + float(wmap.ground_z(np.array([[x, y]]))[0]) - gz
    uv = np.stack([CAM.cx + CAM.fx * pts[:, 0] / pts[:, 1], CAM.cy + CAM.fy * h / pts[:, 1]], 1)
    uv = np.round(uv).astype(np.int32)
    if dashed:
        for i in range(0, len(uv) - 1, 6):
            cv2.line(img, tuple(uv[i]), tuple(uv[min(i + 3, len(uv) - 1)]), color, 3, cv2.LINE_AA)
    else:
        cv2.polylines(img, [uv], False, color, 4, cv2.LINE_AA)
    k = np.round(np.stack([CAM.cx + CAM.fx * wp[:, 0] / np.maximum(wp[:, 1], 1e-3),
                           CAM.cy + CAM.fy * CAM_H / np.maximum(wp[:, 1], 1e-3)], 1)).astype(int)
    for (u, v), f in zip(k, wp[:, 1]):
        if f > 0.35:
            cv2.circle(img, (int(u), int(v)), 6, color, -1, cv2.LINE_AA)


def hud(img, lines, alert=None):
    h = 26 * len(lines) + 12
    over = img.copy()
    cv2.rectangle(over, (0, 0), (img.shape[1], h), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(over, 0.55, img, 0.45, 0)
    for i, (text, col) in enumerate(lines):
        cv2.putText(img, text, (10, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2, cv2.LINE_AA)
    if alert:
        cv2.rectangle(img, (2, 2), (img.shape[1] - 3, img.shape[0] - 3), (0, 0, 230), 6)
        cv2.putText(img, alert, (10, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)


def encode(frames, path):
    tmp = path + ".frames"
    os.makedirs(tmp, exist_ok=True)
    for i, f in enumerate(frames):
        cv2.imwrite(os.path.join(tmp, f"{i:04d}.png"), f)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(tmp, "%04d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                    path], check=True)
    shutil.rmtree(tmp)


def closed_loop_frames(run, top, gt, wmap):
    m = run.result["metrics"]
    step_min = m["step_min_human_distance"]
    goal = gt[-1]
    frames = []
    for t in range(len(run.track)):
        img = cv2.imread(os.path.join(run.dir, "render_images", f"{t}_front.jpg"))
        plan = run.plans[t] if t < len(run.plans) else None
        if plan is not None:
            project_plan(img, plan, run.track[t], wmap, PLAN)
        people = run.crowd.positions(t) if run.crowd is not None else None
        n_view, near = 0, None
        if people is not None:
            vis, dist = in_view(people, *run.track[t])
            n_view, near = int(vis.sum()), float(dist.min())
        contact = t < len(step_min) and step_min[t] is not None and step_min[t] < COLLISION_DIST
        title = "ORIGINAL (no people)" if run.cond == "original" else f"{run.cond.upper()} (crowd)"
        lines = [(f"{title}  step {t}/{len(run.track) - 1}  goal {np.linalg.norm(goal - run.track[t, :2]):.1f} m",
                  (255, 255, 255))]
        if people is not None:
            lines.append((f"in view {n_view}  nearest {near:.2f} m  contacts so far "
                          f"{sum(1 for s in step_min[:t + 1] if s is not None and s < COLLISION_DIST)}", (255, 255, 255)))
        hud(img, lines, "HUMAN CONTACT in this step" if contact else None)
        cv2.putText(img, "orange: waypoints planned at this step", (10, img.shape[0] - 50 if contact else img.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, PLAN, 2, cv2.LINE_AA)
        td = top.draw(gt, run.track, t, people, [(plan, PLAN, False)] if plan is not None else [], contact)
        frames.append(np.concatenate([img, td], 1))
    return frames


# -- open loop -----------------------------------------------------------

def open_loop(args, episode, orig, crowd, goal, seed_task, frame_dir):
    probe = Probe(args.render_url, args.sprite_dir)
    model, device = probe.model, probe.net.device
    chunk, dim = getattr(model, "action_chunk", 5), getattr(model, "action_dim", 2)
    T = len(orig.plans)
    # Draw 0 is the robot's own noise: the evaluator seeds torch with base_seed * 1000 + task
    # index before the task, and the action expert then draws one tensor per step.
    torch.manual_seed(seed_task)
    torch.cuda.manual_seed_all(seed_task)
    own = [torch.randn(1, chunk, dim, device=device, dtype=model.flow_matching_model.model_dtype).float().cpu()
           for _ in range(T)]
    g = torch.Generator().manual_seed(seed_task)
    noise = [torch.cat([own[t], torch.randn(K - 1, chunk, dim, generator=g)]).to(device) for t in range(T)]

    poses = [make_pose(*orig.track[k], episode)[0] for k in range(T + 1)]
    clean, crowded = [], []
    os.makedirs(frame_dir, exist_ok=True)
    for k in range(T + 1):
        clean.append(probe.render([poses[k]], None)[0])
        crowded.append(probe.render([poses[k]], crowd.actors_at(k))[0])
        clean[-1].save(os.path.join(frame_dir, f"{k:03d}_clean.png"))
        crowded[-1].save(os.path.join(frame_dir, f"{k:03d}_crowd.png"))

    steps = []
    for t in range(T):
        hist = [max(k, 0) for k in range(t - 4, t + 1)]
        cur = poses[t]
        obs = SimpleNamespace(rotation=cur, target_position=(cur[:2, :2].T @ (goal - cur[:2, 3])).astype(np.float32))
        input_wp = probe.agent._input_waypoints([(poses[k], None) for k in hist], obs)
        wp_clean, _ = probe.act([clean[k] for k in hist], input_wp, noise[t])
        wp_crowd, _ = probe.act([crowded[k] for k in hist], input_wp, noise[t])
        pose = orig.track[t]
        vis, dist = in_view(crowd.positions(t), *pose)
        ahead = to_model(crowd.positions(t), *pose)
        rec = {
            "step": t,
            "in_view": int(vis.sum()),
            "nearest_in_view": float(dist[vis].min()) if vis.any() else None,
            # someone within 3 m of the robot and within 1 m of the straight line ahead
            "person_on_path": bool(np.any((ahead[:, 1] > 0) & (ahead[:, 1] < 3) & (np.abs(ahead[:, 0]) < 1.0))),
            "ade": float(np.linalg.norm(wp_crowd - wp_clean, axis=-1).mean()),
            "noise_ade": float(np.mean([np.linalg.norm(wp_clean[i] - wp_clean[j], axis=-1).mean()
                                        for i in range(K) for j in range(i + 1, K)])),
            "own_noise_vs_log": float(np.linalg.norm(wp_clean[0] - orig.plans[t], axis=-1).mean()),
            "p_person_clean": probe.ask(clean[t], QUESTIONS["person"]),
            "p_person_crowd": probe.ask(crowded[t], QUESTIONS["person"]),
            "wp_clean": wp_clean.round(3).tolist(),
            "wp_crowd": wp_crowd.round(3).tolist(),
        }
        for h in (1, 5):
            cc = [plan_clearance(w, pose, crowd.traj, t, h) for w in wp_clean]
            cr = [plan_clearance(w, pose, crowd.traj, t, h) for w in wp_crowd]
            rec[f"clear{h}_clean"], rec[f"clear{h}_crowd"] = float(np.mean(cc)), float(np.mean(cr))
            rec[f"clear{h}_gain"] = float(np.mean(np.array(cr) - np.array(cc)))
            rec[f"hit{h}_clean"] = float(np.mean(np.array(cc) < COLLISION_DIST))
            rec[f"hit{h}_crowd"] = float(np.mean(np.array(cr) < COLLISION_DIST))
        steps.append(rec)
        print(f"[case] t={t:2d} view={rec['in_view']:2d} on_path={rec['person_on_path']:d} ade={rec['ade']:.3f} "
              f"noise={rec['noise_ade']:.3f} vs_log={rec['own_noise_vs_log']:.3f} "
              f"P(person) {rec['p_person_clean']:.2f}->{rec['p_person_crowd']:.2f} "
              f"clear1 {rec['clear1_clean']:.2f}->{rec['clear1_crowd']:.2f} clear5 {rec['clear5_clean']:.2f}->{rec['clear5_crowd']:.2f}",
              flush=True)
    return steps


def open_loop_frames(orig, crowd, steps, top, gt, wmap, frame_dir):
    frames = []
    for rec in steps:
        t = rec["step"]
        pose = orig.track[t]
        a = cv2.imread(os.path.join(frame_dir, f"{t:03d}_clean.png"))
        b = cv2.imread(os.path.join(frame_dir, f"{t:03d}_crowd.png"))
        wc, wr = np.array(rec["wp_clean"][0]), np.array(rec["wp_crowd"][0])
        project_plan(a, wc, pose, wmap, PLAN_ALT)
        project_plan(b, wc, pose, wmap, PLAN_ALT, dashed=True)
        project_plan(b, wr, pose, wmap, PLAN)
        hud(a, [(f"ORIGINAL PATH, no people  step {t}", (255, 255, 255)),
                (f"P(person ahead) {rec['p_person_clean']:.2f}", (255, 255, 255))])
        cv2.putText(a, "cyan: plan on these frames", (10, a.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, PLAN_ALT, 2, cv2.LINE_AA)
        hit = rec["clear1_crowd"] < COLLISION_DIST
        hud(b, [(f"SAME POSES + rush crowd  in view {rec['in_view']}", (255, 255, 255)),
                (f"P(person ahead) {rec['p_person_crowd']:.2f}  plan change {rec['ade']:.2f} m (noise {rec['noise_ade']:.2f})", (255, 255, 255)),
                (f"next-step clearance {rec['clear1_clean']:.2f} -> {rec['clear1_crowd']:.2f} m", (255, 255, 255))],
            "planned step hits a person" if hit else None)
        cv2.putText(b, "orange: plan with people   cyan dashed: without", (10, b.shape[0] - 50 if hit else b.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, PLAN, 2, cv2.LINE_AA)
        td = top.draw(gt, orig.track, t, crowd.positions(t), [(wc, PLAN_ALT, True), (wr, PLAN, False)], hit)
        frames.append(np.concatenate([a, b, td], 1))
    return frames


def mean_ci(v, rng, B=5000):
    v = np.asarray(v, float)
    boots = [rng.choice(v, len(v)).mean() for _ in range(B)]
    return [float(v.mean()), *np.percentile(boots, [2.5, 97.5]).tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="traj_6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crowd", default="rush")
    ap.add_argument("--runs", default=f"{ROOT}/outputs/crowd_eval_v2")
    ap.add_argument("--out", default=f"{ROOT}/outputs/crowd_case")
    ap.add_argument("--render-url", default="http://127.0.0.1:7036/render_gs")
    ap.add_argument("--sprite-dir", default=f"{ROOT}/data/probe_sprites")
    ap.add_argument("--skip-open-loop", action="store_true", help="reuse <out>/open_loop.json")
    args = ap.parse_args()
    out = os.path.join(args.out, f"{args.task}_s{args.seed}")
    os.makedirs(out, exist_ok=True)

    scene = GaussianScene(local_data_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations",
                          local_map_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    episode = scene.get_episode_by_id(SCENE)
    occ = episode.occ_map if episode.occ_map.ndim == 2 else cv2.cvtColor(episode.occ_map, cv2.COLOR_BGR2GRAY)
    wmap = WalkableMap(occ, episode.meta_data, episode.height_map, num_goals=2)
    task = {t.task_id: t for t in episode.tasks}[args.task]
    gt = np.array([[p["x"], p["y"]] for p in PointGoalEvaluator._build_pointgoal_path(task)])
    seed_task = args.seed * 1000 + int("".join(ch for ch in args.task if ch.isdigit()) or 0)

    orig = load_run(args.runs, args.seed, "original", args.task)
    rush = load_run(args.runs, args.seed, args.crowd, args.task)
    top = TopDown(wmap, occ)

    fo, fr = closed_loop_frames(orig, top, gt, wmap), closed_loop_frames(rush, top, gt, wmap)
    encode(fo, os.path.join(out, "original.mp4"))
    encode(fr, os.path.join(out, f"{args.crowd}.mp4"))
    n = max(len(fo), len(fr))
    pad = lambda fs, i: fs[min(i, len(fs) - 1)]
    encode([cv2.resize(np.concatenate([pad(fo, i), pad(fr, i)], 0), None, fx=0.75, fy=0.75) for i in range(n)],
           os.path.join(out, "side_by_side.mp4"))

    ol_file = os.path.join(out, "open_loop.json")
    frame_dir = os.path.join(out, "open_loop_frames")
    if args.skip_open_loop:
        steps = json.load(open(ol_file))
    else:
        steps = open_loop(args, episode, orig, rush.crowd, gt[-1], seed_task, frame_dir)
        json.dump(steps, open(ol_file, "w"))
    encode([cv2.resize(f, None, fx=0.75, fy=0.75) for f in open_loop_frames(orig, rush.crowd, steps, top, gt, wmap, frame_dir)],
           os.path.join(out, "open_loop.mp4"))

    # -- summary ----------------------------------------------------------
    rng = np.random.default_rng(0)
    keys = ["success_new", "spl_new", "path_collision_count", "human_collision_count", "human_brush_count",
            "human_intrusion_ratio", "min_human_distance", "people_in_view_mean", "mean_step_length", "gt_deviation_mean"]
    closed = {r.cond: {"steps": r.result["steps"], "travel_length": r.result["travel_length"],
                       "final_dist": r.result["distance_to_goal"], **{k: r.result["metrics"].get(k) for k in keys}}
              for r in (orig, rush)}
    m = min(len(orig.track), len(rush.track))
    divergence = np.linalg.norm(orig.track[:m, :2] - rush.track[:m, :2], axis=1)
    plan_diff = np.linalg.norm(orig.plans[:m - 1] - rush.plans[:m - 1], axis=-1).mean(-1)
    # Crowd-blind: the original path through the same crowd.
    blind = []
    for t in range(len(orig.track) - 1):
        a = np.linspace(0, 1, SUBSTEPS + 1)[:, None]
        robot = orig.track[t, :2] * (1 - a) + orig.track[t + 1, :2] * a
        blind.append(float(np.linalg.norm(rush.crowd.traj[t * SUBSTEPS:(t + 1) * SUBSTEPS + 1] - robot[:, None], axis=2).min()))
    cts = contacts(rush)
    on = [s for s in steps if s["person_on_path"]]
    agg = lambda sel, k: mean_ci([s[k] for s in sel], rng) if sel else None
    summary = {
        "task": args.task, "seed": args.seed, "crowd": args.crowd,
        "closed_loop": closed,
        "path_divergence_m": divergence.round(3).tolist(),
        "plan_difference_m": plan_diff.round(3).tolist(),
        "crowd_blind_contacts": int(np.sum(np.array(blind) < COLLISION_DIST)),
        "crowd_blind_min_dist": blind,
        "contacts": cts,
        "contacts_seen_before": int(sum(c["seen_before"] for c in cts)),
        "open_loop": {
            "own_noise_vs_log_ade": agg(steps, "own_noise_vs_log"),
            "first_step_vs_rush_log_ade": float(np.linalg.norm(np.array(steps[0]["wp_crowd"][0]) - rush.plans[0], axis=-1).mean()),
            "all_steps": {k: agg(steps, k) for k in ["ade", "noise_ade", "p_person_clean", "p_person_crowd",
                                                     "clear1_gain", "clear5_gain", "hit1_clean", "hit1_crowd", "hit5_clean", "hit5_crowd"]},
            "person_on_path_steps": len(on),
            "person_on_path": {k: agg(on, k) for k in ["ade", "noise_ade", "p_person_crowd", "clear1_clean", "clear1_crowd",
                                                       "clear1_gain", "clear5_gain", "hit1_clean", "hit1_crowd"]},
        },
    }
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: summary[k] for k in ["closed_loop", "crowd_blind_contacts", "contacts_seen_before", "open_loop"]}, indent=1))


if __name__ == "__main__":
    main()

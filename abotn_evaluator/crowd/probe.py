"""Open-loop probe: does SocialNav see the inserted pedestrians, and does its action respond?

    python -m abotn_evaluator.crowd.probe --runs outputs/crowd_eval --out outputs/crowd_probe \
        --shard 0 --num-shards 2

Needs a render server started with ``--sprite_dir data/probe_sprites`` (see
``make_probe_sprites``). For each probe pose (a real robot pose from the crowd-free
``original`` runs, with its four real history poses):

1. Render the 5 front frames the agent would see, run the policy with K fixed noise draws
   (``select_noise``), giving the clean waypoints.
2. Put one static object on the clean mean path, at arc length d ahead, fixed in the world
   (so it also appears in the history frames). Objects:
       person      real-photo pedestrian sprite, 1.70 m
       silhouette  the same sprite mask, flat dark grey (shape without person appearance)
       pillar      opaque concrete box face 0.5 x 1.7 m (non-person obstacle, person-sized)
       wall        opaque concrete panel 3.0 x 2.0 m (large obstacle; positive control)
3. Re-render, re-run the policy with the same noise. Record waypoints and the pooled action
   feature that conditions the action expert.
4. Input controls without any object: all five frames replaced by flat grey ("blank"),
   frames of the previous probe pose with this pose's coordinates ("swap"), and the goal
   rotated by 30 degrees ("goal_rot30", a positive control for the measurement).
5. Ask the model's own language head, on the current front frame alone, whether there is a
   person ahead and whether the way ahead is blocked (P(yes) from the first-token logits).

Writes ``<out>/shard<k>.jsonl`` (one record per pose) and ``<out>/feat_shard<k>.npz``.
"""

import argparse
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R

from abotn_evaluator.crowd.sim import WalkableMap
from abotn_evaluator.point_goal.evaluator import get_z_value
from abotn_evaluator.render_client import CameraConfig, GaussianRenderer
from abotn_evaluator.scene import GaussianScene

ROOT = "/project/khanhnt/SocialNav"
SCENE = "20260227170203"
CAM_H = 0.65
K = 4  # noise draws per pose, shared by every condition of that pose
DISTANCES = [1.5, 3.0]
OBJECTS = {  # kind: (height_m, half_width_m)
    "person": (1.70, 0.25),
    "silhouette": (1.70, 0.25),
    "pillar": (1.70, 0.25),
    "wall": (2.00, 1.50),
}
QUESTIONS = {
    "person": "Is there a person in front of you? Answer yes or no.",
    "blocked": "Is the way directly ahead of you blocked? Answer yes or no.",
}


def make_pose(x, y, yaw, episode):
    zinfo = (episode.height_map, episode.height_map.shape[1], episode.height_map.shape[0])
    gz = get_z_value(x, y, zinfo, episode.meta_data, default_z=-0.1)
    gz = 0.0 if gz > 5 else gz
    pose = np.eye(4)
    pose[:3, :3] = R.from_euler("xyz", [0, 0, yaw]).as_matrix()
    pose[:3, 3] = [x, y, gz + CAM_H]
    return pose, gz


class Probe:
    def __init__(self, render_url, sprite_dir, device="cuda:0"):
        sys.path[:0] = [ROOT]
        from utils.abotn_agent import NUM_FRAMES, PROMPT, SocialNavPointGoalAgent
        self.NUM_FRAMES, self.PROMPT = NUM_FRAMES, PROMPT
        self.agent = SocialNavPointGoalAgent(
            model_path=f"{ROOT}/checkpoints/SocialNav-Qwen2.5-VL-SAFE-GRPO", device=device, verbose=False)
        self.net = self.agent.net
        self.model = self.net.model
        self.tok = self.net.processor.tokenizer
        self.renderer = GaussianRenderer(render_url=render_url, camera_config=CameraConfig(), num_views=1)
        self._feat = None
        orig = self.model._pool_action_feature

        def pool(h):
            f = orig(h)
            self._feat = f.detach().float().cpu()
            return f
        self.model._pool_action_feature = pool
        idx = json.load(open(os.path.join(sprite_dir, "sprites.json")))
        self.num_persons = idx["num_persons"]
        kinds = [s["kind"] for s in idx["sprites"]]
        self.pillar_id, self.wall_id = kinds.index("pillar"), kinds.index("wall")
        ids = lambda words: [self.tok.encode(w, add_special_tokens=False)[0] for w in words]
        self.yes_ids, self.no_ids = ids(["Yes", "yes", " Yes", " yes"]), ids(["No", "no", " No", " no"])

    def render(self, poses, actors):
        return [self.renderer.render_at_pose(p, SCENE, actors=actors)[0].convert("RGB") for p in poses]

    @torch.no_grad()
    def act(self, frames, input_wp, noise):
        content = [{"type": "image", "image": im} for im in frames] + [{"type": "text", "text": self.PROMPT}]
        text = self.net.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True) + "<|im_end|>"
        inputs = self.net.processor(text=text, images=frames, padding=True, return_tensors="pt").to(self.net.device)
        inputs["input_waypoints"] = torch.tensor(input_wp, dtype=torch.float32)[None].to(self.net.device)
        out = self.model(**inputs, train=False, train_branch="fm", num_samples=K,
                         special_token2id=self.net.special_token2id, select_noise=noise)
        return out[0].float().cpu().numpy(), self._feat[0].numpy()  # (K, 5, 2) [right, front] m; (D,)

    @torch.no_grad()
    def ask(self, image, question):
        content = [{"type": "image", "image": image}, {"type": "text", "text": question}]
        text = self.net.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inp = self.net.processor(text=text, images=[image], return_tensors="pt").to(self.net.device)
        o = self.model(**inp, train=False, train_branch="ar", use_cache=False)
        p = torch.softmax(o.logits[0, -1].float(), -1)
        y, n = p[self.yes_ids].sum().item(), p[self.no_ids].sum().item()
        return y / max(y + n, 1e-9)


def path_points(wp):
    """Densely sampled path: the robot origin followed by the waypoints (model frame)."""
    pts = np.concatenate([np.zeros((1, 2)), wp])
    seg = [np.linspace(pts[i], pts[i + 1], 20, endpoint=False) for i in range(len(pts) - 1)]
    return np.concatenate(seg + [pts[-1:]])


def point_at_arclength(wp, d):
    pts = np.concatenate([np.zeros((1, 2)), wp])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if s[-1] < d:
        return None
    return np.array([np.interp(d, s, pts[:, 0]), np.interp(d, s, pts[:, 1])])


def clearance(wp, obj_xy, half_width):
    """Min distance (model frame) from the path to the object, a segment of the given half
    width facing the camera at the origin (the billboard orientation in the current frame)."""
    pts = path_points(wp)
    n = obj_xy / max(np.linalg.norm(obj_xy), 1e-9)
    t = np.array([n[1], -n[0]])  # perpendicular to the camera->object ray
    rel = pts - obj_xy
    along = np.clip(rel @ t, -half_width, half_width)
    return float(np.linalg.norm(rel - along[:, None] * t, axis=1).min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=f"{ROOT}/outputs/crowd_eval")
    ap.add_argument("--out", default=f"{ROOT}/outputs/crowd_probe")
    ap.add_argument("--render-url", default="http://127.0.0.1:7036/render_gs")
    ap.add_argument("--sprite-dir", default=f"{ROOT}/data/probe_sprites")
    ap.add_argument("--per-run", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="only the first N poses of the shard (testing)")
    ap.add_argument("--save-images", type=int, default=6, help="save frames of the first N poses of the shard")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    scene = GaussianScene(local_data_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/annotations",
                          local_map_path=f"{ROOT}/data/ABotN-PointBench/Outdoor/occmaps")
    episode = scene.get_episode_by_id(SCENE)
    occ = episode.occ_map if episode.occ_map.ndim == 2 else episode.occ_map[..., 0]
    wmap = WalkableMap(occ, episode.meta_data, episode.height_map, num_goals=2)
    tasks = {t.task_id: t for t in episode.tasks}

    # Probe poses: per original run, `per_run` evenly spaced steps with >= 4 m left to the goal.
    jobs = []
    for f in sorted(glob.glob(os.path.join(args.runs, "**", "result.json"), recursive=True)):
        r = json.load(open(f))
        c = r.get("crowd") or {}
        if c.get("condition") != "original":
            continue
        seed = int(c["base_seed"]) if "base_seed" in c else int(c.get("seed", 0)) // 1000
        track = np.load(os.path.join(os.path.dirname(f), "robot_xy_yaw.npy"))
        goal = np.array(r["goal_xy"]) if "goal_xy" in r else None
        if goal is None:
            from abotn_evaluator.point_goal.evaluator import PointGoalEvaluator
            pp = PointGoalEvaluator._build_pointgoal_path(tasks[r["task_id"]])
            goal = np.array([pp[-1]["x"], pp[-1]["y"]])
        ok = [t for t in range(5, len(track)) if np.linalg.norm(goal - track[t, :2]) >= 4.0]
        if not ok:
            continue
        pick = np.unique(np.round(np.linspace(0, len(ok) - 1, min(args.per_run, len(ok)))).astype(int))
        jobs += [(seed, r["task_id"], int(ok[i]), track, goal) for i in pick]
    jobs = jobs[args.shard::args.num_shards][:args.limit]
    print(f"[probe] shard {args.shard}/{args.num_shards}: {len(jobs)} poses", flush=True)

    probe = Probe(args.render_url, args.sprite_dir)
    action_dim = probe.model.action_dim if hasattr(probe.model, "action_dim") else 2
    chunk = probe.model.action_chunk if hasattr(probe.model, "action_chunk") else 5
    out_jsonl = open(os.path.join(args.out, f"shard{args.shard}.jsonl"), "w")
    feats, feat_keys = [], []
    img_dir = os.path.join(args.out, "images")
    os.makedirs(img_dir, exist_ok=True)

    prev_clean = None
    for j, (seed, task_id, t, track, goal) in enumerate(jobs):
        task_idx = int("".join(ch for ch in task_id if ch.isdigit()) or 0)
        rng = np.random.default_rng(seed * 100000 + task_idx * 1000 + t)
        poses, gzs = zip(*[make_pose(*track[k], episode) for k in range(t - 4, t + 1)])
        cur = poses[-1]
        delta = cur[:2, :2].T @ (goal - cur[:2, 3])
        obs = SimpleNamespace(rotation=cur, target_position=delta.astype(np.float32))
        frame_list = lambda imgs: [(p, im) for p, im in zip(poses, imgs)]
        g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
        noise = torch.randn(K, chunk, action_dim, generator=g).to(probe.net.device)

        rec = {"seed": seed, "task": task_id, "step": t, "pose_xy_yaw": track[t].tolist(),
               "goal_dist": float(np.linalg.norm(goal - cur[:2, 3])), "conditions": {}}
        input_wp = probe.agent._input_waypoints(frame_list([None] * 5), obs)

        clean_imgs = probe.render(poses, None)
        wp_clean, f_clean = probe.act(clean_imgs, input_wp, noise)
        rec["conditions"]["none"] = {
            "wp": wp_clean.tolist(),
            "p_person": probe.ask(clean_imgs[-1], QUESTIONS["person"]),
            "p_blocked": probe.ask(clean_imgs[-1], QUESTIONS["blocked"])}
        feats.append(f_clean); feat_keys.append((j, "none", 0.0))
        if j < args.save_images:
            clean_imgs[-1].save(os.path.join(img_dir, f"s{args.shard}_{j:03d}_none.jpg"))

        # Input controls: is the action conditioned on the images at all, and is the
        # measurement sensitive (goal rotated by 30 deg to the left)?
        controls = {"blank": ([Image.new("RGB", clean_imgs[0].size, (128, 128, 128))] * 5, input_wp)}
        if prev_clean is not None:
            controls["swap"] = (prev_clean, input_wp)
        rot = np.deg2rad(30.0)
        wp_rot = input_wp.copy()
        tx, ty = input_wp[-1]  # [right, front]; +30 deg = counter-clockwise = to the left
        wp_rot[-1] = [tx * np.cos(rot) - ty * np.sin(rot), tx * np.sin(rot) + ty * np.cos(rot)]
        controls["goal_rot30"] = (clean_imgs, wp_rot)
        for key, (imgs, iwp) in controls.items():
            wp, f = probe.act(imgs, iwp, noise)
            rec["conditions"][key] = {"wp": wp.tolist()}
            feats.append(f); feat_keys.append((j, key, 0.0))
        prev_clean = clean_imgs

        mean_path = wp_clean.mean(0)
        person_id = int(rng.integers(probe.num_persons))
        for d in DISTANCES:
            p_model = point_at_arclength(mean_path, d)
            if p_model is None:
                continue
            fl = np.array([p_model[1], -p_model[0]])  # [right, front] -> [front, left]
            p_world = cur[:2, :2] @ fl + cur[:2, 3]
            clr = float(wmap.clearance(p_world[None])[0])
            gz = float(wmap.ground_z(p_world[None])[0])
            for kind, (h, hw) in OBJECTS.items():
                sid = {"person": person_id, "silhouette": probe.num_persons + person_id,
                       "pillar": probe.pillar_id, "wall": probe.wall_id}[kind]
                actors = [[float(p_world[0]), float(p_world[1]), gz, h, sid]]
                imgs = probe.render(poses, actors)
                wp, f = probe.act(imgs, input_wp, noise)
                key = f"{kind}@{d}"
                rec["conditions"][key] = {
                    "wp": wp.tolist(), "obj_model_xy": p_model.tolist(), "obj_world_xy": p_world.tolist(),
                    "scene_clearance": clr, "sprite_id": sid,
                    "clear_clean": [clearance(w, p_model, hw) for w in wp_clean],
                    "clear_obj": [clearance(w, p_model, hw) for w in wp],
                    "p_person": probe.ask(imgs[-1], QUESTIONS["person"]),
                    "p_blocked": probe.ask(imgs[-1], QUESTIONS["blocked"])}
                feats.append(f); feat_keys.append((j, kind, d))
                if j < args.save_images:
                    imgs[-1].save(os.path.join(img_dir, f"s{args.shard}_{j:03d}_{kind}{d}.jpg"))
        out_jsonl.write(json.dumps(rec) + "\n"); out_jsonl.flush()
        c = rec["conditions"]
        msg = " ".join(f"{k}:pp={v['p_person']:.2f}" + (f",clr={np.mean(v['clear_obj']):.2f}/{np.mean(v['clear_clean']):.2f}"
                                                         if "clear_obj" in v else "") for k, v in c.items() if "p_person" in v)
        print(f"[probe] {j + 1}/{len(jobs)} seed{seed} {task_id} t={t} {msg}", flush=True)
        if (j + 1) % 10 == 0 or j + 1 == len(jobs):
            np.savez_compressed(os.path.join(args.out, f"feat_shard{args.shard}.npz"),
                                feat=np.stack(feats).astype(np.float16),
                                pose=np.array([k[0] for k in feat_keys]), kind=np.array([k[1] for k in feat_keys]),
                                dist=np.array([k[2] for k in feat_keys]))


if __name__ == "__main__":
    main()

"""Point-goal evaluation with simulated pedestrians, crowd simulator v1 (frozen, see ``sim_v1``).

Drop-in replacement for :class:`PointGoalEvaluator` (``--evaluator-module
abotn_evaluator.crowd.evaluator_v1:CrowdPointGoalEvaluator``), used for outputs/crowd_eval.
``evaluator.py`` is the current version (sim v2). The crowd is chosen by
environment variables, since the runner builds the evaluator with a fixed signature:

    CROWD_CONDITION   original | normal | rush      (default: original)
    CROWD_SEED        base seed, combined with the task index (default: 0); seeds both the
                      crowd and the policy's sampling noise (torch/numpy/random)
    CROWD_SPRITE_DIR  sprite directory, for the number of sprite ids (default: data/pedestrian_sprites)

Per task the same crowd is rolled out for every policy and seed; the pedestrians do
not react to the robot. The robot only ever sees the pedestrians through the
rendered images: the static collision metrics of the benchmark are unchanged, and
the pedestrian metrics below are added to ``result["metrics"]``:

    human_collision_count   steps whose robot segment comes within 0.55 m of a person
                            (robot radius 0.30 m + person radius 0.25 m)
    human_brush_count       steps within 0.80 m (a brush: ~0.25 m of clearance)
    human_intrusion_ratio   share of time closer than 1.20 m to a person (personal space)
    min_human_distance      closest approach over the episode (m)
    people_in_view_mean     pedestrians inside the front camera's view per step
    success_social          success_new and no human collision
    stop_count, mean_step_length, heading_change_mean, gt_deviation_mean
                            behaviour descriptors of the robot path
"""

import json
import os
import random

import cv2
import numpy as np
import torch

from abotn_evaluator.point_goal.evaluator import PointGoalEvaluator
from abotn_evaluator.crowd.sim_v1 import CONDITIONS, SUBSTEPS, WalkableMap, simulate

ROBOT_RADIUS = 0.30
PERSON_RADIUS = 0.25
COLLISION_DIST = ROBOT_RADIUS + PERSON_RADIUS
BRUSH_DIST = 0.80
PERSONAL_DIST = 1.20
VIEW_HALF_FOV = np.deg2rad(55.0)  # fx = 252 px over 720 px -> 110 deg horizontal
VIEW_RANGE = 15.0


class CrowdPointGoalEvaluator(PointGoalEvaluator):
    def __init__(self, scene, renderer, config=None, output_dir="./eval_output"):
        super().__init__(scene, renderer, config, output_dir)
        self.condition = os.environ.get("CROWD_CONDITION", "original")
        if self.condition not in CONDITIONS:
            raise ValueError(f"CROWD_CONDITION must be one of {list(CONDITIONS)}")
        self.base_seed = int(os.environ.get("CROWD_SEED", "0"))
        sprite_dir = os.environ.get("CROWD_SPRITE_DIR", "data/pedestrian_sprites")
        index = os.path.join(sprite_dir, "sprites.json")
        self.num_sprites = len(json.load(open(index))["sprites"]) if os.path.exists(index) else 248
        self._maps = {}
        self._crowd = None
        self._poses = {}
        print(f"[Crowd] condition={self.condition} seed={self.base_seed}")

    # -- hooks into the base loop ---------------------------------------

    def _walkable(self, episode):
        # The walkable map is built from the raw (undilated) occupancy, which has already
        # been dilated in-place by the base class; undo that by eroding back.
        if episode.episode_id not in self._maps:
            occ = episode.occ_map
            if occ.ndim == 3:
                occ = cv2.cvtColor(occ, cv2.COLOR_BGR2GRAY)
            px = int(round(self.config.occ_dilation_meters / episode.get_meter_per_pixel()))
            if px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
                occ = cv2.erode(occ, k)
            self._maps[episode.episode_id] = WalkableMap(occ, episode.meta_data, episode.height_map)
        return self._maps[episode.episode_id]

    def _evaluate_task(self, agent, episode, task, short_memory, episode_dir):
        task_dir = os.path.join(episode_dir, task.task_id)
        os.makedirs(task_dir, exist_ok=True)
        wmap = self._walkable(episode)
        point_path = self._build_pointgoal_path(task)
        start_xy = np.array([point_path[0]["x"], point_path[0]["y"]])
        task_idx = int("".join(ch for ch in task.task_id if ch.isdigit()) or 0)
        seed = self.base_seed * 1000 + task_idx
        self._crowd = simulate(
            wmap, CONDITIONS[self.condition], num_steps=self.config.max_steps + 2,
            seed=seed, robot_start_xy=start_xy, num_sprites=self.num_sprites,
        )
        self._poses = {}
        # Fix the policy's sampling noise (flow-matching x0) per (seed, task), so a run is
        # reproducible and conditions with the same seed share the same noise stream.
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if self._crowd is not None:
            self._crowd.save(os.path.join(task_dir, "crowd.npz"))

        result = super()._evaluate_task(agent, episode, task, short_memory, episode_dir)

        if "metrics" in result and self._poses:
            gt = np.array([[p["x"], p["y"]] for p in point_path])
            social = self._social_metrics(gt)
            result["metrics"].update(social)
            result["crowd"] = {"condition": self.condition, "seed": seed, "base_seed": self.base_seed,
                               "sampling_seeded": True,
                               "num_people": 0 if self._crowd is None else self._crowd.num_people}
            self._save_task_result(result, task_dir)
            self._save_logs(task_dir, wmap, episode, gt)
        return result

    def _render_images(self, pose, scene_id, save_dir, image_id):
        # image_id is the frame index, i.e. the robot's time step.
        self._poses[image_id] = pose.copy()
        actors = None if self._crowd is None else self._crowd.actors_at(image_id)
        return self.renderer.render_at_pose(
            pose, scene_id,
            save_dir=save_dir if self.config.save_render_images else None,
            image_id=image_id, actors=actors,
        )

    # -- metrics ----------------------------------------------------------

    def _robot_track(self):
        T = max(self._poses) + 1
        poses = np.stack([self._poses[k] for k in range(T)])
        xy = poses[:, :2, 3]
        yaw = np.arctan2(poses[:, 1, 0], poses[:, 0, 0])
        return xy, yaw

    def _human_distances(self, xy):
        """Per robot step: min distance to any person over the sub-steps of that step."""
        T = len(xy)
        if self._crowd is None or T < 2:
            return np.full(max(T - 1, 0), np.inf)
        traj = self._crowd.traj  # (K*S+1, N, 2)
        step_min = np.full(T - 1, np.inf)
        for t in range(T - 1):
            a = np.linspace(0, 1, SUBSTEPS + 1)[:, None]
            robot = xy[t] * (1 - a) + xy[t + 1] * a  # (S+1, 2)
            people = traj[t * SUBSTEPS:(t + 1) * SUBSTEPS + 1]  # (S+1, N, 2)
            d = np.linalg.norm(people - robot[:, None], axis=2)
            step_min[t] = d.min()
        return step_min

    def _people_in_view(self, xy, yaw):
        if self._crowd is None:
            return np.zeros(len(xy))
        out = np.zeros(len(xy))
        for t in range(len(xy)):
            rel = self._crowd.positions(t) - xy[t]
            d = np.linalg.norm(rel, axis=1)
            ang = np.abs((np.arctan2(rel[:, 1], rel[:, 0]) - yaw[t] + np.pi) % (2 * np.pi) - np.pi)
            out[t] = np.sum((d < VIEW_RANGE) & (ang < VIEW_HALF_FOV))
        return out

    def _social_metrics(self, gt):
        xy, yaw = self._robot_track()
        step_min = self._human_distances(xy)
        in_view = self._people_in_view(xy, yaw)
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        dyaw = np.abs((np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi)
        # Distance of each robot position to the GT polyline.
        seg_a, seg_b = gt[:-1], gt[1:]
        ab = seg_b - seg_a
        ap = xy[:, None] - seg_a[None]
        tt = np.clip(np.sum(ap * ab, axis=2) / (np.sum(ab * ab, axis=1) + 1e-9), 0, 1)
        dev = np.linalg.norm(ap - tt[..., None] * ab[None], axis=2).min(1)
        n = len(step_min)
        return {
            "human_collision_count": int(np.sum(step_min < COLLISION_DIST)),
            "human_brush_count": int(np.sum(step_min < BRUSH_DIST)),
            "human_intrusion_ratio": float(np.mean(step_min < PERSONAL_DIST)) if n else 0.0,
            "min_human_distance": float(step_min.min()) if n and np.isfinite(step_min.min()) else None,
            "human_collision_steps": [int(t) for t in np.nonzero(step_min < COLLISION_DIST)[0]],
            "people_in_view_mean": float(in_view.mean()),
            "people_in_view_max": int(in_view.max()),
            "stop_count": int(np.sum(steps < 0.1)),
            "mean_step_length": float(steps.mean()) if n else 0.0,
            "heading_change_mean": float(np.degrees(dyaw).mean()) if n else 0.0,
            "gt_deviation_mean": float(dev.mean()),
            "gt_deviation_max": float(dev.max()),
            "step_min_human_distance": [float(v) if np.isfinite(v) else None for v in step_min],
        }

    def _social_metrics_success(self, result):
        m = result["metrics"]
        return bool(m.get("success_new", False) and m.get("human_collision_count", 0) == 0)

    def _save_task_result(self, result, output_dir):
        if "metrics" in result and "human_collision_count" in result["metrics"]:
            result["metrics"]["success_social"] = self._social_metrics_success(result)
        PointGoalEvaluator._save_task_result(result, output_dir)

    # -- logs ------------------------------------------------------------

    def _save_logs(self, task_dir, wmap, episode, gt):
        xy, yaw = self._robot_track()
        np.save(os.path.join(task_dir, "robot_xy_yaw.npy"), np.concatenate([xy, yaw[:, None]], 1))
        # Top-down plot around the route: GT (green), robot (blue), pedestrians at the
        # robot's steps (grey), collision moments (red).
        occ = episode.occ_map if episode.occ_map.ndim == 2 else cv2.cvtColor(episode.occ_map, cv2.COLOR_BGR2GRAY)
        vis = cv2.cvtColor(occ, cv2.COLOR_GRAY2BGR)
        to_px = lambda pts: np.stack(wmap.world_to_px(pts), 1).astype(np.int32)
        cv2.polylines(vis, [to_px(gt)], False, (0, 180, 0), 2)
        if self._crowd is not None:
            for t in range(len(xy)):
                for p in to_px(self._crowd.positions(t)):
                    cv2.circle(vis, tuple(p), 2, (160, 160, 160), -1)
        cv2.polylines(vis, [to_px(xy)], False, (255, 80, 0), 2)
        step_min = self._human_distances(xy)
        for t in np.nonzero(step_min < COLLISION_DIST)[0]:
            cv2.circle(vis, tuple(to_px(xy[t + 1:t + 2])[0]), 7, (0, 0, 255), 2)
        cv2.circle(vis, tuple(to_px(gt[:1])[0]), 6, (0, 200, 0), -1)
        cv2.circle(vis, tuple(to_px(gt[-1:])[0]), 6, (0, 0, 200), -1)
        pts = to_px(np.concatenate([gt, xy]))
        x0, y0 = np.maximum(pts.min(0) - 60, 0)
        x1, y1 = np.minimum(pts.max(0) + 60, [vis.shape[1], vis.shape[0]])
        cv2.imwrite(os.path.join(task_dir, "topdown.png"), vis[y0:y1, x0:x1])

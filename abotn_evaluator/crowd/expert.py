"""Crowd-aware expert for rush-hour point-goal demonstrations.

The expert gives the label a SocialNav policy is trained on at one robot step: five
waypoints, one per second, in the robot frame. It is a sampling-based receding-horizon
planner. A fixed library of ~30k candidate 5 s paths (a heading change at the start, two
turn rates, three speed levels) is scored in the world frame against

    progress     geodesic cost-to-go to the goal at every waypoint (Dijkstra on the raw
                 occupancy map at 0.25 m, edge cost growing within 1 m of obstacles, as for
                 the pedestrians of sim.py), later waypoints weighted more
    obstacles    hard: >= 0.35 m from raw obstacles (robot radius 0.30 m + 5 cm) all along
                 the path; soft: within 0.8 m
    people       hard: >= 0.65 m centre distance (robot 0.30 m + person 0.25 m + 10 cm)
                 over the first 2 s, against the predicted and the true future;
                 soft: an asymmetric personal space, longer in front of a walker than behind,
                 so the expert passes behind people crossing its path; discounted with time
    comfort      heading changes, speed changes, and the change from the previous plan
                 (no chattering between near-equal candidates)

Observability. A label is only learnable if it follows from what the policy gets: the last
five front frames and positions, and the goal. The expert therefore only reacts to people
seen in one of those five frames (inside the 110 deg field of view, closer than 15 m), and
predicts them at constant velocity from the last second, which the frames show. People
who were never in view, e.g. walking up from behind, do not exist for it. The pedestrians
do not react to the robot (as in the SocialNav training data and SocNav-Bench), so their
true future is known; it is used only for the hard 2 s safety check, of people in view.

Kinematics follow PointGoalEvaluator: the robot moves to the first waypoint and turns
along the segment to the second; a first waypoint at the robot's position (speed 0) is a
turn on the spot, which is how the expert turns more than 60 deg.
"""

import numpy as np
from scipy.sparse.csgraph import dijkstra

from abotn_evaluator.crowd.evaluator import COLLISION_DIST, VIEW_HALF_FOV, VIEW_RANGE
from abotn_evaluator.crowd.sim import SUBSTEPS, WalkableMap

HORIZON = 5  # waypoints, one per robot step (1 s)
HISTORY = 5  # frames the policy sees (4 past + current)
ROBOT_CLEARANCE = 0.35  # m to raw obstacles
SAFE_DIST = COLLISION_DIST + 0.10  # m, robot-person centre distance
HARD_SECONDS = 2.0
SPEEDS = (0.0, 0.25, 0.5, 0.75, 1.0)  # m/s; SocialNav moves ~0.9 m per 1 s step on the benchmark
ARRIVE_DIST = 0.5  # the benchmark's arrive_threshold

DEFAULT_WEIGHTS = {
    "progress": 1.0,
    "wall": 2.0,
    "people": 10.0,
    "turn": 0.3,
    "accel": 0.5,
    "consistency": 0.2,
}
PROGRESS_W = np.array([0.1, 0.1, 0.15, 0.25, 0.4])  # per waypoint
TURN_W = np.array([1.0, 0.5, 0.5, 0.5, 0.5])  # per segment
GAMMA = 0.8  # per second, discount of the people terms (prediction gets worse)
SIGMA_SIDE, SIGMA_BACK = 0.6, 0.5  # m, personal space
SIGMA_FRONT0, SIGMA_FRONT_V = 0.9, 0.5  # m, m per m/s of walking speed


# -- frames -----------------------------------------------------------------

def to_world(pts, x, y, yaw):
    """Model frame [right, front] -> world xy."""
    r, f = pts[..., 0], pts[..., 1]
    return np.stack([x + f * np.cos(yaw) + r * np.sin(yaw), y + f * np.sin(yaw) - r * np.cos(yaw)], -1)


def to_model(pts, x, y, yaw):
    """World xy -> model frame [right, front] of a robot at (x, y, yaw)."""
    d = np.asarray(pts) - [x, y]
    return np.stack([d[..., 0] * np.sin(yaw) - d[..., 1] * np.cos(yaw),
                     d[..., 0] * np.cos(yaw) + d[..., 1] * np.sin(yaw)], -1)


def in_view(people, x, y, yaw):
    """Inside the front camera's field of view and range (as the crowd evaluator counts it)."""
    b = to_model(people, x, y, yaw)
    return (np.abs(np.arctan2(b[..., 0], b[..., 1])) < VIEW_HALF_FOV) & (np.linalg.norm(b, axis=-1) < VIEW_RANGE)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def next_yaw(p1, p2, yaw):
    """Heading after moving to p1, as PointGoalEvaluator.get_pred_poses sets it."""
    d = np.asarray(p2) - np.asarray(p1)
    return float(np.arctan2(d[1], d[0])) if np.linalg.norm(d) > 1e-6 else yaw


# -- the robot's map ------------------------------------------------------------

class RobotMap(WalkableMap):
    """Clearance to the raw obstacles and geodesic cost-to-go, on cells >= 0.45 m from them."""

    def __init__(self, occ, meta, height_map=None):
        super().__init__(occ, meta, height_map, cell=0.25, clearance=0.45, num_goals=0)

    def dijkstra_from(self, xy, predecessors=False):
        node = int(self.node_of(np.asarray(xy, float)[None])[0])
        out = dijkstra(self.graph, directed=False, indices=node, return_predecessors=predecessors)
        if predecessors:
            return out[0] * self.cell, out[1], node
        return out * self.cell

    def field(self, node_dist):
        f = np.full(self.walk.shape, np.inf)
        f[self.walk] = node_dist  # node i is the i-th walkable cell in row-major order
        return f

    def cost_to_go(self, field, xy):
        """Cost-to-go at any point: min over the 3x3 surrounding cells of cell value + distance."""
        xy = np.asarray(xy, float)
        px, py = self.world_to_px(xy)
        gh, gw = self.walk.shape
        r0, c0 = np.floor(py / self.f).astype(int), np.floor(px / self.f).astype(int)
        best = np.full(r0.shape, np.inf)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r, c = np.clip(r0 + dr, 0, gh - 1), np.clip(c0 + dc, 0, gw - 1)
                centre = self.px_to_world((c + 0.5) * self.f, (r + 0.5) * self.f)
                best = np.minimum(best, field[r, c] + np.linalg.norm(xy - centre, axis=-1))
        return best

    def path_from(self, start_xy, goal_xy):
        """Cell path start -> goal (world xy), and its cost; None if unreachable."""
        dist, pred, goal_node = self.dijkstra_from(goal_xy, predecessors=True)
        node = int(self.node_of(np.asarray(start_xy, float)[None])[0])
        if not np.isfinite(dist[node]):
            return None, np.inf
        path = [node]
        while path[-1] != goal_node:
            path.append(int(pred[path[-1]]))
        return self.node_xy[path], float(dist[node])


# -- candidate library ----------------------------------------------------------------

def _library():
    """Relative segment headings (K, 5) and speeds (K, 5) of the candidate paths."""
    phi0 = np.radians(np.r_[0, 5, -5, 10, -10, 15, -15, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60,
                            75, -75, 90, -90, 120, -120, 150, -150, 180])
    omega = np.radians([-30, -15, 0, 15, 30])
    lv = len(SPEEDS)
    profiles = [(a, b, c) for a in range(lv) for b in range(lv) for c in range(lv)
                if abs(a - b) <= 2 and abs(b - c) <= 2]  # <= 0.5 m/s change per second
    heads, speeds = [], []
    for p in phi0:
        # Turning while moving is limited; beyond 60 deg the robot first turns on the spot.
        vmax = 1.0 if abs(p) <= np.radians(30) + 1e-6 else 0.5 if abs(p) <= np.radians(60) + 1e-6 else 0.0
        for wa in omega:
            for wb in omega:
                h = p + np.array([0, wa, 2 * wa, 2 * wa + wb, 2 * wa + 2 * wb])
                for a, b, c in profiles:
                    if SPEEDS[a] > vmax + 1e-6:
                        continue
                    heads.append(h)
                    speeds.append([SPEEDS[a], SPEEDS[b], SPEEDS[c], SPEEDS[c], SPEEDS[c]])
    return np.array(heads, np.float32), np.array(speeds, np.float32)


class Expert:
    def __init__(self, rmap, weights=None, chunk=4096):
        self.map = rmap
        self.w = dict(DEFAULT_WEIGHTS, **(weights or {}))
        self.heads, self.speeds = _library()
        self.chunk = chunk
        n = HORIZON * SUBSTEPS
        self.tau = (np.arange(1, n + 1) / SUBSTEPS).astype(np.float32)  # s
        self.hard = self.tau <= HARD_SECONDS + 1e-6
        self.disc = (GAMMA ** self.tau).astype(np.float32)

    @property
    def num_candidates(self):
        return len(self.heads)

    def _candidates(self, x, y, yaw, goal):
        h = yaw + self.heads
        step = self.speeds[..., None] * np.stack([np.cos(h), np.sin(h)], -1)
        wps = np.array([x, y], np.float32) + np.cumsum(step, axis=1)  # (K, 5, 2)
        d = float(np.hypot(goal[0] - x, goal[1] - y))
        if d < HORIZON * SPEEDS[-1] + 0.5:
            # Straight to the goal and stop there (the library rarely lands on it exactly).
            snap = []
            for v in SPEEDS[1:]:
                k = np.arange(1, HORIZON + 1)
                frac = np.minimum(k * v / max(d, 1e-6), 1.0)[:, None]
                snap.append(np.array([x, y]) + frac * (np.asarray(goal) - [x, y]))
            wps = np.concatenate([wps, np.array(snap, np.float32)])
        return wps

    def _dense(self, x, y, wps):
        """Positions at every sub-step (K, H*S, 2), constant speed within a segment."""
        prev = np.concatenate([np.broadcast_to(np.array([x, y], np.float32), (len(wps), 1, 2)), wps[:, :-1]], 1)
        a = (np.arange(1, SUBSTEPS + 1) / SUBSTEPS).astype(np.float32)[None, None, :, None]
        dense = prev[:, :, None] + a * (wps - prev)[:, :, None]
        return dense.reshape(len(wps), -1, 2)

    def _comfort(self, x, y, yaw, v0, wps, prev_plan):
        seg = np.diff(np.concatenate([np.broadcast_to(np.array([x, y], np.float32), (len(wps), 1, 2)), wps], 1), axis=1)
        v = np.linalg.norm(seg, axis=2)
        head = np.arctan2(seg[..., 1], seg[..., 0])
        turn = np.zeros(len(wps), np.float32)
        cur = np.full(len(wps), yaw, np.float32)
        for k in range(HORIZON):
            moving = v[:, k] > 1e-3
            dk = np.where(moving, wrap(head[:, k] - cur), 0.0)
            turn += TURN_W[k] * dk ** 2
            cur = np.where(moving, head[:, k], cur)
        vv = np.concatenate([np.full((len(wps), 1), v0, np.float32), v], 1)
        accel = np.sum(np.diff(vv[:, :4], axis=1) ** 2, axis=1)
        cost = self.w["turn"] * turn + self.w["accel"] * accel
        if prev_plan is not None:
            ref = np.concatenate([prev_plan[1:], prev_plan[-1:]])
            cost += self.w["consistency"] * np.mean(np.sum((wps[:, :4] - ref[:4]) ** 2, axis=2), axis=1)
        return cost

    def plan(self, x, y, yaw, v0, field, goal, people=None, prev_plan=None, people_weight=None):
        """Best 5-waypoint plan (world xy) from pose (x, y, yaw), moving at v0 m/s.

        people: None, or dict with ``pos`` (N, 2), ``vel`` (N, 2) of the people the policy has
        seen, and ``future`` (N, H*S, 2) their true positions at the sub-steps after now.
        people_weight: overrides the weight of the personal-space cost (not the hard distance).
        """
        wps = self._candidates(x, y, yaw, goal)
        dense = self._dense(x, y, wps)
        clear = self.map.clearance(dense.reshape(-1, 2)).reshape(dense.shape[:2])
        ok = clear.min(1) >= ROBOT_CLEARANCE
        c2g = self.map.cost_to_go(field, wps.reshape(-1, 2)).reshape(wps.shape[:2])
        c0 = float(self.map.cost_to_go(field, np.array([[x, y]]))[0])
        ok &= np.isfinite(c2g).all(1)
        info = {"num_static_ok": int(ok.sum()), "fallback": None}
        if not ok.any():
            info["fallback"] = "stay"
            return np.tile(np.array([x, y], np.float32), (HORIZON, 1)), info

        idx = np.nonzero(ok)[0]
        wps, dense, clear, c2g = wps[idx], dense[idx], clear[idx], c2g[idx]
        cost = self.w["progress"] * ((c2g - c0) @ PROGRESS_W)
        cost += self.w["wall"] * np.mean(np.clip(0.8 - clear, 0, None) ** 2, axis=1)
        cost += self._comfort(x, y, yaw, v0, wps, prev_plan)

        min_hard = np.full(len(idx), np.inf, np.float32)
        if people is not None and len(people["pos"]):
            pos = np.asarray(people["pos"], np.float32)
            vel = np.asarray(people["vel"], np.float32)
            pred = pos[:, None] + vel[:, None] * self.tau[None, :, None]  # (N, T, 2) constant velocity
            true = np.asarray(people["future"], np.float32)
            # Only people who can come near the robot within the horizon.
            reach = SPEEDS[-1] * self.tau + 1.5
            near = (np.linalg.norm(pred - [x, y], axis=2) < reach).any(1) | \
                   (np.linalg.norm(true - [x, y], axis=2) < reach).any(1)
            pred, true, vel = pred[near], true[near], vel[near]
            info["num_people_considered"] = int(near.sum())
            if len(pred):
                speed = np.linalg.norm(vel, axis=1)
                e = np.where(speed[:, None] > 0.2, vel / (speed[:, None] + 1e-9), 0.0).astype(np.float32)
                e_perp = np.stack([-e[:, 1], e[:, 0]], 1)
                s_front = np.where(speed > 0.2, SIGMA_FRONT0 + SIGMA_FRONT_V * speed, SIGMA_SIDE).astype(np.float32)
                pred_t, true_t = pred.transpose(1, 0, 2)[None], true.transpose(1, 0, 2)[None]  # (1, T, N, 2)
                ped = np.zeros(len(idx), np.float32)
                for s in range(0, len(idx), self.chunk):
                    r = dense[s:s + self.chunk, :, None]  # (k, T, 1, 2)
                    rel = r - pred_t  # (k, T, N, 2) robot relative to the person
                    d_pred = np.linalg.norm(rel, axis=3)
                    d_true = np.linalg.norm(r - true_t, axis=3)
                    hard = np.minimum(d_pred[:, self.hard], d_true[:, self.hard])
                    min_hard[s:s + self.chunk] = hard.min(axis=(1, 2))
                    a = np.sum(rel * e[None, None], axis=3)
                    b = np.sum(rel * e_perp[None, None], axis=3)
                    s_long = np.where(a > 0, s_front[None, None], SIGMA_BACK)
                    space = np.exp(-0.5 * ((a / s_long) ** 2 + (b / SIGMA_SIDE) ** 2))
                    ped[s:s + self.chunk] = np.einsum("ktn,t->k", space, self.disc) / len(self.tau)
                cost += (self.w["people"] if people_weight is None else people_weight) * ped

        safe = min_hard >= SAFE_DIST
        if safe.any():
            best = int(np.argmin(np.where(safe, cost, np.inf)))
        else:
            # Nothing keeps the distance: keep as much of it as possible.
            info["fallback"] = "closest_safe"
            best = int(np.argmin(cost + 100.0 * np.clip(SAFE_DIST - min_hard, 0, None)))
        info.update(cost=float(cost[best]), min_hard_dist=float(min_hard[best]), num_safe=int(safe.sum()),
                    clearance=float(clear[best].min()), progress=float(c0 - c2g[best, -1]))
        return wps[best].astype(np.float64), info


def people_state(traj, t, known):
    """Position, last-second velocity and true future of the people `known` at robot step t."""
    T = len(traj) - 1
    i = min(t * SUBSTEPS, T)
    pos = traj[i]
    j = max(i - SUBSTEPS, 0)
    vel = (traj[i] - traj[j]) / max((i - j) / SUBSTEPS, 1e-9) if i > j else (traj[min(i + SUBSTEPS, T)] - traj[i])
    fut_idx = np.clip(i + np.arange(1, HORIZON * SUBSTEPS + 1), 0, T)
    future = np.transpose(traj[fut_idx], (1, 0, 2))
    return {"pos": pos[known], "vel": vel[known], "future": future[known]}

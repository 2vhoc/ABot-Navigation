"""Pedestrian crowds on an ABotN occupancy map.

Pedestrians do not react to the robot (as in the SocNav-Bench protocol of the
SocialNav paper, App. A.4.2), so a crowd is a function of (scene, condition, seed)
only. It is rolled out once per episode and every policy faces exactly the same
people.

Each pedestrian walks to a goal by descending the geodesic distance field of the
walkable area (Dijkstra on a 0.25 m grid whose cost grows near walls), keeps a
personal lateral lane offset from that path, and avoids other pedestrians with an
anisotropic social force whose strength at contact, A = V0 / sigma = 7 m/s^2,
follows Helbing & Molnar (1995) (V0 = 2.1 m^2/s^2, sigma = 0.3 m). Bodies are
hard discs: overlapping pairs are pushed apart and their approaching normal
velocity is removed (an inelastic, position-based stand-in for the body and
friction forces of Helbing et al. 2000, which are too stiff for this time step).
Walls are a hard constraint. The occupancy map must be the raw one, not the
robot's map with dilated free space, or thin obstacles disappear.

Desired speeds follow Weidmann (1993) / Helbing et al. (2000): 1.34 +- 0.26 m/s.

Conditions:
    original  no pedestrians (the benchmark as released).
    normal    sparse, independent walkers, about the paper's density of
              <= 6 people per 100 m of path.
    rush      commuter flows in both directions along the main axis of the map,
              groups of 2-3, 0.15 people/m^2 (6.7 m^2 per person: HCM 2010
              walkway level of service A, > 5.6 m^2/p, i.e. a busy but freely
              flowing pedestrian street, not a congested station at peak hour).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.ndimage import distance_transform_edt


@dataclass
class CrowdConfig:
    density: float  # pedestrians per m^2 of walkable area
    speed_mean: float  # m/s
    speed_std: float
    commuter_frac: float  # share walking end to end along the main axis
    group_frac: float  # share walking in groups of 2-3


CONDITIONS = {
    "original": None,
    "normal": CrowdConfig(density=0.012, speed_mean=1.34, speed_std=0.26, commuter_frac=0.0, group_frac=0.0),
    "rush": CrowdConfig(density=0.15, speed_mean=1.34, speed_std=0.26, commuter_frac=0.75, group_frac=0.3),
}
SIM_VERSION = 2  # 1: closed occupancy map, A = 2 m/s^2, no contact; 2: raw map, A = 7 m/s^2, hard bodies

PERSON_RADIUS = 0.25
SUBSTEPS = 4  # per robot step
MICROSTEPS = 5  # integration steps per sub-step (dt = 0.05 s)
B_WALL = 0.2  # m, range of the wall repulsion
A_NEAR, B_NEAR = 25.0, 0.08  # Helbing et al. (2000): 2000 N / 80 kg, 0.08 m
STEP_SECONDS = 1.0  # one robot step (~0.9 m at ~1 m/s, the 1 Hz waypoint spacing SocialNav was trained on)

_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class WalkableMap:
    """Walkable area of one scene: fine clearance map, coarse graph and distance fields."""

    def __init__(self, occ, meta, height_map=None, cell=0.25, clearance=0.35, num_goals=40, seed=0):
        self.meta = meta
        self.height_map = height_map
        H, W = occ.shape[:2]
        self.mpp_x = meta["COORDINATE_RANGE_X"] / meta["IMAGE_WIDTH"]
        self.mpp_y = meta["COORDINATE_RANGE_Y"] / meta["IMAGE_HEIGHT"]
        self.sx = 1.0 if meta["TOP_RIGHT_X"] - meta["TOP_LEFT_X"] >= 0 else -1.0
        self.sy = 1.0 if meta["BOTTOM_LEFT_Y"] - meta["TOP_LEFT_Y"] >= 0 else -1.0
        self.shape = (H, W)

        free = (occ >= 128).astype(np.uint8)
        self.clear_px = cv2.distanceTransform(free, cv2.DIST_L2, 5) * self.mpp_x  # metres to the nearest obstacle
        self._away_px = None

        # Coarse grid, sampled at cell centres.
        self.cell = cell
        self.f = cell / self.mpp_x
        gh, gw = int(H // self.f), int(W // self.f)
        rows = ((np.arange(gh) + 0.5) * self.f).astype(int)
        cols = ((np.arange(gw) + 0.5) * self.f).astype(int)
        clear = self.clear_px[rows][:, cols]
        walk = clear >= clearance

        # Keep the largest connected walkable component.
        idx = -np.ones(walk.shape, int)
        idx[walk] = np.arange(walk.sum())
        graph = self._graph(walk, idx, clear)
        _, labels = connected_components(graph, directed=False)
        main = np.bincount(labels).argmax()
        walk[walk] = labels == main
        idx[:] = -1
        idx[walk] = np.arange(walk.sum())
        self.graph = self._graph(walk, idx, clear)
        self.walk, self.idx = walk, idx
        self.node_rc = np.argwhere(walk)
        self.node_xy = self.rc_to_world(self.node_rc)
        self.area = walk.sum() * cell * cell

        # Nearest walkable node for every coarse cell (for people pushed off the graph).
        _, (nr, nc) = distance_transform_edt(~walk, return_indices=True)
        self.nearest_node = idx[nr, nc]

        # Neighbour table, for steepest descent on the distance fields.
        n = len(self.node_rc)
        self.nbrs = -np.ones((n, 8), int)
        for k, (dr, dc) in enumerate(_NEIGHBOURS):
            r, c = self.node_rc[:, 0] + dr, self.node_rc[:, 1] + dc
            ok = (r >= 0) & (r < gh) & (c >= 0) & (c < gw)
            self.nbrs[ok, k] = idx[r[ok], c[ok]]

        if num_goals:  # pedestrian destinations (the robot's map needs none)
            self._goals(num_goals, seed)

    @staticmethod
    def _graph(walk, idx, clear):
        cost = 1.0 + 2.0 * np.clip(1.0 - clear, 0.0, None)  # prefer staying > 1 m from walls
        gh, gw = walk.shape
        src, dst, w = [], [], []
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            a = walk[max(0, -dr):gh - max(0, dr), max(0, -dc):gw - max(0, dc)]
            b = walk[max(0, dr):, max(0, dc):][: a.shape[0], : a.shape[1]] if dc >= 0 else walk[dr:, :gw + dc][: a.shape[0]]
            ra, ca = np.nonzero(a & b)
            ra, ca = ra + max(0, -dr), ca + max(0, -dc)
            rb, cb = ra + dr, ca + dc
            length = np.hypot(dr, dc)
            src.append(idx[ra, ca])
            dst.append(idx[rb, cb])
            w.append(length * 0.5 * (cost[ra, ca] + cost[rb, cb]))
        n = int(walk.sum())
        src, dst, w = np.concatenate(src), np.concatenate(dst), np.concatenate(w)
        return csr_matrix((w, (src, dst)), shape=(n, n))

    def _goals(self, num_goals, seed):
        rng = np.random.RandomState(seed)
        xy = self.node_xy
        # Portals: the two ends of the main (first principal) axis of the walkable area.
        centred = xy - xy.mean(0)
        axis = np.linalg.svd(centred, full_matrices=False)[2][0]
        s = centred @ axis
        portal_a = np.nonzero(s <= np.quantile(s, 0.04))[0]
        portal_b = np.nonzero(s >= np.quantile(s, 0.96))[0]
        goals = list(_farthest_points(xy, num_goals, rng))
        self.portal_goals = []
        for portal in (portal_a, portal_b):
            pick = portal[_farthest_points(xy[portal], 4, rng)]
            self.portal_goals.append(list(range(len(goals), len(goals) + len(pick))))
            goals.extend(pick)
        self.goal_nodes = np.array(goals)
        dist = dijkstra(self.graph, directed=False, indices=self.goal_nodes)
        self.goal_dist = dist * self.cell
        # Next hop toward each goal: the neighbour with the smallest distance.
        nb = np.where(self.nbrs >= 0, self.nbrs, np.arange(len(xy))[:, None])
        cand = np.concatenate([np.arange(len(xy))[:, None], nb], axis=1)  # staying put is allowed at the goal
        self.next_hop = cand[np.arange(len(xy))[None, :], np.argmin(dist[:, cand], axis=2)]

    @property
    def away_px(self):
        """d clearance / d world xy (computed on first use: 2 float maps of the full image)."""
        if self._away_px is None:
            gy, gx = np.gradient(cv2.GaussianBlur(self.clear_px, (0, 0), 2))
            self._away_px = np.stack([gx * self.sx / self.mpp_x, gy * self.sy / self.mpp_y], -1)
        return self._away_px

    # --- coordinates -----------------------------------------------------

    def world_to_px(self, xy):
        xy = np.asarray(xy, float)
        px = self.sx * (xy[..., 0] - self.meta["TOP_LEFT_X"]) / self.mpp_x
        py = self.sy * (xy[..., 1] - self.meta["TOP_LEFT_Y"]) / self.mpp_y
        return px, py

    def px_to_world(self, px, py):
        x = self.meta["TOP_LEFT_X"] + self.sx * px * self.mpp_x
        y = self.meta["TOP_LEFT_Y"] + self.sy * py * self.mpp_y
        return np.stack([x, y], -1)

    def rc_to_world(self, rc):
        return self.px_to_world((rc[:, 1] + 0.5) * self.f, (rc[:, 0] + 0.5) * self.f)

    def node_of(self, xy):
        px, py = self.world_to_px(xy)
        r = np.clip((py / self.f).astype(int), 0, self.walk.shape[0] - 1)
        c = np.clip((px / self.f).astype(int), 0, self.walk.shape[1] - 1)
        return self.nearest_node[r, c]

    def clearance(self, xy):
        px, py = self.world_to_px(xy)
        H, W = self.shape
        inside = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        out = np.zeros(np.shape(px))
        out[inside] = self.clear_px[py[inside].astype(int), px[inside].astype(int)]
        return out

    def away(self, xy):
        """Unit vector pointing away from the nearest obstacle (zero far from obstacles)."""
        px, py = self.world_to_px(xy)
        H, W = self.shape
        g = self.away_px[np.clip(py.astype(int), 0, H - 1), np.clip(px.astype(int), 0, W - 1)]
        return g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9)

    def ground_z(self, xy):
        if self.height_map is None:
            return np.full(len(xy), -0.1)
        px, py = self.world_to_px(xy)
        H, W = self.height_map.shape[:2]
        z = self.height_map[np.clip(py.astype(int), 0, H - 1), np.clip(px.astype(int), 0, W - 1)].astype(float)
        return np.where(z > 5, 0.0, z)  # same fallback as the evaluator's _adjust_pose_z


def _farthest_points(xy, k, rng):
    k = min(k, len(xy))
    chosen = [rng.randint(len(xy))]
    d = np.linalg.norm(xy - xy[chosen[0]], axis=1)
    for _ in range(k - 1):
        chosen.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(xy - xy[chosen[-1]], axis=1))
    return np.array(chosen)


@dataclass
class CrowdRollout:
    traj: np.ndarray  # (num_steps * SUBSTEPS + 1, N, 2) world xy
    z: np.ndarray  # (num_steps + 1, N) ground height at each step
    height: np.ndarray  # (N,) body height, m
    sprite: np.ndarray  # (N,) sprite id
    group: np.ndarray  # (N,) group leader index, -1 for people walking alone

    @property
    def num_people(self):
        return self.traj.shape[1]

    def positions(self, step):
        return self.traj[min(step, self.z.shape[0] - 1) * SUBSTEPS]

    def actors_at(self, step):
        step = min(step, self.z.shape[0] - 1)
        xy = self.traj[step * SUBSTEPS]
        return [
            [float(x), float(y), float(z), float(h), int(s)]
            for (x, y), z, h, s in zip(xy, self.z[step], self.height, self.sprite)
        ]

    def save(self, path):
        np.savez_compressed(path, traj=self.traj, z=self.z, height=self.height, sprite=self.sprite, group=self.group)


def _resolve_contacts(pos, vel, wmap, iters=3):
    """Hard-disc bodies: push overlapping pairs apart (a person never into a wall) and
    remove the velocity with which touching pairs still approach each other."""
    n = len(pos)
    for _ in range(iters):
        diff = pos[:, None] - pos[None]
        d = np.linalg.norm(diff, axis=2) + np.eye(n) * 1e6
        overlap = np.clip(2 * PERSON_RADIUS - d, 0.0, None)
        if not overlap.any():
            break
        new = pos + 0.5 * np.sum(overlap[..., None] * diff / d[..., None], axis=1)
        ok = wmap.clearance(new) >= PERSON_RADIUS
        pos = np.where(ok[:, None], new, pos)
    diff = pos[:, None] - pos[None]
    d = np.linalg.norm(diff, axis=2) + np.eye(n) * 1e6
    nij = diff / d[..., None]  # from j to i
    vn = np.sum((vel[:, None] - vel[None]) * nij, axis=2)  # < 0: approaching
    touching = d < 2 * PERSON_RADIUS + 0.02
    vel = vel - 0.5 * np.sum((np.minimum(vn, 0.0) * touching)[..., None] * nij, axis=1)
    return pos, vel


def simulate(wmap, cfg, num_steps, seed, robot_start_xy, keep_out=2.5, num_sprites=10000):
    """Roll out a crowd for `num_steps` robot steps. Returns None for the empty condition."""
    if cfg is None:
        return None
    rng = np.random.RandomState(seed)
    n = max(1, int(round(cfg.density * wmap.area)))
    xy_nodes = wmap.node_xy
    goal_xy = xy_nodes[wmap.goal_nodes]

    # --- who walks how -------------------------------------------------
    leader = -np.ones(n, int)
    i = 0
    while i < n:
        if rng.rand() < cfg.group_frac and i + 1 < n:
            size = min(n - i, rng.choice([2, 3]))
            leader[i + 1:i + size] = i
            i += size
        else:
            i += 1
    commuter = rng.rand(n) < cfg.commuter_frac
    commuter[leader >= 0] = commuter[leader[leader >= 0]]
    speed = np.clip(rng.normal(cfg.speed_mean, cfg.speed_std, n), cfg.speed_mean - 2 * cfg.speed_std, cfg.speed_mean + 2 * cfg.speed_std)
    lane = np.clip(rng.normal(0.0, 0.8, n), -1.6, 1.6)
    side = np.where(rng.rand(n) < 0.5, -0.7, 0.7)
    for f in np.nonzero(leader >= 0)[0]:
        speed[f] = speed[leader[f]]
        lane[f] = lane[leader[f]] + side[f] * (1 + (f - leader[f] > 1))

    # --- where they start ----------------------------------------------
    candidates = np.nonzero(wmap.clearance(xy_nodes) >= 0.45)[0]
    candidates = candidates[np.linalg.norm(xy_nodes[candidates] - robot_start_xy, axis=1) > keep_out]
    pos = np.zeros((n, 2))
    placed = []
    for p in range(n):
        for _ in range(200):
            if leader[p] >= 0:
                q = pos[leader[p]] + rng.normal(0, 0.6, 2)
                if wmap.clearance(q[None])[0] < 0.35 or np.linalg.norm(q - robot_start_xy) <= keep_out:
                    continue
            else:
                q = xy_nodes[rng.choice(candidates)] + rng.uniform(-0.12, 0.12, 2)
            if all(np.linalg.norm(q - pos[o]) > 0.7 for o in placed):
                break
        pos[p] = q
        placed.append(p)

    # --- goals -----------------------------------------------------------
    direction = rng.randint(2, size=n)  # commuters: which portal they walk to

    def new_goal(p):
        if commuter[p]:
            return rng.choice(wmap.portal_goals[direction[p]])
        far = np.nonzero(np.linalg.norm(goal_xy - pos[p], axis=1) > 8.0)[0]
        return rng.choice(far) if len(far) else rng.randint(len(goal_xy))

    goal = np.array([new_goal(p) for p in range(n)])
    for f in np.nonzero(leader >= 0)[0]:
        goal[f], direction[f] = goal[leader[f]], direction[leader[f]]

    # --- roll out ----------------------------------------------------------
    dt = STEP_SECONDS / SUBSTEPS / MICROSTEPS
    tau, A, B, lam, lookahead = 0.5, 7.0, 0.3, 0.35, 6
    vel = np.zeros((n, 2))
    started = False
    traj = [pos.copy()]
    for _ in range(num_steps * SUBSTEPS):
        node = wmap.node_of(pos)
        # Arrival: commuters turn back to the other end, others pick a new goal.
        arrived = np.linalg.norm(pos - goal_xy[goal], axis=1) < 1.0
        for p in np.nonzero(arrived & (leader < 0))[0]:
            direction[p] = 1 - direction[p]
            goal[p] = new_goal(p)
        goal[leader >= 0] = goal[leader[leader >= 0]]

        # Target: the farthest of the next `lookahead` path nodes still in straight-line
        # reach (so nobody aims across the corner of an obstacle).
        ahead = wmap.next_hop[goal, node]
        target = xy_nodes[ahead]
        for _ in range(lookahead - 1):
            ahead = wmap.next_hop[goal, ahead]
            cand = xy_nodes[ahead]
            reach = np.ones(n, bool)
            for a in np.linspace(0.2, 1.0, 5):
                reach &= wmap.clearance(pos + a * (cand - pos)) >= PERSON_RADIUS + 0.05
            target = np.where(reach[:, None], cand, target)
        heading = target - pos
        heading /= np.linalg.norm(heading, axis=1, keepdims=True) + 1e-9
        left = np.stack([-heading[:, 1], heading[:, 0]], 1)
        # Lane offset, shrunk where the corridor is too narrow for it (rather than dropped,
        # which made the target jump sideways).
        shifted = target
        for scale in (0.0, 0.5, 1.0):
            trial = target + scale * lane[:, None] * left
            shifted = np.where((wmap.clearance(trial) >= 0.45)[:, None], trial, shifted)
        desired = shifted - pos
        desired /= np.linalg.norm(desired, axis=1, keepdims=True) + 1e-9
        if not started:  # people are already walking when the episode starts
            vel = speed[:, None] * desired
            started = True

        v_pref = speed.copy()
        f = leader >= 0
        if f.any():  # followers keep level with their leader
            lead_heading = vel[leader[f]] / (np.linalg.norm(vel[leader[f]], axis=1, keepdims=True) + 1e-9)
            along = np.sum((pos[f] - pos[leader[f]]) * lead_heading, axis=1)
            v_pref[f] = speed[f] * np.clip(1.0 - 0.5 * along, 0.7, 1.3)

        for _ in range(MICROSTEPS):
            # Social force between pedestrians.
            diff = pos[:, None] - pos[None]
            d = np.linalg.norm(diff, axis=2) + np.eye(n) * 1e6
            nij = diff / d[..., None]
            e = vel / (np.linalg.norm(vel, axis=1, keepdims=True) + 1e-9)
            cos = -np.sum(nij * e[:, None], axis=2)
            w = lam + (1 - lam) * (1 + cos) / 2
            mag = A * np.exp(-d / B) * w * (d < 3.0)  # -grad of V0 exp(-d / sigma), d centre distance
            mag += A_NEAR * np.exp((2 * PERSON_RADIUS - d) / B_NEAR)  # body-zone repulsion, isotropic
            force = np.sum(mag[..., None] * nij, axis=1)
            # Wall repulsion (Helbing et al. 2000 form, same strength as between people).
            away = wmap.away(pos)
            force += (A * np.exp((PERSON_RADIUS - wmap.clearance(pos)) / B_WALL))[:, None] * away

            vel = vel + dt * ((v_pref[:, None] * desired - vel) / tau + force)
            speed_now = np.linalg.norm(vel, axis=1, keepdims=True)
            vel *= np.minimum(1.0, 1.3 * speed[:, None] / (speed_now + 1e-9))

            new = pos + vel * dt
            blocked = wmap.clearance(new) < PERSON_RADIUS
            if blocked.any():  # slide along the wall (drop the velocity into it), else stop
                b = np.nonzero(blocked)[0]
                into = np.minimum(np.sum(vel[b] * away[b], axis=1), 0.0)
                vel[b] -= into[:, None] * away[b]
                trial = pos[b] + vel[b] * dt
                ok = wmap.clearance(trial) >= PERSON_RADIUS
                new[b[ok]] = trial[ok]
                new[b[~ok]] = pos[b[~ok]]
                vel[b[~ok]] = 0.0
            pos, vel = _resolve_contacts(new, vel, wmap)
        traj.append(pos.copy())

    traj = np.stack(traj)
    z = np.stack([wmap.ground_z(traj[k * SUBSTEPS]) for k in range(num_steps + 1)])
    height = np.clip(rng.normal(1.70, 0.08, n), 1.55, 1.90)
    sprite = rng.randint(num_sprites, size=n)
    return CrowdRollout(traj=traj, z=z, height=height, sprite=sprite, group=leader)

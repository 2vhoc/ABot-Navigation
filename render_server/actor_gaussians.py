"""Billboard pedestrians as Gaussians, merged into a scene for one render request.

Each sprite (an RGBA cut-out of a real pedestrian photo) is resampled to a grid of
`GRID_H` rows; every cell with enough alpha becomes one isotropic Gaussian with the
cell's colour and opacity. At render time each actor's grid is placed upright on
the ground at (x, y, z), scaled to the actor's height and turned about the vertical
axis to face the camera (a cylindrical billboard), so the depth sorting of the
rasteriser handles occlusion with the scene.

Actor format (one list per person): [x, y, z_ground, height_m, sprite_id].
"""

import json
import os

import cv2
import numpy as np
import torch

GRID_H = 160
MIN_ALPHA = 0.08
SH_C0 = 0.28209479177387814
# Do not draw a person whose centre is closer than this to the camera.
MIN_CAMERA_DIST = 0.3


class SpriteBank:
    def __init__(self, sprite_dir, device="cuda", grid_h=GRID_H):
        index = os.path.join(sprite_dir, "sprites.json")
        if os.path.exists(index):
            files = [s["file"] for s in json.load(open(index))["sprites"]]
        else:
            files = sorted(f for f in os.listdir(sprite_dir) if f.endswith(".png"))
        self.device = device
        self.grid_h = grid_h
        self.sprites = []
        for f in files:
            rgba = cv2.imread(os.path.join(sprite_dir, f), cv2.IMREAD_UNCHANGED)
            self.sprites.append(self._to_cells(rgba))
        print(f"[SpriteBank] {len(self.sprites)} sprites from {sprite_dir}")

    def _to_cells(self, rgba):
        h, w = rgba.shape[:2]
        gw = max(4, int(round(self.grid_h * w / h)))
        rgb = rgba[..., 2::-1].astype(np.float32) / 255.0  # BGR -> RGB
        a = rgba[..., 3:].astype(np.float32) / 255.0
        # Average premultiplied colour, so background pixels do not bleed into the edge.
        prem = cv2.resize(rgb * a, (gw, self.grid_h), interpolation=cv2.INTER_AREA)
        a = cv2.resize(a, (gw, self.grid_h), interpolation=cv2.INTER_AREA)
        rows, cols = np.nonzero(a > MIN_ALPHA)
        alpha = a[rows, cols]
        color = prem[rows, cols] / alpha[:, None]
        # Sprite-plane coordinates in units of the person's height: u to the right of
        # the body axis, v up from the feet.
        u = (cols + 0.5 - gw / 2.0) / self.grid_h
        v = (self.grid_h - rows - 0.5) / self.grid_h
        t = lambda x: torch.tensor(np.asarray(x, np.float32), device=self.device)
        return {"u": t(u), "v": t(v), "color": t(np.clip(color, 0, 1)), "alpha": t(np.clip(alpha, 0, 0.99))}

    def build(self, actors, cam_center, num_sh_coeffs):
        """Gaussians (xyz, features, opacity, scaling, rotation) for the actors seen from cam_center."""
        cam = cam_center.reshape(3).float().to(self.device)
        up = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        parts = []
        for x, y, z, height, sprite_id in actors:
            s = self.sprites[int(sprite_id) % len(self.sprites)]
            base = torch.tensor([x, y, z], dtype=torch.float32, device=self.device)
            to_cam = cam[:2] - base[:2]
            dist = torch.linalg.norm(to_cam)
            if dist < MIN_CAMERA_DIST:
                continue
            fwd = torch.cat([-to_cam / dist, torch.zeros(1, device=self.device)])  # camera -> actor
            right = torch.linalg.cross(fwd, up)
            xyz = base + float(height) * (s["u"][:, None] * right + s["v"][:, None] * up)
            parts.append((xyz, s["color"], s["alpha"], float(height) / self.grid_h))
        if not parts:
            return None

        xyz = torch.cat([p[0] for p in parts])
        color = torch.cat([p[1] for p in parts])
        opacity = torch.cat([p[2] for p in parts])[:, None]
        # Isotropic splats a little wider than half a cell, so neighbours overlap.
        scale = torch.cat([torch.full((len(p[0]),), 0.6 * p[3], device=self.device) for p in parts])
        features = torch.zeros((len(xyz), num_sh_coeffs, 3), device=self.device)
        features[:, 0] = (color - 0.5) / SH_C0
        rotation = torch.zeros((len(xyz), 4), device=self.device)
        rotation[:, 0] = 1.0
        return {"xyz": xyz, "features": features, "opacity": opacity, "scale": scale, "rotation": rotation}


class MergedGaussians:
    """The subset of the GaussianModel interface that `pgsr.render` uses (no app/ntc/c3d)."""

    def __init__(self, scene, extra):
        self.active_sh_degree = scene.active_sh_degree
        self.max_sh_degree = scene.max_sh_degree
        scene_scaling = scene.get_scaling
        scale = extra["scale"][:, None].expand(-1, scene_scaling.shape[1])
        self.get_xyz = torch.cat([scene.get_xyz, extra["xyz"]])
        self.get_features = torch.cat([scene.get_features, extra["features"]])
        self.get_opacity = torch.cat([scene.get_opacity, extra["opacity"]])
        self.get_scaling = torch.cat([scene_scaling, scale])
        self.get_rotation = torch.cat([scene.get_rotation, extra["rotation"]])


def with_actors(gaussians, actors, cam_center, bank):
    if not actors or bank is None:
        return gaussians
    extra = bank.build(actors, cam_center, num_sh_coeffs=(gaussians.max_sh_degree + 1) ** 2)
    if extra is None:
        return gaussians
    return MergedGaussians(gaussians, extra)

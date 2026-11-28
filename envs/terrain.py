"""Ground height query: flat floor (z = 0) plus one ramp box geom named 'ramp'.

All ramp parameters are read from the MuJoCo model; the XML is the single
source of truth.
"""
from __future__ import annotations

import mujoco
import numpy as np


class Terrain:
    def __init__(self, model, floor_name="floor", ramp_name="ramp"):
        floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor_name)
        if floor_id < 0:
            raise RuntimeError("The scene has no ground geom named %r" % floor_name)
        self.ramp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, ramp_name)

        # All geoms that count as ground. Contact detection uses this to decide
        # whether a foot is on the ground.
        self.ground_geom_ids = {int(floor_id)}

        if self.ramp_id < 0:
            # No ramp (e.g. the original scene.xml): fall back to flat ground
            self.slope_angle = 0.0
            self.tilt_quat = np.array([1.0, 0.0, 0.0, 0.0])
            return

        self.ground_geom_ids.add(int(self.ramp_id))
        self._cache(model)
        # Remember the boundary position (x of the ramp's starting edge); it stays fixed when the slope changes
        start = self.center + self.R @ np.array([-self.half[0], 0.0, self.half[2]])
        self.x0 = float(start[0])
        
    def _cache(self, model):
        """Read the ramp parameters from the model and cache them for height queries."""
        self.half = model.geom_size[self.ramp_id].copy()        # (half-length, half-width, half-thickness)
        self.center = model.geom_pos[self.ramp_id].copy()       # ramp box center (world frame)
        self.tilt_quat = model.geom_quat[self.ramp_id].copy()   # ramp rotation (quaternion, wxyz)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.tilt_quat)
        self.R = R.reshape(3, 3)                                # box local frame -> world frame
        self.normal = self.R[:, 2]                              # ramp surface normal (world frame)
        self.top_point = self.center + self.normal * self.half[2]
        self.slope_angle = float(np.arccos(np.clip(self.normal[2], -1.0, 1.0)))

    def set_slope(self, model, angle):
        """Set the ramp to `angle` (rad), keeping the boundary position and ramp size unchanged."""
        if self.ramp_id < 0:
            return
        L, h = self.half[0], self.half[2]
        model.geom_pos[self.ramp_id] = [
            self.x0 + L * np.cos(angle) + h * np.sin(angle),
            self.center[1],
            L * np.sin(angle) - h * np.cos(angle),
        ]
        model.geom_quat[self.ramp_id] = [np.cos(-angle / 2), 0.0, np.sin(-angle / 2), 0.0]
        self._cache(model)
        
    def normal_at(self, x, y):
        """Unit ground normal (world frame) at world position (x, y). (0, 0, 1) on flat ground."""
        if self.ramp_id >= 0 and self.height(x, y) > 0.0:
            return self.normal.copy()          # on the ramp: use the ramp normal
        return np.array([0.0, 0.0, 1.0])       # on flat ground

    def height(self, x, y):
        """Ground height (m) at world position (x, y)."""
        if self.ramp_id < 0:
            return 0.0
        n, p0 = self.normal, self.top_point
        # Plane of the ramp surface: n . (p - p0) = 0, solved for z
        z = p0[2] - (n[0] * (x - p0[0]) + n[1] * (y - p0[1])) / n[2]
        # Check whether (x, y) lies within the ramp footprint (compared in the box local frame)
        local = self.R.T @ (np.array([x, y, z]) - self.center)
        if abs(local[0]) <= self.half[0] and abs(local[1]) <= self.half[1]:
            return max(0.0, float(z))
        return 0.0

    def heights(self, xy):
        """Batch query: xy has shape (N, 2), returns shape (N,). Used for the four feet."""
        return np.array([self.height(float(x), float(y)) for x, y in xy])
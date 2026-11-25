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
            raise RuntimeError("场景里缺少名为%r 的地面几何体" % floor_name)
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
        # 记住交界线位置（坡面起始边的 x），改坡度时保持不变
        start = self.center + self.R @ np.array([-self.half[0], 0.0, self.half[2]])
        self.x0 = float(start[0])
        
    def _cache(self, model):
        """从模型读取斜坡参数并缓存，供高度查询使用。"""
        self.half = model.geom_size[self.ramp_id].copy()        # (半长, 半宽, 半厚)
        self.center = model.geom_pos[self.ramp_id].copy()       # 斜坡 box 的中心（世界坐标）
        self.tilt_quat = model.geom_quat[self.ramp_id].copy()   # 斜坡的旋转（四元数 wxyz）
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.tilt_quat)
        self.R = R.reshape(3, 3)                                # box 局部坐标 → 世界坐标
        self.normal = self.R[:, 2]                              # 坡面法向（世界坐标）
        self.top_point = self.center + self.normal * self.half[2]
        self.slope_angle = float(np.arccos(np.clip(self.normal[2], -1.0, 1.0)))

    def set_slope(self, model, angle):
        """把斜坡改成 angle（弧度），交界线位置和斜坡尺寸不变。"""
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
        """世界坐标 (x, y) 处地面的单位法向量（世界坐标）。平地为 (0, 0, 1)。"""
        if self.ramp_id >= 0 and self.height(x, y) > 0.0:
            return self.normal.copy()          # 在斜坡上：用斜坡的法向
        return np.array([0.0, 0.0, 1.0])       # 在平地上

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
        
    def distance(self, p):
        """点 p 到地面的垂直距离（沿地面法向），p 是世界坐标，形状 (3,) 或 (N, 3)。

        地面 = 平地 z = 0 和斜坡顶面的并集，取到两个平面距离中较小的那个：
        在平地上方就是 z；在斜坡上方，到坡面的距离总是更小；在交界线附近也成立。
        """
        p = np.asarray(p, dtype=float)
        d_flat = p[..., 2]
        if self.ramp_id < 0:
            return d_flat.copy() if p.ndim > 1 else float(d_flat)
        top = self.center + self.normal * self.half[2]       # 斜坡顶面上的一个点
        d_ramp = (p - top) @ self.normal
        d = np.minimum(d_flat, d_ramp)
        return d if p.ndim > 1 else float(d)

    def heights(self, xy):
        """Batch query: xy has shape (N, 2), returns shape (N,). Used for the four feet."""
        return np.array([self.height(float(x), float(y)) for x, y in xy])
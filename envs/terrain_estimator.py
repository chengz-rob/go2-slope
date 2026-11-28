"""Slope project v4a: estimate the ground normal from proprioception only
(replaces the simulator ground truth used in the v3 observation).

Inputs (all available on the real robot):
  - 12 joint angles (encoders)              -> forward kinematics gives foot positions in the body frame
  - which of the 4 feet are in contact      -> only feet in stance are used
    (foot force sensors)
  - base orientation quaternion (IMU)       -> brings vectors from different times into one frame

Method:
  The segment between two feet that are on the ground at the same time lies in
  the ground plane. Accumulate these segment vectors (rotated into world
  orientation with the IMU attitude; no position needed) and find the direction
  perpendicular to all of them. That direction is the ground normal:

      M = sum_k w_k v_k v_k^T     (w_k decays exponentially in time, time constant tau)
      n = eigenvector of M with the smallest eigenvalue

  In a trot only one diagonal pair is in stance at a time, and a single pair
  only defines a line. The two diagonals alternate, so within a window of tau
  both diagonals are present and together they define a plane.
  Both feet are spheres of the same radius, so the offset r*n between the
  sphere-center segment and the contact-point segment cancels; sphere centers
  are used directly.

  While the plane is not yet determined (right after reset, or only one line
  seen in the window), the previous estimate is kept. The initial estimate is
  flat ground (normal = straight up).

Depends only on mujoco and numpy. Does not read the base position, the terrain,
or any other simulator-only quantity.
"""
import mujoco
import numpy as np


class SlopeEstimator:
    def __init__(self, model, foot_geom_ids, tau=0.3, min_ratio=0.05):
        """
        tau:       forgetting time constant (s). Larger is smoother but reacts more
                   slowly when crossing the flat/slope boundary.
        min_ratio: if (second-largest eigenvalue / largest eigenvalue) is below this,
                   the plane is treated as not yet determined.
        """
        self.model = model
        self.foot_geom_ids = np.asarray(foot_geom_ids)
        self.tau = float(tau)
        self.min_ratio = float(min_ratio)
        self._fk = mujoco.MjData(model)          # separate data used only for forward kinematics; does not touch the simulation
        self.reset()

    def reset(self):
        self.M = np.zeros((3, 3))
        self.n_w = np.array([0.0, 0.0, 1.0])     # assume flat ground initially
        self.valid = False                        # whether a plane has been determined from the feet yet

    def feet_in_body(self, joint_qpos):
        """Forward kinematics: joint angles -> positions of the 4 foot sphere centers in the body frame, shape (4, 3)."""
        d = self._fk
        d.qpos[0:3] = 0.0
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)       # base at the origin with no rotation, so world frame == body frame
        d.qpos[7:] = joint_qpos
        mujoco.mj_kinematics(self.model, d)
        return d.geom_xpos[self.foot_geom_ids].copy()

    def update(self, joint_qpos, base_quat, contacts, dt):
        """Call once per control step. Returns the ground-normal estimate in the body frame, shape (3,)."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(base_quat, dtype=float))
        R = R.reshape(3, 3)

        if dt > 0.0:
            self.M *= np.exp(-dt / self.tau)
        stance = np.where(np.asarray(contacts) > 0.5)[0]
        if len(stance) >= 2:
            p = self.feet_in_body(joint_qpos) @ R.T   # rotate only, no translation: foot positions in world orientation
            for a in range(len(stance)):
                for b in range(a + 1, len(stance)):
                    v = p[stance[a]] - p[stance[b]]
                    self.M += np.outer(v, v)

        w, V = np.linalg.eigh(self.M)              # eigenvalues in ascending order
        if w[2] > 1e-9 and w[1] > self.min_ratio * w[2]:
            n = V[:, 0]
            if n[2] < 0.0:                          # make the normal point up
                n = -n
            self.n_w = n / np.linalg.norm(n)
            self.valid = True
        return R.T @ self.n_w                       # back to the body frame
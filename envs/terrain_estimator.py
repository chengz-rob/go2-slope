"""斜坡项目 v4a：只用本体感受估计地面法向（替代 v3 观测里的仿真真值）。

用到的信息（真机上都有）：
  - 12 个关节角（编码器）          → 正运动学得到脚在机身坐标系下的位置
  - 4 只脚是否着地（足端力传感器）  → 只用着地的脚
  - 机身姿态四元数（IMU 姿态估计）  → 把不同时刻的向量转到同一个参考系

方法：
  同一时刻着地的两只脚，它们的连线落在地面上。把这些连线向量（用 IMU 姿态转到世界方向，
  不需要位置）累积起来，求一个与它们都垂直的方向，就是地面法向：

      M = Σ w_k v_k v_kᵀ          （w_k 随时间指数衰减，时间常数 tau）
      n = M 的最小特征值对应的特征向量

  对角小跑时同一时刻只有一对对角脚着地，单独一对只能确定一条线；但两个对角交替着地，
  在 tau 的时间窗口里会同时有两条对角线，就能确定一个平面。
  两只脚都是球形足端，球心连线和接触点连线相差的 r·n 两边抵消，所以直接用球心。

  平面还确定不了时（刚 reset，或窗口里只见过一条线），沿用上一次的估计；
  一开始假设是平地（法向 = 竖直向上）。

只依赖 mujoco 和 numpy，不读取机身位置、地形或任何仿真专有的量。
"""
import mujoco
import numpy as np


class SlopeEstimator:
    def __init__(self, model, foot_geom_ids, tau=0.3, min_ratio=0.05):
        """
        tau:       遗忘时间常数（秒）。越大越平滑，但过交界线时反应越慢。
        min_ratio: 第二大特征值 / 最大特征值 低于它时，认为平面还没确定。
        """
        self.model = model
        self.foot_geom_ids = np.asarray(foot_geom_ids)
        self.tau = float(tau)
        self.min_ratio = float(min_ratio)
        self._fk = mujoco.MjData(model)          # 专门做正运动学的数据，不影响仿真
        self.reset()

    def reset(self):
        self.M = np.zeros((3, 3))
        self.n_w = np.array([0.0, 0.0, 1.0])     # 一开始假设平地
        self.valid = False                        # 是否已经从脚的位置确定过平面

    def feet_in_body(self, joint_qpos):
        """正运动学：关节角 → 4 只脚（球心）在机身坐标系下的位置，形状 (4, 3)。"""
        d = self._fk
        d.qpos[0:3] = 0.0
        d.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)       # 机身放在原点、不旋转，世界系就是机身系
        d.qpos[7:] = joint_qpos
        mujoco.mj_kinematics(self.model, d)
        return d.geom_xpos[self.foot_geom_ids].copy()

    def update(self, joint_qpos, base_quat, contacts, dt):
        """每个控制步调用一次。返回机身坐标系下的地面法向估计 (3,)。"""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.asarray(base_quat, dtype=float))
        R = R.reshape(3, 3)

        if dt > 0.0:
            self.M *= np.exp(-dt / self.tau)
        stance = np.where(np.asarray(contacts) > 0.5)[0]
        if len(stance) >= 2:
            p = self.feet_in_body(joint_qpos) @ R.T   # 只旋转、不平移：得到"世界方向"下的脚位置
            for a in range(len(stance)):
                for b in range(a + 1, len(stance)):
                    v = p[stance[a]] - p[stance[b]]
                    self.M += np.outer(v, v)

        w, V = np.linalg.eigh(self.M)              # 特征值从小到大
        if w[2] > 1e-9 and w[1] > self.min_ratio * w[2]:
            n = V[:, 0]
            if n[2] < 0.0:                          # 法向朝上
                n = -n
            self.n_w = n / np.linalg.norm(n)
            self.valid = True
        return R.T @ self.n_w                       # 转回机身坐标系
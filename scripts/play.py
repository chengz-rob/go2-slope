"""Drive the trained policy by hand in the MuJoCo viewer.

This is the payoff script for v2. v1 could only be watched going forwards at a
fixed speed; here you steer it.

    python scripts/play.py --model models/go2_ppo_final.zip

Controls
    W / S      forward / backward velocity
    A / D      strafe left / right
    Q / E      yaw rate left / right
    SPACE      stop (zero command, switches to the standing schedule)
    1..5       gait: trot, pace, bound, walk, pronk
    [ / ]      step frequency down / up
    - / =      body height down / up
    R          reset the episode
    P          print the current command
    ESC        quit (handled by the viewer)

Notes on how this works: the command is just three numbers in the observation,
so changing it live is enough - no retraining, no separate policies per
direction. The gait is a phase schedule the policy was trained to match, so
switching gait mid-stride is likewise just an input change.
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402

from envs.commands import CommandRanges  # noqa: E402
from envs.gait import GAIT_NAMES  # noqa: E402
from envs.go2_env import Go2Env  # noqa: E402

GAIT_KEYS = {
    ord("1"): "trot",
    ord("2"): "pace",
    ord("3"): "bound",
    ord("4"): "walk",
    ord("5"): "pronk",
}

VEL_STEP = 0.1
YAW_STEP = 0.2
FREQ_STEP = 0.1
HEIGHT_STEP = 0.01


def base_heading(env):
    """机身 x 轴在水平面上的朝向（弧度），逆时针为正。"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, env.data.qpos[3:7])
    return float(np.arctan2(R[3], R[0]))


class Teleop:
    """Mutable command state driven by the viewer's key callback."""

    def __init__(self, env, heading_hold=False, kp=2.0, wz_max=1.0):
        self.env = env
        self.vx = 0.0
        self.vy = 0.0
        self.yaw = 0.0
        self.gait = "trot"
        self.freq = 2.0
        self.height = 0.30
        self.reset_requested = False
        # 朝向闭环
        self.heading_hold = heading_hold
        self.kp = kp
        self.wz_max = wz_max
        self.target_heading = None   # 目标朝向；None 表示下一步记录当前朝向

    def apply(self):
        self.env.set_command(
            lin_vel_x=self.vx,
            lin_vel_y=self.vy,
            ang_vel_yaw=self.yaw,
            # A zero command uses the standing schedule, so the robot plants its
            # feet instead of marching on the spot.
            gait="stand" if self._is_stopped() else self.gait,
            gait_frequency=self.freq,
            base_height=self.height,
        )

    def _is_stopped(self):
        return abs(self.vx) < 0.05 and abs(self.vy) < 0.05 and abs(self.yaw) < 0.05

    def hold_heading(self):
        """朝向闭环：不转向、不站立时，用朝向误差算转向指令。返回 True 表示改了指令。"""
        if not self.heading_hold:
            return False
        h = base_heading(self.env)
        if self._is_stopped() or abs(self.yaw) >= 0.05:
            # 站立或正在手动转向：不干预，只把目标朝向更新为当前朝向
            self.target_heading = h
            return False
        if self.target_heading is None:
            self.target_heading = h
        err = self.target_heading - h
        err = float(np.arctan2(np.sin(err), np.cos(err)))   # 包到 [-π, π]
        self.env.command.ang_vel_yaw = float(np.clip(self.kp * err, -self.wz_max, self.wz_max))
        return True

    def describe(self):
        return (
            "vx=%+.2f  vy=%+.2f  yaw=%+.2f  gait=%-6s  freq=%.1fHz  h=%.2fm"
            % (self.vx, self.vy, self.yaw,
               "stand" if self._is_stopped() else self.gait,
               self.freq, self.height)
        )

    def on_key(self, keycode):
        if keycode == ord("W"):
            self.vx = min(self.vx + VEL_STEP, 2.0)
        elif keycode == ord("S"):
            self.vx = max(self.vx - VEL_STEP, -1.5)
        elif keycode == ord("A"):
            self.vy = min(self.vy + VEL_STEP, 1.0)
        elif keycode == ord("D"):
            self.vy = max(self.vy - VEL_STEP, -1.0)
        elif keycode == ord("Q"):
            self.yaw = min(self.yaw + YAW_STEP, 2.0)
        elif keycode == ord("E"):
            self.yaw = max(self.yaw - YAW_STEP, -2.0)
        elif keycode == ord(" "):
            self.vx = self.vy = self.yaw = 0.0
        elif keycode in GAIT_KEYS:
            self.gait = GAIT_KEYS[keycode]
        elif keycode == ord("["):
            self.freq = max(self.freq - FREQ_STEP, 0.8)
        elif keycode == ord("]"):
            self.freq = min(self.freq + FREQ_STEP, 4.0)
        elif keycode == ord("-"):
            self.height = max(self.height - HEIGHT_STEP, 0.22)
        elif keycode == ord("="):
            self.height = min(self.height + HEIGHT_STEP, 0.38)
        elif keycode == ord("R"):
            self.reset_requested = True
        elif keycode == ord("P"):
            print(self.describe())
            return
        else:
            return
        self.apply()
        print("\r" + self.describe() + "   ", end="", flush=True)


def load_policy(model_path, vecnormalize_path):
    """Return ``predict(obs) -> action``.

    The VecNormalize statistics are part of the policy: the network was trained
    on normalised observations, so replaying it on raw ones produces garbage.
    This is the same failure as bug B12, just at inference time.
    """
    if model_path.endswith(".npz"):
        # A GPU-trained (brax) policy, exported by mjx/export_policy.py. It
        # carries its own observation normaliser, so vecnormalize is unused.
        from envs.brax_policy import BraxPolicy

        policy = BraxPolicy.load(model_path)
        print("Loaded brax policy from %s  (%s)" % (
            model_path, ", ".join("%s=%s" % kv for kv in sorted(policy.meta.items()))
            or "no metadata"))
        return policy
    import pickle

    from stable_baselines3 import PPO

    model = PPO.load(model_path, device="cpu")

    obs_rms = None
    clip_obs = 10.0
    epsilon = 1e-8
    if vecnormalize_path and os.path.exists(vecnormalize_path):
        # VecNormalize.load wants a live venv to attach to. We only need the
        # running statistics, so unpickle the object directly.
        with open(vecnormalize_path, "rb") as f:
            vec = pickle.load(f)
        obs_rms = vec.obs_rms
        clip_obs = vec.clip_obs
        epsilon = vec.epsilon
        print("Loaded observation normalisation from " + vecnormalize_path)
    else:
        print(
            "WARNING: no VecNormalize statistics found. The policy was trained "
            "on normalised observations; without them it will not walk."
        )

    def predict(obs):
        x = obs
        if obs_rms is not None:
            x = np.clip(
                (obs - obs_rms.mean) / np.sqrt(obs_rms.var + epsilon),
                -clip_obs,
                clip_obs,
            ).astype(np.float32)
        action, _ = model.predict(x, deterministic=True)
        return action

    return predict


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="models/go2_ppo_final.zip",
                   help="SB3 .zip, or a brax policy exported to .npz by "
                        "mjx/export_policy.py")
    p.add_argument("--vecnormalize", default=None)
    p.add_argument("--xml", default="mujoco_menagerie/unitree_go2/scene.xml")
    p.add_argument("--random", action="store_true",
                   help="Drive with random actions; for checking the viewer "
                        "and the teleop plumbing without a trained model.")
    p.add_argument("--realtime", type=float, default=1.0,
                   help="Playback speed multiplier.")
    p.add_argument("--heading-hold", action="store_true",
                   help="朝向闭环：不转向时自动保持朝向")
    p.add_argument("--heading-kp", type=float, default=2.0)
    p.add_argument("--heading-max", type=float, default=1.0)
    p.add_argument("--terrain-obs", action="store_true", help="v3 模型：观测含地面法向")
    args = p.parse_args()

    env = Go2Env(
        xml_path=args.xml,
        terrain_obs=args.terrain_obs,
        randomize_dynamics=False,
        push_enabled=False,
        max_episode_steps=10 ** 9,      # never truncate; you are driving
        command_ranges=CommandRanges(),
        command_resample_interval_s=0.0,  # teleop owns the command
    )

    if args.random:
        def predict(_obs):
            return env.action_space.sample()
    else:
        vecnorm = args.vecnormalize
        if vecnorm is None:
            guess = os.path.splitext(args.model)[0].replace("_final", "")
            guess += "_vecnormalize.pkl"
            vecnorm = guess if os.path.exists(guess) else None
        predict = load_policy(args.model, vecnorm)

    teleop = Teleop(env, args.heading_hold, args.heading_kp, args.heading_max)
    if args.heading_hold:
        print("朝向闭环：开启（kp=%.1f，|wz| ≤ %.1f）" % (args.heading_kp, args.heading_max))
    obs, _ = env.reset(seed=0)
    teleop.apply()

    print(__doc__.split("Controls")[1].split("Notes")[0])
    print("Available gaits: " + ", ".join(GAIT_NAMES))
    print(teleop.describe())

    with mujoco.viewer.launch_passive(
        env.model, env.data, key_callback=teleop.on_key
    ) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = env.base_body_id
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -15

        while viewer.is_running():
            tic = time.perf_counter()

            if teleop.reset_requested:
                obs, _ = env.reset()
                teleop.apply()
                teleop.target_heading = None
                teleop.reset_requested = False

            if teleop.hold_heading():
                obs = env._get_obs()   # 让观测里的转向指令立即生效

            action = predict(obs)
            obs, _, terminated, _, _ = env.step(action)
            if terminated:
                print("\nfell over - resetting")
                obs, _ = env.reset()
                teleop.apply()
                teleop.target_heading = None

            viewer.sync()
            elapsed = time.perf_counter() - tic
            sleep = env.dt / max(args.realtime, 1e-6) - elapsed
            if sleep > 0:
                time.sleep(sleep)

    env.close()


if __name__ == "__main__":
    main()

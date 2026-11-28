"""Video recording for the slope project: records the fixed conditions of
eval_slope.py automatically, with no manual driving.

One clip per condition (8 s by default). The frame shows:
  green line = intended path (straight line from the spawn point along the command direction, drawn on the ground)
  red line   = path actually travelled by the base
  top-left text = condition name, slope, heading-hold setting, live heading drift and lateral offset

--mode both (default) puts "no heading hold" and "PI heading hold" side by side in one frame.

Usage:
  python scripts/record_slope.py --model models/slope_v3_final.zip \
      --vec-normalize models/slope_v3_vecnormalize.pkl \
      --xml assets/unitree_go2/scene_slope20.xml --tag v3_20

  # Record only some conditions
  python scripts/record_slope.py ... --conditions slope_uphill slope_across cross_up

  # Top view (shows path deviation most clearly)
  python scripts/record_slope.py ... --view top

Output: videos/<tag>/<condition>.mp4, plus videos/<tag>/all.mp4 with all conditions concatenated.
If you get OpenGL errors, run `export MUJOCO_GL=egl` first.
"""
import argparse
import os
import sys

import imageio
import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from envs.go2_env import Go2Env  # noqa: E402
from eval_slope import CONDITIONS, heading  # noqa: E402  conditions and heading computation identical to the evaluation

GREEN = (0.1, 0.85, 0.2, 1.0)
RED = (0.95, 0.15, 0.1, 1.0)
LINE_LIFT = 0.015   # draw lines 1.5 cm above the ground so the ground does not hide them


# --------------------------------------------------------------------------- #
#  Drawing lines in the rendered scene
# --------------------------------------------------------------------------- #

def _add_segment(scene, p0, p1, rgba, width=0.012):
    """Add a capsule segment to the rendered scene (display only, not part of the physics)."""
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.zeros(9), np.asarray(rgba, dtype=np.float32))
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if hasattr(mujoco, "mjv_connector"):          # MuJoCo ≥ 3.2
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, p0, p1)
    else:                                          # older versions
        mujoco.mjv_makeConnector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width,
                                 *p0.tolist(), *p1.tolist())
    scene.ngeom += 1


def _ground_point(env, x, y):
    z = env.terrain.height(x, y) if hasattr(env, "terrain") else 0.0
    return np.array([x, y, z + LINE_LIFT])


def _add_polyline(scene, env, xy_list, rgba):
    for a, b in zip(xy_list[:-1], xy_list[1:]):
        _add_segment(scene, _ground_point(env, *a), _ground_point(env, *b), rgba)


# --------------------------------------------------------------------------- #
#  A single condition
# --------------------------------------------------------------------------- #

class Recorder:
    """One environment + one renderer + one heading-hold setting."""

    def __init__(self, env, predict, label, hold, kp, ki, wz_max, view, size):
        self.env, self.predict, self.label = env, predict, label
        self.hold_on, self.kp, self.ki, self.wz_max = hold, kp, ki, wz_max
        self.view = view
        w, h = size
        self.renderer = mujoco.Renderer(env.model, height=h, width=w)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self.cam.trackbodyid = env.base_body_id

    def start(self, x0, yaw0, cmd, seed, seconds):
        env = self.env
        env.spawn_x_range = (x0, x0)
        env.spawn_y_range = (0.0, 0.0)
        self.obs, _ = env.reset(seed=seed, options={"yaw": yaw0})
        self.gait = "stand" if np.linalg.norm(cmd) < 0.1 else "trot"
        env.set_command(lin_vel_x=cmd[0], lin_vel_y=cmd[1], ang_vel_yaw=cmd[2], gait=self.gait)
        self.cmd = cmd
        self.h0 = heading(env)
        self.p0 = env.data.qpos[:2].copy()
        self.hold = self.hold_on and cmd[2] == 0.0 and self.gait != "stand"
        self.integ = 0.0
        self.i_lim = 0.5 / self.ki if self.ki > 0 else 0.0
        self.fell = False
        self.trail = [tuple(self.p0)]

        # intended path: straight line from the spawn point along the commanded direction of motion
        move = np.hypot(cmd[0], cmd[1])
        if move > 0.05 and cmd[2] == 0.0:
            d = self.h0 + np.arctan2(cmd[1], cmd[0])
            length = move * seconds + 1.0
            s = np.arange(0.0, length + 1e-9, 0.25)
            self.ref = [(self.p0[0] + t * np.cos(d), self.p0[1] + t * np.sin(d)) for t in s]
        else:
            # turning in place / standing: a short 0.8 m line marks the initial heading
            self.ref = [tuple(self.p0),
                        (self.p0[0] + 0.8 * np.cos(self.h0), self.p0[1] + 0.8 * np.sin(self.h0))]
        # camera: behind = looking from directly behind the initial heading; top = top-down view
        if self.view == "top":
            self.cam.azimuth, self.cam.elevation, self.cam.distance = np.degrees(self.h0), -89.0, 4.0
        else:
            self.cam.azimuth, self.cam.elevation, self.cam.distance = np.degrees(self.h0), -30.0, 3.0

    def step(self, step_i):
        env = self.env
        if self.fell:
            return
        if self.hold:
            err = self.h0 - heading(env)
            err = float(np.arctan2(np.sin(err), np.cos(err)))
            self.integ = float(np.clip(self.integ + err * env.dt, -self.i_lim, self.i_lim))
            env.command.ang_vel_yaw = float(np.clip(self.kp * err + self.ki * self.integ,
                                                    -self.wz_max, self.wz_max))
            self.obs = env._get_obs()
        self.obs, _, terminated, _, _ = env.step(self.predict(self.obs))
        if step_i % 5 == 0:
            self.trail.append(tuple(env.data.qpos[:2]))
        if terminated:
            self.fell = True

    def status(self):
        """Live readout: heading drift (deg, + = left), lateral offset from the intended path (m, + = left), distance travelled."""
        env = self.env
        drift = np.degrees(np.arctan2(np.sin(heading(env) - self.h0), np.cos(heading(env) - self.h0)))
        dp = env.data.qpos[:2] - self.p0
        move = np.hypot(self.cmd[0], self.cmd[1])
        if move > 0.05 and self.cmd[2] == 0.0:
            d = self.h0 + np.arctan2(self.cmd[1], self.cmd[0])
        else:
            d = self.h0
        along = dp[0] * np.cos(d) + dp[1] * np.sin(d)
        side = -dp[0] * np.sin(d) + dp[1] * np.cos(d)
        return drift, side, along

    def frame(self):
        self.renderer.update_scene(self.env.data, camera=self.cam)
        scene = self.renderer.scene
        _add_polyline(scene, self.env, self.ref, GREEN)
        _add_polyline(scene, self.env, self.trail + [tuple(self.env.data.qpos[:2])], RED)
        return self.renderer.render()

    def close(self):
        self.renderer.close()


# --------------------------------------------------------------------------- #
#  Text
# --------------------------------------------------------------------------- #

def _font(size):
    try:
        from PIL import ImageFont
        try:
            return ImageFont.load_default(size=size)    # Pillow ≥ 10.1
        except TypeError:
            return ImageFont.load_default()
    except ImportError:
        return None


def annotate(img, lines, font, warn=False):
    """Write a few lines of text in the top-left corner (English only; the default font has no CJK glyphs)."""
    if font is None:
        return img
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im, "RGBA")
    pad, lh = 8, font.size + 6 if hasattr(font, "size") else 16
    w = max(dr.textlength(t, font=font) for t in lines) + 2 * pad
    dr.rectangle([0, 0, w, pad * 2 + lh * len(lines)], fill=(0, 0, 0, 150))
    for k, t in enumerate(lines):
        color = (255, 90, 80) if (warn and k == len(lines) - 1) else (255, 255, 255)
        dr.text((pad, pad + k * lh), t, font=font, fill=color)
    return np.asarray(im)


def title_card(text_lines, size, font, frames):
    w, h = size
    img = np.full((h, w, 3), 30, dtype=np.uint8)
    if font is None:
        return [img] * frames
    from PIL import Image, ImageDraw
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    lh = (font.size if hasattr(font, "size") else 12) + 10
    y = h // 2 - lh * len(text_lines) // 2
    for t in text_lines:
        tw = dr.textlength(t, font=font)
        dr.text(((w - tw) / 2, y), t, font=font, fill=(255, 255, 255))
        y += lh
    return [np.asarray(im)] * frames


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model")
    p.add_argument("--vec-normalize")
    p.add_argument("--xml", default="assets/unitree_go2/scene_slope.xml")
    p.add_argument("--tag", default="model")
    p.add_argument("--slope-label", default=None,
                   help="Slope label shown in the frame; guessed from the file name by default (scene_slope20 -> 20 deg)")
    p.add_argument("--conditions", nargs="+", default=None,
                   help="Condition names to record; all by default (see CONDITIONS in eval_slope.py)")
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", choices=("both", "hold", "nohold"), default="both",
                   help="both = no heading hold on the left, PI heading hold on the right, side by side")
    p.add_argument("--heading-kp", type=float, default=2.0)
    p.add_argument("--heading-ki", type=float, default=2.0)
    p.add_argument("--heading-max", type=float, default=1.0)
    p.add_argument("--view", choices=("behind", "top"), default="behind")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frame-every", type=int, default=2,
                   help="Render one frame every N steps; 2 gives 25 fps, i.e. real time")
    p.add_argument("--outdir", default="videos")
    p.add_argument("--terrain-est", action="store_true",
                   help="v4a: use the estimated ground normal (plane fitted to the feet) in the observation")
    p.add_argument("--dry-run", action="store_true",
                   help="Do not load a model; use zero actions, only to check the camera and line drawing")
    args = p.parse_args()

    if args.dry_run:
        def predict(_obs):
            return np.zeros(12)
        obs_dim = None
    else:
        if not args.model or not args.vec_normalize:
            p.error("--model and --vec-normalize are required (or use --dry-run)")
        from evaluate import load_policy
        from stable_baselines3 import PPO
        predict = load_policy(args.model, args.vec_normalize)
        obs_dim = PPO.load(args.model, device="cpu").observation_space.shape[0]
        print("Model observation dim: %d (%s ground normal)" % (obs_dim, "with" if obs_dim == 53 else "without"))

    slope = args.slope_label
    if slope is None:
        base = os.path.splitext(os.path.basename(args.xml))[0]
        digits = base.replace("scene_slope", "")
        slope = (digits if digits.isdigit() else "10") + " deg"

    def make_env():
        return Go2Env(xml_path=args.xml, randomize_dynamics=False, push_enabled=False,
                      terrain_obs=(obs_dim == 53),
                      terrain_obs_source=("estimated" if args.terrain_est else "true"),
                      command_resample_interval_s=0.0, max_episode_steps=10 ** 9)

    size = (args.width, args.height)
    setups = {"both": [("no heading hold", False), ("PI heading hold", True)],
              "hold": [("PI heading hold", True)],
              "nohold": [("no heading hold", False)]}[args.mode]
    recs = [Recorder(make_env(), predict, label, hold, args.heading_kp, args.heading_ki,
                     args.heading_max, args.view, size) for label, hold in setups]

    font = _font(max(12, args.height // 28))
    big = _font(max(16, args.height // 16))
    outdir = os.path.join(args.outdir, args.tag)
    os.makedirs(outdir, exist_ok=True)
    fps = int(round(1.0 / (recs[0].env.dt * args.frame_every)))
    full = (args.width * len(recs), args.height)
    all_writer = imageio.get_writer(os.path.join(outdir, "all.mp4"), fps=fps,
                                    macro_block_size=1)

    wanted = args.conditions or [c[0] for c in CONDITIONS]
    unknown = set(wanted) - {c[0] for c in CONDITIONS}
    if unknown:
        p.error("Unknown conditions: %s" % sorted(unknown))

    steps = int(args.seconds / recs[0].env.dt)
    for name, x0, yaw0, cmd in CONDITIONS:
        if name not in wanted:
            continue
        print("Recording %-15s cmd=(%.1f, %.1f, %.1f)" % (name, *cmd))
        for r in recs:
            r.start(x0, yaw0, cmd, args.seed, args.seconds)
        path = os.path.join(outdir, name + ".mp4")
        writer = imageio.get_writer(path, fps=fps, macro_block_size=1)
        card = title_card(["%s   slope %s" % (args.tag, slope), name,
                           "cmd vx=%.1f vy=%.1f wz=%.1f" % cmd], full, big, fps)
        for f in card:
            all_writer.append_data(f)

        for i in range(steps):
            for r in recs:
                r.step(i)
            if i % args.frame_every:
                continue
            tiles = []
            for r in recs:
                drift, side, along = r.status()
                lines = ["%s | %s | slope %s" % (args.tag, name, slope),
                         r.label + ("" if r.hold or not r.hold_on else " (not used here)"),
                         "t=%.1fs  heading drift %+.1f deg" % (i * r.env.dt, drift),
                         "lateral offset %+.2f m  (forward %.2f m)" % (side, along)]
                if r.fell:
                    lines.append("FELL")
                tiles.append(annotate(r.frame(), lines, font, warn=r.fell))
            img = np.concatenate(tiles, axis=1)
            writer.append_data(img)
            all_writer.append_data(img)
        writer.close()
        for r in recs:
            drift, side, along = r.status()
            print("    %-18s heading drift %+6.1f°  lateral offset %+5.2f m  forward %5.2f m%s"
                  % (r.label, drift, side, along, "  FELL" if r.fell else ""))

    all_writer.close()
    for r in recs:
        r.close()
        r.env.close()
    print("Saved: %s/ (one mp4 per condition; all.mp4 has them all concatenated)" % outdir)


if __name__ == "__main__":
    main()
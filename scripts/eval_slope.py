"""Quantitative evaluation for the slope project.

Under fixed conditions (terrain x heading x command) it measures velocity
tracking, fall rate, heading drift, pitch and displacement. Each condition is
repeated over several random seeds; results are printed as a table and saved
to CSV so that different models can be compared.

Usage:
  # Evaluate a model (50-D / 53-D observation detected automatically)
  python scripts/eval_slope.py --model models/slope_v3_final.zip \
      --vec-normalize models/slope_v3_vecnormalize.pkl \
      --xml assets/unitree_go2/scene_slope20.xml --tag slope_v3_20

  # Enable the heading controller (deployment-side heading hold, no retraining)
  python scripts/eval_slope.py ... --heading-hold --tag slope_v3_20_hold

  # Compare several CSVs (aligned by condition name; conditions missing from older CSVs show "(no data)")
  python scripts/eval_slope.py --compare experiments/eval_a.csv experiments/eval_b.csv

Requires go2_env.py: reset accepts options={"yaw": ...}; the terrain_obs argument (v3).
"""
import argparse
import csv
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from envs.go2_env import Go2Env  # noqa: E402
from evaluate import load_policy  # noqa: E402  reuse the original project's model + normalization loader

FLAT_X, SLOPE_X = -3.0, 8.0   # flat spawn x, slope spawn x (boundary at x = 2)

# (condition name, spawn x, initial yaw, command (vx, vy, wz))
# yaw = 0 means the body faces +x, i.e. uphill
CONDITIONS = [
    ("flat_forward",   FLAT_X,  0.0,       (0.5, 0.0, 0.0)),  # flat ground, forward
    ("slope_uphill",   SLOPE_X, 0.0,       (0.5, 0.0, 0.0)),  # on the slope, walking uphill
    ("slope_downhill", SLOPE_X, np.pi,     (0.5, 0.0, 0.0)),  # on the slope, walking downhill
    ("slope_across",   SLOPE_X, np.pi / 2, (0.5, 0.0, 0.0)),  # on the slope, walking across along the contour
    ("flat_lateral",   FLAT_X,  0.0,       (0.0, 0.3, 0.0)),  # flat ground, strafing
    ("slope_lateral",  SLOPE_X, 0.0,       (0.0, 0.3, 0.0)),  # on the slope, facing uphill, strafing
    ("flat_turn",      FLAT_X,  0.0,       (0.0, 0.0, 0.8)),  # flat ground, turning in place
    ("slope_turn",     SLOPE_X, 0.0,       (0.0, 0.0, 0.8)),  # on the slope, turning in place
    ("cross_up",       0.0,     0.0,       (0.5, 0.0, 0.0)),  # from flat ground onto the slope (crosses the boundary at ~4 s)
    ("cross_down",     4.0,     np.pi,     (0.5, 0.0, 0.0)),  # from the slope back onto flat ground
    ("flat_stand",     FLAT_X,  0.0,       (0.0, 0.0, 0.0)),  # flat ground, standing still (does it drift?)
    ("slope_stand",    SLOPE_X, 0.0,       (0.0, 0.0, 0.0)),  # on the slope, standing still, facing uphill
]

FIELDS = ["condition", "seed", "fell", "cmd_vx", "cmd_vy", "cmd_wz",
          "vx", "vy", "wz", "rmse_vx", "rmse_vy", "rmse_wz",
          "heading_drift_deg", "base_height", "pitch_deg", "disp_fwd", "disp_left",
          "normal_err_deg", "normal_err_p90"]

NAN_KEYS = ["vx", "vy", "wz", "rmse_vx", "rmse_vy", "rmse_wz",
            "heading_drift_deg", "base_height", "pitch_deg", "disp_fwd", "disp_left",
            "normal_err_deg", "normal_err_p90"]


def _rotmat(env):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, env.data.qpos[3:7])
    return R


def heading(env):
    """Heading of the body x axis in the horizontal plane (rad). Positive = counter-clockwise = turning left."""
    R = _rotmat(env)
    return float(np.arctan2(R[3], R[0]))   # R[1,0], R[0,0]


def pitch_deg(env):
    """Body pitch (deg) relative to the horizontal. Positive = nose up (front higher than rear)."""
    R = _rotmat(env)
    return float(np.degrees(np.arcsin(np.clip(R[6], -1.0, 1.0))))  # R[2,0]: vertical component of the body x axis


def run_trial(env, predict, x0, yaw0, cmd, steps, settle, seed,
              heading_hold=False, kp=1.0, wz_max=1.0, ki=0.0):
    env.spawn_x_range = (x0, x0)
    env.spawn_y_range = (0.0, 0.0)
    obs, _ = env.reset(seed=seed, options={"yaw": yaw0})
    gait = "stand" if np.linalg.norm(cmd) < 0.1 else "trot"
    env.set_command(lin_vel_x=cmd[0], lin_vel_y=cmd[1], ang_vel_yaw=cmd[2], gait=gait)
    h0 = heading(env)
    p0 = env.data.qpos[:2].copy()
    # heading hold applies only to commands with no turning and no standing; target heading = initial heading
    hold = heading_hold and cmd[2] == 0.0 and gait != "stand"

    vel, heights, pitches, nerr = [], [], [], []
    fell = False
    integ = 0.0                                   # integral of the heading error (the I term of PI)
    i_lim = 0.5 / ki if ki > 0 else 0.0           # anti-windup: integral term contributes at most +/-0.5 rad/s
    for i in range(steps):
        if hold:
            err = h0 - heading(env)
            err = float(np.arctan2(np.sin(err), np.cos(err)))        # wrap to [-pi, pi]
            integ = float(np.clip(integ + err * env.dt, -i_lim, i_lim))
            env.command.ang_vel_yaw = float(np.clip(kp * err + ki * integ, -wz_max, wz_max))
            obs = env._get_obs()                                      # make the new command visible in the observation immediately
        obs, _, terminated, truncated, info = env.step(predict(obs))
        if i >= settle:  # the first `settle` steps are the start-up transient and are excluded
            vel.append([info["lin_vel_b"][0], info["lin_vel_b"][1], info["ang_vel_b"][2]])
            heights.append(info["base_height"])
            pitches.append(pitch_deg(env))
            if "normal_err_deg" in info:          # v4a: angle between estimated and true normal
                nerr.append(info["normal_err_deg"])
        if terminated:
            fell = True
            break
        if truncated:
            break

    row = dict(fell=int(fell), cmd_vx=cmd[0], cmd_vy=cmd[1], cmd_wz=cmd[2])
    if not vel:  # fell during start-up
        row.update({k: float("nan") for k in NAN_KEYS})
        return row
    v = np.array(vel)
    c = np.array(cmd)  # with heading hold the actual wz command varies; rmse_wz is still computed against the original command
    rmse = np.sqrt(np.mean((v - c) ** 2, axis=0))
    # heading drift is only meaningful for commands without turning; positive = drifted left
    if cmd[2] == 0.0:
        d = heading(env) - h0
        drift = float(np.degrees(np.arctan2(np.sin(d), np.cos(d))))
    else:
        drift = float("nan")
    # total displacement in the initial-heading frame: forward positive, left positive
    dp = env.data.qpos[:2] - p0
    cs, sn = np.cos(h0), np.sin(h0)
    row.update(vx=v[:, 0].mean(), vy=v[:, 1].mean(), wz=v[:, 2].mean(),
               rmse_vx=rmse[0], rmse_vy=rmse[1], rmse_wz=rmse[2],
               heading_drift_deg=drift, base_height=float(np.mean(heights)),
               pitch_deg=float(np.mean(pitches)),
               disp_fwd=float(cs * dp[0] + sn * dp[1]),
               disp_left=float(-sn * dp[0] + cs * dp[1]),
               normal_err_deg=float(np.mean(nerr)) if nerr else float("nan"),
               normal_err_p90=float(np.percentile(nerr, 90)) if nerr else float("nan"))
    return row


def main_axis(cmd):
    return int(np.argmax(np.abs(cmd)))  # 0 = vx, 1 = vy, 2 = wz; vx when all zero


def _ms(a):
    """Return (mean, std), ignoring NaN."""
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return (float(a.mean()), float(a.std())) if len(a) else (float("nan"), float("nan"))


def _col(rs, key):
    """Get one numeric column; NaN when an older CSV lacks the column."""
    def val(v):
        return float("nan") if v is None or v == "" else float(v)   # note: 0.0 is a valid value, not a missing one
    return np.array([val(r.get(key)) for r in rs])


def summarize(rows):
    """Summarize per condition; returns {condition name: statistics}."""
    out = {}
    names = ["vx", "vy", "wz"]
    for name, _, _, cmd in CONDITIONS:
        rs = [r for r in rows if r["condition"] == name]
        if not rs:
            continue
        ax = names[main_axis(cmd)]
        ok = [r for r in rs if not np.isnan(_col([r], ax)[0])]
        drifts = _col(ok, "heading_drift_deg")
        out[name] = dict(
            name=name, ax=ax, cmd=cmd[main_axis(cmd)],
            fall=float(np.mean([float(r["fell"]) for r in rs])),
            ach=_ms(_col(ok, ax)),
            rmse=_ms(_col(ok, "rmse_" + ax)),
            drift=_ms(drifts),              # signed: which way it drifts overall (positive = left)
            absdrift=_ms(np.abs(drifts)),   # absolute: how far it drifts
            pitch=_ms(_col(ok, "pitch_deg")),
            left=_ms(_col(ok, "disp_left")),  # leftward displacement (m), positive = left
        )
    return out


def print_summary(title, summary):
    print("\n" + title)
    print("%-15s %-4s %5s %5s %15s %7s %8s %8s %8s %8s" %
          ("condition", "axis", "cmd", "fall", "actual", "rmse",
           "drift", "|drift|", "pitch", "left(m)"))
    for name, _, _, _ in CONDITIONS:
        s = summary.get(name)
        if s is None:
            continue
        print("%-15s %-4s %5.2f %4.0f%% %7.3f±%-6.3f %7.3f %+8.1f %8.1f %+8.1f %+8.2f" % (
            s["name"], s["ax"], s["cmd"], s["fall"] * 100, *s["ach"], s["rmse"][0],
            s["drift"][0], s["absdrift"][0], s["pitch"][0], s["left"][0]))


def print_normal_error(rows):
    """v4a: ground-normal estimation error per condition (deg). Only steps after `settle` are counted."""
    print("\nGround-normal estimation error (angle between estimate and ground truth, deg)")
    print("%-15s %10s %10s" % ("condition", "mean", "p90"))
    for name, _, _, _ in CONDITIONS:
        rs = [r for r in rows if r["condition"] == name]
        if not rs:
            continue
        m = _ms(_col(rs, "normal_err_deg"))[0]
        q = _ms(_col(rs, "normal_err_p90"))[0]
        print("%-15s %10.2f %10.2f" % (name, m, q))


def compare(paths):
    tables = []
    for p in paths:
        with open(p) as f:
            tables.append((os.path.basename(p), summarize(list(csv.DictReader(f)))))
    print("\nactual speed ± std / RMSE / fall rate / heading drift (signed, deg, +=left) / leftward displacement (m)")
    header = "%-15s %5s" % ("condition", "cmd")
    for tag, _ in tables:
        header += " | %-40s" % tag[:40]
    print(header)
    for name, _, _, cmd in CONDITIONS:
        if not any(name in t for _, t in tables):
            continue
        line = "%-15s %5.2f" % (name, cmd[main_axis(cmd)])
        for _, t in tables:
            s = t.get(name)
            if s is None:
                line += " | %-40s" % "(no data)"
            else:
                line += " | %5.2f±%4.2f / %5.3f / %3.0f%% / %+6.1f / %+5.2f" % (
                    s["ach"][0], s["ach"][1], s["rmse"][0], s["fall"] * 100,
                    s["drift"][0], s["left"][0])
        print(line)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--vec-normalize")
    p.add_argument("--xml", default="assets/unitree_go2/scene_slope.xml")
    p.add_argument("--tag", default="model")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=400)    # 400 steps = 8 s
    p.add_argument("--settle", type=int, default=50)    # the first 1 s is excluded
    p.add_argument("--outdir", default="experiments")
    p.add_argument("--heading-hold", action="store_true",
                   help="Heading hold for commands without turning: wz = kp * error + ki * integral of error (clipped)")
    p.add_argument("--heading-kp", type=float, default=1.0)
    p.add_argument("--heading-max", type=float, default=1.0)
    p.add_argument("--heading-ki", type=float, default=0.0,
                   help="Integral gain of the heading controller; 0 means pure P control")
    p.add_argument("--terrain-est", action="store_true",
                   help="v4a: use the estimated ground normal (plane fitted to the feet) in the observation instead of simulator ground truth")
    p.add_argument("--terrain-blind", action="store_true",
                   help="Diagnostic: the ground normal in the observation is always 'flat', to see how much the policy relies on these 3 dims")
    p.add_argument("--est-tau", type=float, default=0.3,
                   help="Estimator forgetting time constant (s)")
    p.add_argument("--compare", nargs="+")
    args = p.parse_args()

    if args.compare:
        compare(args.compare)
        return
    if not args.model or not args.vec_normalize:
        p.error("--model and --vec-normalize are required")
    if not os.path.exists(args.vec_normalize):
        p.error("Normalization statistics file not found: %s" % args.vec_normalize)

    predict = load_policy(args.model, args.vec_normalize)
    from stable_baselines3 import PPO
    obs_dim = PPO.load(args.model, device="cpu").observation_space.shape[0]
    print("Model observation dim: %d (%s ground normal)" % (obs_dim, "with" if obs_dim == 53 else "without"))
    if args.heading_hold:
        print("Heading hold: on (kp=%.2f, ki=%.2f, |wz| <= %.2f)"
              % (args.heading_kp, args.heading_ki, args.heading_max))

    if (args.terrain_est or args.terrain_blind) and obs_dim != 53:
        p.error("--terrain-est / --terrain-blind only apply to models with a 53-D observation")
    if args.terrain_est and args.terrain_blind:
        p.error("--terrain-est and --terrain-blind are mutually exclusive")
    source = "estimated" if args.terrain_est else ("flat" if args.terrain_blind else "true")
    if obs_dim == 53:
        print("Ground normal: %s (estimator tau = %.2f s)"
              % ({"estimated": "estimated", "flat": "always flat (diagnostic)", "true": "simulator ground truth"}[source],
                 args.est_tau))
    env = Go2Env(xml_path=args.xml, randomize_dynamics=False, push_enabled=False,
                 terrain_obs=(obs_dim == 53),
                 terrain_obs_source=source,
                 estimate_terrain=(obs_dim == 53),   # 53-D models always run the estimator and report its error
                 estimator_tau=args.est_tau,
                 command_resample_interval_s=0.0,   # the evaluation script owns the command; no automatic resampling
                 max_episode_steps=args.steps + 10)

    rows = []
    for name, x0, yaw0, cmd in CONDITIONS:
        for seed in range(args.seeds):
            r = run_trial(env, predict, x0, yaw0, cmd, args.steps, args.settle, seed,
                          args.heading_hold, args.heading_kp, args.heading_max, args.heading_ki)
            r.update(condition=name, seed=seed)
            rows.append(r)
        print("  done: %s" % name)

    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "eval_%s.csv" % args.tag)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print_summary("[%s]  %d seeds × %d s" % (args.tag, args.seeds, args.steps // 50),
                  summarize(rows))
    if obs_dim == 53:
        print_normal_error(rows)
    print("\nSaved: %s" % path)


if __name__ == "__main__":
    main()
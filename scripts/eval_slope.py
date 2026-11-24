"""斜坡项目的定量评估。

在固定条件下（地形 × 朝向 × 指令）测量：速度跟踪、摔倒率、航向漂移。
每个条件用多个随机种子重复，结果打印成表格并保存为 CSV，方便不同模型对比。

用法：
  # 评估一个模型
  python scripts/eval_slope.py --model models/slope_v1_final.zip \
      --vec-normalize models/slope_v1_vecnormalize.pkl --tag slope_v1

  # 对比多个模型的 CSV
  python scripts/eval_slope.py --compare experiments/eval_baseline.csv experiments/eval_slope_v1.csv

依赖 go2_env.py 的修改 9：reset 支持 options={"yaw": ...} 指定初始朝向。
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
from evaluate import load_policy  # noqa: E402  复用原项目的模型 + 归一化加载

FLAT_X, SLOPE_X = -3.0, 8.0   # 平地出生点、斜坡出生点（交界线在 x = 2）

# (条件名, 出生 x, 初始朝向 yaw, 指令 (vx, vy, wz))
# 朝向 yaw = 0 表示机身朝 +x，也就是朝上坡方向
CONDITIONS = [
    ("flat_forward",   FLAT_X,  0.0,       (0.5, 0.0, 0.0)),  # 平地前进
    ("slope_uphill",   SLOPE_X, 0.0,       (0.5, 0.0, 0.0)),  # 斜坡上，朝上坡前进
    ("slope_downhill", SLOPE_X, np.pi,     (0.5, 0.0, 0.0)),  # 斜坡上，朝下坡前进
    ("slope_across",   SLOPE_X, np.pi / 2, (0.5, 0.0, 0.0)),  # 斜坡上，沿等高线横穿前进
    ("flat_lateral",   FLAT_X,  0.0,       (0.0, 0.3, 0.0)),  # 平地横移
    ("slope_lateral",  SLOPE_X, 0.0,       (0.0, 0.3, 0.0)),  # 斜坡上，正对上坡横移
    ("flat_turn",      FLAT_X,  0.0,       (0.0, 0.0, 0.8)),  # 平地原地转
    ("slope_turn",     SLOPE_X, 0.0,       (0.0, 0.0, 0.8)),  # 斜坡上原地转
    ("cross_up",       0.0,     0.0,       (0.5, 0.0, 0.0)),  # 从平地走上斜坡（约第 4 秒过交界线）
    ("cross_down",     4.0,     np.pi,     (0.5, 0.0, 0.0)),  # 从斜坡走回平地
]

FIELDS = ["condition", "seed", "fell", "cmd_vx", "cmd_vy", "cmd_wz",
          "vx", "vy", "wz", "rmse_vx", "rmse_vy", "rmse_wz",
          "heading_drift_deg", "base_height", "pitch_deg"]


def heading(env):
    """机身 x 轴在水平面上的朝向（弧度）。"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, env.data.qpos[3:7])
    R = R.reshape(3, 3)
    return float(np.arctan2(R[1, 0], R[0, 0]))

def pitch_deg(env):
    """机身俯仰角（度），相对水平面。正值 = 抬头（前高后低）。"""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, env.data.qpos[3:7])
    return float(np.degrees(np.arcsin(np.clip(R[6], -1.0, 1.0))))  # R[6] = 机身 x 轴的竖直分量

def run_trial(env, predict, x0, yaw0, cmd, steps, settle, seed):
    env.spawn_x_range = (x0, x0)
    env.spawn_y_range = (0.0, 0.0)
    obs, _ = env.reset(seed=seed, options={"yaw": yaw0})
    env.set_command(lin_vel_x=cmd[0], lin_vel_y=cmd[1], ang_vel_yaw=cmd[2], gait="trot")
    h0 = heading(env)

    vel, heights, pitches = [], [], []
    fell = False
    for i in range(steps):
        obs, _, terminated, truncated, info = env.step(predict(obs))
        if i >= settle:  # 前 settle 步是起步过渡，不计入
            vel.append([info["lin_vel_b"][0], info["lin_vel_b"][1], info["ang_vel_b"][2]])
            heights.append(info["base_height"])
            pitches.append(pitch_deg(env))
        if terminated:
            fell = True
            break
        if truncated:
            break

    row = dict(fell=int(fell), cmd_vx=cmd[0], cmd_vy=cmd[1], cmd_wz=cmd[2])
    if not vel:  # 起步阶段就摔了
        row.update({k: float("nan") for k in
                    ["vx", "vy", "wz", "rmse_vx", "rmse_vy", "rmse_wz",
                     "heading_drift_deg", "base_height", "pitch_deg"]})
        return row
    v = np.array(vel)
    c = np.array(cmd)
    rmse = np.sqrt(np.mean((v - c) ** 2, axis=0))
    # 航向漂移只对"不转向"的指令有意义
    if cmd[2] == 0.0:
        d = heading(env) - h0
        drift = float(np.degrees(np.arctan2(np.sin(d), np.cos(d))))
    else:
        drift = float("nan")
    row.update(vx=v[:, 0].mean(), vy=v[:, 1].mean(), wz=v[:, 2].mean(),
               rmse_vx=rmse[0], rmse_vy=rmse[1], rmse_wz=rmse[2],
               heading_drift_deg=drift, base_height=float(np.mean(heights)), pitch_deg=float(np.mean(pitches)))
    return row


def main_axis(cmd):
    return int(np.argmax(np.abs(cmd)))  # 0 = vx, 1 = vy, 2 = wz


def summarize(rows):
    """按条件汇总：摔倒率，以及主方向实际速度、RMSE、航向漂移的均值和标准差。"""
    out = []
    names = ["vx", "vy", "wz"]

    def ms(a):  # 返回 (均值, 标准差)
        return (float(a.mean()), float(a.std())) if len(a) else (float("nan"), float("nan"))

    for name, _, _, cmd in CONDITIONS:
        rs = [r for r in rows if r["condition"] == name]
        if not rs:
            continue
        ax = names[main_axis(cmd)]
        ok = [r for r in rs if not np.isnan(float(r[ax]))]
        ach = np.array([float(r[ax]) for r in ok])
        rmse = np.array([float(r["rmse_" + ax]) for r in ok])
        drifts = np.array([float(r["heading_drift_deg"]) for r in ok
                           if not np.isnan(float(r["heading_drift_deg"]))])
        out.append(dict(
            name=name, ax=ax, cmd=cmd[main_axis(cmd)],
            fall=float(np.mean([float(r["fell"]) for r in rs])),
            ach=ms(ach), rmse=ms(rmse),
            drift=ms(drifts),              # 带符号：看整体往哪边偏
            absdrift=ms(np.abs(drifts)),   # 绝对值：看偏得多厉害，左右不会互相抵消
            pitch=ms(np.array([float(r.get("pitch_deg", "nan")) for r in ok]))
        ))
    return out


def print_summary(title, summary):
    print("\n" + title)
    print("%-15s %-4s %5s %5s %16s %16s %16s %10s" %
          ("condition", "axis", "cmd", "fall", "actual", "rmse", "|drift|(deg)", "pitch(deg)"))
    for s in summary:
        print("%-15s %-4s %5.2f %4.0f%% %8.3f±%-7.3f %8.3f±%-7.3f %8.1f±%-7.1f %10.1f" % (
            s["name"], s["ax"], s["cmd"], s["fall"] * 100,
            *s["ach"], *s["rmse"], *s["absdrift"], s["pitch"][0]))


def compare(paths):
    tables = []
    for p in paths:
        with open(p) as f:
            tables.append((os.path.basename(p), summarize(list(csv.DictReader(f)))))
    print("\n实际速度±标准差 / RMSE / 摔倒率 / |航向漂移|（绝对值平均）")
    header = "%-15s %5s" % ("condition", "cmd")
    for tag, _ in tables:
        header += " | %-33s" % tag[:33]
    print(header)
    for i, s0 in enumerate(tables[0][1]):
        line = "%-15s %5.2f" % (s0["name"], s0["cmd"])
        for _, summ in tables:
            s = summ[i]
            line += " | %5.2f±%4.2f / %5.3f / %3.0f%% / %5.1f" % (
                s["ach"][0], s["ach"][1], s["rmse"][0], s["fall"] * 100, s["absdrift"][0])
        print(line)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--vec-normalize")
    p.add_argument("--xml", default="assets/unitree_go2/scene_slope.xml")
    p.add_argument("--tag", default="model")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--steps", type=int, default=400)    # 400 步 = 8 秒
    p.add_argument("--settle", type=int, default=50)    # 前 1 秒不计入
    p.add_argument("--outdir", default="experiments")
    p.add_argument("--compare", nargs="+")
    args = p.parse_args()

    if args.compare:
        compare(args.compare)
        return
    if not args.model or not args.vec_normalize:
        p.error("需要 --model 和 --vec-normalize")
    if not os.path.exists(args.vec_normalize):
        p.error("找不到归一化统计量文件：%s" % args.vec_normalize)

    predict = load_policy(args.model, args.vec_normalize)
    from stable_baselines3 import PPO
    obs_dim = PPO.load(args.model, device="cpu").observation_space.shape[0]
    print("模型观测维度：%d（%s地面法向）" % (obs_dim, "含" if obs_dim == 53 else "不含"))
    env = Go2Env(xml_path=args.xml, randomize_dynamics=False, push_enabled=False,
                 terrain_obs=(obs_dim == 53),
                 command_resample_interval_s=0.0,   # 指令由评估脚本控制，不自动重采样
                 max_episode_steps=args.steps + 10)

    rows = []
    for name, x0, yaw0, cmd in CONDITIONS:
        for seed in range(args.seeds):
            r = run_trial(env, predict, x0, yaw0, cmd, args.steps, args.settle, seed)
            r.update(condition=name, seed=seed)
            rows.append(r)
        print("  done: %s" % name)

    os.makedirs(args.outdir, exist_ok=True)
    path = os.path.join(args.outdir, "eval_%s.csv" % args.tag)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print_summary("[%s]  %d seeds × %d 秒" % (args.tag, args.seeds, args.steps // 50),
                  summarize(rows))
    print("\n已保存：%s" % path)


if __name__ == "__main__":
    main()
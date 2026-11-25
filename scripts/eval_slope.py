"""斜坡项目的定量评估。

在固定条件下（地形 × 朝向 × 指令）测量：速度跟踪、摔倒率、航向漂移、俯仰角、位移。
每个条件用多个随机种子重复，结果打印成表格并保存为 CSV，方便不同模型对比。

用法：
  # 评估一个模型（自动识别 50 维 / 53 维观测）
  python scripts/eval_slope.py --model models/slope_v3_final.zip \
      --vec-normalize models/slope_v3_vecnormalize.pkl \
      --xml assets/unitree_go2/scene_slope20.xml --tag slope_v3_20

  # 开启朝向闭环（部署端的朝向保持，不需要重新训练）
  python scripts/eval_slope.py ... --heading-hold --tag slope_v3_20_hold

  # 对比多个 CSV（按条件名对齐，旧 CSV 缺少的条件显示"无数据"）
  python scripts/eval_slope.py --compare experiments/eval_a.csv experiments/eval_b.csv

依赖 go2_env.py：reset 支持 options={"yaw": ...}；terrain_obs 参数（v3）。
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
    ("flat_stand",     FLAT_X,  0.0,       (0.0, 0.0, 0.0)),  # 平地原地站立（看会不会自己挪动）
    ("slope_stand",    SLOPE_X, 0.0,       (0.0, 0.0, 0.0)),  # 斜坡上原地站立，正对上坡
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
    """机身 x 轴在水平面上的朝向（弧度）。正方向 = 逆时针 = 向左转。"""
    R = _rotmat(env)
    return float(np.arctan2(R[3], R[0]))   # R[1,0], R[0,0]


def pitch_deg(env):
    """机身俯仰角（度），相对水平面。正值 = 抬头（前高后低）。"""
    R = _rotmat(env)
    return float(np.degrees(np.arcsin(np.clip(R[6], -1.0, 1.0))))  # R[2,0]：机身 x 轴的竖直分量


def run_trial(env, predict, x0, yaw0, cmd, steps, settle, seed,
              heading_hold=False, kp=1.0, wz_max=1.0, ki=0.0):
    env.spawn_x_range = (x0, x0)
    env.spawn_y_range = (0.0, 0.0)
    obs, _ = env.reset(seed=seed, options={"yaw": yaw0})
    gait = "stand" if np.linalg.norm(cmd) < 0.1 else "trot"
    env.set_command(lin_vel_x=cmd[0], lin_vel_y=cmd[1], ang_vel_yaw=cmd[2], gait=gait)
    h0 = heading(env)
    p0 = env.data.qpos[:2].copy()
    # 朝向闭环只用于"不转向、不站立"的指令；目标朝向 = 起始朝向
    hold = heading_hold and cmd[2] == 0.0 and gait != "stand"

    vel, heights, pitches, nerr = [], [], [], []
    fell = False
    integ = 0.0                                   # 朝向误差的积分（PI 的 I 项）
    i_lim = 0.5 / ki if ki > 0 else 0.0           # 抗饱和：积分项贡献最多 ±0.5 rad/s
    for i in range(steps):
        if hold:
            err = h0 - heading(env)
            err = float(np.arctan2(np.sin(err), np.cos(err)))        # 包到 [-π, π]
            integ = float(np.clip(integ + err * env.dt, -i_lim, i_lim))
            env.command.ang_vel_yaw = float(np.clip(kp * err + ki * integ, -wz_max, wz_max))
            obs = env._get_obs()                                      # 让观测里的指令立即生效
        obs, _, terminated, truncated, info = env.step(predict(obs))
        if i >= settle:  # 前 settle 步是起步过渡，不计入
            vel.append([info["lin_vel_b"][0], info["lin_vel_b"][1], info["ang_vel_b"][2]])
            heights.append(info["base_height"])
            pitches.append(pitch_deg(env))
            if "normal_err_deg" in info:          # v4a：估计法向与真值的夹角
                nerr.append(info["normal_err_deg"])
        if terminated:
            fell = True
            break
        if truncated:
            break

    row = dict(fell=int(fell), cmd_vx=cmd[0], cmd_vy=cmd[1], cmd_wz=cmd[2])
    if not vel:  # 起步阶段就摔了
        row.update({k: float("nan") for k in NAN_KEYS})
        return row
    v = np.array(vel)
    c = np.array(cmd)  # 朝向闭环时实际 wz 指令在变；rmse_wz 仍相对原指令计算
    rmse = np.sqrt(np.mean((v - c) ** 2, axis=0))
    # 航向漂移只对"不转向"的指令有意义；正值 = 向左偏
    if cmd[2] == 0.0:
        d = heading(env) - h0
        drift = float(np.degrees(np.arctan2(np.sin(d), np.cos(d))))
    else:
        drift = float("nan")
    # 总位移，投影到起始朝向坐标系：前进为正，向左为正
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
    return int(np.argmax(np.abs(cmd)))  # 0 = vx, 1 = vy, 2 = wz；全零时为 vx


def _ms(a):
    """返回 (均值, 标准差)，忽略 nan。"""
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return (float(a.mean()), float(a.std())) if len(a) else (float("nan"), float("nan"))


def _col(rs, key):
    """取一列数值；旧 CSV 没有这一列时返回 nan。"""
    def val(v):
        return float("nan") if v is None or v == "" else float(v)   # 注意 0.0 是有效值，不能当成缺失
    return np.array([val(r.get(key)) for r in rs])


def summarize(rows):
    """按条件汇总，返回 {条件名: 统计量}。"""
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
            drift=_ms(drifts),              # 带符号：看整体往哪边偏（正 = 左）
            absdrift=_ms(np.abs(drifts)),   # 绝对值：看偏得多厉害
            pitch=_ms(_col(ok, "pitch_deg")),
            left=_ms(_col(ok, "disp_left")),  # 向左的位移（米），正 = 左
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
    """v4a：每个条件的地面法向估计误差（度）。只统计 settle 之后的步。"""
    print("\n地面法向估计误差（估计值与真值的夹角，度）")
    print("%-15s %10s %10s" % ("condition", "平均", "90%分位"))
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
    print("\n实际速度±标准差 / RMSE / 摔倒率 / 航向漂移（带符号，度，正=左）/ 左移（米）")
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
    p.add_argument("--steps", type=int, default=400)    # 400 步 = 8 秒
    p.add_argument("--settle", type=int, default=50)    # 前 1 秒不计入
    p.add_argument("--outdir", default="experiments")
    p.add_argument("--heading-hold", action="store_true",
                   help="不转向的指令使用朝向闭环：wz = kp × 误差 + ki × 误差积分（限幅）")
    p.add_argument("--heading-kp", type=float, default=1.0)
    p.add_argument("--heading-max", type=float, default=1.0)
    p.add_argument("--heading-ki", type=float, default=0.0,
                   help="朝向闭环的积分增益；0 表示纯 P 控制")
    p.add_argument("--terrain-est", action="store_true",
                   help="v4a：观测里的地面法向用估计值（脚的位置拟合平面），而不是仿真真值")
    p.add_argument("--est-tau", type=float, default=0.3,
                   help="估计器的遗忘时间常数（秒）")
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
    if args.heading_hold:
        print("朝向闭环：开启（kp=%.2f，ki=%.2f，|wz| ≤ %.2f）"
              % (args.heading_kp, args.heading_ki, args.heading_max))

    if args.terrain_est and obs_dim != 53:
        p.error("--terrain-est 只适用于 53 维观测的模型")
    if obs_dim == 53:
        print("地面法向：%s（估计器 tau = %.2f s）"
              % ("估计值（v4a）" if args.terrain_est else "仿真真值（v3）", args.est_tau))
    env = Go2Env(xml_path=args.xml, randomize_dynamics=False, push_enabled=False,
                 terrain_obs=(obs_dim == 53),
                 terrain_obs_source=("estimated" if args.terrain_est else "true"),
                 estimate_terrain=(obs_dim == 53),   # 53 维模型总是运行估计器，报告估计误差
                 estimator_tau=args.est_tau,
                 command_resample_interval_s=0.0,   # 指令由评估脚本控制，不自动重采样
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

    print_summary("[%s]  %d seeds × %d 秒" % (args.tag, args.seeds, args.steps // 50),
                  summarize(rows))
    if obs_dim == 53:
        print_normal_error(rows)
    print("\n已保存：%s" % path)


if __name__ == "__main__":
    main()
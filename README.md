# Go2 Slope Locomotion: Privileged Terrain Information and Its Geometric Replacement

A Unitree Go2 policy (MuJoCo + PPO) that tracks velocity commands (forward `vx`, lateral `vy`, yaw rate `ωz`) on terrain made of flat ground joined to a ramp of random slope. Policies are trained on slopes of 0°–20° and tested at 25°, which is outside the training range. The final system is a policy trained with the ground-truth terrain normal in its observation. At deployment the terrain normal comes from a geometric estimator that uses only joint angles, foot contacts and IMU orientation.

![Final system on a 20° slope](docs/media/demo.gif)

*Final system (v3 policy + estimated terrain normal + PI heading hold) on a 20° slope, one continuous run: (1) walk forward from flat ground up onto the slope, crossing the flat/slope boundary; (2) turn 180° in place on the slope; (3) walk back down onto flat ground; (4) strafe sideways on flat ground. Each segment follows a scripted velocity command; the current action is shown in the top-left corner.*

**Highlights**

- Adding the terrain normal to the observation doubles 20° uphill speed, from 0.21 to 0.43 m/s (command 0.5). At 25°, uphill speed rises from 0.02 to 0.27 m/s.
- Replacing the ground-truth normal with an estimate from forward kinematics and foot contacts costs almost nothing: 25° uphill speed goes from 0.27 to 0.26 m/s, with no falls. Estimation error is below 0.5° on planar ground.
- A deployment-side PI heading controller cuts heading drift on a 25° climb from +53.0° to −0.1° without retraining.
- Training directly on the estimated normal (v4b, 2 seeds) matches v4a inside the training range but drops to 0.06 / 0.11 m/s uphill at 25°. Feeding v4b the ground-truth normal does not fix this, so it is not an estimation-error problem.

**Motivation.** The original flat-ground policy, on a 10° ramp with a 0.5 m/s command, climbs at only 0.22 m/s and overspeeds to 0.71 m/s downhill.

## Versions

| Name | Normal in observation (training) | Normal in observation (deployment) | Model | Config |
|---|---|---|---|---|
| v2 | none (50-D observation) | none | `models/slope_v2_final.zip` | `configs/training_config_v2.yaml` |
| v3 | ground truth (53-D) | ground truth | `models/slope_v3_final.zip` | `configs/training_config_v3.yaml` |
| **v4a** | ground truth | **geometric estimate** | same as v3 | same as v3 (`--terrain-est` at evaluation) |
| v4b | geometric estimate | geometric estimate | `models/slope_v4b_final.zip` (seed0), `models/slope_v4b_seed1_final.zip` (seed1) | `configs/training_config_v4b.yaml` |

Every model has a matching `*_vecnormalize.pkl`. All versions share the same rewards, PPO hyperparameters and training length (18 M steps). v2 already randomizes the slope angle for each episode. v3 adds the 3-D body-frame terrain normal to the observation.

The final model (`models/slope_v3_final.zip`, used by both v3 and v4a) is included in the repository, so evaluation and playback run out of the box. Models for v2 and v4b are not included; train them with the commands in Usage.

## Setup

- **Terrain:** flat ground for x < 2 m and a ramp for x > 2 m; the ramp angle is drawn uniformly from 0°–20° every episode. Spawn position (x ∈ [−3, 6] m, y ∈ [−1, 1] m) and heading are random.
- **Observation (53-D):** projected gravity, base angular and linear velocity, joint positions and velocities, previous action, velocity command, gait clock, and the 3-D terrain normal in the body frame (v2 has no terrain normal: 50-D).
- **Action (12-D):** joint position offsets from the nominal pose (±0.40 rad), tracked by a PD controller (kp = 55, kd = 1.4). Control runs at 50 Hz, physics at 500 Hz.
- **Reward:** exponential-kernel tracking of the commanded (vx, vy, ωz), a gait-phase term for a trot schedule, foot air time and an alive bonus, and penalties on foot clearance error, orientation, base height, vertical and roll/pitch velocity, torque, action rate, joint acceleration, joint limits, collisions, foot slip and motion while standing (17 terms, unchanged from the original project).
- **Commands:** resampled every 5 s, 10% of them zero (stand); a curriculum widens the ranges up to vx ∈ [−0.70, 0.85] m/s, |vy| ≤ 0.4 m/s, |ωz| ≤ 1.5 rad/s.
- **Domain randomization:** friction ×[0.5, 1.4], payload −1 to +2 kg, PD gains ×[0.8, 1.2], random pushes up to 40 N.
- **Training:** Stable-Baselines3 PPO, 16 parallel environments, 18 M steps (about 1.7 h on CPU), episodes of 20 s that end on a fall.

## 1. Main Results

v4a matches the privileged policy v3 within 0.01 m/s on every slope in this table, and neither falls even at 25°. v4b is close to both at 20° but falls far behind at 25°.

| Policy | Normal (train) | Normal (deploy) | 20° uphill | 25° uphill | 20° flat→slope | 25° falls |
|---|---|---|---|---|---|---|
| v2 | — | — | 0.21 | 0.02 | 0.35 | slope turn 80%, flat→slope 20% |
| v3 | ground truth | ground truth | 0.43 | 0.27 | 0.46 | 0% |
| **v4a** | ground truth | estimated | **0.44** | **0.26** | **0.45** | **0%** |
| v4b (seed0 / seed1) | estimated | estimated | 0.39 / 0.43 | 0.06 / 0.11 | 0.42 / 0.44 | 0% / across-slope 40%, lateral 20% |

Speeds are in m/s along the commanded axis, for a 0.5 m/s command. Each cell averages 5 seeds × 8 s, with the first 1 s excluded. All policies run with the PI heading controller (Section 4). 25° is outside the training range. No policy falls in any condition at 10° or 20°; falls occur only at 25°, and the "25° falls" column covers all 8 conditions on or crossing the slope. A v3 policy retrained with a second seed gives consistent uphill results (25°: 0.27 vs 0.29).

## 2. Uphill Speed vs. Slope

![Uphill speed vs. slope](docs/media/uphill_vs_slope.png)

Without terrain information, v2 slows steadily as the slope grows. With the terrain normal, v3 and v4a (the two lines overlap) still reach 0.43 m/s at 20° and generalize partly to 25°. v4b stays close to them up to 20° but falls off sharply past the training range. Its error bars mark the two seeds.

## 3. Geometric Terrain-Normal Estimation

The estimate is accurate to within 0.5° on planar ground. It degrades only at the flat-to-slope boundary, and even there the closed-loop policy loses almost no performance.

**Method.** The estimator uses only joint angles $q$ (encoders), foot contacts $c$ (foot force sensors) and base orientation $R$ (IMU).

- Forward kinematics gives each foot's position in the body frame: $p_i^B = \mathrm{FK}_i(q)$.
- The segment between two feet in stance lies in the ground plane. Rotate it into world orientation; no position is needed: $v_{ij} = R(p_i^B - p_j^B)$.
- Accumulate these segments with exponential forgetting, $\tau = 0.3$ s:

$$M \leftarrow e^{-\Delta t/\tau} M + \sum_{(i,j)\ \text{in stance}} v_{ij} v_{ij}^\top$$

- The normal is the direction most perpendicular to all segments, which is the eigenvector of the smallest eigenvalue of $M$:

$$n^W = \arg\min_{\|n\|=1} n^\top M n, \quad n_z > 0, \qquad n^B = R^\top n^W$$

In a trot only one diagonal pair is in stance at a time, and a single segment cannot define a plane; the two diagonals alternate, so accumulating segments over time determines the plane within about 0.25 s. Code: [`envs/terrain_estimator.py`](envs/terrain_estimator.py).

**Accuracy.** Each value is the angle between the estimated and the true terrain normal, in degrees, given as *mean / p90* (90% of control steps have an error below the p90 value). *Open loop*: the policy acts on the true normal and the estimator only runs alongside, so this measures the estimator alone. *Closed loop*: the policy acts on the estimate (v4a), as in deployment.

On **flat ground** the error is 0.1 / 0.2 in both settings.

On scenes with a ramp, by ramp angle:

| Where the robot walks | Setting | 10° ramp | 20° ramp | 25° ramp |
|---|---|---|---|---|
| On the slope | open loop | 0.2 / 0.2 | 0.3 / 0.5 | 0.4 / 0.5 |
| On the slope | closed loop | 0.2 / 0.2 | 0.3 / 0.4 | 0.4 / 0.5 |
| Crossing flat ↔ slope | open loop | 0.7 / 1.9 | 1.5 / 3.8 | 1.8 / 5.4 |
| Crossing flat ↔ slope | closed loop | 0.8 / 2.1 | 1.6 / 5.4 | 2.1 / 8.1 |

On flat ground and on the slope the error stays below 0.5°. It grows only while crossing the boundary: for a moment the front and hind feet stand on two different planes, so the fitted normal is a blend of both, and the 0.3 s memory keeps old foot segments for a short while. This error is brief, so the mean rises only slightly while the p90 rises more. Even so, closed-loop performance matches the ground-truth policy (25° uphill: 0.26 vs 0.27 m/s).

## 4. PI Heading Hold (Deployment Layer)

Under a zero yaw-rate command, the policy has a small constant yaw bias. Steep slopes amplify this bias. Absolute heading is not in the observation, so the policy cannot correct accumulated drift. A P controller on heading leaves a steady-state error, and an integral term removes it.

$$e = \mathrm{wrap}(\psi_{\text{target}} - \psi), \qquad \omega_z^{\text{cmd}} = \mathrm{clip}\Big(k_p e + k_i \int e \mathrm{d}t,\ \pm\omega_{\max}\Big)$$

The gains are $k_p = 2$ and $k_i = 2$, with $\omega_{\max} = 1$ rad/s. The integral contribution is limited to $|k_i \int e \mathrm{d}t| \le 0.5$ rad/s. The controller is active only when no yaw rate is commanded and the robot is not standing.

Results on 25° (v3 policy, ground-truth normal; with the estimated normal the PI result is the same, −0.1° uphill drift):

| | No hold | P (kp = 2) | PI (kp = 2, ki = 2) |
|---|---|---|---|
| Uphill heading drift (deg) | +53.0 | +4.9 | −0.1 |
| Flat→slope heading drift (deg) | +28.9 | +4.9 | −0.3 |
| Uphill speed (m/s) | 0.30 | 0.27 | 0.27 |

Without the hold, the robot turns diagonally across the slope. A diagonal path is less steep, which accounts for the slightly higher speed in the no-hold column.

![No hold (left) vs. PI heading hold (right)](docs/media/pi_compare.gif)

*25° slope, uphill command (vx = 0.5 m/s), same start and same policy (v3 + estimated normal). Left: no heading hold, the robot gradually turns off course. Right: PI heading hold keeps the heading. Green line: intended path; red line: actual trajectory.*

## 5. Training on Estimated Normals (v4b): A Regression and Its Analysis

Training on the estimated normal did not help. Two seeds match v4a inside the training range but regress clearly on the 25° climb.

**25° uphill speed (m/s), by normal source at deployment:**

| Policy | estimated | ground truth | blinded (always flat) |
|---|---|---|---|
| v3 | 0.26 | 0.27 | −0.06 |
| v4b seed0 | 0.06 | 0.05 | −0.41 |
| v4b seed1 | 0.11 | 0.16 | −0.33 |

The v3 "estimated" column is v4a. With the normal blinded, all three policies fall in many 25° slope conditions, with 100% falls in 4, 2 and 6 conditions respectively.

**Posture on the 25° climb** (trials without a fall):

| Policy | Base height (m) | Pitch (deg) | Uphill speed (m/s) |
|---|---|---|---|
| v3 | 0.262 | 13.9 | 0.27 |
| v4a | 0.262 | 14.0 | 0.26 |
| v4b seed0 | 0.276 | 18.2 | 0.06 |
| v4b seed1 | 0.284 | 16.6 | 0.11 |

**Analysis**

- **Deployment-time estimation error is ruled out.** Given the ground-truth normal, v4b still climbs poorly.
- **"The policy ignores the normal" is ruled out.** With the normal blinded, v4b degrades as severely as v3.
- **Training observations differ in only two ways:**
  - At the start of each episode the estimate needs 1–11 control steps to converge. Until then it reports flat ground, so on a ramp spawn its error equals the slope angle.
  - At the flat/slope boundary the estimate lags by about 0.3 s.

  Early in training, episodes are short, so these wrong inputs make up a larger share of the data. *Hypothesis:* this is what shifts v4b's learned behavior.
- **Observation:** the regressed policies stand higher and pitch closer to the slope surface. Whether this posture causes the slowdown has not been tested.
- **Possible fix (untested):** let the estimator converge after spawning before the policy takes control.


## 6. Limitations

- **Side-slip:** PI corrects heading only. When crossing a steep slope, the body drifts sideways downhill. Fixing this needs position or odometry feedback.
- **Standing drift:** under a zero command the robot slowly yaws in place. The original flat-ground policy does this too.
- **Planar terrain only:** the estimator assumes locally planar ground. It does not handle stairs or rubble.
- **25° is out of range:** uphill speed there is about half the command.
- **Base linear velocity:** as in the original project, the policy observes the base linear velocity directly from the simulator; on hardware it would come from a state estimator (IMU + leg odometry).

## 7. Repository Layout

*(new)* = added in this project, *(modified)* = changed from the original project, *(original)* = unchanged from [quadruped-rl-locomotion](https://github.com/N1CKX-MU/quadruped-rl-locomotion).

```
go2-slope/
├── assets/unitree_go2/
│   ├── go2.xml, scene.xml, ...       Go2 model from MuJoCo Menagerie (original, with its LICENSE)
│   └── scene_slope*.xml              flat + ramp scenes: 10° (scene_slope.xml), 5°, 15°, 20°, 25° (new)
├── configs/
│   ├── training_config.yaml          default config read by train.py (modified)
│   └── training_config_v{2,3,4b}.yaml  configs of the versions above (new)
├── envs/
│   ├── go2_env.py                    Gymnasium env (modified: terrain, ground-relative heights, terrain normal in observation, estimator interface)
│   ├── terrain.py                    ground height / normal queries, per-episode slope (new)
│   ├── terrain_estimator.py          geometric terrain-normal estimator (new)
│   ├── rewards.py, gait.py, commands.py, paths.py  (original)
├── callbacks/                        command curriculum, logging (original)
├── scripts/
│   ├── train.py                      PPO training (original)
│   ├── eval_slope.py                 fixed-condition slope evaluation, CSV output, --compare (new)
│   ├── record_slope.py               records evaluation conditions to video (new)
│   ├── play.py                       interactive teleop (modified: heading hold, terrain-normal options)
│   ├── check_env.py                  environment sanity check (modified)
│   ├── evaluate.py                   original flat-ground evaluation (original)
│   └── check_terrain.py, ramp_params.py  helper scripts (new)
├── docs/media/                       figures and GIFs
└── requirements.txt
```

## 8. Installation

Tested on Ubuntu 22.04 (WSL2) with Python 3.10.12. No GPU is required: MuJoCo simulation runs on the CPU.

```bash
git clone https://github.com/chengz-rob/go2-slope.git && cd go2-slope
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/check_env.py      # expect "observation dim : 53" and "All checks passed."
```

The default `torch` wheel pulls in CUDA libraries, and the environment comes to about 6 GB. To install a CPU-only build instead, run `pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu` before installing `requirements.txt`.

## 9. Usage

**Training.** One run takes about 1.7 h on an i9-14900HX CPU with 16 parallel environments.

```bash
python scripts/train.py --config configs/training_config_v3.yaml  --timesteps 18000000 --run-name slope_v3   # v4a reuses this model
python scripts/train.py --config configs/training_config_v4b.yaml --timesteps 18000000 --run-name slope_v4b
```

**Evaluation.** Both commands run the fixed evaluation conditions on the 25° scene with the PI heading controller enabled.

```bash
# v4a: geometrically estimated normal
python scripts/eval_slope.py --model models/slope_v3_final.zip \
    --vec-normalize models/slope_v3_vecnormalize.pkl \
    --xml assets/unitree_go2/scene_slope25.xml \
    --terrain-est --heading-hold --heading-kp 2.0 --heading-ki 2.0 --tag v4a_25

# v3: privileged ground-truth normal
python scripts/eval_slope.py --model models/slope_v3_final.zip \
    --vec-normalize models/slope_v3_vecnormalize.pkl \
    --xml assets/unitree_go2/scene_slope25.xml \
    --heading-hold --heading-kp 2.0 --heading-ki 2.0 --tag v3_25
```

Results are saved to `experiments/eval_<tag>.csv`.

**Interactive playback.** Drive the final system on the 25° scene with the keyboard.

```bash
python scripts/play.py --model models/slope_v3_final.zip \
    --xml assets/unitree_go2/scene_slope25.xml \
    --terrain-obs --terrain-est --heading-hold
```

| Key | Action |
|---|---|
| W / S | forward / backward |
| A / D | strafe left / right |
| Q / E | turn left / right |
| Space | stop |
| R | reset |
| P | print state |
| 1–5 | gait |
| [ / ] | gait frequency |
| - / = | base height |

## 10. Acknowledgements

- [N1CKX-MU/quadruped-rl-locomotion](https://github.com/N1CKX-MU/quadruped-rl-locomotion): the environment, rewards, gait and command code, and the training scripts this project builds on. Files marked *(original)* or *(modified)* above come from that project. That project has no license file, so all rights to the code taken from it remain with its author. If the author would prefer this repository not to be public, please open an issue and I will take it down.
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): the Unitree Go2 model, under the license in `assets/unitree_go2/LICENSE`.
- [MuJoCo](https://mujoco.org/), [Gymnasium](https://gymnasium.farama.org/) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).

"""Slope terrain self-check: run before training to verify the terrain, spawn
positions, contacts and height computations.

    python scripts/check_terrain.py           # numeric checks
    python scripts/check_terrain.py --view    # also open a viewer window
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from envs.go2_env import Go2Env  # noqa: E402

XML = "assets/unitree_go2/scene_slope.xml"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--view", action="store_true")
    args = p.parse_args()

    env = Go2Env(xml_path=XML, push_enabled=False)
    t = env.terrain
    x0 = 2.0  # boundary line position, must match the XML
    print("slope angle = %.2f°" % np.degrees(t.slope_angle))

    print("\n[1] Ground height function")
    for x in [-2.0, 0.0, 1.99, 2.0, 2.5, 5.0, 10.0]:
        expect = max(0.0, (x - x0) * np.tan(t.slope_angle))
        got = t.height(x, 0.0)
        flag = "OK" if abs(got - expect) < 1e-3 else "!!! WRONG"
        print("  x=%6.2f  ground height %.4f  expected %.4f  %s" % (x, got, expect, flag))

    print("\n[2] Different spawn positions, stand for 2 s with zero action")
    for sx in [-2.0, 1.5, 2.0, 2.3, 3.0, 5.0]:
        env.spawn_x_range = (sx, sx)
        env.spawn_y_range = (0.0, 0.0)
        env.reset(seed=0)
        feet0 = env._feet_height() - env.foot_radius
        h0 = env._base_height()
        fell = False
        for _ in range(100):  # 100 steps = 2 s
            _, _, term, _, _ = env.step(np.zeros(12))
            if term:
                fell = True
                break
        contacts, _, _ = env._contact_state()
        print("  spawn x=%4.1f | at spawn: base height %.3f, feet clearance %s | after 2 s: base height %.3f, feet in contact %d/4 | %s"
              % (sx, h0, np.round(feet0, 3), env._base_height(), int(contacts.sum()),
                 "FELL!" if fell else "standing"))

    if args.view:
        import mujoco.viewer
        env.spawn_x_range = (1.0, 1.0)
        env.reset(seed=1)
        with mujoco.viewer.launch_passive(env.model, env.data) as v:
            while v.is_running():
                _, _, term, _, _ = env.step(np.zeros(12))
                if term:
                    env.reset()
                v.sync()
                time.sleep(env.dt)


if __name__ == "__main__":
    main()
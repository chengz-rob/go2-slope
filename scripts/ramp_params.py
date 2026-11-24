"""计算斜坡 geom 的 pos 和 quat。用法：python scripts/ramp_params.py 15"""
import sys
import numpy as np

deg = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
a, x0, L, h = np.radians(deg), 2.0, 15.0, 0.05   # 坡度、交界线位置、半长、半厚（和 XML 的 size 一致）
print('坡度 %.1f°，把下面两个值填进 scene_slope.xml 的 ramp：' % deg)
print('pos="%.4f 0 %.4f"' % (x0 + L*np.cos(a) + h*np.sin(a), L*np.sin(a) - h*np.cos(a)))
print('quat="%.6f 0 %.6f 0"' % (np.cos(-a/2), np.sin(-a/2)))
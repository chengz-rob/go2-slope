"""Compute pos and quat of the ramp geom. Usage: python scripts/ramp_params.py 15"""
import sys
import numpy as np

deg = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
a, x0, L, h = np.radians(deg), 2.0, 15.0, 0.05   # slope, boundary position, half-length, half-thickness (must match size in the XML)
print('slope %.1f deg; put these two values into the ramp geom of scene_slope.xml:' % deg)
print('pos="%.4f 0 %.4f"' % (x0 + L*np.cos(a) + h*np.sin(a), L*np.sin(a) - h*np.cos(a)))
print('quat="%.6f 0 %.6f 0"' % (np.cos(-a/2), np.sin(-a/2)))
"""Minimal test to diagnose the constraint correction ratio."""
from mannrs import Stencil, Constraint
import numpy as np
from scipy.interpolate import RegularGridInterpolator

params = {"L": 33.6, "gamma": 3.9, "Lx": 300.0, "Ly": 260.0, "Lz": 260.0, "Nx": 32, "Ny": 31, "Nz": 31}
ae, seed = 0.01863, 1

# Build unconstrained
uncon = Stencil(**params).build()
wf0 = uncon.turbulence(ae, seed)
x, y, z = uncon.get_axes()
interp0 = RegularGridInterpolator((x, y, z), wf0.U, method='linear')

print(f"x: [{x[0]:.3f}, {x[1]:.3f}, ..., {x[-1]:.3f}], dx={x[1]-x[0]:.4f}, Lx/Nx={params['Lx']/params['Nx']:.4f}")
print(f"y: [{y[0]:.3f}, {y[1]:.3f}, ..., {y[-1]:.3f}], dy={y[1]-y[0]:.4f}, Ly/Ny={params['Ly']/params['Ny']:.4f}")
print(f"z: [{z[0]:.3f}, {z[1]:.3f}, ..., {z[-1]:.3f}], dz={z[1]-z[0]:.4f}, Lz/Nz={params['Lz']/params['Nz']:.4f}")

# Test constraints at various positions
test_points = [
    ("origin", 0.0, 0.0, 0.0),
    ("grid_x1_y0_z0", x[1], 0.0, 0.0),
    ("grid_x0_y1_z0", 0.0, y[1], 0.0),
    ("grid_x0_y0_z1", 0.0, 0.0, z[1]),
    ("mid_y", 0.0, y[15], z[3]),
    ("off_grid", 0.0, 50.0, 50.0),
]

for label, cx, cy, cz in test_points:
    c = Constraint(x=cx, y=cy, z=cz, u=-2.0)
    try:
        inst = Stencil(**params).constrain([c], spectral_compression_target=0.0).build()
        wf = inst.turbulence(ae, seed)
        interp = RegularGridInterpolator((x, y, z), wf.U, method='linear')
        u_con = interp([cx, cy, cz])[0]
        u_uncon = interp0([cx, cy, cz])[0]
        corr = u_con - u_uncon
        need = c.u - u_uncon
        ratio = corr / need if abs(need) > 1e-6 else float('nan')
        print(f"  {label:20s}: ratio={ratio:.6f}")
    except Exception as e:
        print(f"  {label:20s}: ERROR {e}")

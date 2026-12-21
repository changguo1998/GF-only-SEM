import numpy as np
title = "loh3_point_force"
nx_elements = 50
ny_elements = 50
polynomial_order = 4
output_dt_s = 0.050000000000000003
total_duration_s = 6
cfl_safety = 0.5
log_stride = 100
restart_dt_s = 0
storage_limit_gb = 320
record_depth_max_m = 15000
n_ranks = 8
source_x_m = 12500
source_y_m = 12500
source_z_m = 2000
source_force_amplitude_n = 1e+18
f0_for_pml_hz = 1
lx, ly, lz = 25000, 25000, 15000
nz_elements = round(lz * nx_elements / lx)
snapshot_precision = 'float32'
tilex_elements = [40]
tiley_elements = [40]
pml_thickness = dict(xmin=5, xmax=5, ymin=5, ymax=5, zmin=0, zmax=5)
def stf_func(time_s):
    phase = np.pi * (time_s - 1.2)
    return source_force_amplitude_n * (1 - 2*phase**2) * np.exp(-phase**2)
interface_depth_m = 1000
def vp_m_s(x, y, z): return np.where(z <= interface_depth_m, 4000, 6000)
def vs_m_s(x, y, z): return np.where(z <= interface_depth_m, 2000, 3464)
def density_kg_m3(x, y, z): return np.where(z <= interface_depth_m, 2600, 2700)
def q_mu(z): return np.where(z <= interface_depth_m, 40, 69.299999999999997)
q_kappa = 1000000000
n_sls = 3
attenuation_reference_frequency_hz = 2.5

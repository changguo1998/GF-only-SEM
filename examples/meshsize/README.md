# Mesh-size study: fullspace 18 / 20 / 22 / 24 / 28

五组网格固定 18 km 域、震源坐标、频率、时长及目标采样点，改变空间分辨率。
PML 取整数层，厚度约为 4.91～5.40 km。CFL 时间步与最近 GLL 点也可能变化。
比较时应使用回波前的相同时间窗，在实际采样坐标求参考解。

另有[固定 26 个实际采样点的三网格对照](../../results/elastic/README.md)，使用中心垂直点力，与本组偏心震源的结果分开记录。

**28³ is the agreed ceiling** — no denser grids will be added. Memory is the
binding constraint: estimated postprocess peak ~57 GB at 28³ vs ~89 GB for a
hypothetical 32³ on this 125 GB host.

## Layout

```
examples/meshsize/
├── gen_grids.py               # single source of truth: writes all case dirs'
│                              #   config.py + config_user_fullspace.cpp and
│                              #   receivers_fixed.npy
├── receivers_fixed.npy        # 64 fixed receiver points, seed 0,
│                              #   uniform in [5500, 12500]³ m — the SAME
│                              #   physical locations compared on every grid
├── run_study.sh               # driver: each case pipeline + fixed-receiver
│                              #   analytical comparison + fullspace-cubic restore
├── results/                   # per-case logs + postprocess peak RSS
├── fullspace18/               # 1000 m elements, PML 5 (5.00 km)
├── fullspace20/               #  900 m elements, PML 6 (5.40 km)
├── fullspace22/               #  818 m elements, PML 6 (4.91 km)
├── fullspace24/               #  750 m elements, PML 7 (5.25 km)
└── fullspace28/               #  643 m elements, PML 8 (5.14 km) — coarsest ceiling
```

Each case dir is a self-contained example: `config.py`,
`config_user_fullspace.cpp`, `compare.sh`, `mesh_gen.py`, and its own
artifacts (`model.h5`, `config.h5`, `wavefields/`, `greenfun/`).

## Fixed parameters (identical in all five)

| parameter | value |
|-----------|-------|
| Domain | 18 km × 18 km × 18 km |
| GLL order | N=4 |
| 震源 | 五组均位于 (9375, 9375, 9375) m。24³ 网格上恰好位于单元中心 GLL 节点。 |
| Force | 1e20 N |
| STF | Ricker f0=1 Hz, t0=2 s, 8 s duration |
| 采样 | 输出间隔 0.01 s，8 s 共 800 帧。求解步长与快照步幅以预处理生成的 `config.h5` 为准。 |
| Material | vp=5000 / vs=3000 / rho=2700 |
| PML | ≈1.0 λp in meters (5.00 / 5.40 / 4.91 / 5.25 / 5.14 km) |
| Receivers | 64 fixed points; each grid compares at its NEAREST recorded GLL node, and the analytical solution is evaluated at that node's true coordinates |
| HDF5 | uncompressed (project rule, AGENTS.md / design-decisions §10) |

## Grid-varying parameters

| case | elements | elem. size | elem/λs | PML | interior | tiles |
|------|----------|-----------|---------|-----|----------|-------|
| 18 | 5832 | 1000 m | 3.0 | 5 | 8 elem | [2,2,2,2]² |
| 20 | 8000 | 900 m | 3.3 | 6 | 8 elem | [2,2,2,2]² |
| 22 | 10648 | 818 m | 3.7 | 6 | 10 elem | [2,2,3,3]² |
| 24 | 13824 | 750 m | 4.0 | 7 | 10 elem | [2,2,3,3]² |
| 28 | 21952 | 643 m | 4.7 | 8 | 12 elem | [3,3,3,3]² |

## How to run

```bash
# regenerate configs + fixed receivers from the single source
python3 examples/meshsize/gen_grids.py

# one case end-to-end (solver: CUDA elastic; postprocess MPI)
cd examples/meshsize/fullspace18 && bash compare.sh

# the whole study (all five cases + fixed-receiver comparison + logs)
bash examples/meshsize/run_study.sh
```

Parallelism follows the 16-core host: postprocess MPI ranks per grid are
18/20³ → 12 ranks, 22³/24³ → 4, 28³ → 3 (peak memory scales ~linearly
with surviving ranks — tile-local extraction, see
`docs/design/postprocess-tile-parallel.md`), all with a 64 GB cgroup cap.

## 验证状态

[网格与扩域研究](../../docs/test-reports/04-numerics/grid-convergence.md)说明复测方法。保留的 `results/peak.<n>.txt` 记录后处理内存峰值。

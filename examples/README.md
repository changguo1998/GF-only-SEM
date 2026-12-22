# Examples

End-to-end computation examples for gf-calculation.

## 单独执行正演

1. 先按根目录说明加载环境并构建 Debug 求解器。进入算例目录后执行
   `bash forward.sh --check` 可检查配置，不生成网格。执行 `bash forward.sh cpu`
   使用 MPI，`bash forward.sh cuda` 使用单卡。五网格组在各自的子目录执行。
   默认读取 `bin-debug/`，可用绝对路径 `GF_BIN_DIR` 指定其他目录。
1. 新脚本将网格、预处理文件和波场写入算例下的
   `build-forward-后端/物理类型/`，物理类型为 `elastic` 或 `viscoelastic`。
   同名运行目录已存在时停止，重算前需移走该目录。旧版对比脚本仍按原路径读取。
1. 既有的 `halfspace`、`layer`、`layer-shallow-source` 仍用无参数的
   `bash forward.sh`，后端在脚本中选择，输出在算例目录。纯 C++ 地表震源只支持
   CUDA，输出直接位于 `build-forward-cuda/`。周期平面波支持单进程 CPU、MPI 和单卡 CUDA。
1. 常规算例依次执行三个力方向。有限 Q 横波只执行 y 方向，分别生成弹性和黏弹性波场。
   [专项算例](forward-benchmarks/README.md)按对照设计选择方向。正演入口不执行格林函数提取或理论对比。

## 正演对照设计

| 编号 | 算例 | 保持不变的条件与比较方法 |
| ---: | --- | --- |
| 1 | `fullspace-cubic`、`fullspace-expanded`、`fullspace-40cube` | 边长依次为 18、28、40 km。固定 1 km 单元、五层 C-PML、8 s 时长和 0.05 s 输出间隔。各轴震源坐标均比域中心大 500 m。按相对震源坐标比较回波。 |
| 2 | [五网格研究](meshsize/README.md) | 固定域和物理震源坐标，改变分辨率。此组震源坐标与扩域组不同，不共用波场。 |
| 3 | `halfspace`、`layer`、`layer-shallow-source`、`layer-surface-source-cpp` | 统一 22×22×11 网格数量及 1 Hz 点力。均匀模型用 Lamb 解，分层模型用 PyFK。分层源深为 278、100、0 m，与下层激发的 LOH 点力算例互补。 |
| 4 | `finite-q-propagation`、[有限 Q 纵波](forward-benchmarks/README.md) | 共用波速、密度和峰值时刻 1.2 s 的 1 Hz 点力。横波组只开剪切损耗，纵波组只开体积损耗。两组分别与各自的弹性基线比较。 |
| 5 | `halfspace-50x50x25`、`layered-50x50x25` | 统一记录 10 s。跨模型对照时将两组 `GF_SOURCE_DEPTH_M` 都设为 100 m，避开 1 km 层界面。保留原有独立默认埋深。 |

大型模型的 Python 配置均设三个 SLS 机制，Qμ、Qκ 均为 1e9，供弹性极限对照。
实际执行还需选用对应求解器并写入衰减数据。现有深度扫描使用弹性求解器，不能据此判断有限 Q 精度。

## 完整算例的运行流程

```
mesh generation → preprocess (GLL + material + PML + SLS attenuation) →
forward solver → postprocess (Green's ftn extraction)
```

Python 预处理在配置同时提供 `q_mu` 和 `q_kappa` 时写入 SLS 数据，参考频率取
`attenuation_reference_frequency_hz`，未指定时使用 `f0_for_pml_hz`。
两种 Q 均可设为常数或接收 GLL 节点深度数组的函数。纯 C++ 预处理不自动写入这些数据。

## Finite-Q Propagation

`finite-q-propagation` is the small analytical attenuation/dispersion regression. It runs an
elastic baseline and a Qμ=20 viscoelastic y-force on a 20×14×14 full-space mesh, then compares
the finite-Q/elastic transfer between one and two S wavelengths against the exact complex SLS
Green function at 0.75–1.0 Hz. The x direction and time are a two-times scaling of the former
2 Hz case. The transverse section was widened from 12 to 14 km so its non-PML width exceeds
one S wavelength without changing the 1 km element size.

```bash
bash examples/finite-q-propagation/run.sh auto  # CUDA when available, else 2-rank CPU
bash examples/finite-q-propagation/run.sh cpu
bash examples/finite-q-propagation/run.sh cuda
```

[有限 Q 的理论依据与结果](../docs/test-reports/03-viscoelastic/attenuation.md)

## Half-Space

Homogeneous elastic half-space with a buried point force at 278 m depth.

同等计算规模的远场验证见 `halfspace-50x50x25/`：62,500个1 km单元、40×40×20 km
物理区、1 Hz偏置震源埋深1 km。该算例后处理长轴上的三个tile，覆盖2–14 km水平距离
及0–2 km接收深度，同时避免输出与验证无关的区域。
后续大范围网格研究统一以该几何和震源布置为基线，速度与密度模型可按研究目标替换。

| File | Purpose |
|------|---------|
| `halfspace/config.py` | Simulation configuration (Python config script) |
| `halfspace/mesh_gen.py` | Regular hex mesh generator (standalone) |
| `halfspace/compare.sh` | **Full validation pipeline** — SEM → analytic Lamb reference → comparison |
| `halfspace/reference.py` | Analytic Lamb (Johnson 1974) reference waveform (self-contained, no PYTHONPATH needed) |
| `halfspace/compare.py` | Compare reference vs SEM GreenFunctionLibrary result |
| `halfspace/setenv.sh` | Environment init (Spack MPI/Eigen/HDF5) |
| `halfspace/mesh.sh` | Stage 1: mesh generation |
| `halfspace/preprocess.sh` | Stage 2: GLL geometry, materials, PML, partition |
| `halfspace/forward.sh` | Stage 3: forward solver (3 force directions) — **solver switchable inside** (uncomment one) |
| `halfspace/postprocess.sh` | Stage 4: Green's function tile extraction |

**Quick start — full validation:**

```bash
# End-to-end: SEM pipeline → Lamb analytic reference → comparison plot
bash examples/halfspace/compare.sh

# Or step by step:
source examples/halfspace/setenv.sh
bash examples/halfspace/preprocess.sh   # Stage 1+2: mesh + preprocess
bash examples/halfspace/forward.sh      # Stage 3: forward solver
bash examples/halfspace/postprocess.sh  # Stage 4: Green's function extraction

# Generate analytic reference + compare (no PYTHONPATH needed)
# --source = displacement observation point; --receiver = point matching SEM source
python examples/halfspace/reference.py examples/halfspace/greenfun \
  --source 5778 5278 0 --receiver 5278 5278 278 --source-depth-m 278.0 \
  --output /tmp/lamb_ref.npz

python examples/halfspace/compare.py examples/halfspace/greenfun \
  --source 5778 5278 0 --receiver 5278 5278 278 \
  --reference /tmp/lamb_ref.npz --output /tmp/lamb_cmp.npz --fit-scale

# Compare 10 deterministic surface points in several directions and distances
python examples/halfspace/multi_compare.py \
  --library examples/halfspace/greenfun --n-points 10 --early-end-s 2.0 \
  --output examples/halfspace/multi_comparison.npz
```

**What it does:**

1. Generates a 22×22×11 regular hex mesh (5324 elements, 10km×10km×5km)
1. Runs preprocessor: GLL geometry, constant material (Vp=5000, Vs=3000, ρ=2700), PML boundaries, 16-rank METIS partition
1. Runs the selected forward solver in 3 directions (x, y, z)
1. Extracts Green's functions into spatial tiles with 4 MPI ranks
1. Generates analytic Lamb (Johnson 1974) reference waveform
1. Compares SEM result with analytic reference (relative L² error, best-fit amplitude scaling)

[均匀半空间验证](../docs/test-reports/02-elastic/halfspace.md)

**Output layout:**

```
examples/halfspace/
├── model.h5                  # Extended mesh (topology + GLL + materials + PML)
├── config.h5                 # Simulation parameters + STF
├── partitions/
│   └── partition_{r}.h5      # Per-rank local elements + exchange patterns
├── wavefields/
│   ├── x/record_*.h5         # shallow mesh-vertex strain, force x
│   ├── y/record_*.h5         # shallow mesh-vertex strain, force y
│   └── z/record_*.h5         # shallow mesh-vertex strain, force z
├── greenfun/
│   └── tile_x*_y*.h5         # horizontal Green tiles
├── lamb_reference.npz        # Analytic reference (500, 3, 3)
├── lamb_comparison.npz       # Comparison with SEM
└── vtk/                      # Visualization outputs
```

**Build requirements:**

```bash
# Python dependencies
uv sync --group dev

# C++ forward solver — all targets auto-detected:
cmake -B build && cmake --build build
# All binaries go to bin/

# MPI environment (if using Spack)
source env_setup.sh
```

## Layered Half-Space

Two-layer model (soft 500 m layer over stiff half-space) with PyFK reference.

| File | Purpose |
|------|---------|
| `layer/config.py` | SEM + PyFK configuration (depth-dependent vp/vs/rho) |
| `layer/mesh_gen.py` | Layer-aligned hex mesh generator (standalone) |
| `layer/reference.py` | PyFK layered reference Green tensor (needs Python 3.9 venv) |
| `layer/compare.py` | Compare reference vs SEM GreenFunctionLibrary result |
| `layer/compare.sh` | **Full validation pipeline** — SEM → PyFK reference → comparison |

**Quick start:**

```bash
# End-to-end: SEM pipeline → PyFK layered reference → comparison
bash examples/layer/compare.sh

# Or manually (after SEM pipeline has run):
# --source = displacement observation point; --receiver = point matching SEM source
examples/layer/.venv/bin/python examples/layer/reference.py examples/layer/greenfun \
  --source 5778 5278 0 --receiver 5278 5278 278 --output /tmp/layer_ref.npz

python examples/layer/compare.py examples/layer/greenfun \
  --source 5778 5278 0 --receiver 5278 5278 278 \
  --reference /tmp/layer_ref.npz --output /tmp/layer_cmp.npz --fit-scale
```

**Model:**

| Layer | Thickness (km) | Vs (km/s) | Vp (km/s) | ρ (g/cm³) |
|-------|---------------|-----------|-----------|-----------|
| 1 | 0.5 | 1.5 | 2.5 | 2.2 |
| 2 (∞) | 0.0 | 3.0 | 5.0 | 2.7 |

Material functions (`vp_m_s`, `vs_m_s`, `density_kg_m3`) are depth-dependent
piecewise functions compatible with the SEM preprocessor. The 22×22×11 mesh uses
one 500 m surface-layer element and ten 450 m lower-layer elements, keeping the
500 m material interface on an element boundary.

[三种源深的 PyFK 对照](../docs/test-reports/02-elastic/layered.md)

**PyFK environment setup:**

```bash
cd examples/layer
uv venv .venv --python 3.9
uv pip install --python .venv/bin/python \
  'cython<3' poetry-core setuptools wheel numpy scipy h5py obspy
uv pip install --python .venv/bin/python --no-build-isolation pyfk
```

## 浅源层状半空间

`layer-shallow-source/` 是两层介质模型的浅源版本。保持相同的
22×22×11 层界面对齐网格和 1 Hz Ricker 震源，将点力放在
500 m 软表层内的 `(5278, 5278, 100) m`。完整运行命令为：

```bash
bash examples/layer-shallow-source/compare.sh
```

浅源加载、插值权重与时间窗对照见[层状介质验证](../docs/test-reports/02-elastic/layered.md)。

## 全 C++ 层状地表震源

`layer-surface-source-cpp/` 使用与层状模型相同的 22×22×11 层界面对齐
网格和 1 Hz Ricker 点力，但将震源自动定位到 z-min 自由表面。从拓扑网格
生成到预处理、CUDA 正演和 MPI 后处理均不调用 Python，且使用独立构建目录，
不会覆盖 `layer/` 用例或主构建中的预处理器。

```bash
bash examples/layer-surface-source-cpp/run.sh
```

## Canonical Examples & Solver Selection

Three canonical, self-contained examples replace the earlier
`{model}-{physics}-{runtime}-{language}` test-case matrix (GPU/CPU and solver
are no longer encoded in directory names):

| Case | Purpose |
|------|---------|
| `halfspace/` | Homogeneous half-space — vs analytic Lamb (Johnson 1974) reference |
| `layer/` | Two-layer half-space — vs PyFK reference |
| `fullspace-cubic/` | Full-space (all-PML) — **solver / backend (GPU vs CPU) comparison** |

三个主算例的 Python 配置均采用弹性极限。有限 Q 横波传播另见
[衰减验证报告](../docs/test-reports/03-viscoelastic/attenuation.md)。

默认回归组合刻意避免全排列：`halfspace` 使用 SLS CPU+MPI，`layer` 使用
elastic CPU+MPI，`fullspace-cubic` 使用 elastic CUDA。前两者的 0–2 s 主体波
比较现在包含相关系数、拟合 L2 和绝对幅值硬门限；全空间继续使用 Stokes
解析比较门限。完整选择理由见 [`docs/testing.md`](../docs/testing.md)。

对于提供 `forward.sh` 的算例，可在脚本中选择一个求解器。全空间主算例由
`compare.sh` 直接调用 CUDA 求解器。

| Option | Solver | Backend |
|--------|--------|---------|
| (A) `gf_solver_viscoelastic_mpi` | viscoelastic (SLS) | CPU + MPI (default) |
| (B) `gf_solver_viscoelastic_cuda` | viscoelastic (SLS) | CUDA single-GPU |
| (C) `gf_solver_viscoelastic_mpi_cuda` | viscoelastic (SLS) | CUDA + MPI |
| (D) `gf_solver_elastic_mpi` | elastic | CPU + MPI |
| (E) `gf_solver_elastic_cuda` | elastic | CUDA single-GPU |
| (F) `gf_solver_elastic_mpi_cuda` | elastic | CUDA + MPI |
| (G) custom ranks | any `*_mpi` | override `config.py:n_ranks` |
| (H) custom path | any | build variant |

The chosen solver runs all 3 force directions. MPI rank count comes from
`config.py:n_ranks` by default.

**Usage:**

```bash
source scripts/env.sh && scripts/build.sh --backend cpu
bash examples/halfspace/compare.sh                # single case

bash scripts/run_all_examples.sh --dry-run        # list the 3 cases
bash scripts/run_all_examples.sh --case halfspace # run one case
bash scripts/run_all_examples.sh                  # run all cases
```

`fullspace-cubic/compare.sh` 在没有 GPU 时跳过。它不自动生成 CPU 对照波场。
另行准备同一配置的 MPI-CPU 记录后，`compare_solvers.py` 默认按物理坐标对齐
最接近 4 s 和 7 s 的快照。显式参数仍是求解步号。见[后端验证](../docs/test-reports/06-consistency/backend.md)。

[五网格运行方法](meshsize/README.md)与[扩域研究](../docs/test-reports/04-numerics/grid-convergence.md)用于检查网格和边界影响。

## Adding a New Example

1. Create `examples/<name>/` with:
   - `config.py` — Python config (see `preprocess/config_loader.py` for schema)
   - `mesh_gen.py` — Mesh generator
   - `reference.py` — Analytic/numerical reference (if applicable)
   - `compare.sh` — Orchestration script
1. Follow the halfspace example as a template
1. Update this README

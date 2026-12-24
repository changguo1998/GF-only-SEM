# gf-calculation

**项目状态（2026 年 12 月 24 日）**。暂停格林函数专用功能开发，保留当前离线流程和[测试基准](docs/test-reports/README.md)。待通用正演流程通过独立参考解验证后，再按[项目分工设想](docs/design/project-direction.md)恢复开发。

3D elastic/viscoelastic SEM wave-equation solver + strain Green's function extraction.

Python pre-processing, C++17 postprocess + MPI compute, HDF5 I/O, METIS partitioning.

## Pipeline

```
config.py + model.h5 → preprocess → partition_{r}.h5 + config.h5
                                   → forward solver (x3 directions)
                                   → wavefields/{x,y,z}/record_{r}_{step}.h5
                                   → postprocess index preparation
                                   → wavefields/tile_indexes/tile_index_x{i}_y{j}.h5
                                   → postprocess → greenfun/tile*.h5
```

## Quick Start

```bash
# Environment
# Install dependencies
uv sync --group dev

# Set up environment (Spack + venv + PATH)
source scripts/env.sh

# Build all solvers and tools
scripts/build.sh

# Run a solver (interactive menu)
scripts/solver.sh

# Or run directly:
scripts/solver.sh elastic cpu mpi -- --direction x
scripts/solver.sh elastic cuda -- --direction x
```

## Forward Solvers

Six solver binaries, selected via `scripts/solver.sh` or directly:

| Binary | Physics | Backend | MPI |
|--------|---------|---------|-----|
| `gf_solver_elastic_mpi` | elastic | CPU | yes |
| `gf_solver_elastic_cuda` | elastic | CUDA | no |
| `gf_solver_elastic_mpi_cuda` | elastic | CUDA | yes |
| `gf_solver_viscoelastic_mpi` | viscoelastic | CPU | yes |
| `gf_solver_viscoelastic_cuda` | viscoelastic | CUDA | no |
| `gf_solver_viscoelastic_mpi_cuda` | viscoelastic | CUDA | yes |

- MPI and CUDA are auto-detected by CMake. Missing dependencies skip their targets.
- GPU auto-binds via `cudaSetDevice(rank % n_devices)`.
- When MPI ranks exceed GPUs (e.g. `-n 16` on 1-GPU host), solver warns, reduces to 1 rank per GPU, and redistributes partitions.

## Modules

| Module | Language | Purpose |
|--------|----------|---------|
| `preprocess/` | Python + C++17 | GLL geometry, material, PML, partition, config |
| `forward/` | C++17 | Elastic CG-SEM solver (libgf_elastic) + 3 MPI/CUDA executables |
| `forward/viscoelastic/` | C++17 | Viscoelastic SEM solver with finite-Q SLS attenuation |
| `postprocess/` | C++17 | Strain Green's function extraction (Python archived) |
| `tools/` | Python + C++17 | GMSH->HDF5 converter (Python); VTK tools (C++ primary, Python archived) |

## Key Commands

### Build

弹性波和黏弹性波正演默认使用单精度（FP32），适用于 CPU、MPI 和 CUDA。需要双精度（FP64）时给构建脚本加上 `--double`，直接使用 CMake 时设置 `-DGF_DOUBLE_PRECISION=ON`。再次执行构建脚本时省略该选项即可恢复单精度。快照精度由 `snapshot_precision` 单独控制。

```bash
scripts/build.sh              # all targets (auto-detect CPU/CUDA)
scripts/build.sh --backend cpu          # CPU only
scripts/build.sh --backend cuda         # CPU + CUDA
scripts/build.sh --debug                # diagnostics + C++ tests, output to bin-debug/
scripts/build.sh -t gf_postprocess  # single target
```

The default `DEBUG=OFF` build writes production binaries to `bin/`. It records only compact
recording-cell strain, writes only the strain Green tensor, and excludes profiling code, verbose
diagnostics, Catch2, and C++ test targets. `--debug` sets `DEBUG=ON`, uses `build-debug/` and
`bin-debug/`, and retains full-domain strain/displacement/velocity/acceleration records, diagnostic
tile fields, profiling, and tests.

### Solver run

```bash
scripts/solver.sh                       # interactive menu
scripts/solver.sh elastic cpu mpi -- --direction x
```

### Full pipeline run

```bash
# Preprocess
python -m preprocess                          # reads config.py + model.h5 from CWD

# Forward (3 directions) — choose your binary:
mpirun -n $N_RANKS bin/gf_solver_elastic_mpi --direction x
mpirun -n $N_RANKS bin/gf_solver_elastic_mpi --direction y
mpirun -n $N_RANKS bin/gf_solver_elastic_mpi --direction z

# Or single-GPU (no MPI):
bin/gf_solver_elastic_cuda --direction x

# Or multi-GPU via MPI:
mpirun -n $N_RANKS bin/gf_solver_elastic_mpi_cuda --direction x

# Post-process
gf_postprocess model.h5 config.h5 --fx wavefields/x/ --fy wavefields/y/ --fz wavefields/z/

# C++ accelerator thread count
export OMP_NUM_THREADS=8   # default: all available CPUs
```

### Install

```bash
scripts/install.sh                              # → /usr/local, auto-backend
scripts/install.sh /opt/gf-calculation          # custom prefix
scripts/install.sh ~/.local cpu                 # user install, CPU only
```

Binaries go to `$PREFIX/bin/`. Add to PATH and run:

```bash
export PATH="/opt/gf-calculation/bin:$PATH"
solver.sh                                       # interactive solver selector
solver.sh elastic cpu mpi -- --direction x
```

## Configuration

Python 算例以 `config.py` 为入口，见 [均匀半空间配置](examples/halfspace/config.py)。
纯 C++ 算例使用 `config_user*.cpp`，参数接口见 [gf_config.h](preprocess/include/gf_config.h)。

Key fields: `polynomial_order`, `output_dt_s`, `total_duration_s`, `cfl_safety`,
`n_ranks`, `pml_thickness`, `source_x_m`/`source_y_m`, `record_depth_max_m`,
`tilex_elements`, `tiley_elements`, `stf_func(t_s)`, `vp_m_s`/`vs_m_s`/`density_kg_m3` callables.

[正演对照设计](examples/README.md)说明如何选择全空间、半空间和分层算例。
[专项正演脚本](examples/forward-benchmarks/README.md)支持五个点力算例，周期平面波支持单进程 CPU、MPI 和单卡 CUDA。

## Design Highlights

- **No receivers** — production snapshots contain compact shallow non-PML recording-cell strain;
  Debug builds retain full-domain dynamic fields for diagnosis
- **Timestep split** — `solver_dt` (CFL) + `output_dt_s` (snapshot interval)
- **Source direction** not in config — CLI `--direction {x,y,z}` per run
- **Elastic + viscoelastic** — SLS attenuation complete; Q→∞ elastic-limit regression is bit-identical
- **Full variable names** — `solver_dt`, `snapshot_stride`, `vertex_ids` (no abbreviations)
- **VTK output with GLL sub-cells** — mesh hexahedra supplemented with GLL-derived edge, face, and sub-volume cells for proper ParaView interpolation; cell data broadcast from parent hex to child GLL cells

## Testing

```bash
.venv/bin/python -m pytest tests -q
ctest --test-dir build-debug --output-on-failure    # C++/CUDA (DEBUG build only)
bash scripts/run_all_examples.sh                    # Three complementary pipelines
```

CTest requires a CUDA-capable GPU for CUDA tests and a working two-process MPI runtime for
exchange tests; tests are not skipped automatically when the runtime is unavailable.

[测试指南](docs/testing.md)列出参数组合和验收门限。验证结果见
[专题报告索引](docs/test-reports/README.md)。

## Documentation

| Document | Contents |
|----------|----------|
| `docs/design-decisions.md` | Architecture, schemas, rationale |
| `docs/math.md` | Full mathematical formulation |
| `docs/testing.md` | Test inventory, validation matrix, thresholds |
| `preprocess/AGENTS.md` | Preprocess module |
| `forward/AGENTS.md` | Forward solver (CPU+GPU backend) |
| `postprocess/AGENTS.md` | Post-process module |

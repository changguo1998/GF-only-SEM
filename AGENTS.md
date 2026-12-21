# gf-calculation — Root AGENTS.md

## Project Purpose

3D viscoelastic SEM forward solver + post-hoc Green's function extraction.
Python pre + C++17 kernel + HDF5 I/O + METIS partitioning.

Full design decisions: [`docs/design-decisions.md`](docs/design-decisions.md)
Full math formulation: [`docs/math.md`](docs/math.md)

## Modules

| Module | Language | Purpose | AGENTS.md |
|--------|----------|---------|-----------|
| `preprocess/` | Python + C++17 | GLL geometry, material interpolation, PML, partition, config; C++ accelerator (default, OpenMP) | [`preprocess/AGENTS.md`](preprocess/AGENTS.md) |
| `forward/` | C++17 | Elastic SEM solver (libgf_elastic) + MPI executable | [`forward/AGENTS.md`](forward/AGENTS.md) |
| `forward/viscoelastic/` | C++17 | Viscoelastic SEM solver (SLS) — SLS attenuation — complete | [`forward/viscoelastic/AGENTS.md`](forward/viscoelastic/AGENTS.md) |
| `postprocess/` | C++17 | Strain Green's function extraction (Python archived in `_archive/`) | [`postprocess/AGENTS.md`](postprocess/AGENTS.md) |
| `tools/` | C++17 + Python | VTK visualization tools (C++ primary, Python archived); GMSH→HDF5 conversion (Python) | [`tools/AGENTS.md`](tools/AGENTS.md) |
| `tests/` | Python + C++ | Shared test infrastructure (pytest + Catch2) | [`tests/AGENTS.md`](tests/AGENTS.md) |
| `greenfun/` | Python | Green's function reader with reciprocity query | [`greenfun/AGENTS.md`](greenfun/AGENTS.md) |

## Tech Stack

| Layer | Tool |
|-------|------|
| Core compute | C++17, MPI (OpenMPI/MPICH), CUDA (implemented), Eigen (small matrices) |
| Build | CMake |
| I/O | HDF5 |
| Mesh partitioning | METIS (called from preprocessor) |
| Pre/post + VTK | Python + C++17 (OpenMP for preprocessor and VTK tools) |
| External reference | `external_reference_codes/` (read-only, untracked by git) |
| Design docs | `docs/design-decisions.md`, `docs/math.md`, `docs/design/` — per-module design docs in `docs/design/` |

## Build Environment

### Spack (development machine)

### Build Environment

First-time setup:

```bash
uv sync                                # create Python venv + dev tools
source scripts/env.sh                  # load Spack packages + add bin/ to PATH
```

Build all solvers and tools:

```bash
scripts/build.sh                       # auto-detect CPU / CUDA
scripts/build.sh --backend cpu         # CPU only
scripts/build.sh --backend cuda        # CPU + CUDA
scripts/build.sh --debug               # diagnostic build → build-debug/, bin-debug/
scripts/build.sh -t gf_postprocess     # single target
```

Run a solver:

```bash
scripts/solver.sh                      # interactive menu
scripts/solver.sh elastic cpu mpi -- --direction x
scripts/solver.sh elastic cuda -- --direction x
```

Install to system (requires Spack + venv):

```bash
scripts/install.sh                      # → /usr/local/bin, auto-backend
scripts/install.sh /opt/gf-calculation  # → custom prefix
scripts/install.sh ~/.local cpu         # → user install, CPU only
```

To uninstall:

```bash
# List installed files
cmake --install build-install --component gf_solver --prefix /tmp/list 2>/dev/null; \
  grep -r ... ;# alternatively, check scripts/install.sh output
rm -f /usr/local/bin/gf_solver_*
rm -f /usr/local/bin/gf_preprocess
rm -f /usr/local/bin/gf_postprocess
rm -f /usr/local/bin/gf_model2vtk
rm -f /usr/local/bin/gf_partition2vtk
rm -f /usr/local/bin/gf_wavefield2vtk*
rm -f /usr/local/bin/solver.sh build.sh env.sh
```

Spack packages required: `openmpi@5.0.10`, `cuda@13.2.1` (optional), `eigen@3.4.0`.
System HDF5 at `/usr/include/hdf5/serial/`.

### Formatting

Run `bash format.sh` before staging/committing. Requires `.venv` (ruff, mdformat)
and spack-installed `llvm` for clang-format.

## 测试与验证

1. 运行入口、环境要求与验收门限见[测试指南](docs/testing.md)。
1. 物理精度、后端一致性与资源测量见[专题报告索引](docs/test-reports/README.md)。
1. 修改参考解、边界或记录格式前，先读[验证边界](docs/design/known-limitations.md)。

## Cross-Cutting Conventions

- **Naming**: X2Y for topology relations, 1-based with signed direction
- **Header extension**: `.hpp` for C++ headers (no `.hh` or `.h`). CUDA-specific headers use `.cuh`.
- **Config**: Python importable scripts (no YAML/TOML)
- **Data model**: `model.h5` = mesh-dependent precomputed data; `config.h5` = simulation params
- **SI-unit suffixes** on config fields (`_m`, `_s`, `_m_s`, `_kg_m3`)
- **Full names for scientific/physical variables**: Use descriptive full words, not single-letter or abbreviated names. Examples: `displacement`, `velocity`, `acceleration`, `strain`, `solver_dt`, `snapshot_stride`, `vertex_ids`, `green_tile_size_m`, `tilex_elements`. No `u`, `v`, `a`, `dt`, `ss`, `vid`, `tile_sz` — even in local scope. Single letters allowed only for pure math indices (`i`, `j`, `k`) in tight loops
- **Timestep split**: `solver_dt` (auto from CFL) + `output_dt_s` (user snapshot interval), `snapshot_stride = output_dt_s / solver_dt`
- **No receivers**: Postprocess uses shallow element-local GLL records, not receiver locations. No receivers.csv, receiver search, or interpolation. See `docs/design-decisions.md`.
- **config.py is source of truth**: All simulation parameters live in `config.py`. Scripts read it at runtime; no duplicated constants. See `examples/halfspace/config.py`.
- **Fixed filenames**: Examples use fixed output names (`model.h5`, `config.h5`, `partition_{r}.h5`, `record_{r}_{step}.h5`, `tile_index_x{i}_y{j}.h5`, `restart_{r}.h5`). No CLI overrides, except input paths.
- **Console scripts in root pyproject**: Tool entry points live in root `pyproject.toml` `[project.scripts]` and install via `gf-calculation`, not `gf-preprocess`.
- **Pipeline scripts read config**: `compare.sh` derives `N_RANKS` and runtime params from `config.py`, not hardcoded values.
- **Large-domain baseline**: New large-domain studies use the `examples/halfspace-50x50x25`
  geometry: 50×50×25 one-kilometre elements, a free surface, five-element side/bottom C-PML,
  and a 1 Hz source buried 1 km below the free surface, offset to one third of the physical x
  extent. Material velocity and density functions may change between studies; the geometry and
  source layout remain the baseline.
- **HDF5 写入不压缩 (强制)**: All `.h5` writes must explicitly disable compression. Python: every `create_dataset`/`require_dataset` call must pass `compression=None` explicitly (no gzip/shuffle/deflate, no omission). C++: dataset creation uses `H5P_DEFAULT` or chunking only (`H5Pset_chunk`); `H5Pset_deflate`/`H5Pset_gzip` etc. are forbidden. All compression was removed 2026-08-09 (see `docs/design-decisions.md` §10); re-enabling requires a design review and a coordinated update of this rule.
- **Run formatter before stage/commit**: Run `bash format.sh` before `git add` or `git commit`. It formats Python, Markdown, C/C++, CUDA, and CMake files.

## External Reference Codes

`external_reference_codes/` has SPECFEM3D Cartesian and Globe implementations
(read-only, untracked by git) — study SEM patterns only.

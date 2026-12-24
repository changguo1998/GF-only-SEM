# Preprocess Module — Technical Design

> Parent: [../design-decisions.md](../design-decisions.md)

## Goal

Reads mesh topology plus either runtime `config.py` or a compiled C++ `Config`. Computes derived
model data and the shallow recording map. Writes `model.h5`, `partition_{r}.h5`, and `config.h5`.

## Data Flow

```
model.h5 (/topology/) ─────────┐
config.py / config_user.cpp ────┤
                                ↓
                          preprocessor (two complete entry paths)
                          ├── C++ run: GLL geometry → material → λ/μ → complete C-PML
                          │           → STF → source → METIS → rank/GLL maps
                          │           → recording map → all HDF5 outputs
                          └── config.py: Python orchestration with C++ stage acceleration
                          ↓
                     model.h5 (extended) + partition_{r}.h5 + config.h5
                          │
                          ↓
                     forward solver (C++)
```

Optional output: `model_auxiliary.h5` (CSR adjacency for validation/acceleration).

## Architecture

Single Python CLI. Reads `model.h5` and `config.py` from CWD. No CLI args. No YAML/TOML. Loads config with `importlib`.

Outputs: extend `model.h5` and write one `partition_{r}.h5` per rank. No monolithic `model.h5`.

```text
preprocess/
├── __init__.py
├── cli.py              — config.py orchestration with per-stage C++ acceleration
├── accelerator.py      — legacy; `_ensure_domain_attrs()` only; `run_accelerator` superseded
├── stage2_runner.py    — wrap `gf_preprocess stage2` for λ/μ, solver_dt, nsteps (fallback)
├── config_loader.py    — importlib load config.py, validate
├── config_writer.py    — write config.h5 (Python fallback)
├── topology_reader.py  — read model.h5 /topology/
├── gll_geometry.py     — compute GLL node coords, jacobian, dξ/dx per element (Python fallback)
├── model_loader.py     — evaluate config vp/vs/density at GLL nodes (Python fallback)
├── model_writer.py     — write model.h5 fields + partition files + /recording/ map
├── boundary_detector.py — auto boundary tagging (surface level), set is_pml flags
├── pml.py              — legacy damping profiles; C-PML via pml_cpml.py
├── partition.py        — METIS partitioning + GLL node global numbering (Python fallback)
├── stf_evaluator.py    — evaluate stf_func() → time series array (Python fallback)
├── source_locator.py   — locate source elements, compute natural coords (Python fallback)
├── cfl_validator.py    — compute cfl_dt, derive solver_dt and snapshot_stride (Python fallback)
├── preflight.py        — comprehensive pre-flight validation
├── recording_map.py    — build shallow GLL recording map for the Python path
├── cpp/
│   ├── CMakeLists.txt    — builds gf_preprocess (METIS, HDF5, Eigen3)
│   ├── gf_preprocess.cpp — unified entry: stage1 / stage2 / run subcommands
│   ├── main.cpp          — stage1: GLL geom, CFL h_min, PML damping, boundary tag
│   ├── stage2_main.cpp   — stage2: λ/μ, solver_dt, nsteps, pre-flight stats
│   ├── cpml.cpp          — C-PML profiles, parameter separation, all coefficients
│   ├── source_locator.cpp — Newton iteration + Lagrange weights
│   ├── config_default.cpp — default config + STF + material model
│   ├── metis_partition.cpp — METIS C API wrapper + global node numbering
│   ├── partition_writer.cpp — rank compaction, MPI exchange, recording + partition writer
│   ├── config_writer.cpp — config.h5 writer
```

Single `gf_preprocess` binary with `stage1`/`stage2`/`run` subcommands. `gf_preprocess run`
executes the full pipeline (stage1 → material → stage2 → complete C-PML → STF → source → METIS
→ global/rank node IDs → MPI exchange → recording map → partition files → config.h5). It does
not invoke Python after a topology-only `model.h5` has been supplied.

Adaptive integration: `cli.py` uses `config.py` as the sole source of truth and dispatches
compatible stages to `gf_preprocess stage1` and `gf_preprocess stage2`. Material, C-PML,
source location, and STF evaluation remain Python-orchestrated because they may use arbitrary
Python callables. Each accelerated stage independently falls back to Python when the binary is
missing or fails.

`gf_preprocess run` is a separate, direct C++ workflow for builds configured with
`GF_USER_CONFIG`. It is not called by `python -m preprocess`: its material, STF, and source
configuration is compiled into the binary and therefore cannot safely consume an arbitrary
runtime `config.py`.

### Stage1: `gf_preprocess stage1`

- **Source**: `preprocess/cpp/main.cpp`
- **Dependencies**: HDF5, Eigen3
- **Data flow**: reads `/topology/`, writes `/field/cell/{coords,dxi_dx,jacobian,mass,is_pml,damping}` + `/field/surface/boundary_tag`
- **CLI**: `gf_preprocess stage1 <model.h5> --N N --cfl-safety VAL [--nx N] [--ny N] [--pml-* THICK]`
- **stdout**: prints `H_MIN=...`, `CFL_DT=...`, `OMP_THREADS=...`
- **OpenMP**: auto-detected; single-thread fallback if unavailable

### Stage2: `gf_preprocess stage2`

- **Source**: `preprocess/cpp/stage2_main.cpp`
- **Dependencies**: HDF5 (no Eigen3 needed)
- **Data flow**: reads `/field/element/{coords,jacobian,vp,vs,density}`; writes `/field/element/{lambda,mu}`
- **CLI**: `gf_preprocess stage2 <model.h5>`
  - **Single-thread** (no OpenMP needed)

### Unified: `gf_preprocess run`

- **Source**: `preprocess/cpp/gf_preprocess.cpp`
- **Dependencies**: HDF5, Eigen3, METIS
- **Data flow**: chains all preprocess steps. Reads model.h5 topology; writes coords, vp/vs/density,
  lambda/mu, C-PML profiles and convolution coefficients, STF, global/rank node IDs, MPI exchange
  patterns, recording maps, `partition_{r}.h5`, and config.h5.
- **CLI**: `gf_preprocess run <model.h5> --N N --cfl-safety VAL [--nx N] [--ny N] [--n-ranks N] [--pml-* THICK]`
- **Config**: user compiles the complete C++ config via `-DGF_USER_CONFIG=config.cpp`
- **Python path**: without user material, vp/vs/density must already exist in model.h5 (Python stage)

### Build

```sh
cmake -S preprocess/cpp -B build-preprocess \
  -DGF_USER_CONFIG=/absolute/path/to/config_user.cpp
cmake --build build-preprocess
# binary: bin/gf_preprocess

cd path/to/case
gf_preprocess run model.h5 --N 4 --cfl-safety 0.5 \
  --nx 22 --ny 22 --n-ranks 16 \
  --pml-xmin 6 --pml-xmax 6 --pml-ymin 6 --pml-ymax 6 \
  --pml-zmin 0 --pml-zmax 6
```

## Technology

- Python 3.10+
- numpy, h5py, scipy (interpolation), pytest
- METIS — called via ctypes or subprocess (partition step)
- Optional C++17 (HDF5, Eigen3) for heavy loops via subprocess
- No YAML/TOML dependency
- SLS τ-method preprocessor available in `preprocess/attenuation.py` — writes Q, `tau_sigma`, `tau_epsilon_mu`, and `tau_epsilon_kappa` to model.h5

## CLI

```
python -m preprocess
```

No arguments — reads `model.h5` and `config.py` from the current working directory.

| File | Description |
|------|-------------|
| `model.h5` | Converter output in CWD — read topology, write extended geometry + is_pml back |
| `config.py` | User's Python config script in CWD |
Output files are placed alongside the inputs:

- `config.h5` — single rank-invariant config
- `partitions/partition_{r}.h5` — per-rank partition files
- `model.h5` is extended in-place with `/field/element/` geometry and `is_pml`

## Config Script (`config.py`)

User writes importable `config.py`. Preprocess imports it, reads variables, and samples the STF over the full time range.

```python
# Example config.py — imported by preprocessor
title = "test_run"
polynomial_order = 5       # N (GLL order)

# Time
output_dt_s = 0.001        # user-specified snapshot interval (s)
total_duration_s = 10.0    # simulation duration (s)
cfl_safety = 0.5           # CFL safety factor (0 < cfl_safety < 1)

# Storage / output
snapshot_precision = "float32"  # "float32" or "float64"
storage_limit_gb = 100           # abort if estimated output exceeds this
record_depth_max_m = 50_000.0    # requested max recorded depth below free surface
restart_dt_s = 60.0              # overwrite latest restart every 60 s
tilex_elements = [5, 5]          # horizontal x tile sizes in elements
ny_elements = 16
tiley_elements = [5, 5]          # horizontal y tile sizes in elements
strict_validation = True

# Material — callable functions evaluated at each GLL node
def vp_m_s(x_m, y_m, z_m):
    return 3000.0

def vs_m_s(x_m, y_m, z_m):
    return 1500.0

def density_kg_m3(x_m, y_m, z_m):
    return 2500.0

# PML thickness per face (zmin=0 because z_min is free surface)
pml_thickness = {"xmin": 3, "xmax": 3, "ymin": 3, "ymax": 3, "zmin": 0, "zmax": 3}

# Source position (z is auto-placed on free surface at z ≈ z_min)
source_x_m = 500.0
source_y_m = 500.0
source_z_m = None  # None→free surface, float→buried (debugging only)
# source_z auto-placed on top free surface (z ≈ z_min) by preprocessor when source_z_m is None

# Source direction is NOT in config.py — preprocessor generates one config.h5.
# Forward solver takes direction via CLI flag --direction {x,y,z}

# Output
n_ranks = 4                   # MPI ranks for partition

def stf_func(t_s):
    """Source time function. t_s in seconds, returns amplitude."""
    import numpy as np
    f0_hz = 5.0
    t0_s = 0.3
    a = np.pi * f0_hz * (t_s - t0_s)
    return (1 - 2 * a**2) * np.exp(-a**2)
```

### Config Validation

| Check | Rule |
|-------|------|
| polynomial_order | ≥ 1, integer |
| output_dt_s | > 0 |
| total_duration_s | > 0 |
| cfl_safety | 0 < cfl_safety < 1 |
| snapshot_precision | "float32" or "float64" |
| restart_dt_s | > 0 |
| record_depth_max_m | ≥ 0 and within domain depth |
| tilex_elements | list[int], positive, sum(tilex)+pml_xmin+pml_xmax==nx_elements |
| tiley_elements | list[int], positive, sum(tiley)+pml_ymin+pml_ymax==ny_elements |
| storage_limit_gb | > 0 |
|| source position | source_x_m and source_y_m within xy domain bounds; source_z_m = None (surface) or float (buried, debugging); buried mode excludes PML elements |
| stf_func | callable, signature `(float) -> float`, returns finite non-NaN values for t ∈ [0, nsteps×solver_dt] |
| vp_m_s, vs_m_s, density_kg_m3 | callable, each signature `(float, float, float) -> float`, returns positive values |
| n_ranks | ≥ 1, integer |
| log_stride | ≥ 1, integer (progress-report interval in solver steps) |
| pml_thickness | dict with keys xmin, xmax, ymin, ymax, zmin, zmax; values ≥ 0 integers |
| strict_validation | bool, default True |

### Pre-flight Validation

Before writing output files, the preprocessor runs comprehensive validation:

| Category | Check | Failure Mode |
|----------|-------|-------------|
| Mesh | n_cell > 0, n_vertex > 0 | Empty mesh → abort |
| Mesh | All hex elements have 8 distinct vertices | Degenerate hex → abort |
| Mesh | det(J) > 0 at all GLL nodes | Inverted/tangled element → abort |
| Material | vp > 0, vs ≥ 0, density > 0 at all GLL nodes | Invalid material → abort |
| CFL | elastic_cfl_dt = cfl_safety × h_min / vp_max; h_min = minimum GLL node spacing | — |
| C-PML | cpml_dt_limit = 1 / Σ d_axis,max at the worst active edge/corner | — |
| CFL | Find smallest stride where output_dt_s / stride ≤ min(elastic_cfl_dt, cpml_dt_limit); set solver_dt and snapshot_stride | No stride ≤ MAX_STRIDE → abort with suggestion |
| Time | nsteps = ceil(total_duration_s / solver_dt); nsteps % snapshot_stride == 0; restart_stride = round(restart_dt_s / solver_dt) ≥ 1 | Invalid derived stride → abort |
| Boundary | `pml_zmin=0` 时 zmin 为自由表面；`pml_zmin>0` 时为吸收边界 | — |
| Boundary | PML has ≥ 2 elements per absorbing face | Too thin PML → warn |
| Source | source_x_m, source_y_m within domain bounds | Outside domain → abort |
| STF | stf_func(t_s) returns finite, non-NaN for t_s ∈ [0, nsteps×solver_dt] | Bad STF → abort |
| Recording | record_depth_actual_m is a horizontal spectral-element face at or deeper than record_depth_max_m; at least one non-PML vertex selected | Invalid recording map → abort |
| Storage | Estimated disk usage ≤ storage_limit_gb | Exceeds limit → abort |
| Partition | All ranks have ≥ 1 element | Empty rank → abort |

## Processing Steps

### 1. Load Topology

Read model.h5 `/topology/` datasets into memory. All datasets follow X2Y naming, 1-based indexing, signed direction.

### 2. Compute GLL Node Geometry

For each element with 8 corner vertices and polynomial order N:

1. Compute (N+1)³ GLL node positions via the element's geometric mapping:
   `x(ξ,η,ζ) = Σ l_a(ξ)·l_b(η)·l_c(ζ)·x_abc` where `l_a` are GLL Lagrange basis functions and `x_abc` are corner coordinates.
1. Compute Jacobian: `dx/dξ` (3×3) via differentiation of the mapping.
1. `dξ/dx = (dx/dξ)^(-1)` — inverse Jacobian at each GLL node.
1. `det(J) = det(dx/dξ)` — integration weight factor.

Output: `/field/element/coords`, `/field/element/dxi_dx`, `/field/element/jacobian`.

Note: lumped mass is computed after material interpolation (step 3) because it requires ρ.

### 3. Evaluate Material at GLL Nodes

Call the user-defined functions from config.py at each GLL node position (computed in step 2):

- `vp_m_s(x_m, y_m, z_m)` → compressional wave speed
- `vs_m_s(x_m, y_m, z_m)` → shear wave speed
- `density_kg_m3(x_m, y_m, z_m)` → mass density

Output: `/field/element/vp`, `/field/element/vs`, `/field/element/density`.

These three arrays are written temporarily to HDF5 for C++ stage2, then deleted after λ/μ
are read back (see Step 5). They are re-written permanently by `model_writer.py` in the
final output step.

λ and μ are NOT computed here — they are derived in Step 5 (λ/μ + CFL) by either C++ stage2
or Python numpy.

### 4. Compute Lumped Mass

Using the density from step 3, compute lumped mass diagonal at each GLL node:
`mass_ijk = w_i·w_j·w_k·ρ_ijk·det(J_ijk)`

Output: `/field/element/mass`.

### 5. Compute λ/μ and CFL Validation (Stage2)

Compute Lamé parameters λ and μ from material properties, then derive solver timestep.
This step uses C++ stage2 (`gf_preprocess`) if available; otherwise Python fallback.

**λ/μ:**

```
μ = ρ · vs²
λ = ρ · (vp² − 2·vs²)
```

Output: `/field/element/lambda`, `/field/element/mu`.

**CFL derivation:**

1. Compute minimum GLL node spacing `h_min` across all elements (from stage1 or gll_geometry.py)
1. Compute `vp_max = max(vp)` across all GLL nodes
1. Compute `elastic_cfl_dt = cfl_safety × h_min / vp_max`
1. For each active PML axis, use the thinner opposite face to compute
   `d_axis,max = −(NPOWER+1) vp_max ln(R_COEF) / (2 width_axis)`
1. Compute the conservative C-PML limit `cpml_dt_limit = 1 / Σ d_axis,max`; without PML the
   limit is infinite
1. Set `cfl_dt = min(elastic_cfl_dt, cpml_dt_limit)`
1. Search `stride = 1..MAX_STRIDE` for the first value where `output_dt_s / stride ≤ cfl_dt`
1. Set `solver_dt = output_dt_s / stride` and `snapshot_stride = stride`
1. Set `nsteps = ceil(total_duration_s / solver_dt)`
1. Run pre-flight checks (λ > 0, μ ≥ 0, CFL satisfied, storage estimate)

When C++ stage2 is used, vp/vs/density are written temporarily to HDF5, stage2 reads
them, computes λ/μ + CFL, writes λ/μ back, and Python reads them before deleting the
temporary material arrays.

The dimensionless C-PML bound `solver_dt × Σ(d/K) ≤ 1` is a project stability guard. It is
deliberately below the measured XYZ-corner instability threshold (about 1.4) and is not claimed
as a SPECFEM default. Python fallback and C++ stage2 use the same formula. C++ reports
`STAT_ELASTIC_CFL_DT`, `STAT_CPML_DT_LIMIT`, and the effective `STAT_CFL_DT` separately.

Store time fields in `/simulation`. Forward integrates with `solver_dt`, writes strain every `snapshot_stride`, and overwrites restart every `restart_stride`.

### 6. Auto-Detect Boundary Tags

No GMSH physical groups. Boundary tags computed from surface face center geometry:

```
For each surface: check face center position
  z ≈ z_min and pml_zmin = 0 → boundary_tag = 1  (free surface)
  z ≈ z_min and pml_zmin > 0 → boundary_tag = 2  (absorbing/PML)
  on domain bounds → boundary_tag = 2  (absorbing/PML)
  else              → boundary_tag = 0  (interior)
```

Domain bounds auto-detected from `vertex_to_coord`. This makes `pml_zmin` the explicit switch
between shallow-Earth/free-surface and all-face full-space models. Output:
`/field/surface/boundary_tag`.

### 7. Identify PML Elements + C-PML Profile Computation

PML elements are the elements closest to each absorbing boundary, up to `pml_thickness`
layers deep. The `is_pml` flag is computed in two stages:

1. **Surface detection** (`boundary_detector.py`): classify each cell's faces by their
   center coordinates. Faces at `z ≈ z_min` are free only when `pml_zmin=0`; with
   `pml_zmin>0` they are absorbing. Other configured domain faces are absorbing (tag=2), and
   internal faces use tag 0. Cells with any absorbing face get a preliminary 1-layer
   `is_pml=True`.

1. **Layer expansion** (`cli.py`): for structured hex meshes, expand `is_pml` by
   `pml_thickness` using element grid position `(i,j,k)`.

Output: `/field/element/is_pml` (int8, 1=PML).

**C-PML parameters** (`pml_cpml.py` and `cpp/cpml.cpp`, COMPLETE):

- K, d, α per direction per GLL node
- Region classification (1-7: X/Y/Z/XY/XZ/YZ/XYZ)
- α and β convolution coefficients (9 each)
- Accel correction coefficients Ā₁…Ā₅
- Strain correction coefficients A₆…A₂₃ (18 entries)
- SPECFEM3D parameter separation to prevent degenerate denominators
- Parameter-separation threshold uses the minimum adjacent GLL-node distance
- No coefficient clipping; non-finite C-PML coefficients abort preprocessing,
  matching SPECFEM's fail-fast handling of degenerate parameters.
- Min/max faces are selected per element center; damping grows from the PML interface toward the
  physical boundary, including when both faces of one axis are active.

Legacy `pml.py` provides simplified linear-ramp damping as backward-compatible fallback.
See [`docs/design/cpml.md`](../design/cpml.md) for full C-PML design.

### 8. Pre-Flight Validation

Comprehensive validation before partition and writing. Runs as a checklist; with `strict_validation=True` errors abort the run, with `strict_validation=False` errors are logged as warnings and processing continues.

1. **Material**: `vp > 0`, `vs ≥ 0`, `density > 0` at all GLL nodes; `λ = ρ(vp² - 2vs²) > 0` (elastic stability); warn if `vs ≡ 0` anywhere
1. **Mesh quality**: `det(J) > 0` at all GLL nodes (no inverted elements); warn on extreme aspect ratios
1. **CFL/time**: validate `solver_dt ≤ cfl_dt`, integer strides, and `nsteps % snapshot_stride == 0`; log all derived values
1. **Boundary**: require free and absorbing surfaces; validate `pml_thickness`; warn if absorbing face has \<2 PML elements
1. **Source**: within xy domain bounds; `source_z_m = None` → surface mode (search free-surface elements) or `float` → buried mode (search non-PML elements); Newton iteration finds ≥1 containing element; sum of normalized Lagrange weights ≈ 1
1. **STF**: all values finite (no NaN/Inf); warn if non-zero DC component
1. **Partition**: `n_ranks ≤ n_cell` (pre-check before calling METIS)
1. **Recording map**: snap requested depth to `record_depth_actual_m`; mark non-PML elements/vertices above it.
1. **Storage**: conservatively estimate partitions + Debug full-domain dynamic snapshots + latest
   restart, because the preprocessor runs before the production recording map is finalized. Abort if
   > `storage_limit_gb`:
   - `snapshots_per_run = nsteps / snapshot_stride`
   - `snapshot_per_run_GB = snapshots_per_run × n_cell × NGLL³ × 15 × bytes_per_float / 1e9`
     (strain 6 + displacement 3 + velocity 3 + acceleration 3)
   - `restart_GB = n_cell × NGLL³ × 3 × 3 × 8 / 1e9 + pml_memory_GB`
   - `total_GB = snapshot_per_run_GB × 3 + restart_GB × 3 + partition_GB`
   - Production compact-strain records are smaller; this remains a safe upper bound.
   - Print storage estimate to stdout

### 9. Partition (METIS) + GLL Node Global Numbering

1. Build dual graph: elements as nodes, shared faces as edges.
1. Call METIS `PartGraphKway` with `n_ranks`.
1. Validate: METIS returned valid partition (all ranks > 0 elements).
1. Assign `element_to_rank[n_cell]`.
1. For each rank, identify:
   - `local_cell_ids`: owned element global IDs
   - `ghost_cell_ids`: elements sharing a face with owned elements but owned by other ranks
   - `ghost_owners`: which rank owns each ghost
1. **GLL numbering**: assign 0-based global IDs using shared topology faces. Compact the IDs
   over each rank's local + ghost cells to build `local_cell2rank_node` (`ibool`).
1. Build global-node → owning-ranks sets from owned cells. For every co-owner pair, order shared
   nodes by global ID and write matching `send_dof`/`recv_dof` arrays. This includes edge and
   corner nodes shared by three or more ranks, not only face-neighbor pairs.

Output: one `partition_{r}.h5` per rank with owned fields, ghost metadata, `n_rank_node`,
`local_cell2rank_node`, `local_cell2global_node`, MPI exchange arrays, and `/recording/`.
The solver enables CG-SEM assembly when `local_cell2rank_node` is present.

### 10. Build Shallow Recording Map

Green output uses shallow GLL nodes. Preprocess builds the map once; postprocess applies it without
performing a topology search. Forward retains all local elements in each snapshot.

1. Read `record_depth_max_m` and tile sizes (`tilex_elements`, `tiley_elements`) from `config.py`.
1. Compute `target_z = zmin + record_depth_max_m` (z positive downward).
1. Set `record_depth_actual_m` to the first horizontal element face at or below `target_z`.
1. Select non-PML elements whose centroids are above that depth; no element clipping.
1. Select all GLL nodes in those cells and deduplicate them by global GLL ID within each rank.
1. Store each recording cell's flattened GLL indices into the rank-unique node list.

`tile_index` is computed per cell and stored in `/field/cell/tile_index`:

- PML elements → `-1`
- Non-PML elements below `record_depth_actual_m` → `-1`
- Non-PML elements above recording depth → `tile_id = tile_y × n_tilex + tile_x`

Output in each `partition_{r}.h5`:

```
/recording/
  attrs: basis="gll", record_depth_max_m, record_depth_actual_m, excludes_pml=true
  gll_node_ids            int64[n_unique_gll]
  gll_node_coords         float64[n_unique_gll, 3]
  rec_cell_local          int32[n_record_cells]
  rec_cell_global_ids     int64[n_record_cells]
  cell_gll_node_index     int32[n_record_cells * NGLL^3]
```

### 11. Evaluate STF

Call `config.stf_func(t_s)` at `t_s = 0, solver_dt, 2*solver_dt, ..., (nsteps-1)*solver_dt`.

Output: `stf[nsteps]` time series array → written to config.h5 `/source/`.

### 12. Locate Source Elements + Precompute Interpolation Weights

Source position:

- **Surface mode** (default, `source_z_m = None`): source z = z_min (free surface). Search only free-surface elements (boundary_tag == 1).
- **Buried mode** (`source_z_m = float`): source z = user-specified depth (debugging/validation only). Search all non-PML elements via AABB bounding box + Newton iteration.

For both modes:

Source z = z_min (auto-placed on top free surface). Source is only specified by `source_x_m` and `source_y_m` in config.py.

1. Search only free-surface elements (those with a face on boundary_tag = 1) to locate all elements containing the source (source_x_m, source_y_m) projected onto z_min.
   The source may lie on a shared face, edge, or vertex of adjacent elements.
1. For each containing element, map source (x_s, y_s, z_s) to natural coordinates (ξ_s, η_s, ζ_s)
   via Newton iteration using precomputed dξ/dx.
1. Compute Lagrange interpolation weights: `w_ijk = l_i(ξ_s)·l_j(η_s)·l_k(ζ_s)` for each
   GLL node (i,j,k) in each containing element.
1. Normalize Lagrange weights: Σ w_ijk = 1 across all sharing surface elements.
1. Store element IDs, natural coordinates, and weights in config.h5 `/source/cells/`.

The forward solver multiplies these precomputed weights by STF amplitude and adds to the
residual — no runtime Newton iteration or element search needed.

### 13. Write Output Files

- **model.h5** — extended in-place with GLL geometry, `is_pml`, and boundary tags.
- **partition\_{r}.h5** — per-rank element data, GLL numbering, exchange patterns, metadata, and `/recording/` map
- **config.h5** — simulation, domain, source, weights, and STF. No force direction.
- **model_auxiliary.h5** (optional) — CSR adjacency relations

## HDF5 Output

> **Note:** Stage 1 writes to `/field/element/`. The Python writer materializes
> `/field/cell/`; the unified C++ path exposes the same data through a hard link. Forward and
> postprocess read `/field/cell/`.

### model.h5 (extended)

The preprocessor reads topology from `model.h5` and writes back:

- `/field/cell/coords`, `/field/cell/dxi_dx`, `/field/cell/jacobian` — GLL geometry (Stage 2)
- `/field/cell/lambda`, `/field/cell/mu` — elastic coefficients
- `/field/cell/mass` — lumped mass diagonal
- `/field/cell/vp`, `/field/cell/vs`, `/field/cell/density` — material properties
- `/field/cell/is_pml` — int8 flag per element (1=PML, 0=ordinary)
- `/field/cell/damping` — PML damping factor
- `/field/cell/tile_index` — tile assignment per cell (-1 for PML/deep)
- `/field/cell/global_cell2global_node` — global node numbering table
- `/field/surface/boundary_tag` — surface boundary tags (0=interior, 1=free surface, 2=absorbing)
- `/field/element/*` — Stage 1 output (GLL geometry only, no material)

Full schema for `/field/` groups in [model.md](model.md).

### partition\_{r}.h5

One per MPI rank. Contains owned GLL fields, ghost metadata, partition maps, and `/recording/`.
Full field conventions are documented in [model.md](model.md).

### config.h5

Single rank-invariant file shared across all 3 force direction runs. Direction is passed to the forward solver via `--direction {x,y,z}` CLI flag.

#### Schema

```
config.h5
├── /simulation/
│   ├── title                  : string
│   ├── polynomial_order       : int32            — N (GLL order)
│   ├── solver_dt              : float64          — auto-computed CFL timestep (Newmark loop)
│   ├── output_dt_s            : float64          — user-specified snapshot interval
│   ├── snapshot_stride        : int32            — solver steps per snapshot
│   ├── nsteps                 : int32            — derived total solver steps
│   ├── cfl_safety             : float64
│   ├── snapshot_precision     : string           — "float32" or "float64"
│   ├── restart_dt_s           : float64          — restart overwrite interval
│   ├── restart_stride         : int32            — solver steps per restart write
│   ├── record_depth_max_m     : float64          — requested shallow recording depth
│   ├── record_depth_actual_m  : float64          — snapped horizontal element-face depth
│   ├── tilex_elements         : int64[n_tiles]    — horizontal x tile sizes in elements
│   ├── tiley_elements         : int64[n_tiles]    — horizontal y tile sizes in elements
│   ├── nx_elements, ny_elements, nz_elements — mesh grid dims
│   ├── pml_{x,y,z}{min,max}   : int32            — PML thickness in elements
│   └── storage_limit_gb       : int32            — abort if estimated storage exceeds this
│
├── /domain/
│   ├── xmin, xmax             : float64          — domain bounds
│   ├── ymin, ymax             : float64
│   ├── zmin, zmax             : float64          — z positive downward
│   └── pml_thickness          : int32[6]         — [xmin,xmax,ymin,ymax,zmin,zmax] in element layers
│
└── /source/
    ├── x, y, z             : float64 attrs — source position
    ├── stf_t               : float64[nsteps]
    ├── stf_values          : float64[nsteps] — amplitude at t = n·solver_dt
    ├── n_src_cell         : attr int32        — number of containing elements
    └── /cells/
        ├── cell_ids        : int64[n_src_cell]         — global element IDs (0-based)
        ├── xi, eta, zeta      : float64[n_src_cell]       — natural coordinates in [-1, 1]
        └── weights            : float64[n_src_cell, NGLL, NGLL, NGLL] — Lagrange w_ijk (normalized Σw = 1)
```

Note: SLS attenuation data (`tau_sigma`, `tau_epsilon_mu`, `tau_epsilon_kappa`) is stored under `/field/cell/` in model.h5, not config.h5. The `tau_sigma` dataset stores `n_sls` and the attenuation reference frequency `f0_Hz` as attributes.
No `direction` attribute. Runtime `--direction` selects x/y/z; jobs share one `config.h5`.

## No Receivers

Preprocessor does not configure receivers. It builds a shallow GLL recording map from
`record_depth_max_m`. Postprocess uses those nodes directly.

## No Per-Cell Material Tags

Material is at GLL nodes per element via config.py functions. Forward solver reads them directly — no interpolation at runtime.

### 材料间断面

1. **单侧赋参**。当前流程依靠单元内侧探针判断界面物性，没有显式的单元材料标签。探针无法确定单侧值时，保留原采样值并记录 `unresolved`。强梯度或薄层模型需检查这些位置。
1. **界面几何**。八节点三线性六面体可以表示对齐的平面界面，对一般曲面只能分片近似。若间断面穿过单元内部，仅调整边界采样无法恢复单元内的跳变。
1. **流固耦合**。弹性核跳过 `mu <= 0` 的采样点。仅设置 `v_s = 0` 无法模拟流体压力传播和流固耦合。

## 性能调试输出

开发测试时设置 `GF_PRE_PROFILE=1`，预处理结束后会输出机器可解析的阶段计时：

```bash
GF_PRE_PROFILE=1 gf-preprocess
```

每行格式为 `[profile] stage=<名称> seconds=<秒> percent=<占比>%`。计时覆盖配置与拓扑
读取、GLL 几何、边界/PML、材料插值、Lamé 参数与 CFL、C-PML 参数、源定位、STF、
分区、记录映射、SLS 衰减参数以及 HDF5 写入。该开关用于开发期性能定位，未设置时不打印
阶段统计。

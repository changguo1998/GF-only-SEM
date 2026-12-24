# Design Decisions — Green's Function SEM Solver

This document records the architectural decisions made during the `/grill-me` session.
It is a working reference for development, kept under `docs/`.

Mathematical formulation for all methods below: [`docs/math.md`](math.md)

## 1. Physical Model

- **Method**: Continuous Galerkin Spectral Element Method (CG-SEM)
- **Geometry**: 3D Cartesian (start), spherical not planned
- **Physics**: Viscoelastic — elastic (baseline) + SLS (implemented, see `forward/viscoelastic/`)
- **Attenuation**: Fixed Q (frequency-independent) with standard linear solid (SLS) — implemented in `forward/viscoelastic/`, n_sls=3
- **Relaxation**: Per-GLL-node τ-method SLS parameters — implemented, see `preprocess/attenuation.py`
- **Wave equation**: Second-order hyperbolic, forward time integration

## 2. Discretization

- **Element type**: Hexahedra, Gauss-Lobatto-Legendre (GLL) quadrature
- **Polynomial order**: N=3 (testing), N=5 (production)
- **NGLL**: N+1 = 4 (test) / 6 (prod)
- **Time integration**: Newmark explicit (2nd order predictor-corrector, β=0, γ=½)
- **CFL**: Conditional stability, standard SEM constraint
- **NGLL derivation**: Implicit in array shapes — no separate attribute needed

## 3. Boundary Conditions

- **Absorbing boundaries**: C-PML (convolutional Perfectly Matched Layer), matching SPECFEM3D
- **Domain**: Cartesian box with C-PML layers surrounding the physical domain
- **zmin boundary mode**: `pml_zmin=0` selects the shallow-Earth free surface;
  `pml_zmin>0` selects an absorbing bottom face for full-space models
- **Coordinate convention**: z positive downward (seismology standard). z_min = top free surface, z_max = bottom.
- **PML thickness**: Configurable per face (default 3 elements)
- **PML precompute**: Preprocess writes all C-PML arrays. Forward reads and applies them.
- **Boundary detection**: Auto, by geometry. z_min = free surface (z positive downward), other domain bounds = absorbing. Auto-detection: z ≈ z_min → free surface (tag=1), other domain bounds → absorbing (tag=2).
  No GMSH physical groups needed.

## 4. Sources

- **Source type**: Single force (point impulse)
- **Directions**: 3 orthogonal (x, y, z)
- **Green's tensor**: Full 3×3 strain GF requires 3 forward runs (one per orthogonal force direction x, y, z)
- **Injection**: Lagrange interpolation to surrounding GLL nodes (sub-node accuracy)
  | **Source depth**: User specifies `source_x_m`, `source_y_m`. `source_z` is optionally **buried** via config field `source_z_m = None` (free surface, default) or `source_z_m = float` (debugging/validation). Preprocessor auto-detects surface vs buried mode.
- **Source weights**: Preprocessor writes source elements, natural coords, and weights. Forward only distributes them.
- **Source interpolation weights**: Normalized across all sharing surface elements so Σ w_ijk = 1
- **STF**: External — user-defined Python function in config script, evaluated by preprocessor
- **STF evaluation**: Integer timesteps only. STF[n] = force amplitude at t = n·solver_dt
- **No inline STF types**: Single user function replaces all STF parameterization
- **Source direction**: Not in config. Forward gets `--direction`; SLURM runs x/y/z jobs.

## 5. Architecture

- **Language (core)**: C++17

- **Build system**: CMake

- **Glue language**: Python

- **Project structure**:

  ```
  tools/           — GMSH → model.h5 converter (Python) + VTK tools (C++ primary, Python archived)
  preprocess/      — Python + C++17: GLL geometry, material interpolation, partition, config
  forward/— C++17: elastic physics library (libgf_elastic) + MPI solver executable
  forward/viscoelastic/  — C++17: viscoelastic SEM solver (SLS) — IMPLEMENTED
  compress/        - (removed) HDF5 compression - placeholder, see docs/deferred.md §2
  postprocess/     — C++17: strain GF extraction at shallow mesh vertices (Python archived)
  tests/
  external_reference_codes/
  ```

## 6. Mesh, I/O & Data Files

### File Pipeline

```
GMSH .msh → converter → model.h5 (topology only)
                         ↓
  model.h5 ─────────────────────┤
  config.py ───────────────────┤
                         ↓
                    preprocessor
                    ├── GLL geometry, dξ/dx → write back to model.h5 (extend)
                    ├── Material at GLL nodes
                    ├── lumped mass
                    ├── PML damping profiles
                    ├── Auto solver_dt from CFL + output_dt_s snapshot stride
                    ├── Recording map: shallow, non-PML mesh vertices
                    ├── Comprehensive validation
                    ├── METIS partition
                    ├── STF time series
                    ↓
              model.h5 (extended: +coords +dxi_dx)
               partition_{0,1,...}.h5 (per-rank, local subset)
               config.h5 (single, no direction)
                          ↓
                     forward solver --direction {x,y,z}
                         (reads partitions/partition_{r}.h5 + config.h5)
                          ↓
                    wavefields/{x,y,z}/record_{r}_{step}.h5
                    restart/{x,y,z}/restart_{r}.h5
                          ↓
                     postprocess (reads partition recording maps, prepares tile indexes,
                                  projects GLL strain; also reads model.h5/config.h5)
                          ↓
                    wavefields/tile_indexes/tile_index_x{i}_y{j}.h5
                    greenfun/tile_x{i}_y{j}.h5
```

### File Purposes

| File | Producer | Consumer | Content |
|------|----------|----------|---------|
| model.h5 | converter → preprocessor | preprocessor, postprocess | Topology, GLL geometry/material/mass, and `is_pml`; postprocess reads cell mass for strain projection |
| partition\_{r}.h5 | preprocessor | forward, postprocess, VTK tools | Per-rank element data, C-PML, partition metadata, and the only static `/recording/` layout |
| config.h5 | preprocessor | forward, postprocess | Simulation params, cadence, record depth, tile size, domain, source, STF, weights. No direction. |
| wavefields/{direction}/record\_{r}\_{step}.h5 | forward | postprocess | Element-local GLL fields plus source-partition range; one step per file |
| wavefields/tile_indexes/tile_index_x{i}\_y{j}.h5 | postprocess index stage | postprocess workers | One compact record-point→tile-node/mass lookup per output tile |
| wavefields/{direction}/restart\_{r}.h5 | forward | forward (`--resume`) | Latest full-volume restart: u, v, a, C-PML memory, step/time |
| model_auxiliary.h5 | preprocessor (optional) | validation | CSR adjacency relations |
| greenfun/tile_x{i}\_y{j}.h5 | postprocess | user | Projected GLL-node strain Green tensors and interpolation maps, x/y tiled |

### Design Rules

| Rule | Example |
|------|---------|
| X2Y naming for relations | `edge_to_vertex`, `cell_to_surface`, `dxi_dx` |
| Hierarchical scope prefixes | `global_`, `rank_`, `local_`, `ghost_`, `element_`, `node_` — see [naming-convention.md](design/naming-convention.md) |
| 1-based indexing, 0 = null | element IDs, vertex IDs, surface IDs |
| Sign = direction (signed int) | `+edge_id` = positive traversal, `-edge_id` = reverse |
| Element-first layout | `[n_cell, NGLL, NGLL, NGLL, ...]` |
| NGLL = N+1 embedded in shapes | Derived from array dims, not a separate attribute |
| Python configs as importable scripts | No YAML/TOML — `config.py` imported by preprocessor |
| Model and config in separate files | partition\_{r}.h5 = mesh data per rank; config.h5 = simulation parameters |

### Topology Hierarchy

```
vertex → edge → surface → cell
         (2 vertices)   (4 edges, quad)   (6 surfaces, hex)
```

### model.h5 Schema (Extended Geometry)

model.h5 holds topology, geometry, and full material/field data at GLL nodes:

```
model.h5
├── /topology/                  ← copied from converter
│   ├── n_vertex, n_edge, n_surface, n_cell  : attr int64
│   ├── vertex_to_coord         : float64[n_vertex, 3]
│   ├── edge_to_vertex          : int64[n_edge, 2]
│   ├── surface_to_edge         : int64[n_surface, 4]
│   └── cell_to_surface         : int64[n_cell, 6]
│
└── /field/cell/             ← GLL-node level [n_cell, NGLL, NGLL, NGLL, ...]
    ├── coords                  : float64[..., 3]   — GLL node (x,y,z)
    ├── jacobian                : float64[...]       — det(J)
    ├── dxi_dx                  : float64[..., 3,3]  — ∂ξ_i/∂x_j
    ├── mass                    : float64[...]       — lumped mass diagonal
    ├── vp, vs, density         : float64[...]       — material at GLL nodes
    ├── lambda, mu              : float64[...]       — elastic constants
    ├── damping                 : float64[...]       — PML damping profile
    ├── is_pml                  : int8[n_cell]       — PML flag
    └── tile_index              : int64[n_cell]      — tile ID or -1
```

These same field datasets are also written to `partition_{r}.h5` per rank.

### partition\_{r}.h5 Schema (Per-Rank)

Each partition file holds a local subset of all element data needed by one MPI rank:

```
partition_{r}.h5
├── /topology/                  ← local subset of topology
├── /field/cell/*            ← local subset: coords, dxi_dx, jacobian, mass, vp, vs, density, lambda, mu, cpml/*
│
└── /partition/
    ├── n_ranks                 : attr int32
    ├── n_local_cell         : attr int32
    ├── n_ghost_cell         : attr int32
    ├── n_global_nodes          : attr int64              — unique GLL nodes on this rank (n_rank_node)
    ├── use_global_dof          : attr int8               — 1=CG-SEM global DOF, 0=legacy element-local
    ├── local_cell_ids       : int64[n_local_cell]
    ├── ghost_cell_ids       : int64[n_ghost_cell]
    ├── ghost_owners            : int32[n_ghost_cell]
    ├── local_cell2rank_node : int64[n_local_cell * NGLL^3]  — ibool: flat per-rank GLL→node map (absent→legacy)
    └── /exchange/              — precomputed face-pair lists per neighbor

/recording/
├── attrs: basis="gll", record_depth_max_m, record_depth_actual_m, excludes_pml=true
├── gll_node_ids                : int64[n_unique_gll]
├── gll_node_coords             : float64[n_unique_gll, 3]
├── rec_cell_local              : int32[n_record_cells]
├── rec_cell_global_ids         : int64[n_record_cells]
└── cell_gll_node_index         : int32[n_record_cells × NGLL³]
```

### Record and Restart Format

The production build writes only compact recording-cell strain. The `DEBUG` build instead writes
full-domain element-local GLL strain plus displacement/velocity/acceleration, including PML cells,
to retain maximum diagnostic value. Both modes keep static coordinates and cell-to-node relations
in partition files and write separate latest-only restarts.

```
wavefields/{direction}/record_{r}_{step}.h5
├── common attrs: rank, source_direction, source_partition_start, source_partition_count
├── production attrs: cell_scope="recording_cells", n_record_cell
├── production strain : float32[1, n_record_cell, NGLL³, 6]
│
├── DEBUG attrs: cell_scope="all_local_cells", n_local_cell
├── strain              : float32[1, n_local_cell, NGLL³, 6]
├── displacement        : float32[1, n_local_cell, NGLL³, 3]
├── velocity            : float32[1, n_local_cell, NGLL³, 3]
└── acceleration        : float32[1, n_local_cell, NGLL³, 3]

wavefields/tile_indexes/tile_index_x{i}_y{j}.h5
├── attrs: schema_version=2, tile_x_index, tile_y_index, n_node_per_cell
├── rank_ids                   : int32[n_output_ranks]
├── rank_entry_offsets         : int64[n_output_ranks + 1]
├── record_cell_point_index    : int64[n_entries]
├── tile_local_node_index      : int32[n_entries]
├── cell_mass_index            : int64[n_entries]
├── gll_node_ids               : int64[n_tile_nodes]
├── gll_node_coords            : float64[n_tile_nodes, 3]
└── cell_gll_node_index        : int32[n_tile_cells, NGLL³]

wavefields/{direction}/restart_{r}.h5
├── attrs: rank, source_direction, step, time_s, ngll
├── displacement      : float64[n_cell_local, NGLL, NGLL, NGLL, 3]
├── velocity          : float64[n_cell_local, NGLL, NGLL, NGLL, 3]
├── acceleration      : float64[n_cell_local, NGLL, NGLL, NGLL, 3]
└── pml_memory_*      : float64[...]             # all C-PML state required for exact resume
```

Postprocess reconstructs the merged recording layout from `source_partition_start/count`.
Production compact records are read directly; Debug full-domain records use each partition's
`/recording/rec_cell_local` index. Legacy compact records without `cell_scope` remain readable in
their existing order.

### config.h5 Format

One file serves all force directions. Forward gets direction from `--direction {x,y,z}`:

```
config.h5
├── /simulation/
│   ├── title                  : string
│   ├── polynomial_order       : int32
│   ├── solver_dt              : float64            — auto-computed CFL timestep (Newmark loop)
│   ├── output_dt_s            : float64            — user-specified snapshot interval
│   ├── snapshot_stride        : int32              — solver steps per snapshot (integer)
│   ├── nsteps                 : int32              — total solver steps (derived from total_duration_s)
│   ├── cfl_safety             : float64
│   ├── snapshot_precision     : string             — "float32" or "float64"
│   ├── restart_dt_s           : float64            — latest-only restart overwrite interval
│   ├── restart_stride         : int32              — solver steps per restart write
│   ├── record_depth_max_m     : float64            — requested shallow recording depth
│   ├── record_depth_actual_m  : float64            — snapped spectral-element face depth
│   ├── nx_elements, ny_elements, nz_elements  : int64   — mesh grid dims
│   ├── pml_{x,y,z}{min,max}  : int64                — PML thickness in elements
│   ├── tilex_elements, tiley_elements : int64[n_tiles] - horizontal tile sizes in elements

│   ├── green_tile_size_m           : float64 (optional) — spatial tile size in meters; overrides element tiling
│   ├── log_stride             : int32              — progress-report interval in solver steps
│   └── storage_limit_gb       : int32              — abort if estimated storage exceeds this
│
├── /domain/
│   ├── xmin, xmax, ymin, ymax, zmin, zmax  : float64
│   └── pml_thickness          : int32[6]    — xmin,xmax,ymin,ymax,zmin,zmax
│
└── /source/
    │   ├── x, y, z                : float64            — source position (z = z_min for surface, source_z_m for buried)
    ├── stf                     : float64[nsteps]    — pre-evaluated STF time series (amplitude at t = n·solver_dt)
    ├── n_src_cell         : attr int32         — number of containing elements
    └── /elements/
        ├── cell_ids        : int64[n_src_cell]   — global element IDs (1-based)
        ├── xi, eta, zeta      : float64[n_src_cell] — natural coordinates
        └── weights            : float64[n_src_cell, NGLL, NGLL, NGLL] — Lagrange w_ijk (normalized)
```

Notes: `/field/cell/tau_sigma`, `/field/cell/tau_epsilon_mu`, and `/field/cell/tau_epsilon_kappa` are written when SLS attenuation is active. `tau_sigma` carries the `n_sls` and `f0_Hz` attributes needed to reconstruct the analytical complex modulus. No `direction`; runtime CLI sets it.

### Green's Function Output

Green library stores strain, not displacement. Tiles use element-index bins from `tilex_elements`/`tiley_elements` (default) or coordinate-index bins from `green_tile_size_m` (when set):

```
greenfun/
├── tile_x000_y000.h5
├── tile_x001_y000.h5
└── ...
```

Each tile stores projected global GLL nodes in its x/y bounds for all saved depths, including
`gll_node_ids`, `gll_node_coords`, and `cell_gll_node_index` for interpolation.

## 7. Preprocessor Decisions

- **Config format**: Importable Python script, not YAML/TOML. Dimensional fields use SI suffixes.
- **Material functions**: `config.py` defines `vp_m_s`, `vs_m_s`, and `density_kg_m3`. No separate binary model.
- **Output**: partition\_{r}.h5 (per-rank subset of element data) + single config.h5 (rank-invariant simulation + domain + source data).
- **Source direction**: NOT in config.py or config.h5. Preprocessor auto-generates one config.h5. Forward solver takes force direction via CLI `--direction {x,y,z}`.
- **Timestep split**: User sets `output_dt_s`, `restart_dt_s`, and `total_duration_s`. Preprocess computes `solver_dt`, `snapshot_stride`, and `restart_stride`. Forward writes strain/restart on those strides.
- **Validation**: Comprehensive checks at preprocess time:
  - Mesh: n_cell > 0, non-degenerate hex elements, det(J) > 0 at all GLL nodes
  - Material: vp > 0, vs ≥ 0, density > 0 at all GLL nodes
  - CFL: solver_dt auto-derived from the minimum of the elastic SEM CFL limit and the C-PML
    damping limit `1 / Σ d_axis,max`; snapshot_stride and restart_stride validated as integers
  - Boundary: Free surface detected at z ≈ z_min; PML has ≥ 2 elements per absorbing face (warn if thinner)
  - Source: x_m, y_m within domain bounds; stf_func returns finite non-NaN values over [0, nsteps×solver_dt]
  - Storage: estimated disk usage ≤ storage_limit_gb, abort if exceeded
  - Snapshot/restart cadence: nsteps % snapshot_stride == 0; restart_stride >= 1
- **Mesh output**: Preprocess adds GLL geometry and `is_pml` to `model.h5`. Rank-local data and `/recording/` go to `partition_{r}.h5`.
- **STF precompute**: Preprocess samples `stf_func(t_s)` at `solver_dt` and writes an array. Forward does no STF eval.
- **Mass computation**: After material interpolation (ρ needed for lumped mass).
- **CPML precompute**: Tag PML elements and write C-PML profiles (K/d/α per direction) and convolution coefficients (α/β 9 each, Ā₁…Ā₅, A₆…A₂₃). Both displacement-based correction (Ā₁…Ā₅) and strain-based correction (A₆…A₂₃) implemented. See [`docs/design/cpml.md`](design/cpml.md).
- **Partitioning**: METIS k-way partition + GLL node global numbering (ibool equivalent) + precomputed exchange patterns. Each rank gets its own partition\_{r}.h5 with local subset.
- **ibool (local_cell2rank_node)**: Per-rank unique GLL node numbering computed via coordinate sorting (matching SPECFEM3D's `get_global.f90`). Written as flat `int64[n_local * NGLL^3]` to `/field/cell/local_cell2rank_node`. Backward-compatible: absent → element-local DOF. Per-rank `n_rank_node` written as attribute.
- **Exchange pattern conversion**: Send/recv DOF indices use global per-rank DOF numbers (`iglob * 3 + dir`) instead of element-local (`elem * n_node * 3 + dir`).
- **Geometric precompute**: GLL coords, Jacobian, dξ/dx, lumped mass, C-PML arrays — all at GLL nodes. Written to partition\_{r}.h5 `/field/cell/.`

## 8. Forward Solver Decisions

- **Viscoelastic (SLS)**: SLS attenuation implemented — separate `forward/viscoelastic/` with element kernel, solver, and CUDA support. `has_attenuation` flag gates memory variable allocation and kernel branch. Verified: 16 ranks, 1000 steps, 0 crashes.
- **Matrix-free assembly**: No global system matrix. K·u computed element-by-element.
- **Global assembly (dual path)**: Two DOF numbering modes controlled by `use_global_dof` flag:
  - **Global DOF (CG-SEM)**: Element-level temp arrays + explicit `scatter_to_rank`/`gather_from_rank`
    via `local_cell2rank_node` (ibool). MPI exchange sums contributions at shared interface nodes.
    Requires mass exchange + u_tilde sync for multi-rank stability.
  - **Element-local (legacy, backward compat)**: Direct element-level arrays, no cross-element assembly.
    Used when partition file lacks `local_cell2rank_node`.
- **Precomputed data**: All mesh-dependent quantities read from partition\_{r}.h5 — no init phase.
- **Material**: Read at GLL nodes from partition\_{r}.h5 — no runtime interpolation.
- **Source injection**: Precomputed Lagrange weights and element list from config.h5 — forward solver distributes STF amplitude to GLL nodes via stored weights. No runtime Newton iteration.
- **PML damping**: Displacement-based C-PML (Wang et al. 2006, Xie et al. 2014) with accel correction (Ā₁…Ā₅, 3 memory vars/node) AND strain-based correction (A₆…A₂₃, 18 memory vars/node). Both fully implemented. Replaces old `v -= d·v`. See [`docs/design/cpml.md`](design/cpml.md).
- **No runtime PML build**: Damping profile precomputed by preprocessor, read from partition at startup.
- **Shared nodes**: Within-rank sums via `scatter_to_rank` (atomic add on GPU). Cross-rank sums via precomputed MPI exchange patterns (global DOF indices `iglob * 3 + dir`). Mass at shared nodes is exchanged so `a = (r_local + r_neighbor) / (m_local + m_neighbor)`. Predicted displacement (`u_tilde`) is exchanged + averaged before element kernel to keep state consistent across ranks.
- **Runtime loop (global DOF)**: Newmark predict → u_tilde sync (exchange + average at shared nodes via MPI) → gather → element residual → PML damping → source injection → scatter → MPI exchange → Newmark correct (using mass-exchanged mass) → strain recording.
- **Recording-mode strain**: Element-local strain is computed at every GLL point of each recorded
  cell via the derivative matrix and chain rule. Postprocess retains the mass-lumped discrete L2
  projection onto unique global GLL nodes: `Σ(mass × strain) / Σmass`. This reconciles only copies
  of the same node and is not Gaussian or Laplacian filtering. Smooth material models are the
  supported use case. Record one additional cell layer when queries approach the recording-depth
  bottom face, where the projection otherwise has one-sided element support.
- **3 runs per source**: Run x/y/z force jobs. One shared `config.h5`. Each writes `wavefields/{direction}/`.
- **Restart/resume**: Supports both DOF modes. `use_global_dof` attribute written to restart file. Global mode: flat `float64[n_rank_node * 3]` arrays. Element-local mode: `float64[n_local, NGLL, NGLL, NGLL, 3]` arrays. Reader auto-detects format. `--resume` continues from it.
- **Parallelism**: Pure MPI, one rank per core. GPU element residual works alongside MPI (GPU replaces only the element kernel; residual copied back to CPU for exchange); see [`gpu.md`](design/gpu.md).

## 9. Testing & Validation

- **C++ framework**: Catch2 (header-only via CMake FetchContent)
- **Python framework**: pytest + numpy.testing.assert_allclose
- **Testing tiers**:
  - **Unit (CI, always)**: Element assembly, Newmark step, PML variables, mesh loader, snapshot I/O, preprocessor validation (material, mesh, CFL, boundary)
  - **Integration (CI)**: Small forward run (N=3, few time steps), verify no crash, hash-check output
  - **Benchmark (Manual)**: Analytical benchmarks (homogeneous half-space, layered medium)
  - **Profile (Manual)**: Performance profiling, scalability check

## 10. Compression (DISABLED 2026-08-09 — mandatory rule)

- **Status**: Compression removed from all writers — gzip/shuffle filters no
  longer set on any dataset (postprocess tiles, preprocess model.h5). Only
  HDF5 chunking remains (element-first, time dim chunk=1).
- **Rule**: All `.h5` writes must EXPLICITLY disable compression — Python
  `create_dataset(..., compression=None)` on every call, C++ `H5P_DEFAULT` or
  chunk-only property lists (no `H5Pset_deflate`). Live in AGENTS.md
  Cross-Cutting Conventions; enforced on review.
- **Reason**: gzip level-4 on the Green's function tiles throttled post-run
  reads to ~15 MB/s (single-threaded zlib); uncompressed chunked I/O reads
  ~10x faster at the cost of ~3x larger tiles.
- **No post-hoc compression pass**

## 11. External References

- **SPECFEM3D** (Cartesian): `external_reference_codes/specfem3d/` — reference implementation
- **SPECFEM3D Globe** (spherical): `external_reference_codes/specfem3d_globe/` — reference

Both are untracked (`*.gitignore`). Changes to them do not affect the repo.

## 12. Green's Function Pipeline

- **3 orthogonal force directions**: 3 independent forward runs (one per fx, fy, fz) produce the full 6×3 Voigt-strain Green tensor at a single source location.
- **Single source location**: One source position per GF computation. Multiple source locations require separate preprocessor + 3×N forward runs.
- **Postprocess indexing**: Rank 0 rebuilds output-rank layouts from partition recording maps once
  before field I/O, broadcasts shared indexes, and writes one compact lookup file per tile. Each
  tile owner reads its node, record-point, and mass indexes once. The three directions must have
  identical output steps.
- **PML exclusion**: PML cells are excluded by the preprocessing recording map — only
  physical-domain shallow GLL nodes contribute.
- **Element tiling**: `tilex_elements`/`tiley_elements` define x/y tile sizes in elements. Tiles
  partition the non-PML interior. Each tile stores GLL-node Green tensors and cell interpolation
  maps for all recorded depths.
- **Reciprocity**: Source is on the top free surface. Strain records cover the configured shallow output volume.

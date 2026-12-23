"""Matched vertical-force half-space runs, with only surface traces retained."""

import runpy
import sys
from pathlib import Path

import h5py
import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]
base = folder.parent / "forward-baseline/layered-50x50x25/elastic"


def prepare(model, stride, layers, spacing, width, extension):
    from preprocess import cli

    padding = width - 5 + extension
    size = 50 + 2 * padding
    depth = 25 + padding
    if model in ("compact", "strata"):
        size = 22 + 2 * width
        depth = 11 + width
        padding = width - 14
    horizontal = np.arange(size + 1) * 1000.0
    vertical = np.r_[np.linspace(0, 1000, layers + 1), np.arange(2000, depth * 1000 + 1, 1000)]
    # Preserve all five physical targets and both 5 km absorbing layers.
    x_axis = y_axis = horizontal
    if spacing == 750:
        x_axis = np.r_[horizontal[:6], np.arange(5500, 45000, 750), horizontal[45:]]
        y_axis = np.r_[horizontal[:6], np.arange(6000, 45000, 750), horizontal[45:]]
    if spacing == 500:
        x_axis = y_axis = np.r_[horizontal[:5], np.arange(5000, 45000, 500), horizontal[45:]]
    nx, ny = len(x_axis) - 1, len(y_axis) - 1
    nz = len(vertical) - 1
    settings = dict(
        nx_elements=nx,
        ny_elements=ny,
        nz_elements=nz,
        lx=size * 1000.0,
        ly=size * 1000.0,
        lz=depth * 1000.0,
        source_x_m=18500.0 + padding * 1000,
        source_y_m=25500.0 + padding * 1000,
        tilex_elements=[nx - 2 * width],
        tiley_elements=[ny - 2 * width],
        postprocess_tiles=[(0, 0)],
        cfl_safety=1.5 * layers / stride,
        total_duration_s=7.3,
        storage_limit_gb=600.0,
        pml_thickness=dict(xmin=width, xmax=width, ymin=width, ymax=width, zmin=0, zmax=width),
    )
    if model in ("uniform", "compact", "mpi"):
        settings.update(VP_TOP_M_S=5000.0, VS_TOP_M_S=3000.0, DENSITY_TOP_KG_M3=2700.0)
    if model in ("compact", "strata"):
        settings["source_y_m"] = (width + 11.5) * 1000
    Path("config.py").write_text(
        (base / "config.py").read_text() + "".join(f"\n{k} = {v!r}" for k, v in settings.items())
    )
    sys.path.insert(0, str(Path.cwd()))
    __import__("config")
    runpy.run_path(str(root / "examples/halfspace-50x50x25/mesh_gen.py"), run_name="__main__")
    with h5py.File("model.h5", "r+") as file:
        vertices = file["topology/vertex_to_coord"]
        vertices[:, 0] = np.tile(x_axis, (ny + 1) * (nz + 1))
        vertices[:, 1] = np.tile(np.repeat(y_axis, nx + 1), nz + 1)
        vertices[:, 2] = np.repeat(vertical, (nx + 1) * (ny + 1))
    offsets = 18500.0 + padding * 1000 + np.arange(2000, 15000, 3000)
    assert all(
        np.min(abs(x_axis - point)) == 0
        or np.min(abs((x_axis[1:] + x_axis[:-1]) / 2 - point)) == 0
        for point in offsets
    )
    cli.main()
    with h5py.File("config.h5") as file:
        actual = file["simulation"].attrs["snapshot_stride"]
        assert actual == stride, (actual, stride)


def extract(name, targets=None, frames=146, destination=folder):
    from scipy.spatial import cKDTree

    with h5py.File("config.h5") as file:
        source = np.array([file["source"].attrs[key] for key in "xyz"])
        signal = file["source/stf_values"][:]
        times = file["source/stf_t"][:]
        settings = file["simulation"].attrs
        steps = np.arange(frames) * settings["snapshot_stride"]
        interval = settings["solver_dt"]
    if targets is None:
        targets = np.tile(source, (5, 1))
        targets[:, 0] += np.arange(2000, 15000, 3000)
        targets[:, 2] = 0
    nodes = []
    for rank in range(16):
        with h5py.File(f"partitions/partition_{rank}.h5") as file:
            nodes.append(file["field/cell/coords"][:].reshape(-1, 3))
    points = np.concatenate(nodes)
    distances, indices = cKDTree(points).query(targets)
    assert max(distances) < 1e-6, distances
    # CUDA concatenates partitions. MPI records each partition separately.
    mpi = Path("wavefields/z/record_1_0.h5").exists()
    stops = np.cumsum([len(part) for part in nodes]) if mpi else [len(points)]
    values = np.full((len(steps), len(indices), 3), np.nan, dtype=np.float32)
    start = 0
    for rank, stop in enumerate(stops):
        mask = (indices >= start) & (indices < stop)
        local = indices[mask] - start
        start = stop
        if not len(local):
            continue
        cells, index = np.unique(local // 125, return_inverse=True)
        for frame, step in enumerate(steps):
            with h5py.File(f"wavefields/z/record_{rank}_{step}.h5") as record:
                values[frame, mask] = record["displacement"][0, cells, :, :][index, local % 125]
    assert np.isfinite(values).all()
    np.savez(
        destination / f"{name}.npz",
        mpi=mpi,
        xyz=points[indices],
        source=source,
        solver_dt=interval,
        time_s=steps * interval,
        stf=signal,
        stf_t=times,
        displacement=values,
    )


if __name__ == "__main__":
    model, *numbers = sys.argv[2].split("-")
    if sys.argv[1] == "prepare":
        prepare(model, *map(int, numbers))
    else:
        extract(sys.argv[2])

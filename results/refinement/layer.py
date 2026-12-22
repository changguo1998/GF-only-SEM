"""Control the vertical mesh and compare z-force displacement with archived PyFK."""

import runpy
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

folder = Path(__file__).resolve().parent
name = "layered-50x50x25"
baseline = folder.parent / "forward-baseline" / name / "elastic"
original = folder.parent / "interface" / name / "z.npz"


def prepare(layers):
    from preprocess import cli

    config = Path("config.py")
    config.write_text(
        (baseline / "config.py").read_text()
        + f"\nnz_elements = {24 + layers}\ncfl_safety = {layers / 8}\ntotal_duration_s = 7.3\n"
    )
    sys.path.insert(0, str(Path.cwd()))
    __import__("config")
    runpy.run_path(str(folder.parents[1] / "examples" / name / "mesh_gen.py"), run_name="__main__")
    with h5py.File("model.h5", "r+") as model:
        vertices = model["topology/vertex_to_coord"]
        depths = np.concatenate([np.linspace(0, 1000, layers + 1), np.arange(2000, 25001, 1000)])
        vertices[:, 2] = np.repeat(depths, 51**2)

    cli.main()
    with h5py.File("config.h5") as config_file:
        settings = config_file["simulation"].attrs
        print(dict(settings))
        assert settings["snapshot_stride"] == 12
        np.testing.assert_allclose(settings["solver_dt"], 0.05 / 12, rtol=1e-12)
        assert settings["nz_elements"] == 24 + layers


def extract(layers):
    with np.load(original) as old:
        targets = old["xyz"]
    with h5py.File("config.h5") as config:
        source = np.array([config["source"].attrs[axis] for axis in "xyz"])
        settings = config["simulation"].attrs
        interval = settings["solver_dt"]
        steps = np.arange(146) * settings["snapshot_stride"]
        times = steps * interval
        signal = config["source/stf_values"][:]
    coordinates = []
    for rank in range(16):
        with h5py.File(f"partitions/partition_{rank}.h5") as partition:
            coordinates.append(partition["field/cell/coords"][:].reshape(-1, 3))
    points = np.concatenate(coordinates)
    distances, nodes = cKDTree(points).query(targets)
    assert max(distances) < 1e-6 and len(points) == (24 + layers) * 2500 * 125
    cells, index = np.unique(nodes // 125, return_inverse=True)
    values = []
    for step in steps:
        with h5py.File(f"wavefields/z/record_0_{step}.h5") as record:
            assert record["displacement"].shape == (1, len(points) // 125, 125, 3)
            values.append(record["displacement"][0, cells, :, :][index, nodes % 125])
    np.savez(
        folder / f"layer{layers}.npz",
        source=source,
        xyz=points[nodes],
        solver_dt=interval,
        time_s=times,
        displacement=values,
        stf=signal,
    )
    report(layers)


def report(layers):
    path = folder / f"layer{layers}.npz" if layers else original
    with np.load(path) as data:
        for i in range(5):
            with np.load(baseline / f"reference-{i}.npz") as ref:
                prediction = ref["pred"]
                count = len(prediction)
                np.testing.assert_array_equal(ref["src"], data["source"])
                np.testing.assert_allclose(ref["xyz"], data["xyz"][i], atol=1e-6, rtol=0)
                np.testing.assert_allclose(
                    ref["time_s"], data["time_s"][:count], atol=1e-12, rtol=0
                )
                values = data["displacement"][:count, i].astype(float)
                error = np.linalg.norm(values - prediction) / np.linalg.norm(prediction)
                scale = np.sum(values * prediction) / np.sum(prediction**2)
                corr = np.corrcoef(values.ravel(), prediction.ravel())[0, 1]
                assert np.isfinite([error, scale, corr]).all()
                print(
                    layers or 1,
                    data["solver_dt"],
                    ref["xyz"][0] - ref["src"][0],
                    count,
                    error,
                    scale,
                    corr,
                    sep=",",
                )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        {"prepare": prepare, "extract": extract}[sys.argv[1]](int(sys.argv[2]))
    else:
        print("layers,solver_dt,offset_m,frames,L2,scale,corr")
        for count in [0, 1, 2, 4]:
            report(count)
        with np.load(folder / "layer1.npz") as control:
            for count in [2, 4]:
                with np.load(folder / f"layer{count}.npz") as other:
                    for key in ["stf", "time_s", "source", "xyz", "solver_dt"]:
                        np.testing.assert_array_equal(control[key], other[key])

import runpy
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree

folder = Path(__file__).resolve().parent
archive = folder.parent / "forward-baseline"
root = folder.parents[1]
mode, name = sys.argv[1:]
joint = name == "joint"
base = archive / ("finite-q-p/viscoelastic" if joint else name + "/elastic")
if mode == "prepare":
    from preprocess import cli

    text = (base / "config.py").read_text()
    shear = "lambda z: np.where(z<=500.,40.,70.)" if name == "layer" else "20."
    Path("config.py").write_text(
        text
        + f"\nq_mu={shear}\nq_kappa=20.\nn_sls=3\nattenuation_reference_frequency_hz=1.\nrestart_dt_s=0.\nstorage_limit_gb=200.\n"
        + ("" if joint else "total_duration_s=2.5\n")
    )
    sys.path.insert(0, str(Path.cwd()))
    __import__("config")
    mesh = "layer" if name == "layer" else "finite-q-propagation"
    runpy.run_path(str(root / "examples" / mesh / "mesh_gen.py"), run_name="__main__")
    cli.main()
else:
    settings = runpy.run_path("config.py")
    axis = "x" if joint else "z"
    with h5py.File("config.h5") as cfg:
        src = np.array([cfg["source"].attrs[k] for k in "xyz"])
        attrs = cfg["simulation"].attrs
        dt = attrs["solver_dt"]
        steps = (
            np.arange(round(settings["total_duration_s"] / settings["output_dt_s"]))
            * attrs["snapshot_stride"]
        )
        data = dict(
            source=src,
            stf=cfg["source/stf_values"][:],
            stf_t=cfg["source/stf_t"][:],
            time_s=dt * steps,
        )
    with h5py.File("model.h5") as model:
        cells = model["field/cell"]
        rows = [0, len(cells["tau_sigma"]) - 1] if name == "layer" else [0]
        data["times"] = np.stack(
            [
                cells["tau_" + key][rows].reshape(len(rows), -1, 3)[:, 0]
                for key in ("sigma", "epsilon_mu", "epsilon_kappa")
            ],
            axis=1,
        )
    points = []
    for rank in range(settings["n_ranks"]):
        with h5py.File(f"partitions/partition_{rank}.h5") as part:
            points.append(part["field/cell/coords"][:].reshape(-1, 3))
    xyz = np.concatenate(points)
    targets = (
        src + np.array([[3000, 4000, 0], [5000, 0, 0], [0, 5000, 0]])
        if joint
        else np.load(base / "z.npz")["xyz"][[0, 2, 4]]
    )
    distance, index = cKDTree(xyz).query(targets)
    print("target offsets", distance, flush=True)
    data["xyz"] = xyz[index]
    cell, inv = np.unique(index // 125, return_inverse=True)
    values = []
    for step in steps:
        with h5py.File(f"wavefields/{axis}/record_0_{step}.h5") as shot:
            values.append(shot["displacement"][0, cell, :, :][inv, index % 125])
    assert np.isfinite(values).all()
    np.savez(folder / f"{name}.npz", displacement=values, **data)

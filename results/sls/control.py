"""Compare matched archived elastic records and the finite-Q full-space cases."""

import h5py
import numpy as np
from compare import base, full, load

for name, case, axis in [("shear", "finite-q-propagation", "y"), ("bulk", "finite-q-p", "x")]:
    path = base / case / "elastic"
    original = load(name, archived=True)
    data = dict(np.load(path / f"{axis}.npz"))
    with h5py.File(path / "config.h5") as cfg:
        data.update(stf=cfg["source/stf_values"][:], stf_t=cfg["source/stf_t"][:])
    for key in ("stf", "stf_t", "time_s", "source", "xyz"):
        np.testing.assert_allclose(data[key], original[key])
    data["times"] = np.repeat(original["times"][:, :1], 3, axis=1)
    pred = full(name, data, data["time_s"], 8)
    for i in range(len(data["xyz"])):
        error = np.linalg.norm(data["displacement"][:, i] - pred[:, i]) / np.linalg.norm(
            pred[:, i]
        )
        print(name, i, error)

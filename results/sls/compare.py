# ruff: noqa: E402
"""Compare selected raw traces without fitting amplitude or arrival time."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

folder = Path(__file__).resolve().parent
base = folder.parent / "forward-baseline"
root = folder.parents[1]
sys.path[:0] = [str(base), str(root)]
import pyfk
import viscoelastic as cl
from fk_model import predict

from examples.layer import reference
from preprocess.attenuation import compute_tau_from_q

FULL_SPACE = ("shear", "bulk", "joint", "bulk_wide", "joint_wide")


def load(name, archived=False):
    if not archived and name != "loh3":
        return dict(np.load(folder / f"{name}.npz"))
    path = {"bulk": "finite-q-p", "shear": "finite-q-propagation", "loh3": "loh3"}[name]
    source = folder.parent / "interface/loh3" if name == "loh3" else base / path / "viscoelastic"
    axis = {"bulk": "x", "shear": "y", "loh3": "z"}[name]
    data = dict(np.load(source / f"{axis}.npz"))
    with h5py.File(source / "config.h5") as cfg:
        data.update(stf=cfg["source/stf_values"][:], stf_t=cfg["source/stf_t"][:])
    if name == "loh3":
        rows = []
        for q in [40.0, 69.3]:
            stress, strain = compute_tau_from_q(np.full((1, 1, 1, 1), q), 1, 3, 2.5)
            rows.append(np.stack([item.ravel() for item in (stress, strain, stress)]))
        data["times"] = np.array(rows)
    else:
        data["times"] = np.stack(
            [data["tau_" + key] for key in ("sigma", "epsilon_mu", "epsilon_kappa")]
        )[None]
    return data


def surface(name, data, t):
    anchor = 1.0
    model = reference.LAYER_MODEL.copy()
    if name == "halfspace":
        model = model[1:]
    if name == "loh3":
        anchor = 2.5
        model = np.array([[1.0, 2.0, 4.0, 2.6, 40.0, 120.0], [0.0, 3.464, 6.0, 2.7, 69.3, 156.0]])
    config = partial(pyfk.Config, sls_times=data["times"], sls_reference_hz=anchor)
    src = data["source"]
    with patch.object(pyfk, "Config", config), patch.object(reference, "LAYER_MODEL", model):
        return np.stack(
            [
                predict(
                    reference,
                    src,
                    x,
                    t,
                    data["stf_t"],
                    data["stf"],
                    name == "loh3",
                    0.005,
                    [src[2]],
                )
                for x in data["xyz"]
            ],
            axis=1,
        )


def full(name, data, t, padding):
    dt = data["stf_t"][1]
    values = cl.sls_3d(
        5000,
        3000,
        2700,
        1.0,
        data["times"][0],
        dt,
        data["xyz"] - data["source"],
        data["stf"],
        int(name == "shear"),
        "displacement",
        padding,
    )
    index = np.rint(t / dt).astype(int)
    np.testing.assert_allclose(index * dt, t, atol=1e-10)
    return values[index]


def compare(name, compute):
    data = load(name)
    t = data["time_s"]
    if name == "loh3":
        t = t[t < 3.5]
    field = "velocity" if name == "loh3" else "displacement"
    observed = data[field][: len(t)].astype(float)
    target = folder / f"{name}-reference.npz"
    if compute:
        if name in FULL_SPACE:
            pred = full(name, data, t, 4)
            other = full(name, data, t, 8)
            print(
                name,
                "padding",
                np.linalg.norm(pred - other) / np.linalg.norm(other),
                file=sys.stderr,
            )
            pred = other
        else:
            pred = surface(name, data, t)
        assert pred.shape == observed.shape and np.isfinite(pred).all()
        np.savez(target, pred=pred, time_s=t, xyz=data["xyz"], times=data["times"])
    ref = np.load(target)
    for key, value in (("time_s", t), ("times", data["times"]), ("xyz", data["xyz"])):
        np.testing.assert_allclose(ref[key], value)
    for i, xyz in enumerate(data["xyz"]):
        a = observed[:, i].ravel()
        b = ref["pred"][:, i].ravel()
        l2 = np.linalg.norm(a - b) / np.linalg.norm(b)
        scale = a @ b / (b @ b)
        corr = np.corrcoef(a, b)[0, 1]
        assert np.isfinite([l2, scale, corr]).all()
        distance = np.linalg.norm(xyz - data["source"])
        print(f"{name},{i},{field},{distance:.3f},{l2:.9g},{scale:.9g},{corr:.9g}", flush=True)


if __name__ == "__main__":
    print("case,index,field,distance_m,relative_l2,scale,correlation")
    for name in sys.argv[1:] or [*FULL_SPACE, "halfspace", "layer", "loh3"]:
        compare(name, len(sys.argv) > 1)

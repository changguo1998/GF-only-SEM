# ruff: noqa: E402
import sys
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

base = Path(__file__).resolve().parents[1]
archive = base.parent / "results/forward-baseline"
sys.path[:0] = [
    str(base / "PyFK"),
    str(base / "SeisCL/SeisCL/analytical"),
    str(archive),
    str(base.parent),
]
import pyfk
import viscoelastic as cl
from fk_model import predict

from examples.layer import reference

assert base / "PyFK" in Path(pyfk.__file__).parents


def surface(name):
    folder = archive / name / "elastic"
    with np.load(folder / "reference-0.npz") as data, h5py.File(folder / "config.h5") as cfg:
        src = data["src"]
        pred = predict(
            reference,
            src,
            data["xyz"],
            data["time_s"],
            cfg["source/stf_t"][:],
            cfg["source/stf_values"][:],
            False,
            0.005,
            [src[2]],
        )
        print(name, np.linalg.norm(pred - data["pred"]) / np.linalg.norm(data["pred"]), flush=True)
        if name == "layer":
            np.testing.assert_allclose(
                pred, data["pred"], rtol=1e-8, atol=1e-12 * np.max(abs(pred))
            )
        return pred


def stokes():
    x = np.array([3000.0, 4000.0, 2000.0])
    r = np.linalg.norm(x)
    n = x / r
    a, b = r / 5000, r / 3000
    g = np.pi**2

    def force(t):
        return (1 - 2 * g * t * t) * np.exp(-g * t * t)

    def derivative(t):
        return 2 * g * t * (2 * g * t * t - 3) * np.exp(-g * t * t)

    def primitive(t):
        return t * np.exp(-g * t * t)

    t = np.arange(1024) * 0.01 - 2
    for axis in range(3):
        p = n * n[axis]
        z = np.eye(3)[axis]
        v = cl.sls_3d(5000, 3000, 2700, 1, elastic, 0.01, [x], force(t), axis)[:, 0]
        u = t[:, None]
        ref = (
            p * derivative(u - a) / 5000**2
            + (z - p) * derivative(u - b) / 3000**2
            + (3 * p - z)
            * (a * force(u - a) - b * force(u - b) + primitive(u - a) - primitive(u - b))
            / r**2
        ) / (4 * np.pi * 2700 * r)
        displacement = cl.sls_3d(
            5000, 3000, 2700, 1, elastic, 0.01, [x], force(t), axis, "displacement"
        )[:, 0]
        exact = (
            p * force(u - a) / 5000**2
            + (z - p) * force(u - b) / 3000**2
            + (3 * p - z)
            * (
                a * primitive(u - a)
                - b * primitive(u - b)
                + (np.exp(-g * (u - b) ** 2) - np.exp(-g * (u - a) ** 2)) / (2 * g)
            )
            / r**2
        ) / (4 * np.pi * 2700 * r)
        print("displacement", axis, np.linalg.norm(displacement - exact) / np.linalg.norm(exact))
        assert np.isfinite(v).all() and np.isfinite(displacement).all()
        print(
            "Stokes",
            axis,
            np.linalg.norm(v) / np.linalg.norm(ref),
            np.linalg.norm(v - ref) / np.linalg.norm(ref),
            flush=True,
        )


from functools import partial

from pyfk.gf.sls import moduli

from preprocess.attenuation import compute_tau_from_q, compute_unrelaxed_modulus_scale


def times(qs, qk):
    stress, shear = compute_tau_from_q(np.full((1, 1, 1, 1), qs), 1, 3, 1.0)
    _, bulk = compute_tau_from_q(np.full((1, 1, 1, 1), qk), 1, 3, 1.0)
    return np.stack([x.ravel() for x in (stress, shear, bulk)])


elastic = times(1e9, 1e9)


def sweep():
    model = pyfk.SeisModel(np.array([[0.0, 3.0, 5.0, 2.7, 100.0, 200.0]]))
    grid = 2 * np.pi * np.r_[0, np.geomspace(0.05, 3, 100), 1]
    omega = np.r_[grid, grid - 0.78125j]
    for qs, qk in [(20.0, 1e9), (1e9, 10.0), (20.0, 10.0), (1e9, 1e9)]:
        values = times(qs, qk)
        stress, shear, bulk = values

        def response(strain):
            scale = compute_unrelaxed_modulus_scale(stress, strain, 1.0)
            return (
                scale
                * np.sum(
                    (1 + 1j * omega[:, None] * strain) / (1 + 1j * omega[:, None] * stress), axis=1
                )
                / np.sum(strain / stress)
            )

        mu = 2.7 * 9 * response(shear)
        theory = np.stack([2.7 * 13 * response(bulk) + 4 * mu / 3, mu], axis=1)
        fk = np.array(moduli(model, values[None], 1.0, omega))[:, :, 0].T
        se = np.array([cl.sls_moduli(5000, 3000, 2700, 1.0, values, w) for w in omega]) / 1e9
        for result in (fk, se):
            np.testing.assert_allclose(result, theory, rtol=1e-13)
        print("moduli", qs, qk, max(np.max(abs(item / theory - 1)) for item in (fk, se)))


def layered():
    original = reference.LAYER_MODEL.copy()
    values = np.stack([times(20.0, 10.0), times(50.0, 100.0)])
    config = pyfk.Config(
        model=pyfk.SeisModel(original),
        source=pyfk.SourceModel(sdep=0.278, srcType="sf"),
        receiver_distance=[1.0],
        npt=128,
        dt=0.05,
        sls_times=values,
        sls_reference_hz=1.0,
    )
    np.testing.assert_array_equal(config.sls_times, values[[0, 0, 1]])
    data = np.array([trace.data for trace in pyfk.calculate_gf(config)[0]])
    assert np.isfinite(data).all() and np.linalg.norm(data) > 0
    surface("layer")
    reference.LAYER_MODEL = original[1:].copy()
    config_factory = partial(pyfk.Config, sls_times=elastic[None], sls_reference_hz=1.0)
    with patch.object(pyfk, "Config", config_factory):
        surface("halfspace")


if __name__ == "__main__":
    sweep()
    stokes()
    layered()

"""Compare sampled forward fields in SI units without postprocessing."""

import sys
from pathlib import Path

import h5py
import numpy as np

base = Path(__file__).resolve().parent
root = base.parents[1]
sys.path.insert(0, str(root / "examples/_shared"))
import finite_q_propagation as fq  # noqa: E402
from stokes_reference import stokes_displacement_piecewise_linear  # noqa: E402


def full(path):
    data = [np.load(path / "elastic" / f"{axis}.npz") for axis in "xyz"]
    t = data[0]["time_s"]
    for item in data:
        assert np.array_equal(t, item["time_s"])
        assert np.array_equal(data[0]["xyz"], item["xyz"])
    sem = np.stack([item["displacement"] for item in data], axis=-1)
    with h5py.File(path / "elastic/config.h5") as config:
        st = config["source/stf_t"][:]
        values = config["source/stf_values"][:]
    actual = data[0]["xyz"][:64]
    src = data[0]["source"]
    ref = np.stack(
        [
            stokes_displacement_piecewise_linear(xyz, src, 5000, 3000, 2700, t, st, values)
            for xyz in actual
        ],
        axis=1,
    )
    # Use a fixed early window for every full-space box.
    mask = t < 3.5
    obs = sem[mask, :64].astype(float)
    pred = ref[mask]
    norm = np.linalg.norm
    print(
        path.name,
        "L2",
        norm(obs - pred) / norm(pred),
        "scale",
        np.sum(obs * pred) / np.sum(pred**2),
        "corr",
        np.corrcoef(obs.ravel(), pred.ravel())[0, 1],
        "max_distance",
        np.linalg.norm(actual - data[0]["targets"][:64], axis=1).max(),
    )


def finite(path):
    shear = path.name == "finite-q-propagation"
    axis = "y" if shear else "x"
    elastic, visco = [np.load(path / mode / f"{axis}.npz") for mode in ("elastic", "viscoelastic")]
    for data in (elastic, visco):
        np.testing.assert_allclose(data["targets"], data["xyz"], atol=1e-3, rtol=0)
    np.testing.assert_allclose(elastic["time_s"], visco["time_s"])
    with h5py.File(path / "elastic/config.h5") as config:
        peak = config["source/stf_t"][np.argmax(abs(config["source/stf_values"][:]))]
    rho = float(visco["density"])
    mu = float(visco["mu"])
    bulk = float(visco["lambda"]) + 2 * mu / 3
    for f in (0.75, 0.875, 1.0):

        def ratio(data):
            return fq._windowed_transfer(
                data["time_s"],
                data["displacement"][:, :, int(shear)].T.astype(float),
                f,
                peak + np.array([1, 2]),
                1.2,
            )

        measured = ratio(visco) / ratio(elastic)
        if shear:
            omega = 2 * np.pi * f

            def transverse(modulus):
                return fq._transverse_green(
                    6000, omega, rho, modulus, bulk
                ) / fq._transverse_green(3000, omega, rho, modulus, bulk)

            # The independently preprocessed elastic model uses the reference velocity.
            expected = transverse(
                mu * fq._sls_modulus_ratio(omega, visco["tau_sigma"], visco["tau_epsilon_mu"])
            ) / transverse(rho * 3000**2)
        else:
            omega = 2 * np.pi * f

            # Axial Green function including both near-field terms.
            def axial(r, kappa):
                ks = omega * np.sqrt(rho / mu)
                kp = omega * np.sqrt(rho / (kappa + 4 * mu / 3))
                p = np.exp(-1j * kp * r)
                s = np.exp(-1j * ks * r)
                return kp**2 * p / r + 2 * (s * (1 + 1j * ks * r) - p * (1 + 1j * kp * r)) / r**3

            def transfer(kappa):
                return axial(10000, kappa) / axial(5000, kappa)

            expected = transfer(
                bulk * fq._sls_modulus_ratio(omega, visco["tau_sigma"], visco["tau_epsilon_kappa"])
            ) / transfer(rho * 5000**2 - 4 * mu / 3)
        print(path.name, f, fq.evaluate_transfer_error(measured, expected))


def grazing():
    for axis in "yz":
        small, large = [
            np.load(base / name / "elastic" / f"{axis}.npz") for name in ("grazing", "expanded")
        ]
        np.testing.assert_allclose(
            small["xyz"] - small["source"], large["xyz"] - large["source"], atol=1e-5
        )
        np.testing.assert_allclose(small["time_s"], large["time_s"])
        mask = large["time_s"] < 5.8
        full = large["displacement"][mask].astype(float)
        diff = small["displacement"][mask] - full
        print(
            "grazing",
            axis,
            np.max(np.linalg.norm(diff, axis=2), axis=0)
            / np.max(np.linalg.norm(full, axis=2), axis=0),
        )


grazing()
for case in sorted({p.parent.parent for p in base.glob("*/*/config.h5")}):
    if case.name.startswith("fullspace"):
        full(case)
    if case.name.startswith("finite-q"):
        finite(case)

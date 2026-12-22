"""Compare continuous material responses at real frequencies, without wave propagation."""

import csv
import runpy
import sys
from pathlib import Path

import numpy as np
from fk_model import loh_model

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base.parents[1]))
from preprocess.attenuation import (  # noqa: E402
    compute_tau_from_q,
    compute_unrelaxed_modulus_scale,
)


def properties(speed, omega):
    wavenumber = omega / speed
    return (speed**2).real / (speed**2).imag, omega / wavenumber.real, -1000 * wavenumber.imag


def evaluate(settings, frequencies):
    anchor = settings["attenuation_reference_frequency_hz"]
    nominal = loh_model(settings, align=False)
    corrected = loh_model(settings)
    np.testing.assert_allclose(
        corrected[:, 1:3] * (1 + np.log(anchor) / np.pi / corrected[:, 4:]), nominal[:, 1:3]
    )
    for layer, (material, reference) in enumerate(zip(nominal, corrected), 1):
        shear, longitudinal = material[1:3] * 1000
        stress, strain = compute_tau_from_q(
            material[4].reshape(1, 1, 1, 1), 1, settings["n_sls"], anchor
        )
        scale = compute_unrelaxed_modulus_scale(stress, strain, anchor).item()
        ratios = (strain / stress).ravel()
        weights = (ratios - 1) / ratios.sum()
        for frequency in frequencies:
            omega = 2 * np.pi * frequency
            # Moduli divided by density. The bulk modulus is lossless.
            shear_modulus = (
                shear**2 * scale * (1 - np.sum(weights / (1 + 1j * omega * stress.ravel())))
            )
            longitudinal_modulus = longitudinal**2 + 4 / 3 * (shear_modulus - shear**2)
            for index, (wave, modulus) in enumerate(
                [("S", shear_modulus), ("P", longitudinal_modulus)]
            ):
                target = reference[4 + index]
                speed = (
                    1000 * reference[1 + index] * (1 + (np.log(frequency) / np.pi + 0.5j) / target)
                )
                yield [
                    layer,
                    wave,
                    frequency,
                    target,
                    *properties(np.sqrt(modulus), omega),
                    *properties(speed, omega),
                ]


if __name__ == "__main__":
    folder = base / "loh3"
    config = runpy.run_path(str(folder / "viscoelastic/config.py"))
    anchor = config["attenuation_reference_frequency_hz"]
    samples = np.unique(np.r_[np.geomspace(anchor / 20, 3 * anchor, 100), 0.5, 1, 2, anchor])
    with (folder / "response.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            "layer wave frequency_hz target_q sls_q sls_speed_m_s sls_np_km fk_q fk_speed_m_s fk_np_km".split()
        )
        writer.writerows(evaluate(config, samples))

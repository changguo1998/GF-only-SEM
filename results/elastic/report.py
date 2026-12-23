"""Recompute comparisons using archived traces."""

import sys
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
results = folder.parent
sys.path.insert(0, str(results.parent / "examples/_shared"))
from stokes_reference import stokes_displacement_piecewise_linear  # noqa: E402

norm = np.linalg.norm
print(
    "case,reference,window_s,point_or_side,relative_l2_percent,coefficient,window_error_over_total_percent"
)


def compare(name, reference, start, end, index, obs, pred, total=None):
    total = pred if total is None else total
    print(
        f"{name},{reference},{start}-{end},{index},{100 * norm(obs - pred) / norm(pred):.8g},,{100 * norm(obs - pred) / norm(total):.8g}"
    )


def surface(data, name, ref, index, start, end, label):
    section = slice(round(start * 20), round(end * 20))
    np.testing.assert_allclose(data["time_s"][section], ref["time_s"][section])
    np.testing.assert_allclose(
        data["xyz"][index] - data["source"],
        ref["xyz"] - ref["source" if "source" in ref else "src"],
    )
    compare(
        name,
        label,
        start,
        end,
        2 + index * 3,
        data["displacement"][section, index].astype(float),
        ref["pred"][section],
        ref["pred"][: section.stop],
    )


control = np.load(results / "refinement/layer4.npz")
for width in (3, 5, 7):
    path = folder / f"strata-12-4-1000-{width}-0.npz"
    data = np.load(path)
    for key in ("time_s", "stf"):
        np.testing.assert_allclose(data[key], control[key])
    np.testing.assert_allclose(data["xyz"] - data["source"], control["xyz"] - control["source"])
    for i in range(5):
        compare(
            path.stem,
            "layer4",
            0,
            7.3,
            2 + 3 * i,
            data["displacement"][:, i].astype(float),
            control["displacement"][:, i].astype(float),
        )

for i in range(5):
    end = [3.5, 4.5, 5.5, 6.5, 7.3][i]
    lamb = np.load(results / f"boundary/lamb{i}.npz")
    for spacing in (1000, 750, 500):
        name = f"uniform-12-4-{spacing}-5-0"
        data = np.load(results / f"boundary/{name}.npz")
        surface(data, name, lamb, i, 0, 7.3, "Lamb")
        surface(data, name, lamb, i, end - 2, end, "Lamb")
    ref = np.load(folder / f"late{i}.npz")
    old = np.load(results / "interface/layered-50x50x25/z.npz")
    surface(old, "coarse", ref, i, 0, 10, "PyFK")
    surface(old, "coarse", ref, i, end, 10, "PyFK")
    for spacing in (1000, 750, 500):
        data = (
            control
            if spacing == 1000
            else np.load(results / f"boundary/layer-12-4-{spacing}-5-0.npz")
        )
        surface(data, f"layer{spacing}", ref, i, 0, 7.3, "PyFK")
        if end < 7.3:
            surface(data, f"layer{spacing}", ref, i, end, 7.3, "PyFK")

for size in (20, 24, 28):
    path = folder / f"full-{size}-10.npz"
    data = np.load(path)
    pred = np.stack(
        [
            stokes_displacement_piecewise_linear(
                point, data["source"], 5000, 3000, 2700, data["time_s"], data["stf_t"], data["stf"]
            )[:, :, 2]
            for point in data["xyz"]
        ],
        axis=1,
    )
    compare(path.stem, "Stokes", 0, 3.5, "all", data["displacement"].astype(float), pred)

for path in (folder / f"interface-{axis}-{n}.csv" for axis in "xy" for n in (8, 12, 16)):
    rows = np.loadtxt(path, delimiter=",")
    for side, expected in [(-1, -0.2), (1, 0.8)]:
        cross, basis, response = rows[rows[:, 1] == side, 2:].sum(axis=0)
        error = np.sqrt(
            max(0, response - 2 * expected * cross + expected**2 * basis) / basis
        ) / abs(expected)
        print(f"{path.stem},Zoeppritz,0-0.6,{side},{100 * error:.8g},{cross / basis:.9g},")

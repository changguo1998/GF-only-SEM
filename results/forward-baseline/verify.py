"""Audit the retained baseline against each case's expected time grid and directions."""

import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np

base = Path(__file__).resolve().parent
cases = sorted({p.parent.parent for p in base.glob("*/*/config.h5")})
assert len(cases) == 20
rows = []
for case in cases:
    expected = {"elastic": "xyz"}
    if case.name.startswith("finite-q"):
        axis = "x" if case.name == "finite-q-p" else "y"
        expected = {"elastic": axis, "viscoelastic": axis}
    if case.name in ("grazing", "expanded"):
        expected = {"elastic": "yz"}
    if case.name == "loh1":
        expected = {"elastic": "z"}
    if case.name == "loh3":
        expected = {"viscoelastic": "z"}
    for physics, axes in expected.items():
        folder = case / physics
        with h5py.File(folder / "config.h5") as config:
            sim = config["simulation"].attrs
            steps = np.arange(0, sim["nsteps"], sim["snapshot_stride"])
            dt = sim["solver_dt"]
            source = np.array([config["source"].attrs[key] for key in "xyz"])
        for axis in axes:
            path = folder / f"{axis}.npz"
            with np.load(path) as data:
                np.testing.assert_array_equal(data["source"], source)
                np.testing.assert_array_equal(data["step"], steps)
                np.testing.assert_array_equal(data["time_s"], steps * dt)
                points = len(data["xyz"])
                assert points > 0 and np.isfinite(data["xyz"]).all()
                for field in ("strain", "displacement", "velocity", "acceleration"):
                    values = data[field]
                    assert values.shape == (len(steps), points, 6 if field == "strain" else 3)
                    assert np.isfinite(values).all()
                peak = np.abs(data["displacement"]).max()
                assert peak > 0
                rows.append(
                    [
                        len(rows) + 1,
                        case.name,
                        physics,
                        axis,
                        points,
                        len(steps),
                        dt,
                        peak,
                        hashlib.sha256(path.read_bytes()).hexdigest(),
                    ]
                )
assert len(rows) == 52
output = base / "manifest.csv"
if output.exists():
    with output.open() as old:
        assert list(csv.reader(old))[1:] == [list(map(str, row)) for row in rows]
else:
    with output.open("w") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "编号",
                "算例",
                "类型",
                "加力方向",
                "采样点数",
                "帧数",
                "求解步长（秒）",
                "位移分量绝对峰值（米）",
                "SHA256",
            ]
        )
        writer.writerows(rows)
print(len(cases), "cases,", len(rows), "records,", sum(row[5] for row in rows), "frames")

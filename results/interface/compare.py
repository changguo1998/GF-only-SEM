"""Compare interface reruns with the fixed nonperiodic baseline and its references."""

import csv
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np

folder = Path(__file__).resolve().parent
baseline = folder.parent / "forward-baseline"
sys.path.insert(0, str(folder.parents[1] / "examples/_shared"))
from stokes_reference import stokes_displacement_piecewise_linear  # noqa: E402

cases = [
    "layer",
    "layer-shallow-source",
    "layer-surface-source-cpp",
    "layered-50x50x25",
    "loh1",
    "loh3",
    "halfspace",
    "fullspace-cubic",
]


def relative(observed, reference):
    return np.linalg.norm(observed.astype(float) - reference.astype(float)) / np.linalg.norm(
        reference.astype(float)
    )


def local_strain(path, old, new):
    with np.load(path) as local:
        strain = local["strain"]
        counts = local["counts"]
        assert np.all(counts > 0) and sum(counts) == strain.shape[1]
        points = np.repeat(new["xyz"], counts, axis=0)
        np.testing.assert_allclose(points, local["xyz"], rtol=0, atol=1e-6)
        starts = np.cumsum([0, *counts[:-1]])
        averaged = np.add.reduceat(strain, starts, axis=1) / counts[None, :, None]
        indices = []
        for start, count, nearest in zip(starts, counts, local["near"], strict=True):
            matches = np.flatnonzero(local["nodes"][start : start + count] == nearest)
            assert len(matches) == 1
            indices.append(start + matches[0])
        return [relative(strain[:, indices], old["strain"]), relative(averaged, new["strain"])]


def compare_fields(name, source, current):
    axes = "z" if name.startswith("loh") else "xyz"
    records = []
    for axis in axes:
        path = current / f"{axis}.npz"
        with np.load(source / path.name) as old, np.load(path) as new:
            for key in ["targets", "xyz", "source", "solver_dt", "step", "time_s"]:
                np.testing.assert_array_equal(new[key], old[key])
            changes = []
            for field in ["displacement", "velocity", "acceleration", "strain"]:
                values = new[field]
                assert values.shape == old[field].shape and np.isfinite(values).all()
                changes.append(relative(values, old[field]))
            if name in ("halfspace", "fullspace-cubic"):
                changes.extend(local_strain(current / f"local-{axis}.npz", old, new))
            else:
                changes.extend(["", ""])
            records.append(
                [
                    name,
                    axis,
                    len(new["step"]),
                    float(new["solver_dt"]),
                    *changes,
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                ]
            )
    return records


def metrics(name, point, end, old, new, prediction):
    scale = np.sum(new * prediction) / np.sum(prediction**2)
    corr = np.corrcoef(new.ravel(), prediction.ravel())[0, 1]
    values = [relative(old, prediction), relative(new, prediction), scale, corr]
    assert np.isfinite(values).all()
    return [name, point, end, *values]


def surface(name, source, current):
    field = "velocity" if name.startswith("loh") else "displacement"
    with np.load(source / "z.npz") as old, np.load(current / "z.npz") as new:
        for i, xyz in enumerate(new["xyz"]):
            with np.load(source / f"reference-{i}.npz") as ref:
                prediction = ref["pred"]
                count = len(prediction)
                np.testing.assert_array_equal(ref["src"], new["source"])
                np.testing.assert_array_equal(ref["xyz"], xyz)
                np.testing.assert_array_equal(ref["time_s"], new["time_s"][:count])
                end = float(
                    (source.parent / "reference.log")
                    .read_text()
                    .split("RESULT ")[i + 1]
                    .split()[2]
                )
                assert count == np.count_nonzero(new["time_s"] < end)
                row = metrics(
                    name,
                    i,
                    end,
                    old[field][:count, i],
                    new[field][:count, i].astype(float),
                    prediction,
                )
                np.testing.assert_allclose(row[3], ref["l2"], rtol=1e-12)
                yield row


def fullspace(name, source, current):
    with np.load(current / "x.npz") as data, h5py.File(current / "config.h5") as config:
        time = data["time_s"]
        mask = time < 3.5
        prediction = np.stack(
            [
                stokes_displacement_piecewise_linear(
                    xyz,
                    data["source"],
                    5000,
                    3000,
                    2700,
                    time,
                    config["source/stf_t"][:],
                    config["source/stf_values"][:],
                )
                for xyz in data["xyz"][:64]
            ],
            axis=1,
        )[mask]

    def stack(directory):
        return np.stack(
            [np.load(directory / f"{axis}.npz")["displacement"][mask, :64] for axis in "xyz"],
            axis=-1,
        ).astype(float)

    return metrics(name, "all64", 3.5, stack(source), stack(current), prediction)


def audit(name):
    source = baseline / name / ("viscoelastic" if name == "loh3" else "elastic")
    current = folder / name
    with h5py.File(current / "config.h5") as new, h5py.File(source / "config.h5") as old:
        for key in ["source/stf_t", "source/stf_values"]:
            np.testing.assert_array_equal(new[key][:], old[key][:])
        for key in ["solver_dt", "nsteps", "snapshot_stride"]:
            assert new["simulation"].attrs[key] == old["simulation"].attrs[key]
    records = compare_fields(name, source, current)
    rows = (
        [fullspace(name, source, current)]
        if name == "fullspace-cubic"
        else list(surface(name, source, current))
    )
    return records, rows


def check_table(filename, header, rows):
    path = folder / filename
    if path.exists():
        with path.open() as stream:
            assert list(csv.reader(stream)) == [
                header.split(),
                *[list(map(str, row)) for row in rows],
            ]
    else:
        with path.open("w") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)


if __name__ == "__main__":
    records, rows = [], []
    for name in cases:
        fields, errors = audit(name)
        records.extend(fields)
        rows.extend(errors)
        print(name, [round(100 * r[4], 5) for r in errors])
    assert len(records) == 20 and len(rows) == 36
    check_table(
        "records.csv",
        "case axis frames solver_dt displacement velocity acceleration strain nearest_strain repeat_mean_strain sha256",
        records,
    )
    check_table("metrics.csv", "case point end_s baseline_l2 current_l2 scale corr", rows)
    print(
        len(records), "records,", sum(r[2] for r in records), "frames,", len(rows), "comparisons"
    )

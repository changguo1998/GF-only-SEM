"""Check one PyFK case against the archived GPU records and sensitivity runs."""

import csv
import io
import subprocess
import sys
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parent
name = sys.argv[1]
folder = base / name / ("viscoelastic" if name == "loh3" else "elastic")
controls = base.parents[1] / "tmp" / "fk" / name
data = np.load(folder / "z.npz")
rows = []
log = (folder.parent / "reference.log").read_text().splitlines()
assert len(log) == len(data["xyz"])
for index, xyz in enumerate(data["xyz"]):
    filename = f"reference-{index}.npz"
    path = folder / filename
    old = np.load(
        io.BytesIO(
            subprocess.check_output(
                ["git", "show", "b7dc5ee:" + str(path.relative_to(base.parents[1]))], cwd=base
            )
        )
    )
    ref = np.load(path)
    pred = ref["pred"]
    np.testing.assert_array_equal(ref["src"], data["source"])
    np.testing.assert_array_equal(ref["xyz"], xyz)
    np.testing.assert_array_equal(ref["time_s"], data["time_s"][: len(pred)])
    np.testing.assert_array_equal(ref["time_s"], old["time_s"])
    assert ref["dt_s"] == 0.005 and ref["npt"] == 2048 and ref["kmax"] == 15
    assert ref["dk"] == 0.00625 and ref["suppression_sigma"] == 8
    obs = data["velocity" if name.startswith("loh") else "displacement"][
        : len(pred), index
    ].astype(float)
    metrics = [
        np.linalg.norm(obs - pred) / np.linalg.norm(pred),
        np.sum(obs * pred) / np.sum(pred**2),
        np.corrcoef(obs.ravel(), pred.ravel())[0, 1],
    ]
    assert np.isfinite(metrics).all()
    np.testing.assert_allclose(metrics, [ref[k] for k in ("l2", "scale", "corr")], rtol=1e-12)
    np.testing.assert_allclose(metrics, list(map(float, log[index].split()[4:])), rtol=1e-12)
    row = [
        name,
        index,
        float(old["l2"]),
        metrics[0],
        np.linalg.norm(old["pred"] - pred) / np.linalg.norm(pred),
    ]
    for variant in ("coarse", "cutoff", "depth", "unaligned"):
        control = controls / variant / filename
        if (
            variant == "depth"
            and name != "layer-surface-source-cpp"
            or variant == "unaligned"
            and name != "loh3"
        ):
            row.append("")
            continue
        with np.load(control) as test:
            np.testing.assert_array_equal(test["time_s"], ref["time_s"])
            assert test["dt_s"] == (0.01 if variant == "coarse" else 0.005)
            assert test["kmax"] == (30 if variant == "cutoff" else 15)
            row.append(
                float(test["l2"])
                if variant == "unaligned"
                else np.linalg.norm(test["pred"] - pred) / np.linalg.norm(pred)
            )
    rows.append(row)
with (folder.parent / "sensitivity.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(
        "case index old_l2 new_l2 reference_change dt_change kmax_change depth_change unaligned_l2".split()
    )
    writer.writerows(rows)
print(name, len(rows), "verified")

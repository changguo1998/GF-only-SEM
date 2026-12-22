"""Check surface waveforms directly against Lamb or PyFK."""

import os
import runpy
import sys
from pathlib import Path

import h5py
import numpy as np

base = Path(__file__).resolve().parent
root = base.parents[1]
sys.path.insert(0, str(root))
name = sys.argv[1]
folder = base / name / ("viscoelastic" if name == "loh3" else "elastic")
data = np.load(folder / "z.npz")
src = data["source"].copy()
time = data["time_s"]
with h5py.File(folder / "config.h5") as cfg:
    st = cfg["source/stf_t"][:]
    force = cfg["source/stf_values"][:]
if name.startswith("halfspace"):
    from examples.halfspace.reference_sampling import converged_displacement, sampled_displacement
else:
    from fk_model import loh_model, predict

    from examples.layer import reference

    variant = os.environ.get("FK_VARIANT", "final")
    if variant not in ("final", "coarse", "cutoff", "depth", "unaligned"):
        raise ValueError(variant)
    if name.startswith("loh"):
        reference.LAYER_MODEL = loh_model(
            runpy.run_path(str(folder / "config.py")), variant != "unaligned"
        )
    elif (folder / "config.py").exists():
        reference.LAYER_MODEL = runpy.run_path(str(folder / "config.py"))["LAYER_MODEL"]
    dt = 0.01 if variant == "coarse" else 0.005
    if variant == "cutoff":
        reference.KMAX *= 2
    depths = [src[2]]
    if src[2] == 0:
        depths = [80, 40, 20] if variant == "depth" else [40, 20, 10]
    destination = folder if variant == "final" else root / "tmp" / "fk" / name / variant
    destination.mkdir(parents=True, exist_ok=True)
for index, xyz in enumerate(data["xyz"]):
    if len(sys.argv) > 2 and index != int(sys.argv[2]):
        continue
    assert xyz[2] == 0
    end = (
        [3.5, 4.5, 5.5, 6.5, 7.3][index]
        if "50x" in name
        else (3.5 if name.startswith("loh") else 2.5)
    )
    t = time[time < end]
    if name.startswith("halfspace"):
        offset = xyz[:2] - src[:2]
        radius = np.linalg.norm(offset)
        radial = src.copy()
        radial[0] += radius
        radial[2] = 0

        def evaluate(level):
            return sampled_displacement(
                5000, 3000, 2700, src, radial, t, st, force, level, n_quad_pts=32, n_seg=100
            )

        ref, level, change = converged_displacement(
            evaluate, t, end, initial_refinement=4, max_refinement=128
        )
        pred = ref[:, :, 2].copy()
        pred[:, :2] = ref[:, 0, 2, None] * offset / radius
    else:
        pred = predict(reference, src, xyz, t, st, force, name.startswith("loh"), dt, depths)
    obs = data["velocity" if name.startswith("loh") else "displacement"][: len(t), index].astype(
        float
    )
    scale = np.sum(obs * pred) / np.sum(pred**2)
    l2 = np.linalg.norm(obs - pred) / np.linalg.norm(pred)
    corr = np.corrcoef(obs.ravel(), pred.ravel())[0, 1]
    assert np.isfinite([scale, l2, corr]).all()
    print("RESULT", name, index, end, l2, scale, corr, flush=True)
    np.savez(
        (folder if name.startswith("halfspace") else destination) / f"reference-{index}.npz",
        time_s=t,
        pred=pred,
        xyz=xyz,
        src=src,
        l2=l2,
        scale=scale,
        corr=corr,
        **(
            {}
            if name.startswith("halfspace")
            else dict(
                dk=reference.DK,
                suppression_sigma=reference.SUPPRESSION_SIGMA,
                kmax=reference.KMAX,
                dt_s=dt,
                npt=round(10.24 / dt),
                samples_before_first_arrival=round(1 / dt),
                depths_m=depths,
                layer_model=reference.LAYER_MODEL,
            )
        ),
    )

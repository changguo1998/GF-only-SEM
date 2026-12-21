"""Check surface waveforms directly against Lamb or PyFK."""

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
    from examples.layer import reference

    if name.startswith("loh"):
        reference.LAYER_MODEL = np.array(
            [[1.0, 2.0, 4.0, 2.6, 1e9, 1e9], [0.0, 3.464, 6.0, 2.7, 1e9, 1e9]]
        )
        if name == "loh3":
            for row, q in zip(reference.LAYER_MODEL, (40, 69.3)):
                row[4:] = [q, q * 0.75 * (row[2] / row[1]) ** 2]
    if name.startswith("layered"):
        reference.LAYER_MODEL = runpy.run_path(str(folder / "config.py"))["LAYER_MODEL"]
    if src[2] == 0:
        src[2] = 1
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
        dt = min(time[1], 0.01)
        fine_t = np.arange(0, 10.24, dt)
        impulse = reference.compute_green_tensor(src, xyz, fine_t)
        signal = np.interp(fine_t, st, force, right=0)
        fine_pred = np.stack(
            [np.convolve(impulse[:, k, 2], signal)[: len(fine_t)] * dt for k in range(3)], axis=1
        )
        if name.startswith("loh"):
            fine_pred = np.gradient(fine_pred, dt, axis=0)
        pred = np.stack([np.interp(t, fine_t, c) for c in fine_pred.T], axis=1)
    obs = data["velocity" if name.startswith("loh") else "displacement"][: len(t), index].astype(
        float
    )
    scale = np.sum(obs * pred) / np.sum(pred**2)
    l2 = np.linalg.norm(obs - pred) / np.linalg.norm(pred)
    corr = np.corrcoef(obs.ravel(), pred.ravel())[0, 1]
    assert np.isfinite([scale, l2, corr]).all()
    print("RESULT", name, index, end, l2, scale, corr, flush=True)
    np.savez(
        folder / f"reference-{index}.npz",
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
            else dict(dk=reference.DK, suppression_sigma=reference.SUPPRESSION_SIGMA)
        ),
    )

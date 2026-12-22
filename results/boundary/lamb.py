"""Generate a common reference for all time steps from the fine source samples."""

import sys
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parents[1]))


def generate(index):
    from examples.halfspace.reference_sampling import converged_displacement, sampled_displacement

    with np.load(folder.parent / "refinement/layer4.npz") as data:
        source = data["source"]
        xyz = data["xyz"][index]
        times = data["time_s"]
        signal = data["stf"]
        source_times = np.arange(len(signal)) * data["solver_dt"]

    def evaluate(level):
        return sampled_displacement(
            5000,
            3000,
            2700,
            source,
            xyz,
            times,
            source_times,
            signal,
            level,
            n_quad_pts=32,
            n_seg=100,
        )

    ref, level, change = converged_displacement(
        evaluate, times, 7.3, initial_refinement=4, max_refinement=256
    )
    print(index, level, change, flush=True)
    np.savez(
        folder / f"lamb{index}.npz",
        pred=ref[:, :, 2],
        xyz=xyz,
        src=source,
        time_s=times,
        level=level,
        change=change,
    )


if __name__ == "__main__":
    generate(int(sys.argv[1]))

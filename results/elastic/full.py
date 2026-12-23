"""Keep source, receivers, PML width and time step fixed across grids."""

import itertools
import runpy
import sys
from pathlib import Path

import h5py
import numpy as np

folder = Path(__file__).resolve().parent
root = folder.parents[1]


def prepare(count, stride):
    from preprocess import cli

    width = count // 4
    settings = dict(
        nx_elements=count,
        ny_elements=count,
        nz_elements=count,
        source_x_m=9000.0,
        source_y_m=9000.0,
        source_z_m=9000.0,
        pml_thickness={key: width for key in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")},
        tilex_elements=[count // 2],
        tiley_elements=[count // 2],
        total_duration_s=3.5,
        output_dt_s=0.05,
        storage_limit_gb=150.0,
        cfl_safety=0.16 * count / 18 * 10 / stride,
    )
    template = folder.parent / "forward-baseline/fullspace24/elastic/config.py"
    Path("config.py").write_text(
        template.read_text() + "".join(f"\n{k} = {v!r}" for k, v in settings.items())
    )
    sys.path.insert(0, str(Path.cwd()))
    __import__("config")
    runpy.run_path(str(root / "examples/meshsize/fullspace24/mesh_gen.py"), run_name="__main__")
    cli.main()
    with h5py.File("config.h5") as file:
        actual = file["simulation"].attrs["snapshot_stride"]
        assert actual == stride, (actual, stride)


if __name__ == "__main__":
    name = sys.argv[2]
    _, count, stride = name.split("-")
    if sys.argv[1] == "prepare":
        prepare(int(count), int(stride))
    else:
        from results.boundary.case import extract

        offsets = np.array(list(itertools.product([-2250.0, 0.0, 2250.0], repeat=3)))
        extract(name, 9000.0 + offsets[np.any(offsets, axis=1)], 70, folder)

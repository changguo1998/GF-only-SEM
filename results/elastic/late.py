import runpy
import sys
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
base = folder.parent / "forward-baseline"
sys.path[:0] = [str(base), str(base.parents[1])]
from fk_model import predict  # noqa: E402

from examples.layer import reference  # noqa: E402

reference.LAYER_MODEL = runpy.run_path(str(base / "layered-50x50x25/elastic/config.py"))[
    "LAYER_MODEL"
]
data = np.load(folder.parent / "refinement/layer4.npz")
times = np.arange(200) * 0.05
for index, point in enumerate(data["xyz"]):
    source = data["source"]
    pred = predict(
        reference,
        source,
        point,
        times,
        np.arange(len(data["stf"])) * data["solver_dt"],
        data["stf"],
        False,
        0.005,
        [source[2]],
    )
    np.savez(folder / f"late{index}.npz", time_s=times, pred=pred, xyz=point, source=source)
    print(index, flush=True)

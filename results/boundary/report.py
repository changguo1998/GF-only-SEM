"""Compare vector displacements in identical windows, with no amplitude fitting."""

from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
base = folder.parent / "forward-baseline/layered-50x50x25/elastic"
control = folder / "uniform-12-1-1000-5-0.npz"


def metrics(values, prediction):
    error = values - prediction
    norm = np.linalg.norm(prediction)
    peak = np.max(np.linalg.norm(prediction, axis=1))
    projection = np.sum(values * prediction) / norm**2
    correlation = np.corrcoef(values.ravel(), prediction.ravel())[0, 1]
    amplitude = np.max(np.linalg.norm(values, axis=1)) / peak - 1
    peak_ratio = np.max(np.linalg.norm(error, axis=1)) / peak
    # Use the dominant nonzero bin for a vector cross-spectrum phase.
    spectrum = np.fft.rfft(prediction, axis=0)
    index = np.argmax(np.linalg.norm(spectrum[1:], axis=1)) + 1
    phase = np.angle(np.vdot(spectrum[index], np.fft.rfft(values, axis=0)[index]))
    cross = np.sum(
        [np.correlate(values[:, i], prediction[:, i], "full") for i in range(3)], axis=0
    )
    center = np.argmax(cross)
    delay = center - (len(values) - 1)
    if 0 < center < len(cross) - 1:
        left, middle, right = cross[center - 1 : center + 2]
        delay += 0.5 * (left - right) / (left - 2 * middle + right)
    return (
        np.linalg.norm(error) / norm,
        projection,
        correlation,
        amplitude,
        peak_ratio,
        np.sum(error**2) / norm**2,
        delay * 50,
        index / (len(values) * 0.05),
        phase,
    )


def compare(path, reference):
    with np.load(path) as data, np.load(folder.parent / "refinement/layer4.npz") as original:
        stride = round(data["solver_dt"] / original["solver_dt"])
        np.testing.assert_allclose(data["stf"], original["stf"][::stride], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(data["time_s"], original["time_s"], rtol=0, atol=1e-12)
        for index, count in enumerate([70, 90, 110, 130, 146]):
            if reference == "PyFK":
                other = base / f"reference-{index}.npz"
            elif reference == "Lamb":
                other = folder / f"lamb{index}.npz"
            else:
                other = control if reference == "CUDA" else folder / "uniform-12-1-1000-5-6.npz"
                count = 146
            with np.load(other) as ref:
                if "pred" in ref:
                    offset = ref["xyz"] - ref["src"]
                    pred = ref["pred"][:count]
                else:
                    offset = ref["xyz"][index] - ref["source"]
                    pred = ref["displacement"][:count, index]
                    np.testing.assert_array_equal(ref["stf"], data["stf"])
                np.testing.assert_allclose(
                    data["xyz"][index] - data["source"], offset, atol=1e-6, rtol=0
                )
                np.testing.assert_allclose(
                    data["time_s"][:count], ref["time_s"][:count], atol=1e-12, rtol=0
                )
                values = data["displacement"][:count, index]
                row = metrics(values.astype(float), pred.astype(float))
                assert np.isfinite(row).all()
                print(path.stem, reference, index, offset[0], count, *row, sep=",")


if __name__ == "__main__":
    print(
        "case,reference,index,offset_m,frames,L2,scale,corr,peak_error,residual_peak_ratio,squared_L2,delay_ms,frequency_hz,phase_rad"
    )
    compare(folder.parent / "refinement/layer4.npz", "PyFK")
    for path in sorted(folder.glob("*-*.npz")):
        if path.name.startswith("compact"):
            compare(path, "expanded")
        else:
            compare(path, "PyFK" if path.name.startswith("layer") else "Lamb")
            if path.name.startswith("mpi"):
                compare(path, "CUDA")
            if path == control and (folder / "uniform-12-1-1000-5-6.npz").exists():
                compare(path, "expanded")

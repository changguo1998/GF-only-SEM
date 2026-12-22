from itertools import product

import numpy as np
import pytest

from preprocess.gll_geometry import gll_quadrature_points
from preprocess.material_sampling import _directions, sample_materials


def mesh():
    nodes = (gll_quadrature_points(4) + 1) / 2
    grid = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1)
    return np.array([grid + offset for offset in product((-1, 0), repeat=3)])


def test_directions():
    _, points, _, owners, axes = _directions(4)
    assert len(points) == 98
    np.testing.assert_array_equal(np.bincount(owners), 6 - (abs(points) == 1).sum(axis=1))
    assert np.max(abs(points[owners] + axes * 0.001)) <= 1
    assert len(np.unique(axes, axis=0)) == 6


@pytest.mark.parametrize("step", [1e-2, 1e-3, 1e-4])
@pytest.mark.parametrize("rtol", [1e-8, 1e-9, 1e-10])
def test_continuous_and_junctions(step, rtol):
    coords = mesh() * 500
    original = coords.copy()

    def smooth(p):
        return 2000 + np.sin(p[:, 0] / 500) + abs(p[:, 1]) + p[:, 2]

    def layers(p):
        return np.where(p[:, 2] <= 1e-6, 1500, 3000) + 0.2 * p[:, 2]

    def junction(p):
        return 2000 + (p > 1e-6) @ np.array([100, 200, 400])

    def octant(p):
        return np.where((p > 0).all(axis=1), 4000, 2000)

    fields = sample_materials(coords, [smooth, layers, junction, octant], step=step, rtol=rtol)
    np.testing.assert_array_equal(fields[0].ravel(), smooth(coords.reshape(-1, 3)))
    np.testing.assert_allclose(
        fields[1],
        np.where(coords[:, 2:3, 2:3, 2:3, 2] < 0, 1500, 3000) + 0.2 * coords[..., 2],
        atol=1e-9,
        rtol=0,
    )
    for field in fields[2:]:
        for cell in field:
            np.testing.assert_array_equal(cell, cell[2, 2, 2])
    np.testing.assert_array_equal(coords, original)


@pytest.mark.parametrize("curve", [0, 0.25])
def test_warped_interface(curve):
    coords = mesh()

    def surface(x, y):
        return 0.5 * x + curve * x * y

    coords[..., 2] += surface(coords[..., 0], coords[..., 1])

    def material(p):
        return np.where(p[:, 2] <= surface(p[:, 0], p[:, 1]), 1500, 3000)

    (field,) = sample_materials(coords, [material])
    np.testing.assert_array_equal(field[::2], 1500)
    np.testing.assert_array_equal(field[1::2], 3000)


def test_multiple_interfaces():
    coords = mesh()[:2].copy()
    coords = np.concatenate([coords, coords[1:] + [0, 0, 1]])
    (field,) = sample_materials(coords, [lambda p: 1500.0 + 500 * np.ceil(p[:, 2])])
    for index, cell in enumerate(field):
        np.testing.assert_array_equal(cell, 1500 + 500 * index)


def test_unresolved_retains_original(caplog):
    coords = mesh()[:1]

    def quadratic(p):
        return 2000 + 1000 * p[:, 2] ** 2

    (field,) = sample_materials(coords, [quadratic], levels=3)
    np.testing.assert_array_equal(field.ravel(), quadratic(coords.reshape(-1, 3)))
    assert "unresolved material samples" in caplog.text


def test_adaptive_refinement_at_nonlinear_jump():
    coords = mesh()[:2]

    def nonlinear(p):
        return np.where(p[:, 2] <= 0, 1500, 3000 + 1000 * p[:, 2] ** 2)

    (field,) = sample_materials(coords, [nonlinear])
    np.testing.assert_array_equal(field[0], 1500)
    np.testing.assert_allclose(field[1], 3000 + 1000 * coords[1, ..., 2] ** 2, rtol=1e-9)


def test_cpp_material_sampling_matches_python(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")
    source = Path(__file__).with_name("material_sampling_probe.cpp")
    binary = tmp_path / "probe"
    include = source.parents[2] / "preprocess/cpp"
    subprocess.run([compiler, "-std=c++17", "-I", include, source, "-o", binary], check=True)
    coords = mesh()
    coords[..., 2] += 0.25 * coords[..., 0] * coords[..., 1] + 0.5 * coords[..., 0]

    def depth(p):
        return p[:, 2] - 0.25 * p[:, 0] * p[:, 1] - 0.5 * p[:, 0]

    expected = sample_materials(
        coords,
        [
            lambda p: np.where(depth(p) <= 1e-6, 1500, 3000 + 1000 * depth(p) ** 2),
            lambda p: np.where((p[:, 0] > 0) & (p[:, 1] > 0) & (depth(p) > 1e-6), 4000.0, 2000.0),
            lambda p: 2500 + p[:, 0] + abs(p[:, 1]) + p[:, 2] ** 2,
        ],
    )
    output = subprocess.run(
        [binary],
        input=gll_quadrature_points(4).tobytes() + coords.tobytes(),
        capture_output=True,
        check=True,
    )
    assert b"unresolved=0" in output.stderr
    actual = np.frombuffer(output.stdout, dtype=np.float64).reshape(np.shape(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=0)

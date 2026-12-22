"""Independent 1-D periodic fourth-order SEM with exact modal time evolution."""

import numpy as np
from scipy.linalg import eigh


def solve(wave, elements, x, interval=None):
    points = np.array([-1, -np.sqrt(3 / 7), 0, np.sqrt(3 / 7), 1])
    quadrature = np.array([9, 49, 64, 49, 9]) / 90
    derivative = np.empty((5, 5))
    for j in range(5):
        basis = np.poly1d(np.delete(points, j), r=True)
        derivative[:, j] = basis.deriv()(points) / basis(points[j])
    component, mode, speed = (0, 3, 5000) if wave == "P" else (1, -5, 3000)
    length = 15000
    jacobian = length / (2 * elements)
    local = speed**2 * derivative.T @ np.diag(quadrature) @ derivative / jacobian
    size = 4 * elements
    mass = np.zeros(size)
    stiffness = np.zeros((size, size))
    for i in range(elements):
        nodes = (4 * i + np.arange(5)) % size
        stiffness[np.ix_(nodes, nodes)] += local
        mass[nodes] += jacobian * quadrature
        np.testing.assert_allclose(
            x[4 * i : 4 * i + 5], (2 * i + points + 1) * jacobian, atol=1e-9
        )
    eigenvalues, vectors = eigh(stiffness, np.diag(mass))
    frequencies = np.sqrt(np.maximum(eigenvalues, 0))
    phase = 2 * np.pi * mode * x[:-1] / length
    displacement = vectors.T @ (mass * np.cos(phase))
    velocity = vectors.T @ (mass * 2 * np.pi * np.sin(phase))
    time = 15
    angles = time * frequencies
    if interval is not None:
        # Exact solution of the centered recurrence with a half-step initial kick.
        step_phase = 2 * np.arcsin(interval * frequencies / 2)
        angles = (time / interval) * step_phase
        velocity = velocity / np.sinc(step_phase / np.pi)
    solution = vectors @ (
        np.cos(angles) * displacement + time * np.sinc(angles / np.pi) * velocity
    )
    result = np.zeros((size + 1, 3))
    result[:, component] = np.r_[solution, solution[0]]
    return result

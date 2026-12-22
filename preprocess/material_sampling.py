"""Cell-local one-sided limits for pointwise materials on trilinear hexes."""

import logging
from itertools import product

import numpy as np

from preprocess.gll_geometry import gll_quadrature_points

logger = logging.getLogger(__name__)


def _directions(order):
    nodes = gll_quadrature_points(order)
    points = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 3)
    boundary = np.flatnonzero(np.any(abs(points) == 1, axis=1))
    points = points[boundary]
    inward = np.where(abs(points) == 1, -points, 0)
    axes = np.concatenate((np.eye(3), -np.eye(3)))
    # Keep both tangent signs and only the inward normal on each incident face.
    owners, signs = np.nonzero(inward @ axes.T >= 0)
    return boundary, points, inward, owners, axes[signs]


def _weights(points):
    corners = np.array(list(product((-1, 1), repeat=3)))
    return np.prod(1 + points[:, None, :] * corners, axis=-1) / 8


def _classify(origin, coarse, middle, fine, tolerance):
    # h*D(h) is the signed increment. A jump persists as h halves.
    previous = 2 * middle - coarse
    limit = 2 * fine - middle
    stable = abs(previous - limit) <= tolerance
    jump = abs(limit - origin) > 4 * tolerance
    persistent = abs(fine - middle) <= 0.25 * abs(fine - origin)
    return limit, stable & jump & persistent, stable & ~jump


def _refine(evaluate, corners, points, inward, origin, suspicious, step, rtol, levels):
    # A strictly interior ray resolves edge and vertex values even if all axes lie on faces.
    result = origin.copy()
    cells, nodes = np.indices(origin.shape).reshape(2, -1)
    original = origin.ravel()
    coarse = middle = None
    for level in range(levels):
        weights = _weights(points + step * inward)
        if level < 3:
            xyz = (weights @ corners).reshape(-1, 3)
        else:
            xyz = np.einsum("ij,ijk->ik", weights[nodes], corners[cells])
        fine = evaluate(xyz)
        step *= 0.5
        if level < 2:
            coarse, middle = middle, fine
            continue
        values = original[cells * origin.shape[1] + nodes]
        tolerance = rtol * np.maximum(1, np.maximum(abs(values), abs(fine)))
        limit, jump, continuous = _classify(values, coarse, middle, fine, tolerance)
        # Confirm directional disagreements at one additional scale.
        if level == 2:
            flagged = suspicious[cells, nodes]
            continuous &= ~flagged
            jump &= flagged
        result[cells[jump], nodes[jump]] = limit[jump]
        pending = ~(jump | continuous)
        if not pending.any():
            return result, 0
        cells, nodes = cells[pending], nodes[pending]
        coarse, middle = middle[pending], fine[pending]
    return result, len(nodes)


def sample_materials(coords, evaluators, *, step=1e-3, rtol=1e-9, levels=10):
    """Evaluate flat XYZ callbacks, retaining unresolved and smooth nodal values."""
    shape = coords.shape[:-1]
    fields = [evaluate(coords.reshape(-1, 3)).reshape(shape).copy() for evaluate in evaluators]
    order = shape[1] - 1
    if order < 1 or not fields:
        return fields
    boundary, points, inward, owners, axes = _directions(order)
    step = min(step, np.diff(gll_quadrature_points(order)).min() / 2)
    probes = [_weights(points[owners] + step * axes / 2**k) for k in range(3)]
    unresolved = corrected = 0
    # Bound temporary storage independently of the mesh size.
    for start in range(0, len(coords), 256):
        batch = slice(start, start + 256)
        corners = coords[batch, ::order, ::order, ::order].reshape(-1, 8, 3)
        axial = [(weights @ corners).reshape(-1, 3) for weights in probes]
        for evaluate, field in zip(evaluators, fields, strict=True):
            block = field[batch].reshape(len(corners), -1)
            origin = block[:, boundary]
            base = origin[:, owners]
            samples = [evaluate(xyz).reshape(base.shape) for xyz in axial]
            tolerance = rtol * np.maximum(1, abs(base))
            _, _, smooth = _classify(base, *samples, tolerance)
            flagged = np.zeros_like(origin, dtype=bool)
            rows, columns = np.nonzero(~smooth)
            flagged[rows, owners[columns]] = True
            values, count = _refine(
                evaluate, corners, points, inward, origin, flagged, step, rtol, levels
            )
            unresolved += count
            corrected += np.count_nonzero(values != origin)
            block[:, boundary] = values
    logger.info("Material samples: corrected=%d unresolved=%d", corrected, unresolved)
    if unresolved:
        logger.warning("Kept original values for %d unresolved material samples", unresolved)
    return fields

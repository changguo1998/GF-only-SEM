"""Model loader — evaluates config material callables at GLL nodes.

The only user-facing API is three callables in config.py::

    def vp_m_s(x_m, y_m, z_m) -> float | np.ndarray:
        ...
    def vs_m_s(x_m, y_m, z_m) -> float | np.ndarray:
        ...
    def density_kg_m3(x_m, y_m, z_m) -> float | np.ndarray:
        ...

Users are free to implement these callables however they want —
formulas, h5py reads, scipy interpolation, pandas CSV, etc.
The project imposes no data-format constraints.

If no config module is provided, hardcoded defaults are used
(Vp=3000 m/s, Vs=1500 m/s, density=2500 kg/m³).
"""

import types
from collections.abc import Callable
from typing import cast

import numpy as np
import numpy.typing as npt

from preprocess.material_sampling import sample_materials


def load_and_interpolate(
    model_path: str | None,
    gll_coords: npt.NDArray[np.float64],
    config: types.ModuleType | None = None,
    *,
    vp_func: Callable[[float, float, float], float] | None = None,
    vs_func: Callable[[float, float, float], float] | None = None,
    density_func: Callable[[float, float, float], float] | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Evaluate material model at every GLL node.

    Priority (per-field): explicit ``*_func`` argument > config.py callable >
    hardcoded default.  Each of vp, vs, density is resolved independently.

    Args:
        model_path: Ignored — material is defined purely in config.
        gll_coords: GLL node coordinates, shape ``[n_cell, NGLL, NGLL, NGLL, 3]``.
        config: Config module imported from ``config.py``.  Its ``vp_m_s``,
            ``vs_m_s``, and ``density_kg_m3`` attributes are used if they
            exist and are callable.
        vp_func: Explicit override for P-wave velocity.
        vs_func: Explicit override for S-wave velocity.
        density_func: Explicit override for density.

    Returns:
        ``(vp, vs, density)`` — each ``[n_cell, NGLL, NGLL, NGLL]`` float64.
    """

    def evaluator(explicit, name, fallback):
        func = explicit if explicit is not None else _resolve_callable(config, name, fallback)
        return lambda xyz: _evaluate_field(xyz, func, (len(xyz),))

    vp, vs, density = sample_materials(
        gll_coords,
        [
            evaluator(vp_func, "vp_m_s", _default_vp),
            evaluator(vs_func, "vs_m_s", _default_vs),
            evaluator(density_func, "density_kg_m3", _default_density),
        ],
    )
    return vp, vs, density


def _evaluate_field(
    flat_coords: npt.NDArray[np.float64], func: Callable, shape: tuple[int, ...]
) -> npt.NDArray[np.float64]:
    """Evaluate a material callable at all GLL nodes.

    Tries vectorized call first (``func(x_arr, y_arr, z_arr)`` returning an
    array or broadcastable scalar), then falls back to per-point scalar
    iteration when the callable uses ``if`` / ``else`` control flow.
    """
    try:
        result = func(flat_coords[:, 0], flat_coords[:, 1], flat_coords[:, 2])
        arr = np.asarray(result, dtype=np.float64)
        if arr.ndim == 0:
            return np.full(shape, arr.item())
        return arr.reshape(shape)
    except (TypeError, ValueError):
        return np.array([func(x, y, z) for x, y, z in flat_coords], dtype=np.float64).reshape(
            shape
        )


def _resolve_callable(
    config: types.ModuleType | None,
    attr_name: str,
    fallback: Callable[[float, float, float], float],
) -> Callable[[float, float, float], float]:
    """Return ``config.<attr_name>`` if callable, otherwise *fallback*."""
    if config is not None:
        attr = getattr(config, attr_name, None)
        if callable(attr):
            return cast(Callable[[float, float, float], float], attr)
    return fallback


# ── Hardcoded defaults (used when no config.py provided) ──────────────────


def _default_vp(_x: float, _y: float, _z: float) -> float:
    return 3000.0


def _default_vs(_x: float, _y: float, _z: float) -> float:
    return 1500.0


def _default_density(_x: float, _y: float, _z: float) -> float:
    return 2500.0

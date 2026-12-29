"""Rigid superposition (Kabsch) with the arithmetic of biotite's ``superimpose`` (same operations, same dtypes)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _coord(x: Any) -> np.ndarray:
    return x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.coord


def _to_3d(c: np.ndarray) -> np.ndarray:
    if c.ndim < 2 or c.ndim > 3:
        message = "Coordinates must be two- or three-dimensional"
        raise ValueError(message)
    return c[np.newaxis, ...] if c.ndim == 2 else c


def _multi_matmul(matrices: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    return np.transpose(
        np.matmul(matrices, np.transpose(vectors, axes=(0, 2, 1))), axes=(0, 2, 1)
    )


class AffineTransformation:
    """Translate to the origin, rotate, translate to the target."""

    def __init__(
        self,
        center_translation: np.ndarray,
        rotation: np.ndarray,
        target_translation: np.ndarray,
    ) -> None:
        self.center_translation = np.asarray(center_translation)
        self.rotation = np.asarray(rotation)
        self.target_translation = np.asarray(target_translation)

    def apply(self, atoms: Any) -> Any:
        mobile = _coord(atoms)
        shape = mobile.shape
        mobile = _to_3d(mobile)
        out = mobile.copy()
        out += self.center_translation[:, np.newaxis, :]
        out = _multi_matmul(self.rotation, out)
        out += self.target_translation[:, np.newaxis, :]
        out = out.reshape(shape)
        if isinstance(atoms, np.ndarray):
            return out
        moved = atoms.copy()
        moved.coord = out
        return moved


def _rotations(fixed: np.ndarray, mobile: np.ndarray) -> np.ndarray:
    cov = np.sum(fixed[:, :, :, np.newaxis] * mobile[:, :, np.newaxis, :], axis=1)
    v, _, w = np.linalg.svd(cov)
    reflected = np.linalg.det(v) * np.linalg.det(w) < 0
    v[reflected, :, -1] *= -1
    return np.matmul(v, w)


def superimpose(
    fixed: Any, mobile: Any, atom_mask: Any = None
) -> tuple[Any, AffineTransformation]:
    """Least-squares superposition of ``mobile`` on ``fixed`` (Kabsch); returns the fitted atoms and the transformation."""
    mob = _to_3d(_coord(mobile))
    fix = _to_3d(_coord(fixed))
    if atom_mask is not None:
        mob_f, fix_f = mob[:, atom_mask, :], fix[:, atom_mask, :]
    else:
        mob_f, fix_f = np.copy(mob), np.copy(fix)
    mob_c, fix_c = np.mean(mob_f, axis=-2), np.mean(fix_f, axis=-2)
    rotation = _rotations(
        fix_f - fix_c[:, np.newaxis, :], mob_f - mob_c[:, np.newaxis, :]
    )
    transform = AffineTransformation(-mob_c, rotation, fix_c)
    return transform.apply(mobile), transform

"""Landmark-pair fits, coordinate frames and the overlay Alignment record.

The fitting code is adapted from ~/Documents/Custom Software/Image Aligner/
aligner/transforms.py (projective model dropped). Unlike that project, the
frames here are in micrometres (um), not pixels: every matrix is a 3x3
homogeneous transform between um frames.

Frames: ``F`` maps overlay-local um to reference-local um. A reference's
display matrix ``R`` maps reference-local um to display um, so the overlay is
drawn with ``R @ F``. Pure numpy; no GUI imports.
"""
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

# Model name -> minimum number of landmark pairs.
MODELS: Dict[str, int] = {"similarity": 2, "affine": 3}


class FitError(ValueError):
    pass


class FitResult(NamedTuple):
    matrix: Optional[np.ndarray]
    residuals: Optional[np.ndarray]
    rms: Optional[float]
    error: Optional[str]


def apply(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    hom = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return hom[:, :2] / hom[:, 2:3]


def residuals(H: np.ndarray, src, dst) -> np.ndarray:
    return np.linalg.norm(apply(H, src) - np.asarray(dst, dtype=float), axis=1)


def rms(r: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(r)))) if len(r) else 0.0


def _fit_similarity(src, dst):
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = np.mean(np.sum(sc ** 2, axis=1))
    var_d = np.mean(np.sum(dc ** 2, axis=1))
    if var_s < 1e-12 or var_d < 1e-12:
        raise FitError("landmarks coincide; place them further apart")
    cov = dc.T @ sc / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.diag([1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt)) or 1.0])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / var_s
    if s <= 1e-12:
        raise FitError("landmarks give zero scale; check the pairs match")
    t = mu_d - s * R @ mu_s
    H = np.eye(3)
    H[:2, :2] = s * R
    H[:2, 2] = t
    return H


# Minimum ratio of minor to major spread of the landmarks for the affine
# model; below this they are effectively 1D and the fit extrapolates wildly
# off the line while its residuals still look small.
MIN_SPREAD_RATIO = 0.05


def _check_spread(pts):
    centred = pts - pts.mean(axis=0)
    sv = np.linalg.svd(centred, compute_uv=False)
    if sv[0] > 0 and sv[-1] / sv[0] < MIN_SPREAD_RATIO:
        raise FitError("landmarks lie nearly on a line; add points well off that line "
                       "(similarity still works)")


def _fit_affine(src, dst):
    A = np.column_stack([src, np.ones(len(src))])
    if np.linalg.matrix_rank(A, tol=1e-9 * max(1.0, np.abs(A).max())) < 3:
        raise FitError("landmarks are collinear; affine needs points spread in 2D")
    _check_spread(src)
    _check_spread(dst)
    params, *_ = np.linalg.lstsq(A, dst, rcond=None)
    H = np.eye(3)
    H[:2, :] = params.T
    if abs(np.linalg.det(H[:2, :2])) < 1e-12:
        raise FitError("affine fit is singular; check the pairs match")
    return H


_FITTERS = {"similarity": _fit_similarity, "affine": _fit_affine}


def fit(model: str, src, dst) -> np.ndarray:
    if model not in MODELS:
        raise FitError("unknown model %r" % model)
    src = np.asarray(src, dtype=float).reshape(-1, 2)
    dst = np.asarray(dst, dtype=float).reshape(-1, 2)
    if len(src) != len(dst):
        raise FitError("landmark lists differ in length")
    need = MODELS[model]
    if len(src) < need:
        raise FitError("%s needs at least %d pairs (have %d)" % (model, need, len(src)))
    return _FITTERS[model](src, dst)


def fit_all(src, dst) -> Dict[str, FitResult]:
    out = {}
    for model in MODELS:
        try:
            H = fit(model, src, dst)
        except FitError as e:
            out[model] = FitResult(None, None, None, str(e))
            continue
        r = residuals(H, src, dst)
        out[model] = FitResult(H, r, rms(r), None)
    return out


def default_model(fits: Dict[str, FitResult], n_pairs: int) -> str:
    """Similarity, unless >= 4 pairs and affine's RMS is <= half similarity's."""
    sim, aff = fits.get("similarity"), fits.get("affine")
    if (n_pairs >= 4 and sim is not None and aff is not None
            and sim.rms is not None and aff.rms is not None
            and aff.rms <= 0.5 * sim.rms):
        return "affine"
    return "similarity"


def at_minimum(model: str, n_pairs: int) -> bool:
    return n_pairs == MODELS[model]


def overlay_display_matrix(reference_matrix: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Overlay-local um -> display um, following the reference's placement."""
    return reference_matrix @ F


def to_reference_local(reference_matrix: np.ndarray, display_pt) -> Tuple[float, float]:
    """Map a display-frame point into the reference's local frame."""
    x, y = apply(np.linalg.inv(reference_matrix), [display_pt])[0]
    return float(x), float(y)


@dataclass
class Alignment:
    """Overlay placement. With ``reference_key`` set, ``matrix`` is F
    (overlay-local -> reference-local); with None it is the fixed
    display-frame matrix."""
    reference_key: Optional[str]
    model: str
    overlay_pts: List[Tuple[float, float]]
    reference_pts: List[Tuple[float, float]]
    matrix: np.ndarray
    rms: Optional[float]


def flatten(alignment: Alignment, reference_matrix: np.ndarray) -> Alignment:
    """Detach from the reference, keeping the on-screen placement."""
    return Alignment(
        reference_key=None,
        model=alignment.model,
        overlay_pts=list(alignment.overlay_pts),
        reference_pts=[],
        matrix=reference_matrix @ alignment.matrix,
        rms=alignment.rms,
    )

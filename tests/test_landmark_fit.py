import numpy as np
import pytest

from landmark_fit import (
    MODELS, Alignment, FitError, FitResult, apply, at_minimum, default_model,
    fit, fit_all, flatten, overlay_display_matrix, residuals, rms,
    to_reference_local,
)


def similarity_matrix(s, theta_deg, tx, ty):
    th = np.deg2rad(theta_deg)
    c, si = np.cos(th), np.sin(th)
    return np.array([[s * c, -s * si, tx], [s * si, s * c, ty], [0, 0, 1.0]])


AFFINE = np.array([[0.51, 0.04, 650.0], [-0.02, 0.47, 480.0], [0, 0, 1.0]])
FLIP_X = np.array([[-1.0, 0, 20.0], [0, 1.0, -7.0], [0, 0, 1.0]])


def make_points(n=6, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform([0, 0], [2880, 2048], size=(n, 2))


def test_models_exclude_projective():
    assert MODELS == {"similarity": 2, "affine": 3}


@pytest.mark.parametrize("model,H", [
    ("similarity", similarity_matrix(0.48, 3.0, 700, 500)),
    ("affine", AFFINE),
])
def test_fit_recovers_matrix(model, H):
    src = make_points()
    dst = apply(H, src)
    fitted = fit(model, src, dst)
    np.testing.assert_allclose(fitted, H, rtol=1e-6, atol=1e-6)
    assert rms(residuals(fitted, src, dst)) < 1e-6


def test_noisy_fit_has_rms_near_noise_level():
    src = make_points(30)
    rng = np.random.default_rng(1)
    dst = apply(AFFINE, src) + rng.normal(0, 0.5, size=src.shape)
    r = rms(residuals(fit("affine", src, dst), src, dst))
    assert 0.2 < r < 0.8


def test_similarity_never_reflects():
    src = make_points()
    mirrored = src.copy()
    mirrored[:, 0] *= -1
    H = fit("similarity", src, mirrored)
    assert np.linalg.det(H[:2, :2]) > 0


def test_too_few_pairs():
    src = make_points(2)
    with pytest.raises(FitError):
        fit("affine", src, src)


@pytest.mark.parametrize("name", ["banana", "projective"])
def test_unknown_model(name):
    src = make_points(4)
    with pytest.raises(FitError):
        fit(name, src, src)


def test_length_mismatch():
    with pytest.raises(FitError):
        fit("similarity", make_points(3), make_points(4))


def test_coincident_points_similarity():
    src = np.array([[10.0, 10.0], [10.0, 10.0]])
    dst = np.array([[5.0, 5.0], [7.0, 7.0]])
    with pytest.raises(FitError):
        fit("similarity", src, dst)


def test_collinear_points_affine():
    src = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    dst = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 5.0]])
    with pytest.raises(FitError):
        fit("affine", src, dst)


def test_nearly_collinear_rejected_for_affine():
    rng = np.random.default_rng(3)
    src = np.column_stack([np.linspace(100, 2800, 4), [1000, 1020, 990, 1010]])
    dst = apply(np.array([[0.5, 0, 40], [0, 0.5, 30], [0, 0, 1.0]]), src)
    dst = dst + rng.normal(0, 0.7, size=dst.shape)
    with pytest.raises(FitError, match="nearly on a line"):
        fit("affine", src, dst)
    fit("similarity", src, dst)  # still fine


def test_fit_all_reports_each_model():
    src = make_points(3)
    dst = apply(AFFINE, src)
    results = fit_all(src, dst)
    assert set(results) == set(MODELS)
    assert results["similarity"].matrix is not None
    assert results["affine"].matrix is not None
    assert results["affine"].rms < 1e-6


def test_fit_all_reports_error_for_too_few_pairs():
    src = make_points(2)
    results = fit_all(src, apply(AFFINE, src))
    assert results["affine"].matrix is None and "3" in results["affine"].error
    assert results["similarity"].matrix is not None


def test_mirrored_overlay_needs_affine():
    src = make_points(6); dst = src * [-1, 1] + [5, 3]          # mirror in x
    fits = fit_all(src, dst)
    assert fits["affine"].rms < 1e-6 and fits["similarity"].rms > 1.0


def test_default_model_rules():
    good = lambda r: FitResult(np.eye(3), None, r, None)
    assert default_model({"similarity": good(0.4), "affine": good(0.0)}, 3) == "similarity"
    assert default_model({"similarity": good(0.4), "affine": good(0.2)}, 4) == "affine"
    assert default_model({"similarity": good(0.4), "affine": good(0.21)}, 4) == "similarity"
    assert default_model({"similarity": good(0.4), "affine": FitResult(None, None, None, "x")}, 5) == "similarity"


def test_at_minimum():
    assert at_minimum("similarity", 2) and not at_minimum("similarity", 3)
    assert at_minimum("affine", 3) and not at_minimum("affine", 4)


F_KNOWN = similarity_matrix(1.7, 12.0, 30.0, -8.0)


@pytest.mark.parametrize("R", [
    np.eye(3),
    similarity_matrix(1.0, 30.0, 100.0, 50.0),
    FLIP_X,
])
def test_overlay_follows_reference_rotation_and_flip(R):
    feature_overlay = (3.0, -2.0)
    on_screen = apply(overlay_display_matrix(R, F_KNOWN), [feature_overlay])[0]
    assert np.allclose(on_screen, apply(R, apply(F_KNOWN, [feature_overlay]))[0])


def test_click_round_trip_through_reference_frame():
    R = similarity_matrix(1.0, 17.0, 40.0, -12.0)
    local = to_reference_local(R, (10.0, 5.0))
    assert np.allclose(apply(R, [local])[0], (10.0, 5.0))


def test_flatten_keeps_on_screen_placement():
    R, F = similarity_matrix(1.0, 30.0, 100.0, 50.0), AFFINE
    a = Alignment("microscope_1", "affine", [(0, 0)], [(1, 1)], F, 0.1)
    flat = flatten(a, R)
    assert flat.reference_key is None and flat.reference_pts == [] and flat.overlay_pts == [(0, 0)]
    assert flat.model == "affine" and flat.rms == 0.1
    assert np.allclose(flat.matrix, R @ F)


def test_flatten_then_draw_matches_live_draw():
    """Deleting a reference flattens its overlays; the flattened matrix must
    draw the overlay exactly where the live R @ F did."""
    rng = np.random.default_rng(7)
    for _ in range(20):
        R, F = np.eye(3), np.eye(3)
        R[:2, :] = rng.normal(size=(2, 3)) * [1, 1, 50]
        F[:2, :] = rng.normal(size=(2, 3)) * [1, 1, 50]
        flat = flatten(Alignment("k", "affine", [], [], F, None), R)
        assert np.allclose(overlay_display_matrix(R, F), flat.matrix)

import numpy as np

from gui_app import LayerState, align_dependents, microscope_insert_index
from landmark_fit import Alignment


def _aligned(key, name, ref):
    return LayerState(key, name, is_image=True,
                      align=Alignment(ref, "similarity", [], [], np.eye(3), 0.0))


def test_align_dependents_lists_overlays_of_a_reference():
    layers = {
        "microscope_1": LayerState("microscope_1", "Microscope image 1", is_image=True),
        "image_1": _aligned("image_1", "Image 1", "image_2"),
        "image_2": LayerState("image_2", "Image 2", is_image=True),
        "image_3": _aligned("image_3", "Image 3", None),   # reference deleted
    }
    assert align_dependents(layers, "image_2") == ["Image 1"]
    assert align_dependents(layers, "microscope_1") == []
    assert align_dependents(layers, "image_1") == []


def _stack(order, aligned=()):
    layers = {k: LayerState(k, k, is_image=k not in ("stage", "path")) for k in order}
    for k in aligned:
        layers[k] = _aligned(k, k, None)
    return layers


def test_microscope_insert_index_unchanged_without_aligned_overlays():
    order = ["stage", "path", "microscope_1"]
    assert microscope_insert_index(order, _stack(order)) == 2


def test_microscope_insert_index_goes_below_every_aligned_overlay():
    order = ["stage", "path", "image_1", "microscope_1", "image_2"]
    assert microscope_insert_index(order, _stack(order, ["image_1", "image_2"])) == 5
    order = ["stage", "image_1", "path", "microscope_1"]
    assert microscope_insert_index(order, _stack(order, ["image_1"])) == 3
    order = ["image_1", "stage", "path"]
    assert microscope_insert_index(order, _stack(order, ["image_1"])) == 3

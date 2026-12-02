import numpy as np
import pytest

from landmark_fit import Alignment
from overlay_align import ImageView, PairEditor, open_align_window


def test_click_overlay_then_reference_makes_one_complete_pair():
    ed = PairEditor()
    assert ed.click(0, (1.0, 2.0)) == 0
    assert ed.click(1, (3.0, 4.0)) == 0
    assert ed.pairs == [[(1.0, 2.0), (3.0, 4.0)]]
    src, dst = ed.complete()
    np.testing.assert_allclose(src, [[1.0, 2.0]])
    np.testing.assert_allclose(dst, [[3.0, 4.0]])


def test_second_overlay_click_moves_unpaired_point():
    ed = PairEditor()
    ed.click(0, (1.0, 2.0))
    assert ed.click(0, (5.0, 6.0)) == 0
    assert ed.pairs == [[(5.0, 6.0), None]]


def test_reference_first_then_overlay_completes_same_pair():
    ed = PairEditor()
    assert ed.click(1, (3.0, 4.0)) == 0
    assert ed.click(0, (1.0, 2.0)) == 0
    assert ed.pairs == [[(1.0, 2.0), (3.0, 4.0)]]


def test_remove_renumbers():
    ed = PairEditor()
    for i in range(3):
        ed.click(0, (i, i))
        ed.click(1, (10 + i, 10 + i))
    ed.remove(0)
    assert len(ed.pairs) == 2
    assert ed.pairs[0] == [(1, 1), (11, 11)]
    assert ed.pairs[1] == [(2, 2), (12, 12)]


def test_complete_ignores_incomplete_trailing_pair():
    ed = PairEditor()
    ed.click(0, (0.0, 0.0))
    ed.click(1, (1.0, 1.0))
    ed.click(0, (5.0, 5.0))
    src, dst = ed.complete()
    assert src.shape == (1, 2) and dst.shape == (1, 2)


def test_fits_with_two_pairs():
    ed = PairEditor()
    ed.click(0, (0.0, 0.0))
    ed.click(1, (10.0, 10.0))
    ed.click(0, (1.0, 0.0))
    ed.click(1, (12.0, 10.0))
    fits = ed.fits()
    assert fits["similarity"].error is None
    assert fits["similarity"].rms < 1e-9
    assert fits["affine"].matrix is None
    assert "at least 3" in fits["affine"].error


def test_clear_side_keeps_overlay_points():
    ed = PairEditor()
    ed.click(0, (0.0, 0.0))
    ed.click(1, (10.0, 10.0))
    ed.click(0, (1.0, 0.0))
    ed.clear_side(1)
    assert ed.pairs == [[(0.0, 0.0), None], [(1.0, 0.0), None]]
    # The next reference click fills the oldest pair.
    assert ed.click(1, (7.0, 7.0)) == 0


def test_overlay_click_after_clear_side_appends_new_pair():
    ed = PairEditor()
    for p in [(0.0, 0.0), (1.0, 0.0)]:
        ed.click(0, p)
        ed.click(1, (p[0] + 10, p[1]))
    ed.clear_side(1)
    assert ed.click(0, (5.0, 5.0)) == 2
    assert ed.pairs == [[(0.0, 0.0), None], [(1.0, 0.0), None], [(5.0, 5.0), None]]
    # A second overlay click moves that fresh point, not a kept one.
    assert ed.click(0, (6.0, 6.0)) == 2
    assert ed.pairs[:2] == [[(0.0, 0.0), None], [(1.0, 0.0), None]]
    # Reference clicks still fill the oldest pair missing a reference point.
    assert ed.click(1, (9.0, 9.0)) == 0


def test_overlay_click_after_orphaned_alignment_appends_new_pair():
    a = Alignment(None, "similarity", [(0.0, 0.0), (1.0, 0.0)], [], np.eye(3), 0.1)
    ed = PairEditor.from_alignment(a)
    assert ed.click(0, (5.0, 5.0)) == 2
    assert ed.pairs == [[(0.0, 0.0), None], [(1.0, 0.0), None], [(5.0, 5.0), None]]


def test_pending_point_still_moves_after_removing_earlier_pair():
    ed = PairEditor()
    ed.click(0, (0.0, 0.0))
    ed.click(1, (10.0, 10.0))
    assert ed.click(0, (5.0, 5.0)) == 1
    ed.remove(0)
    assert ed.click(0, (6.0, 6.0)) == 0
    assert ed.pairs == [[(6.0, 6.0), None]]


def test_move_nearest_clear():
    ed = PairEditor()
    ed.click(0, (0.0, 0.0))
    ed.click(1, (10.0, 10.0))
    ed.click(0, (5.0, 5.0))
    assert ed.nearest(0, (4.6, 5.2), tol=1.0) == 1
    assert ed.nearest(0, (2.5, 2.5), tol=1.0) is None
    assert ed.nearest(1, (10.2, 10.0), tol=1.0) == 0
    ed.move(1, 0, (6.0, 6.0))
    assert ed.pairs[1][0] == (6.0, 6.0)
    ed.clear()
    assert ed.pairs == []


def test_from_alignment_round_trips():
    a = Alignment("ref", "affine", [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)],
                  [(5.0, 5.0), (7.0, 5.0), (5.0, 7.0)], np.eye(3), 0.0)
    ed = PairEditor.from_alignment(a)
    src, dst = ed.complete()
    assert [tuple(p) for p in src] == a.overlay_pts
    assert [tuple(p) for p in dst] == a.reference_pts


def test_from_alignment_without_reference_points_keeps_overlay_side():
    a = Alignment(None, "similarity", [(0.0, 0.0), (1.0, 0.0)], [], np.eye(3), 0.1)
    ed = PairEditor.from_alignment(a)
    assert ed.pairs == [[(0.0, 0.0), None], [(1.0, 0.0), None]]


# ---------- Tk smoke test ----------

def _tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except Exception as e:  # no display, no Tcl/Tk
        pytest.skip("Tk cannot start: %s" % e)
    root.withdraw()
    return root


def _view(key, name, w, h, matrix, is_microscope, seed):
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    data[..., 3] = 255
    return ImageView(key, name, data, float(w), float(h), matrix, is_microscope)


def test_window_smoke_apply_four_pairs():
    root = _tk_root()
    try:
        overlay = _view("ov", "Image 2", 64, 48, np.eye(3), False, 1)
        R = np.array([[0.5, 0.0, 30.0], [0.0, 0.5, -10.0], [0, 0, 1.0]])
        ref = _view("ref", "Microscope image 1", 80, 60, R, True, 2)
        got = []
        win = open_align_window(root, overlay, [ref], None, got.append)
        ov_pts = [(-20.0, 15.0), (20.0, 15.0), (-20.0, -15.0), (18.0, -12.0)]
        for p in ov_pts:
            win.editor.click(0, p)
            win.editor.click(1, (p[0] * 0.5 + 3.0, p[1] * 0.5 - 2.0))
        win.refresh()
        win.apply()
        assert len(got) == 1
        a = got[0]
        assert isinstance(a, Alignment)
        assert a.reference_key == "ref"
        assert len(a.overlay_pts) == 4 and len(a.reference_pts) == 4
        assert a.model == "similarity"
        assert a.rms is not None and a.rms < 1e-6
        assert not win.top.winfo_exists()
    finally:
        root.destroy()


def test_window_restores_initial_and_cancel_calls_nothing():
    root = _tk_root()
    try:
        overlay = _view("ov", "Image 2", 64, 48, np.eye(3), False, 1)
        ref_a = _view("a", "Microscope image 1", 80, 60, np.eye(3), True, 2)
        ref_b = _view("b", "Image 3", 80, 60, np.eye(3), False, 3)
        initial = Alignment("b", "affine", [(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)],
                            [(1.0, 1.0), (11.0, 1.0), (1.0, 11.0)], np.eye(3), 0.0)
        got = []
        win = open_align_window(root, overlay, [ref_a, ref_b], initial, got.append)
        assert win.reference.key == "b"
        assert win.model_var.get() == "affine"
        assert len(win.editor.complete()[0]) == 3
        win.cancel()
        assert got == []
        assert not win.top.winfo_exists()

        # Reference deleted: default reference, overlay points kept.
        orphan = Alignment(None, "similarity", [(0.0, 0.0), (10.0, 0.0)], [],
                           np.eye(3), 0.1)
        win = open_align_window(root, overlay, [ref_a, ref_b], orphan, got.append)
        assert win.reference.key == "a"
        assert win.editor.pairs == [[(0.0, 0.0), None], [(10.0, 0.0), None]]
        win.cancel()
    finally:
        root.destroy()


def _press(panel, xdata, ydata, button=1):
    from matplotlib.backend_bases import MouseEvent
    panel.canvas.draw()
    x, y = panel.ax.transData.transform((xdata, ydata))
    for name in ("button_press_event", "button_release_event"):
        panel.canvas.callbacks.process(
            name, MouseEvent(name, panel.canvas, x, y, button=button))


def test_reference_click_is_stored_in_reference_local_frame():
    root = _tk_root()
    try:
        overlay = _view("ov", "Image 2", 64, 48, np.eye(3), False, 1)
        R = np.array([[0.0, -2.0, 30.0], [2.0, 0.0, -10.0], [0, 0, 1.0]])
        ref = _view("ref", "Microscope image 1", 80, 60, R, True, 2)
        win = open_align_window(root, overlay, [ref], None, lambda a: None)
        _press(win.panels[0], 5.0, 6.0)
        # Reference-local (4, -3) is drawn at display R @ (4, -3) = (36, -2).
        _press(win.panels[1], 36.0, -2.0)
        (o, r), = win.editor.pairs
        np.testing.assert_allclose(o, (5.0, 6.0), atol=0.2)
        np.testing.assert_allclose(r, (4.0, -3.0), atol=0.2)
        win.cancel()
    finally:
        root.destroy()


def test_non_microscope_note_sits_under_reference_dropdown():
    root = _tk_root()
    try:
        overlay = _view("ov", "Image 2", 64, 48, np.eye(3), False, 1)
        ref_a = _view("a", "Microscope image 1", 80, 60, np.eye(3), True, 2)
        ref_b = _view("b", "Image 3", 80, 60, np.eye(3), False, 3)
        win = open_align_window(root, overlay, [ref_b, ref_a], None, lambda a: None)
        assert win.ref_note.cget("text") == (
            "This image is not tied to stage positions, so the overlay will only "
            "be as accurate as its own placement.")
        info = win.ref_note.grid_info()
        head = win.ref_combo.master.grid_info()
        assert int(info["column"]) == int(head["column"])
        assert int(info["row"]) == int(head["row"]) + 1
        panel_row = int(win.panels[1].canvas.get_tk_widget().master.grid_info()["row"])
        assert int(info["row"]) < panel_row
        win.ref_combo.current(1)
        win._on_reference_change()
        assert win.ref_note.grid_info() == {}
        win.cancel()
    finally:
        root.destroy()


@pytest.mark.parametrize("answer", [True, False])
def test_changing_reference_asks_before_clearing(monkeypatch, answer):
    root = _tk_root()
    try:
        import overlay_align
        asked = []
        monkeypatch.setattr(overlay_align.messagebox, "askyesno",
                            lambda title, msg, **kw: asked.append(msg) or answer)
        overlay = _view("ov", "Image 2", 64, 48, np.eye(3), False, 1)
        ref_a = _view("a", "Microscope image 1", 80, 60, np.eye(3), True, 2)
        ref_b = _view("b", "Image 3", 80, 60, np.eye(3), False, 3)
        win = open_align_window(root, overlay, [ref_a, ref_b], None, lambda a: None)
        win.editor.click(0, (1.0, 1.0))
        win.editor.click(1, (2.0, 2.0))
        win.ref_combo.current(1)
        win._on_reference_change()
        assert asked == ["Clear the points on the reference?"]
        if answer:
            assert win.reference.key == "b"
            assert win.editor.pairs == [[(1.0, 1.0), None]]
        else:
            assert win.reference.key == "a"
            assert win.ref_combo.current() == 0
            assert win.editor.pairs == [[(1.0, 1.0), (2.0, 2.0)]]
        win.cancel()
    finally:
        root.destroy()


def test_pair_table_shows_reference_in_display_coordinates():
    root = _tk_root()
    try:
        overlay = _view("ov", "Image 2", 64, 48, np.eye(3), False, 1)
        R = np.array([[0.0, -2.0, 30.0], [2.0, 0.0, -10.0], [0, 0, 1.0]])
        ref = _view("ref", "Microscope image 1", 80, 60, R, True, 2)
        win = open_align_window(root, overlay, [ref], None, lambda a: None)
        _press(win.panels[0], 5.0, 6.0)
        _press(win.panels[1], 36.0, -2.0)
        vals = win.table.item("0", "values")
        assert vals[2] == "(36.0, -2.0)"       # display µm, not local (4.0, -3.0)
        win.cancel()
    finally:
        root.destroy()

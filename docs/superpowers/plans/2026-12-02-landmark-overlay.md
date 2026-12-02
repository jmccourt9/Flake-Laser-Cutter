# Landmark Overlay Alignment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let any uploaded/pasted image be aligned onto a microscope image (or another unaligned image) by clicked landmark pairs in a separate window, fitted as similarity or affine. The reference never moves; the overlay follows it and is pinned.

**Architecture:** Pure maths and bookkeeping in `landmark_fit.py` (fits adapted from Image Aligner, frame helpers, the `Alignment` record). Pixel loading in `overlay_image.py`. The Tk window in `overlay_align.py`, which receives plain data and a callback and never imports `gui_app`. `gui_app.py` only composes the overlay's drawing transform, pins and labels the layer, opens the window, handles delete/reset, and writes the run log.

**Tech Stack:** Python ≥3.10, numpy, Pillow, matplotlib (TkAgg), tkinter; pytest via `uv run --with pytest`.

**Spec:** `docs/superpowers/specs/2026-12-02-landmark-overlay-design.md`

## Global Constraints

- No new dependencies. Never import PySide6 or anything from Image Aligner at runtime; code is copied.
- `overlay_align.py` and `landmark_fit.py` must not import `gui_app`.
- Models: `MODELS = {"similarity": 2, "affine": 3}`. No projective.
- `F` maps overlay-local µm → reference-local µm. The overlay's drawing transform is `_image_affine(reference) ∘ F`, i.e. matrix `R @ F` with `R = _image_affine(reference).get_matrix()`.
- Layer-local frame: the image extent `(-img_w/2, img_w/2, -img_h/2, img_h/2)` with `origin="upper"`.
- Only layers with `align is None` may be references; an overlay is never its own reference.
- Default model: `"similarity"`, unless there are ≥ 4 complete pairs and affine's RMS ≤ 0.5 × similarity's RMS (both valid) → `"affine"`.
- Minimum-pairs note (exact copy): `"Add more pairs: with the minimum, the RMS is always near zero and says nothing about the accuracy."`
- Non-microscope reference note (exact copy): `"This image is not tied to stage positions, so the overlay will only be as accurate as its own placement."`
- Apply status (exact copy): `f"Aligned {overlay} to {reference}: {model}, {n} pairs, RMS {rms:.2f} µm."`
- Run log, one line per aligned overlay in the image section: `overlay_alignment={overlay} -> {reference}, {model}, {n} pairs, rms {rms:.3f} um`; reference deleted: `overlay_alignment={overlay} -> (reference deleted, placement kept), {model}, {n} pairs`; none aligned: `overlay_alignment=none`.
- Layer label suffix for an aligned layer: ` (aligned)` instead of ` (fixed)`.
- Any new `__pycache__`/`.pytest_cache`/`.venv` under `~/Documents` is Dropbox-ignored at once: `xattr -w com.dropbox.ignored 1 <dir>; xattr -w 'com.apple.fileprovider.ignore#P' 1 <dir>`.

## Review Focus

- **Reference rotated or flipped by hand after alignment:** the overlay must move with it and stay on the same features. (Task 1 test on `overlay_display_matrix`; Task 4 manual check.)
- **Reference deleted after alignment:** the overlay stays exactly where it was on screen, stays pinned, and reopening the window keeps the overlay-side points. (Task 1 test on `flatten`; Task 4 manual check.)
- **A mirrored overlay:** similarity cannot fit it (large RMS), affine can, and the default model is then affine once there are 4 pairs. (Task 1 tests.)
- **Exported float maps with NaN regions and colour-map PNGs with transparency:** they load with a sensible contrast and transparent holes. (Task 2 tests.)
- **Clicking past the end of an image, or Cancel after many clicks:** no partial alignment is applied, and Cancel leaves the layer untouched. (Task 3 tests on `PairEditor`; Task 4 manual check.)

---

### Task 1: `landmark_fit.py`: fits, frames, the Alignment record

**Files:**
- Create: `landmark_fit.py`, `tests/test_landmark_fit.py`

**Interfaces (produced):**
- `MODELS`, `FitError(ValueError)`, `FitResult(NamedTuple: matrix, residuals, rms, error)`, `apply(H, pts) -> np.ndarray`, `residuals(H, src, dst)`, `rms(r) -> float`, `fit(model, src, dst) -> np.ndarray`, `fit_all(src, dst) -> Dict[str, FitResult]`. These are copied from `~/Documents/Custom Software/Image Aligner/aligner/transforms.py` with the projective model, `_normaliser`, `_fit_projective` and `local_scale` removed. A module docstring credits the source path and says the frames here are µm, not pixels.
- `default_model(fits: Dict[str, FitResult], n_pairs: int) -> str`: implements the Global Constraints rule.
- `at_minimum(model: str, n_pairs: int) -> bool`: `n_pairs == MODELS[model]`.
- `overlay_display_matrix(reference_matrix: np.ndarray, F: np.ndarray) -> np.ndarray`: `reference_matrix @ F`.
- `to_reference_local(reference_matrix: np.ndarray, display_pt) -> Tuple[float, float]`: apply `inv(reference_matrix)`.
- `@dataclass Alignment`: `reference_key: Optional[str]`, `model: str`, `overlay_pts: List[Tuple[float, float]]`, `reference_pts: List[Tuple[float, float]]`, `matrix: np.ndarray`, `rms: Optional[float]`. When `reference_key` is set, `matrix` is `F`; when it is `None`, `matrix` is the fixed display-frame matrix.
- `flatten(alignment: Alignment, reference_matrix: np.ndarray) -> Alignment`: returns a new `Alignment` with `reference_key=None`, `matrix=reference_matrix @ alignment.matrix`, `reference_pts=[]`, and the same `model`, `overlay_pts` and `rms`.

- [ ] **Step 1: Create the environment if missing.** If `.venv` does not exist run `uv sync`, then Dropbox-ignore `.venv` at once (Global Constraints).

- [ ] **Step 2: Write the failing tests.** Adapt Image Aligner's `tests/test_transforms.py` to pytest for similarity and affine only: recovery, noisy RMS, `similarity_never_reflects`, too few pairs, unknown model (including `"projective"` → `FitError`), coincident, collinear, nearly collinear, `fit_all` reports each model. Plus:

```python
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

def test_overlay_follows_reference_rotation_and_flip():
    F = <a known similarity matrix>; feature_overlay = (3.0, -2.0)
    for R in (np.eye(3), <rotation 30° + translate>, <flip x then translate>):
        on_screen = apply(overlay_display_matrix(R, F), [feature_overlay])[0]
        assert np.allclose(on_screen, apply(R, apply(F, [feature_overlay]))[0])

def test_click_round_trip_through_reference_frame():
    R = <rotation 17°, scale 1, translate (40, -12)>
    local = to_reference_local(R, (10.0, 5.0))
    assert np.allclose(apply(R, [local])[0], (10.0, 5.0))

def test_flatten_keeps_on_screen_placement():
    R, F = <any>, <any>; a = Alignment("microscope_1", "affine", [(0, 0)], [(1, 1)], F, 0.1)
    flat = flatten(a, R)
    assert flat.reference_key is None and flat.reference_pts == [] and flat.overlay_pts == [(0, 0)]
    assert np.allclose(flat.matrix, R @ F)
```

- [ ] **Step 3: Run** `uv run --with pytest pytest tests/test_landmark_fit.py -v`. Expected: ImportError.
- [ ] **Step 4: Implement `landmark_fit.py`** per Interfaces.
- [ ] **Step 5: Run** the same command, then `uv run --with pytest pytest tests/ -q`. Expected: all pass, including the 38 existing tests.
- [ ] **Step 6: Commit** with message `Overlay: landmark fits, frames and alignment record`.

---

### Task 2: `overlay_image.py`: load any image for display

**Files:**
- Create: `overlay_image.py`, `tests/test_overlay_image.py`
- Modify: `gui_app.py`: `_upload_image` (~:2198), `_paste_image_from_clipboard` (~:2234), `_install_image` (~:2093)

**Interfaces (produced):**
- `prepare_image(image: PIL.Image.Image) -> Tuple[PIL.Image.Image, List[str]]` returns an RGBA image ready for `_display_pixels`, plus notes for the status bar. Rules:
  - EXIF orientation is applied (`ImageOps.exif_transpose`).
  - Multi-frame images use frame 0, with the note `"Used the first of its {n} frames."`.
  - Modes `I;16`, `I;16B`, `I` and `F` are stretched to 8-bit over their **finite** pixels (min→0, max→255; a constant image → 0). Non-finite pixels become alpha 0.
  - Images with alpha keep it.
  - Everything else goes through `.convert("RGBA")`.
- `_install_image(image, name)` calls `prepare_image` first and appends its notes to the existing status message.

- [ ] **Step 1: Write the failing tests:** `I;16` gradient 1000…40000 → output L-range spans exactly 0 and 255; `F` array with a NaN and an inf → finite min→0, finite max→255, the NaN and inf pixels have alpha 0, all others 255; RGBA input with a half-transparent pixel keeps that alpha; a two-frame TIFF written to `tmp_path` gives frame 0's pixels and the "first of its 2 frames" note; an EXIF-rotated JPEG (orientation 6) comes out with swapped width and height.
- [ ] **Step 2: Run** `uv run --with pytest pytest tests/test_overlay_image.py -v`. Expected: ImportError.
- [ ] **Step 3: Implement `prepare_image`** and wire it into `_install_image`.
- [ ] **Step 4: Run** the whole suite, then `uv run python -c "import gui_app"`. Expected: all pass and the import is silent.
- [ ] **Step 5: Commit** with message `Overlay: load 16-bit, float and multi-frame images correctly`.

---

### Task 3: `overlay_align.py`: pair editor and alignment window

**Files:**
- Create: `overlay_align.py`, `tests/test_overlay_align.py`

**Interfaces:**
- Consumes: everything in `landmark_fit` (Task 1).
- Produces:
  - `ImageView(NamedTuple)`: `key: str`, `name: str`, `img_data: np.ndarray`, `img_w: float`, `img_h: float`, `display_matrix: np.ndarray` (the layer's `_image_affine(...).get_matrix()`), `is_microscope: bool`.
  - `class PairEditor` (pure, no Tk). `pairs: List[List[Optional[Point]]]`, each `[overlay_pt, reference_pt]`. Methods:
    - `click(side: int, pt) -> int`: side 0 = overlay, 1 = reference. If some incomplete pair has `side` empty, fill the oldest such pair. Else, if some incomplete pair has `side` filled, move that point. Else start a new pair. Returns the pair index.
    - `move(index, side, pt)`, `remove(index)`, `clear()`, `clear_side(side)`.
    - `nearest(side, pt, tol) -> Optional[int]`.
    - `complete() -> Tuple[np.ndarray, np.ndarray]`: the complete pairs only, in order.
    - `fits() -> Dict[str, FitResult]`: `fit_all` over the complete pairs.
    - `from_alignment(a: Alignment) -> PairEditor`.
  - `open_align_window(master, overlay: ImageView, references: List[ImageView], initial: Optional[Alignment], on_apply: Callable[[Alignment], None]) -> None`: a modal `tk.Toplevel` per the spec's window section and sketch.
    - `references` arrive already filtered and ordered by the caller: microscope images first, newest first.
    - The right panel draws the reference through `display_matrix`. Clicks there are converted with `to_reference_local` before `PairEditor.click(1, …)`.
    - The left panel draws the overlay in its local frame.
    - Changing the reference with reference-side points present asks "Clear the points on the reference?", then calls `clear_side(1)`, or reverts the drop-down if the answer is no.
    - Apply builds `Alignment(reference.key, model, overlay_pts, reference_pts, F, rms)` from the complete pairs, calls `on_apply`, and closes the window. Cancel or closing the window calls nothing.
    - Scroll zooms about the pointer; right- or middle-drag pans; left-drag on a marker (within 8 screen pixels) moves it; Delete or "Remove pair" removes the selected pair; "Clear all" asks first; one "Fit" button per panel resets its view.
    - The model radio buttons start from `default_model(...)` and re-default after each change only until the user has clicked a model. A model whose fit has an error is greyed out, with its error shown.
    - The minimum-pairs note shows when `at_minimum(model, n)`. The non-microscope note shows when the reference has `is_microscope == False`.

- [ ] **Step 1: Write the failing `PairEditor` tests:**
  - `click(0)`, then `click(1)` makes one complete pair.
  - `click(0)` twice moves the unpaired overlay point; there is still one pair.
  - `click(1)` first, then `click(0)` completes the same pair.
  - `remove` renumbers.
  - `complete()` ignores the incomplete trailing pair.
  - `fits()` with 2 complete pairs gives a valid similarity and an affine error mentioning "at least 3".
  - `clear_side(1)` keeps the overlay points.
  - `from_alignment` round-trips.
- [ ] **Step 2: Run** `uv run --with pytest pytest tests/test_overlay_align.py -v`. Expected: ImportError.
- [ ] **Step 3: Implement `PairEditor` and `ImageView`**; run the tests; expect PASS.
- [ ] **Step 4: Implement `open_align_window`.** Smoke test, appended to `tests/test_overlay_align.py` and skipped when Tk cannot start (`pytest.importorskip("tkinter")`; wrap the `tk.Tk()` construction in try/except → skip): build a hidden root (`withdraw()`), open the window with a 64×48 random overlay and one reference, drive `PairEditor` through the window's editor attribute to 4 pairs, invoke Apply programmatically, assert `on_apply` received an `Alignment` with 4 pairs, then destroy the root. Never leave a window open.
- [ ] **Step 5: Run** the whole suite. Expected: all pass.
- [ ] **Step 6: Commit** with message `Overlay: alignment window and pair editor`.

---

### Task 4: Wire it into the main window, run log and README

**Files:**
- Modify: `gui_app.py`: `LayerState` (~:145), `_image_affine` (~:1597), `_layer_fixed` (~:1392), `_layer_label` (~:1951), `_load_selected_layer_controls` (~:1986), `_apply_layer_controls` (~:2021), `_delete_selected_layer` (~:2059), `_reset_selected_layer` (~:2075), `_build_layer_panel` (~:1795, new button under "Add an image…"), run log image section (~:2550)
- Modify: `README.md` (new short section after "Four ways to define a cut")
- Test: `tests/test_landmark_fit.py` (no Tk tests here; the GUI is checked by hand)

**Interfaces:**
- Consumes: `landmark_fit.Alignment`, `flatten`, `overlay_display_matrix`; `overlay_align.ImageView`, `open_align_window`.
- Produces:
  - `LayerState.align: Optional[Alignment] = None`.
  - `_image_affine(layer)`, when `layer.align` is set: `Affine2D(overlay_display_matrix(R, F))` if `reference_key` is set (with `R = self._image_affine(self.layers[ref]).get_matrix()`), else `Affine2D(layer.align.matrix)`.
  - `_layer_fixed` is true for aligned layers.
  - Label suffix ` (aligned)`.
  - For an aligned layer, `_load_selected_layer_controls` hides the rotation slider, the flip boxes and the placement frame but keeps opacity. `_apply_layer_controls` writes only opacity and visibility for it.
  - Button "Align to microscope image…": enabled iff the selected layer is an image, its key does not start with `microscope_`, no layer's `align.reference_key` equals its key (a layer another overlay depends on cannot be aligned: no chains; the tooltip names the overlay to reset first), and at least one other image layer with `align is None` exists. `on_apply` refuses with a status line, changing nothing, if the reference is now aligned or the overlay is now some layer's reference. Re-evaluated in `_load_selected_layer_controls` and after layer add/delete.
  - `on_apply`:
    - sets `layer.align`;
    - moves the overlay in `layer_order` to directly above its reference: remove it, then insert it at the reference's current index (index 0 is the top of the list and is drawn on top, as the panel's "The top of this list is drawn on top." says);
    - refreshes the list keeping the overlay selected;
    - redraws;
    - writes the Apply status line.
  - Delete of a layer that is some overlay's reference: each such overlay's `align = flatten(align, R)`, computed **before** the reference is removed, and the status adds `" {overlay} kept its placement; its reference was deleted."`.
  - Reset on an aligned layer: `align = None`, then today's free-image reset (scale 1, rotation 0, offsets 0, flips off, opacity 1).
  - Run log: one line per aligned overlay as in Global Constraints, after `microscope_images_flipped`.

- [ ] **Step 1: Write the failing test** `test_flatten_then_draw_matches_live_draw` in tests/test_landmark_fit.py: for a random `R` and `F`, `overlay_display_matrix(R, F)` equals `flatten(Alignment("k", "affine", [], [], F, None), R).matrix`. This is the invariant the delete path relies on.
- [ ] **Step 2: Run it**; expect PASS if Task 1 is right (it guards the contract). Then implement the `gui_app.py` changes above.
- [ ] **Step 3: Run** the whole suite and `uv run python -c "import gui_app, overlay_align, landmark_fit, overlay_image"`. Expected: all pass and the import is silent.
- [ ] **Step 4: README.** Add "Lining an image up with the microscope image": select the image, press "Align to microscope image…", click the same feature in both (at least 2 pairs for similarity, 3 for affine; more than the minimum so the RMS means something), pick the model, Apply. Explain that the image is then pinned and follows the microscope image, that Reset removes the alignment, and which image formats load. Add the two new files to the "The code" table.
- [ ] **Step 5: Manual GUI checks** for Jordan (record them in the report; do not drive the GUI): upload `~/Documents/Work/Stanford/IR Camera/Rhombo_test_averaged_gray.png` and a second image as a stand-in reference; align with 4 or more pairs; confirm the overlay sits above and lines up; rotate and flip the reference by hand and confirm the overlay follows; delete the reference and confirm the overlay stays put and pinned; Reset unpins it; Cancel after clicks changes nothing; the run log contains the `overlay_alignment=` line.
- [ ] **Step 6: Commit** with message `Overlay: align images to the microscope image from the layer panel`.

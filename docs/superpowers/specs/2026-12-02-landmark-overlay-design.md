# Align an image to a microscope image with landmarks — design

Date: 2026-12-02 · Branch: `jordan/isolate-first` · Status: written, awaiting Jordan's review

## Why

The overlay is **any image** of the same sample that shows something the WITec's
optical image does not: an IR camera image (where rhombohedral ABC domains show
as a contrast difference, the motivating example), a Raman map, an AFM scan, a
higher-magnification optical image, and so on. To cut around a feature seen only
in that image, Jordan needs it lying accurately on top of the microscope image in
the cutter's stage coordinates, then draws the area to keep on it. The cut
follows that drawn shape, so the overlay's accuracy in µm is the accuracy of the
cut. Nothing in the alignment depends on what the overlay shows.

Today an uploaded or pasted image can only be placed by hand (drag, scroll to
scale, rotation slider), with scale, rotation, flip and shift as its only
degrees of freedom. That is slow and imprecise, and it cannot represent a
non-uniform scale or shear.

Jordan's separate *Image Aligner* (`~/Documents/Custom Software/Image Aligner`,
PySide6) already does landmark-based alignment: click a feature in each image,
fit a transform, read the RMS error. The same capability is wanted inside the
cutter.

## Goals

- From a selected image layer (the overlay: any uploaded or pasted image), open an
  alignment window showing the overlay and a reference image side by side.
- Click matching features in both (landmark pairs); see the similarity and affine
  fits with their RMS error in µm; pick one and apply it.
- The overlay is then drawn in the main view through the fitted transform, lined
  up with the reference. **The reference never moves.**
- The aligned overlay is pinned (cannot be dragged off) and can be re-aligned
  later, with its landmarks restored.

## Non-goals

- Projective (perspective) fits. Images from microscopes, cameras on microscopes
  and scanning probes (optical, IR, Raman, AFM) look straight down, so affine is
  enough, and matplotlib displays affine transforms natively; projective would
  need the pixels re-rendered. An image taken at an angle (e.g. a phone photo of
  a screen) will not align well; that is accepted.
- Raw instrument files (`.ptw` IR movies, AFM `.ibw`/`.spm`, Raman data cubes).
  The overlay must be an image file Pillow opens (PNG, JPEG, BMP, TIFF including
  16-bit and 32-bit float); export to one of those first.
- Saving the aligned overlay inside a saved design or waypoint file. Designs hold
  shapes and settings, not images.
- Automatic feature matching. Landmarks are clicked by hand.
- Aligning one microscope image to another.

## Anti-goals

- Moving, rescaling, rotating or flipping the reference (microscope) image in any
  way.
- An overlay that silently drifts out of alignment: if the reference is later
  rotated or flipped by hand, the overlay must follow it, not stay where it was.
- Anything that could change a cut path: alignment changes only how an image is
  drawn.

## Constraints

- The cutter is tkinter + matplotlib and must stay self-contained (it runs on the
  lab's Windows machine with its own environment). It cannot import from Image
  Aligner and must not add PySide6.
- New dependencies: none. numpy, Pillow and matplotlib are already used.
- `gui_app.py` is already ~2600 lines; the new window goes in its own module.

## Approaches considered

- **A. Separate alignment window (chosen by Jordan).** Overlay on the left,
  reference on the right, click pairs, side panel with fits and RMS, Apply. Same
  workflow as Image Aligner; neither image hides the other while clicking.
- **B. Click landmarks in the main view.** No new window, but you alternate
  clicks between overlapping layers while fading one with the opacity slider.
  Fiddly. Rejected.

## Design

### Coordinate frames

- **Layer-local frame (µm):** every image layer is drawn with
  `extent=(-img_w/2, img_w/2, -img_h/2, img_h/2)`, `origin="upper"`, then through
  `_image_affine(layer)` into the display frame (`gui_app.py:1597`). Landmarks are
  stored in each image's **layer-local** frame, independent of the display
  thumbnail size.
- **Display frame (µm):** the main view's coordinates (stage minus
  `stage_offset`). The origin is set once, by the first microscope image
  (`gui_app.py:2128`), and is stable afterwards.

### The fit

- New module `landmark_fit.py`, copied from Image Aligner's
  `aligner/transforms.py` (similarity, affine, `apply`, `residuals`, `rms`,
  `fit_all`, `FitError`, the collinearity and spread checks), **without the
  projective model**, with a header crediting the source file. numpy only, no GUI.
- It fits `F`: overlay-local µm → reference-local µm, as a 3×3 matrix.
- Similarity needs ≥ 2 pairs and cannot mirror; affine needs ≥ 3 pairs and can.
  If the overlay is mirrored relative to the WITec view, similarity shows a large
  RMS and affine a small one.
- RMS is reported in µm in the reference's local frame. Reference-local µm are
  real µm for a microscope image.

### How the overlay is drawn after applying

- `LayerState` gets `align: Optional[Alignment]`, where `Alignment` holds
  `reference_key: str`, `model: str` (`"similarity"` or `"affine"`),
  `overlay_pts` and `reference_pts` (lists of (x, y) in the respective local
  frames), and `matrix` (`F`, 3×3).
- When `align` is set, `_image_affine(overlay)` returns
  `_image_affine(reference) ∘ F`, i.e. `Affine2D(F)` followed by the reference's
  own current transform. The overlay therefore follows the reference if it is
  later rotated, flipped or nudged. The overlay's own scale, rotation, flip and
  offset are ignored while aligned.
- **No chains** *(my call)*: only an image layer with `align is None` can be a
  reference, and a layer that another overlay depends on (is its reference)
  cannot itself be aligned until that overlay is reset. So `_image_affine` of an
  overlay is always exactly one level deep, no cycle can form, and aligning a
  layer never moves another overlay.
- If the reference layer is deleted, the overlay keeps its last on-screen
  placement. The alignment's `matrix` is replaced by the fixed display-frame
  matrix it was being drawn with, `reference_key` is cleared, and
  `reference_pts` are dropped, since they belonged to the deleted layer's frame.
  `overlay_pts` are kept. The status bar says so. The layer stays pinned.
  *(My call.)* Opening the alignment window on such a layer starts with the
  default reference, the kept overlay-side points, and no reference-side points,
  so only the reference side has to be re-clicked. Reset behaves exactly as for
  any aligned layer.
- **Stacking** *(my call)*: Apply moves the overlay in `layer_order` to directly
  above its reference. Uploaded images otherwise sit under microscope images, and
  the overlay's Opacity slider, used to check the alignment by eye, would then
  show nothing.

### Pinning and the layer panel

- `_layer_fixed(layer)` is also true when `layer.align` is set. Dragging and
  scrolling then pan or zoom the view instead of moving the layer. The layer
  list shows "(aligned)" after its name.
- While aligned, the overlay's rotation slider, flip boxes and placement boxes are
  hidden. **Opacity and Visible stay available**, which is how the alignment is
  checked by eye.
- **Reset** on an aligned layer clears `align`. The layer returns to manual
  placement at scale 1, rotation 0, offset 0, as Reset does today for a free
  image.
- New button **"Align to microscope image…"** in the layer panel's button area,
  under "Add an image…". It is enabled only when the selected layer is an image
  layer that is not a microscope image, no other overlay depends on it (is
  aligned to it), and at least one other image layer exists that is not itself
  aligned. When another overlay depends on it, the button's tooltip says which one
  to reset first.

### The alignment window (`overlay_align.py`)

A `tk.Toplevel`, modal to the main window, with two matplotlib axes (one figure,
two subplots, or two canvases; builder's choice) and a side panel.

```
┌──────────────────────── Align "Image 2" ────────────────────────────┐
│ Overlay: Image 2             │ Reference: [Microscope image 3 ▾]     │
│                              │                                       │
│   ① ×        ② ×             │      ① ×         ② ×                  │
│          ③ ×                 │            ③ ×                        │
│                              │                                       │
├──────────────────────────────┴───────────────────────────────────────┤
│ #  overlay (µm)     reference (µm)   residual (µm)    Fit:           │
│ 1  (-20.1, 31.0)    (12.4, 40.2)     0.21             ( ) similarity  │
│ 2  ( 18.7, 30.2)    (50.9, 38.8)     0.18                 RMS 0.40 µm │
│ 3  ( -2.0, -5.5)    (31.0,  4.1)     0.25             (●) affine      │
│                                                           RMS 0.22 µm │
│ [Remove pair]  [Clear all]               [Cancel]  [Apply]           │
└──────────────────────────────────────────────────────────────────────┘
```

- **Left panel:** the overlay image in its layer-local frame (no transform), with
  `origin="upper"` as in the main view.
- **Right panel:** the chosen reference drawn exactly as in the main view
  (through `_image_affine(reference)`), so it looks the way Jordan is used to.
  Clicks there are in display µm and are converted to reference-local µm with
  the inverse of `_image_affine(reference)` before storing.
- **Reference drop-down:** every image layer except the overlay itself and
  except layers that are themselves aligned (no chains, above).
  Microscope images are listed first, newest first, and are the default. A
  non-microscope reference shows a grey note under the drop-down: "This image is
  not tied to stage positions, so the overlay will only be as accurate as its own
  placement." This lets the feature be tried away from the microscope. Changing
  the reference clears the reference-side points (asking first if any exist).
- **Clicking:** a click in either panel places that side's point of the next
  pair. Pairs are numbered. A pair is complete when both sides have a point; the
  next click on a side that already holds an unpaired point moves that point
  instead of starting a new pair. Markers are a cross and a number, in a colour
  that shows on both greyscale and colour images.
- **Navigation:** scroll zooms about the pointer and dragging with the right or
  middle button pans, in each panel independently. A plain left-drag on an
  existing marker moves it. "Fit" buttons (one per panel) reset that panel's view.
- **Selection:** clicking a row in the table or a marker selects that pair. The
  Delete key or "Remove pair" removes it. "Clear all" removes every pair (asks
  first).
- **Fits:** recomputed after every change. Each model shows its RMS, or the
  `FitError` message (e.g. "affine needs at least 3 pairs (have 2)"). The
  residual column shows the chosen model's per-pair residual.
- **Default model** *(my call)*: similarity. It switches to affine by default
  only when there are at least 4 pairs and affine's RMS is at most half of
  similarity's. With exactly 3 pairs, affine fits them perfectly (RMS ≈ 0)
  whatever they are, so a mis-click would bend the overlay and with it the drawn
  cut. Jordan can always pick either model by hand. Whenever the chosen model
  has only its minimum number of pairs (2 for similarity, 3 for affine), a grey
  note says: "Add more pairs: with the minimum, the RMS is always near zero and
  says nothing about the accuracy."
- **Apply** is enabled when the chosen model has a valid fit. It sets
  `overlay.align`, closes the window, re-draws the main view, and puts in the
  status bar: "Aligned <overlay> to <reference>: <model>, <n> pairs, RMS <x> µm."
- **Cancel** or closing the window leaves the layer exactly as it was.
- **Re-opening** on an aligned overlay restores its reference, pairs and model.

### Image loading

`_install_image` (`gui_app.py:2093`) currently passes the image straight to
`_display_pixels`, which converts to RGBA. A 16-bit (`I;16`, `I`) or float (`F`)
image would saturate. Stretch such images to 8-bit (min→0, max→255) first, as
Image Aligner's `compose.load_image` does, ignoring NaN/inf pixels (common in
exported Raman and AFM maps) when finding the range and showing them as fully
transparent. Apply EXIF orientation too. Images that already have an alpha
channel (e.g. colour-map PNGs) keep it. A multi-frame TIFF uses its first frame,
and the status bar says so. Applies to every upload and paste, not only to this
feature.

### Run log

In the run log's image section, one line per aligned overlay, for traceability of
which overlay image a cut was traced from:

```
overlay_alignment=<overlay name> -> <reference name>, <model>, <n> pairs, rms <x> um
```

or `overlay_alignment=none`. If the reference was deleted after alignment, say
`-> (reference deleted, placement kept)`.

### Testing

- `landmark_fit.py`: unit tests copied/adapted from Image Aligner's
  `tests/test_transforms.py` for similarity and affine (exact recovery of a known
  transform, mirrored input recovered by affine but not similarity, collinear and
  too-few-pairs errors).
- The frame bookkeeping (a pure function, so no Tk needed):
  `overlay_display_matrix(reference_affine, F)` and
  `to_reference_local(reference_affine, display_pt)`. Tests: a point clicked on
  the reference in display coordinates, stored locally, and re-projected after the
  reference is rotated or flipped, lands back on the same reference feature.
- The image stretch on synthetic images: `I;16` (output spans 0–255); `F` with
  NaN and inf pixels (range taken from finite pixels only, non-finite pixels
  transparent); an RGBA image keeps its alpha; a two-frame TIFF loads frame 0.
- The window itself is checked by hand. A list of manual checks goes in the plan.

## Left to the builder

- One figure with two subplots versus two separate canvases in the window.
- Marker colours and sizes. Exact widget layout within the sketch above.
- Whether `Alignment` is a dataclass in `gui_app.py` or in `overlay_align.py`.
- How the reference's display transform is passed into the window (a callable or
  a precomputed matrix). The window must not import `gui_app`.

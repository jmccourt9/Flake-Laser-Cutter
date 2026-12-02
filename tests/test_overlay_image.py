import numpy as np
from PIL import Image

from overlay_image import prepare_image


def test_uint16_stretches_to_full_range():
    arr = np.linspace(1000, 40000, 50, dtype=np.uint16).reshape(5, 10)
    out, notes = prepare_image(Image.fromarray(arr))
    assert out.mode == "RGBA"
    lum = np.asarray(out.convert("L"))
    assert lum.min() == 0 and lum.max() == 255
    assert notes == []


def test_float_nonfinite_pixels_are_transparent():
    arr = np.array([[0.0, 5.0, 10.0], [np.nan, np.inf, 2.5]], dtype=np.float32)
    out, _ = prepare_image(Image.fromarray(arr, mode="F"))
    px = np.asarray(out)
    assert px[0, 0, 0] == 0 and px[0, 2, 0] == 255
    assert px[1, 0, 3] == 0 and px[1, 1, 3] == 0
    assert px[0, 0, 3] == 255 and px[0, 1, 3] == 255
    assert px[0, 2, 3] == 255 and px[1, 2, 3] == 255


def test_constant_image_is_zero():
    arr = np.full((3, 3), 7.0, dtype=np.float32)
    out, _ = prepare_image(Image.fromarray(arr, mode="F"))
    px = np.asarray(out)
    assert (px[..., 0] == 0).all() and (px[..., 3] == 255).all()


def test_rgba_alpha_kept():
    img = Image.new("RGBA", (2, 1), (10, 20, 30, 255))
    img.putpixel((1, 0), (10, 20, 30, 128))
    out, _ = prepare_image(img)
    assert np.asarray(out)[0, 1, 3] == 128


def test_multiframe_tiff_uses_first_frame(tmp_path):
    a = Image.new("L", (4, 4), 50)
    b = Image.new("L", (4, 4), 200)
    path = tmp_path / "two.tif"
    a.save(path, save_all=True, append_images=[b])
    with Image.open(path) as img:
        img.seek(1)
        out, notes = prepare_image(img)
    assert np.asarray(out)[0, 0, 0] == 50
    assert notes == ["Used the first of its 2 frames."]


def test_exif_rotation_applied(tmp_path):
    img = Image.new("RGB", (6, 2), (200, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "rot.jpg"
    img.save(path, exif=exif)
    with Image.open(path) as im:
        out, _ = prepare_image(im)
    assert out.size == (2, 6)

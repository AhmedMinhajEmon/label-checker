"""Image preparation: free, no API."""

from PIL import Image

from app.images import MAX_TILES, fit_size, image_tokens, prepare_image, real_format


def test_token_formula_is_one_token_per_28px_tile():
    assert image_tokens(28, 28) == 1
    assert image_tokens(29, 28) == 2
    assert image_tokens(1568, 1568) == 56 * 56


def test_fit_size_keeps_shape_and_respects_both_limits():
    w, h = fit_size(3000, 2000, max_side=1568)
    assert w == 1568 and abs(w / h - 1.5) < 0.01
    w, h = fit_size(4000, 4000, max_side=5000)  # bigger than the API allows
    assert max(w, h) <= 2576 and image_tokens(w, h) <= MAX_TILES
    assert fit_size(400, 300, max_side=1568) == (400, 300)  # never enlarges


def test_prepare_handles_png_named_jpg_with_transparency(tmp_path):
    path = tmp_path / "looks_like.jpg"  # like S37: a PNG with a .jpg name
    Image.new("RGBA", (3000, 1000), (255, 0, 0, 0)).save(path, format="PNG")
    assert real_format(path) == "PNG"

    image = prepare_image(path, max_side=1000)
    assert image.media_type == "image/jpeg"
    assert image.original_size == (3000, 1000) and image.sent_size == (1000, 333)
    block = image.as_content_block()
    assert block["type"] == "image" and block["source"]["media_type"] == "image/jpeg"
    # transparent pixels became white, not black
    with Image.open(__import__("io").BytesIO(image.data)) as im:
        assert im.getpixel((10, 10))[0] > 240


def test_exif_rotation_is_applied(tmp_path):
    path = tmp_path / "phone.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees": how phones store portrait photos
    Image.new("RGB", (400, 200), "white").save(path, exif=exif)
    assert prepare_image(path).sent_size == (200, 400)

"""Get a photo ready to send to a vision model: fix rotation, format and size.

Why this matters:
- Phone photos are often stored sideways with an EXIF "rotate me" note. Models see the raw
  pixels, so we apply the rotation first.
- File names lie. Some of our ".jpg" files are really PNGs. We read the real format.
- Cost is set by pixels, not by how much text is in the photo. Claude cuts an image into
  28 x 28 pixel tiles and each tile costs one input token, so a 2000 x 2000 photo costs
  about 5,100 tokens and the same photo at 1000 x 1000 costs about 1,300. Smaller is cheaper,
  but small print may become unreadable. Phase 3 measures that trade-off (--max-side).
"""

import base64
import io
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

# Claude Opus 5.5 / Sonnet 5.5 / Haiku 5.5 accept up to 2576 px on the long edge and
# 4784 tiles per image. Anything bigger is shrunk by the API before the model sees it,
# so sending more pixels than this only makes the upload slower.
MAX_LONG_EDGE = 2576
MAX_TILES = 4784
TILE = 28

# Our default: big enough for most label text, about a third of the maximum cost.
DEFAULT_MAX_SIDE = 1568


def image_tokens(width: int, height: int) -> int:
    """Input tokens one image costs: one per 28 x 28 tile."""
    return math.ceil(width / TILE) * math.ceil(height / TILE)


@dataclass
class PreparedImage:
    data: bytes  # the JPEG/PNG bytes we send
    media_type: str  # "image/jpeg" or "image/png"
    original_size: tuple[int, int]
    sent_size: tuple[int, int]

    @property
    def tokens(self) -> int:
        return image_tokens(*self.sent_size)

    def as_content_block(self) -> dict:
        """The image in the shape the Messages API expects."""
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": self.media_type,
                "data": base64.standard_b64encode(self.data).decode("ascii"),
            },
        }


def fit_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Largest size with the same shape that fits max_side and the API's tile limit."""
    max_side = min(max_side, MAX_LONG_EDGE)
    scale = min(1.0, max_side / max(width, height))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    while image_tokens(w, h) > MAX_TILES:  # very wide or tall images hit this first
        w, h = max(1, int(w * 0.97)), max(1, int(h * 0.97))
    return w, h


def prepare_image(
    path: str | Path, max_side: int = DEFAULT_MAX_SIDE, autocontrast: bool = False
) -> PreparedImage:
    """Open a photo, fix it up and shrink it. Never changes the file on disk."""
    with Image.open(path) as im:
        original_size = im.size
        im = ImageOps.exif_transpose(im)  # apply the phone's rotation note
        if im.mode in ("RGBA", "LA", "P"):
            # Transparent areas would turn black; put them on white like a printed label.
            im = im.convert("RGBA")
            background = Image.new("RGB", im.size, "white")
            background.paste(im, mask=im.getchannel("A"))
            im = background
        else:
            im = im.convert("RGB")
        if autocontrast:
            # Stretches the darkest pixels to black and lightest to white: helps faded or
            # low-light photos, can hurt photos that are already fine. Measure it.
            im = ImageOps.autocontrast(im, cutoff=1)
        sent_size = fit_size(*im.size, max_side)
        if sent_size != im.size:
            im = im.resize(sent_size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        im.save(buffer, format="JPEG", quality=90)
    return PreparedImage(buffer.getvalue(), "image/jpeg", original_size, sent_size)


def real_format(path: str | Path) -> str:
    """What the file really is ('JPEG', 'PNG', 'WEBP'...), whatever its name says."""
    with Image.open(path) as im:
        return im.format or "unknown"

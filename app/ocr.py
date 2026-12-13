"""The other approach: classic OCR with Tesseract. Free, local, no API key, no AI model.

OCR (optical character recognition) only turns pixels into characters. It doesn't know
what a "net quantity" is, so it gives a transcript and no fields. We compare it with the
vision model on how much of each label part shows up in the transcript.

Setup (once, on Windows):
    winget install UB-Mannheim.TesseractOCR     # the OCR program itself
    uv sync --group ocr                         # the Python wrapper (pytesseract)
If Tesseract isn't on your PATH, set TESSERACT_CMD in .env to the full path of tesseract.exe
(usually C:\\Program Files\\Tesseract-OCR\\tesseract.exe).
"""

import os
from pathlib import Path

from PIL import Image, ImageOps

# Some photos (wood grain, wicker, grass) make Tesseract search for "letters" for many
# minutes. We stop it after this many seconds and count the photo as unread.
OCR_TIMEOUT_S = 60

# Tesseract starts several threads per photo. The eval already reads 4 photos at once, so
# extra threads only fight for the CPU: one run went from 11 seconds to over 15 minutes.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")


class OcrUnavailable(RuntimeError):
    pass


def _tesseract():
    try:
        import pytesseract
    except ImportError as exc:
        raise OcrUnavailable("pytesseract is not installed: run `uv sync --group ocr`") from exc
    if os.getenv("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
    return pytesseract


def ocr_image(path: str | Path, preprocess: bool = True) -> str:
    """Run Tesseract on one photo and return the raw text it found."""
    tesseract = _tesseract()
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if preprocess:
            # Classic OCR clean-up: grey and stretch the contrast. Then a fixed size of
            # 2000 px on the long side: small photos get bigger (Tesseract reads best when
            # letters are ~30 px tall), huge ones get smaller (much faster).
            im = ImageOps.autocontrast(ImageOps.grayscale(im), cutoff=1)
            scale = 2000 / max(im.size)
            im = im.resize((round(im.width * scale), round(im.height * scale)))
        try:
            # psm 11 = "sparse text": find text anywhere, in any order. Labels on a photo
            # are not a page of paragraphs, so this works better than the default.
            return tesseract.image_to_string(im, config="--psm 11", timeout=OCR_TIMEOUT_S)
        except RuntimeError as exc:  # pytesseract's timeout
            if "timeout" in str(exc).lower():
                return ""
            raise
        except tesseract.TesseractNotFoundError as exc:
            raise OcrUnavailable(
                "Tesseract is not installed or not on PATH (see the top of app/ocr.py)"
            ) from exc

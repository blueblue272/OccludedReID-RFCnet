"""Preserve part IDs while making masks directly viewable as colored PNGs."""
from pathlib import Path
import tempfile

from PIL import Image


COLORS = ((27, 33, 46), (83, 194, 247), (255, 114, 134),
          (72, 218, 157), (250, 201, 77))
PALETTE = bytes(channel for color in COLORS for channel in color).ljust(768, b"\x00")


def save_indexed_png(mask, destination):
    if mask.mode not in ("L", "P") or mask.getextrema()[1] >= len(COLORS):
        raise ValueError(f"Invalid part IDs for {destination}")
    indexed = Image.frombytes("P", mask.size, mask.tobytes())
    indexed.putpalette(PALETTE)
    destination = Path(destination)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            indexed.save(stream, format="PNG", bits=4)
        temporary.chmod(0o664)
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

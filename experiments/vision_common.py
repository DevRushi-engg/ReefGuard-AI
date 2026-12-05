"""Shared helpers for local smoke tests."""
import re
from pathlib import Path

def check_revision(revision):
    if not re.fullmatch(r'[a-fA-F0-9]{40}',revision):
        raise ValueError('Use an actual immutable 40-character Hugging Face commit SHA.')

def open_image(path):
    from PIL import Image, ImageOps
    import warnings
    path=Path(path)
    if path.stat().st_size>10*1024*1024: raise ValueError('Image >10 MiB')
    Image.MAX_IMAGE_PIXELS=16_000_000
    with warnings.catch_warnings():
        warnings.simplefilter('error',Image.DecompressionBombWarning)
        with Image.open(path) as im:
            if im.format not in ('JPEG','PNG') or getattr(im,'n_frames',1)!=1:
                raise ValueError('Use a single JPEG/PNG image')
            if im.width*im.height>16_000_000: raise ValueError('Image too large')
            return ImageOps.exif_transpose(im).convert('RGB')

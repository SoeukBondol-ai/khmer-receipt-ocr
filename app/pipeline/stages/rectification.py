"""Image Rectification and Preprocessing Pipeline Stage."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from app.pipeline.base import PipelineContext, PipelineStage
from app.services.preprocess import preprocess as preprocess_image


def _load_image_rgb(path: Path) -> Image.Image:
    """Load an image from disk and return a guaranteed RGB 8-bit PIL Image.

    Handles EXIF orientation for phone-camera JPEGs, converts palette / RGBA /
    16-bit modes, and composites transparency onto a white background.
    """
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)

    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        background = Image.new("RGBA", im.size, (255, 255, 255, 255))
        if im.mode != "RGBA":
            im = im.convert("RGBA")
        im = Image.alpha_composite(background, im).convert("RGB")
    else:
        im = im.convert("RGB")

    return im


class RectificationStage(PipelineStage):
    """Loads and preprocesses receipt images (perspective warp, deskew, upscale)."""

    def __init__(self, preprocess_enabled: bool = True) -> None:
        self.preprocess_enabled = preprocess_enabled

    def process(self, context: PipelineContext) -> PipelineContext:
        if context.original_image is None:
            context.original_image = _load_image_rgb(context.image_path)

        if self.preprocess_enabled:
            processed, meta = preprocess_image(context.original_image)
            context.processed_image = processed
            context.metadata["preprocessing"] = meta
        else:
            context.processed_image = context.original_image
            context.metadata["preprocessing"] = {"enabled": False}

        context.image_width, context.image_height = context.processed_image.size
        return context

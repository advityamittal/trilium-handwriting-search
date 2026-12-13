"""Draw strokes as a picture: the input of the render-then-OCR baseline (what Trilium's existing
Tesseract OCR would see) and of image-based recognisers."""
from __future__ import annotations

from PIL import Image, ImageDraw

from .ink import Stroke


def render_strokes(strokes: list[Stroke], height: int = 64, pad: int = 8,
                   min_line_px: int = 2, pen_px: int | None = None) -> Image.Image:
    """Black ink on white, scaled so the strokes' bounding box is `height - 2*pad` pixels tall.
    Line thickness follows each stroke's saved width, or is `pen_px` for every stroke when given
    (so ink from different sources, e.g. IAM-OnDB and Trilium, is drawn the same way)."""
    if not strokes:
        return Image.new("L", (2 * pad + 1, height), 255)
    boxes = [s.bbox() for s in strokes]
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    inner = max(height - 2 * pad, 1)
    scale = inner / max(y1 - y0, 1e-6)
    width = max(int(round((x1 - x0) * scale)) + 2 * pad, 2 * pad + 1)
    img = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(img)
    for s in strokes:
        px = pen_px if pen_px else max(int(round(s.width * scale)), min_line_px)
        pts = [((x - x0) * scale + pad, (y - y0) * scale + pad) for x, y, _ in s.points]
        if len(pts) == 1:
            r = px / 2
            cx, cy = pts[0]
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=0)
        else:
            draw.line(pts, fill=0, width=px, joint="curve")
    return img


def render_page(lines: list[list[Stroke]], line_height: int = 64, gap: int = 32, margin: int = 24,
                pen_px: int = 3) -> Image.Image:
    """A whole page for page-level OCR: each text line drawn as render_strokes() draws it
    (`line_height` px tall, `pen_px` pen), stacked top to bottom in the order given, left-aligned,
    `gap` px of white between lines and `margin` px around. The same layout for IAM-OnDB forms and
    Trilium notes, so the page baseline sees both sets alike; finding the lines is left to the OCR."""
    rows = [render_strokes(l, height=line_height, pen_px=pen_px) for l in lines if l]
    if not rows:
        return Image.new("L", (2 * margin + 1, 2 * margin + 1), 255)
    width = max(r.width for r in rows) + 2 * margin
    height = sum(r.height for r in rows) + gap * (len(rows) - 1) + 2 * margin
    page = Image.new("L", (width, height), 255)
    y = margin
    for r in rows:
        page.paste(r, (margin, y))
        y += r.height + gap
    return page

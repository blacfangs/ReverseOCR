"""Lays text out as handwriting and exports it."""
import io, unicodedata, zipfile
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path(__file__).parent.parent / "assets" / "Caveat.ttf"
PAPERS = {"A4": (210, 297), "Letter": (216, 279), "A5": (148, 210)}
LEVELS = {"Low": .4, "Medium": 1.0, "High": 1.8}
REPLACE = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\t": "    "})

def font_glyph(ch, xh, profile, font):
    box = font.getbbox(ch, anchor="ls")
    w, h = box[2] - box[0], box[3] - box[1]
    if w <= 0 or h <= 0:
        return None
    im = Image.new("L", (w, h))
    ImageDraw.Draw(im).text((-box[0], -box[1]), ch, font=font, fill=255, anchor="ls")
    a = np.array(im)
    pad = int(h * .3) + 2
    a = cv2.copyMakeBorder(a, 0, 0, pad, pad, cv2.BORDER_CONSTANT)
    s = profile.get("slant", 0)
    a = cv2.warpAffine(a, np.float32([[1, -s, s * h / 2], [0, 1, 0]]), a.shape[::-1])
    cols = np.flatnonzero(a.max(0))
    return (a[:, cols[0]:cols[-1] + 1], box[1] / xh) if cols.size else None

def vary(a, amount, rng):
    """Smooth elastic warp, rotation, size, pressure and thickness changes."""
    a = cv2.copyMakeBorder(a, 6, 6, 6, 6, cv2.BORDER_CONSTANT)
    h, w = a.shape
    field = lambda: cv2.resize(rng.normal(0, .02 * h * amount, (4, 4)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    a = cv2.remap(a, xx + field(), yy + field(), cv2.INTER_LINEAR)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.normal(0, 1.3 * amount), 1 + rng.normal(0, .025 * amount))
    a = cv2.warpAffine(a, M, (w, h))
    if rng.random() < .06 * amount:
        a = cv2.dilate(a, np.ones((2, 2), np.uint8))
    return (a * np.clip(rng.normal(.93, .05 * amount), .7, 1)).astype(np.uint8)

def render(text, profile, paper="A4", level="Medium", xh_mm=2.6, margin_mm=20, spacing=3.0,
           align="Left", ink=None, style="ruled", seed=0, dpi=200):
    """Returns (pages, skipped_characters)."""
    if not text.strip():
        raise ValueError("Enter some text first.")
    if len(text) > 20000:
        raise ValueError("Text is limited to 20,000 characters.")
    px = dpi / 25.4
    W, H = (round(v * px) for v in PAPERS[paper])
    xh, m, pitch = xh_mm * px, margin_mm * px, xh_mm * px * spacing
    room = W - 2 * m
    if room < xh * 10 or H - 2 * m < pitch * 2:
        raise ValueError("Margins or writing size are too large for this paper.")
    amt, rng, ink = LEVELS[level], np.random.default_rng(seed), ink or profile.get("ink", (30, 30, 60))
    probe = ImageFont.truetype(str(FONT), 200)
    ratio = -probe.getbbox("x", anchor="ls")[1] / 200
    font = ImageFont.truetype(str(FONT), round(xh / ratio))
    have, last, skipped = profile.get("glyphs", {}), {}, set()

    def glyph(ch):
        if ch in have:
            n = len(have[ch])
            i = int(rng.integers(n))
            if n > 1 and i == last.get(ch):
                i = (i + 1) % n
            last[ch] = i
            a, top, src = have[ch][i]
            a = cv2.resize(a, None, fx=xh / src, fy=xh / src, interpolation=cv2.INTER_CUBIC)
        else:
            g = font_glyph(ch, xh, profile, font) if ord(ch) < 0x250 else None
            if not g:
                skipped.add(ch)
                return None
            a, top = g
        return vary(a, amt, rng), top * xh

    def word(w):
        items, x = [], 0.0
        for ch in w:
            g = glyph(ch)
            if g:
                items.append((x, *g))
                x += g[0].shape[1] - 12 + max(0, profile.get("gap", .15) + rng.normal(0, .04 * amt)) * xh
        return items, x

    lines = []  # (words, width, last line of paragraph)
    for para in unicodedata.normalize("NFC", text).translate(REPLACE).split("\n"):
        cur, width = [], 0.0
        queue = para.split()
        while queue:
            w = queue.pop(0)
            items, ww = word(w)
            if ww > room and len(w) > 1:
                queue[:0] = [w[:len(w) // 2], w[len(w) // 2:]]
                continue
            sp = max(.5, profile.get("space", .9) + rng.normal(0, .12 * amt)) * xh
            if cur and width + sp + ww > room:
                lines.append((cur, width, False)); cur, width = [], 0.0
            gap = sp if cur else 0
            cur.append((gap, items, ww)); width += gap + ww
        lines.append((cur, width, True))

    def blank():
        im = Image.new("RGB", (W, H), (253, 252, 247))
        d = ImageDraw.Draw(im)
        if style in ("ruled", "grid"):
            for y in np.arange(m + pitch, H - m + 1, pitch):
                d.line([(0, y), (W, y)], fill=(190, 208, 230), width=2)
        if style == "grid":
            for x in np.arange(0, W, pitch):
                d.line([(x, 0), (x, H)], fill=(215, 225, 238))
        return im

    pages, y = [blank()], m + pitch
    for words, width, final in lines:
        if y > H - m:
            pages.append(blank()); y = m + pitch
        extra = room - width
        x = m + {"Left": 0, "Centre": extra / 2, "Right": extra, "Justify": 0}[align] + abs(rng.normal(0, .2 * amt)) * xh
        stretch = extra / (len(words) - 1) if align == "Justify" and not final and len(words) > 1 else 0
        slope, phase = rng.normal(0, .0025 * amt), rng.uniform(0, 6)
        for i, (gap, items, ww) in enumerate(words):
            x += gap + (stretch if i else 0)
            for dx, a, top in items:
                gx = x + dx
                base = y + (gx - m) * slope + np.sin(gx / (xh * 12) + phase) * .09 * amt * xh + rng.normal(0, .035 * amt) * xh
                pages[-1].paste(tuple(ink), (round(gx) - 6, round(base + top) - 6), Image.fromarray(a))
            x += ww
        y += pitch
    return pages, sorted(skipped)

def to_pdf(pages, dpi=200):
    b = io.BytesIO()
    pages[0].save(b, "PDF", save_all=True, append_images=pages[1:], resolution=dpi)
    return b.getvalue()

def to_png(pages):
    """One page -> PNG; several -> ZIP of PNGs."""
    blobs = []
    for p in pages:
        b = io.BytesIO(); p.save(b, "PNG"); blobs.append(b.getvalue())
    if len(blobs) == 1:
        return blobs[0], "handwriting.png", "image/png"
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as f:
        for i, data in enumerate(blobs, 1):
            f.writestr(f"page{i}.png", data)
    return z.getvalue(), "handwriting_pages.zip", "application/zip"

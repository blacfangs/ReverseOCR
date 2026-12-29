"""Scan -> cleaned ink mask -> lines, words, glyphs -> writer profile."""
import io, string
import cv2, numpy as np, pymupdf
from PIL import Image, ImageOps

MAX_PAGES = 10

def load(data: bytes, name: str):
    ext = name.lower().rsplit(".", 1)[-1]
    if ext not in ("png", "jpg", "jpeg", "pdf"):
        raise ValueError("Please upload a PNG, JPG or PDF file.")
    try:
        if ext == "pdf":
            with pymupdf.open(stream=data, filetype="pdf") as doc:
                pages = []
                for p in list(doc)[:MAX_PAGES]:
                    pm = p.get_pixmap(dpi=200, colorspace=pymupdf.csRGB)
                    pages.append(np.array(Image.frombytes("RGB", (pm.width, pm.height), pm.samples)))
                return pages
        im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        im.thumbnail((2600, 2600))
        return [np.array(im)]
    except Exception as e:
        raise ValueError(f"Could not read {name}: {e}") from e

def clean(rgb):
    """Flatten shadows and paper texture; remove ruled lines. Returns (alpha, mask)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, None, fx=.25, fy=.25)
    bg = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 21)
    norm = cv2.divide(gray, cv2.resize(bg, gray.shape[::-1]), scale=255)
    alpha = np.clip((215 - norm.astype(float)) * 2.2, 0, 255).astype(np.uint8)
    mask = (alpha > 80).astype(np.uint8)
    rules = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(40, gray.shape[1] // 8)), np.uint8))
    mask[cv2.dilate(rules, np.ones((3, 1), np.uint8)) > 0] = 0
    return alpha * mask, mask

def lines_of(mask):
    rows = np.convolve(mask.sum(1), np.ones(3) / 3, "same") > 1
    edges = np.flatnonzero(np.diff(np.r_[0, rows.astype(int), 0]))
    bands = [(a, b) for a, b in zip(edges[::2], edges[1::2])]
    if not bands:
        return []
    h = np.percentile([b - a for a, b in bands], 75)
    merged = []
    for a, b in bands:  # reattach detached dots and accents
        if merged and a - merged[-1][1] < h * .3 and min(b - a, merged[-1][1] - merged[-1][0]) < h * .4:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if b - a > max(8, h * .4)]

def clusters(line):
    """Ink blobs, joining pieces stacked above each other (i, j, :, =)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(line, 8)
    out = []
    for i in sorted(range(1, n), key=lambda i: st[i, 0]):
        x, y, w, h, area = st[i]
        if area < 6:
            continue
        box = [x, y, x + w, y + h, [i]]
        p = out[-1] if out else None
        over = min(p[2], box[2]) - max(p[0], box[0]) if p else 0
        stacked = p and (y + h <= p[1] or p[3] <= y) and over > -.6 * min(w, h)  # slanted i/j dots
        if p and (stacked or over > .5 * min(w, p[2] - p[0])):
            out[-1] = [min(p[0], x), min(p[1], y), max(p[2], x + w), max(p[3], y + h), p[4] + [i]]
        else:
            out.append(box)
    return out, lab

def slant_of(mask):
    """Shear that makes vertical strokes most upright (positive = leans right)."""
    h, w = mask.shape
    def sharp(s):
        M = np.float32([[1, s, -s * h / 2], [0, 1, 0]])
        return float((cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST).sum(0).astype(float) ** 2).sum())
    return float(max(np.linspace(-.5, .5, 21), key=sharp))

def analyze(pages, transcript=""):
    """transcript: what the sample says, one text line per detected line."""
    typed = [l.split() for l in transcript.splitlines() if l.strip()]
    glyphs, lines, previews = {}, [], []
    n_chars = n_words = 0
    slants, strokes, colours, spaces, gaps, xhs = [], [], [], [], [], []
    for rgb in pages:
        alpha, mask = clean(rgb)
        prev = rgb.copy()
        for top, bot in lines_of(mask):
            cl, lab = clusters(mask[top:bot])
            if not cl:
                continue
            xh = float(np.median([c[3] - c[1] for c in cl]))
            base = float(np.median([c[3] for c in cl]))
            gs = [b[0] - a[2] for a, b in zip(cl, cl[1:])]
            idx = len(lines)
            # With a transcript, split at the widest gaps; otherwise use a threshold.
            k = len(typed[idx]) - 1 if idx < len(typed) else -1
            if 0 <= k <= len(gs):
                cuts = set(np.argsort(gs)[len(gs) - k:].tolist())
            else:
                cuts = {i for i, g in enumerate(gs) if g > xh * .6}
            words = [[cl[0]]]
            for i, (g, c) in enumerate(zip(gs, cl[1:])):
                if i in cuts:
                    words.append([c]); spaces.append(g / xh)
                else:
                    words[-1].append(c); gaps.append(g / xh)
            x0, x1 = cl[0][0], max(c[2] for c in cl)
            lines.append({"image": alpha[top:bot, x0:x1], "xh": xh})
            cv2.rectangle(prev, (int(x0), int(top)), (int(x1), int(bot)), (220, 60, 60), 2)
            cv2.putText(prev, str(idx + 1), (max(0, int(x0) - 40), int(bot)), 0, 1, (220, 60, 60), 2)
            n_words += len(words); n_chars += len(cl); xhs.append(xh)
            ink = mask[top:bot]
            slants.append(slant_of(ink))
            d = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
            strokes.append(float(d[d > 0].mean()) * 3 / xh)
            colours.append(np.median(rgb[top:bot][ink > 0], axis=0))
            if idx < len(typed) and len(typed[idx]) == len(words):
                for text, word in zip(typed[idx], words):
                    if len(text) != len(word):
                        continue  # joined or broken letters: cannot label safely
                    for ch, (a, y, b, c, ids) in zip(text, word):
                        g = np.where(np.isin(lab[y:c, a:b], ids), alpha[top + y:top + c, a:b], 0).astype(np.uint8)
                        glyphs.setdefault(ch, []).append((g, (y - base) / xh, xh))
        previews.append(prev)
    lower = set(glyphs) & set(string.ascii_lowercase)
    total = sum(map(len, glyphs.values()))
    problems = []
    if len(lines) < 4 or n_words < 20 or n_chars < 80:
        problems.append(f"Too little writing ({len(lines)} lines, {n_words} words). Add at least half a page.")
    if xhs and np.median(xhs) < 14:
        problems.append("Letters are too small in the image. Scan at 200 dpi or more.")
    if len(lower) < 20 or total < 80:
        missing = "".join(sorted(set(string.ascii_lowercase) - lower))
        problems.append(f"Only {total} letters could be labelled. Missing lowercase: {missing or 'none'}. "
                        "Type the transcript, and print letters with small gaps between them.")
    mode = "personal" if not problems else "partial" if lines else "generic"
    med = lambda v, d: float(np.median(v)) if v else d
    ink = tuple(int(v) for v in np.median(colours, axis=0)) if colours else (30, 30, 60)
    return dict(glyphs=glyphs, lines=lines, previews=previews, problems=problems, mode=mode,
                typed=transcript, stats=dict(lines=len(lines), words=n_words, labelled=total, unique=len(glyphs)),
                slant=med(slants, 0.), stroke=med(strokes, .14), ink=ink,
                space=med(spaces, .9), gap=max(.04, med(gaps, .15)))

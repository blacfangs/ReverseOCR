import io, string
import numpy as np, pymupdf, pytest
from PIL import Image, ImageDraw, ImageFont
from hw.analyze import analyze, load
from hw.render import FONT, render, to_pdf, to_png

LINES = ["the quick brown fox jumps over the lazy dog"] * 6

def sample(fmt="PNG"):
    im = Image.new("RGB", (2000, 900), "white"); d = ImageDraw.Draw(im); f = ImageFont.truetype(str(FONT), 70)
    for i, line in enumerate(LINES):
        x = 80
        for word in line.split():
            for ch in word:
                d.text((x, 60 + i * 130), ch, font=f, fill=(20, 30, 90)); x += f.getlength(ch) + 10
            x += 55
    b = io.BytesIO(); im.save(b, fmt); return b.getvalue()

@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "PDF"])
def test_formats_and_extraction(fmt):
    p = analyze(load(sample(fmt), "s." + fmt.lower()), "\n".join(LINES))
    print(fmt, p["mode"], p["stats"], p["problems"])
    assert p["mode"] == "personal" and p["stats"]["lines"] == 6
    assert render("hello dog", p)[0]

def test_insufficient_and_fallback():
    blank = analyze([np.full((500, 500, 3), 255, np.uint8)])
    assert blank["mode"] == "generic" and blank["problems"]
    assert analyze(load(sample(), "s.png"))["mode"] == "partial"

def test_variation_pages_exports():
    text = "Hello, world! 123. " * 300
    low, high = (np.array(render(text, {}, level=l)[0][0]) for l in ("Low", "High"))
    assert (low != high).any()
    pages, _ = render(text, {})
    assert len(pages) > 1
    with pymupdf.open(stream=to_pdf(pages), filetype="pdf") as d:
        assert len(d) == len(pages)
    assert to_png(pages)[1].endswith(".zip") and to_png(pages[:1])[1].endswith(".png")

def test_bad_input():
    with pytest.raises(ValueError): load(b"junk", "a.png")
    with pytest.raises(ValueError): render(" ", {})

def test_app_starts():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file("../main.py", default_timeout=60).run()
    assert not at.exception
    at.text_area[0].input("hello there"); at.button[0].click().run()
    assert not at.exception and not at.error

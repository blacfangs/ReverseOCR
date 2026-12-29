"""Optional Emuru backend (zero-shot styled line generation). NOT TESTED with real weights."""
import textwrap
import numpy as np
from PIL import Image

MODEL = "blowing-up-groundhogs/emuru"
_model = None

def generate(text, profile):
    """Returns a list of pages made of generated line images."""
    global _model
    try:
        import torch
        from transformers import AutoModel
    except ImportError as e:
        raise RuntimeError("Neural mode needs: pip install -r requirements-neural.txt") from e
    typed = [l for l in profile["typed"].splitlines() if l.strip()]
    pairs = [(l, t) for l, t in zip(profile["lines"], typed)]
    if not pairs:
        raise RuntimeError("Neural mode needs a transcript of at least one sample line.")
    line, style_text = max(pairs, key=lambda p: len(p[1]))
    ref = Image.fromarray(255 - line["image"]).convert("RGB")
    ref = ref.resize((max(8, round(ref.width * 64 / ref.height)), 64))
    tensor = torch.from_numpy(np.array(ref)).permute(2, 0, 1).float() / 127.5 - 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        if _model is None:
            _model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).to(device).eval()
        outs = [_model.generate(style_text=style_text, gen_text=c, style_img=tensor.to(device), max_new_tokens=256)
                for p in text.split("\n") for c in textwrap.wrap(p, 45)]
    except Exception as e:
        raise RuntimeError(f"Could not load or run {MODEL}: {e}") from e
    pages, y = [], 9999
    for im in outs:
        if y > 2200:
            pages.append(Image.new("RGB", (1654, 2339), "white")); y = 150
        im = im.convert("RGB")
        im.thumbnail((1354, 90))
        pages[-1].paste(im, (150, y)); y += 110
    return pages

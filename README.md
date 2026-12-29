# Handwriting synthesis

## Install and run (Python 3.10+)
    pip install -r requirements.txt
    python main.py
Tests: `python -m pytest tests`

## Use
1. Upload PNG/JPG/PDF pages: even lighting, 200+ dpi, dark pen. Up to 10 pages per file.
2. Type what each numbered line says. This is how letters are identified; there is no automatic recognition.
3. Enter text, choose variation (Low/Medium/High) and page settings, press Generate, download PNG or PDF.

## Sufficiency and modes
Needs at least 4 lines, 20 words, 80 ink shapes, 80 labelled letters, 20 different lowercase letters and large enough writing.
- Personalised: passes. Your letters are reused; anything missing comes from the generic font.
- Partly personalised: fails a check. Your ink, slant, spacing and any labelled letters are used.
- Generic: no sample. Caveat font with variation; not your handwriting.

## How generation works
Your extracted letter images are recombined, each with random elastic warp, rotation, size, thickness and darkness changes, plus baseline drift and uneven spacing. This is image processing, not machine learning.

## Optional neural model (untested)
    pip install -r requirements-neural.txt
Tick the box in the app. It downloads Emuru (https://huggingface.co/blowing-up-groundhogs/emuru, Pippi et al., arXiv 2503.17074),
a pretrained zero-shot styled text-line model. The adapter was written against its published `generate` method but has
never been run with the weights. It executes code from that repository; check its licence on the model page. Dependency list may need adjusting.

## Limitations
- Joined (cursive) letters cannot be cut apart and are skipped. Letters are not connected in the output.
- No deskew: scan pages straight. Ruled-line removal can nick strokes. Printed text on the page is treated as handwriting.
- Neural mode ignores page settings and variation.
- Tested only on synthetic font-rendered samples, not real handwriting.

## Credits
Caveat font: SIL Open Font License (assets/OFL.txt). PyMuPDF is AGPL-3.0 or commercial; this matters if you distribute the app.

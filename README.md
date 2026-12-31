<picture>
  <source media="(max-width: 600px)" srcset="assets/readme/hero-narrow.svg">
  <img src="assets/readme/hero-wide.svg" width="100%" alt="Handwriting synthesis: type text and get a handwritten-style page. Uses OpenCV image processing, not machine learning.">
</picture>

# Handwriting synthesis

*The repository is called ReverseOCR: instead of reading handwriting into text, it turns text back into handwriting.*

<img src="https://img.shields.io/badge/python-3.10%2B-1E2150?style=flat-square&logo=python&logoColor=white" alt="python: 3.10+"> <img src="https://img.shields.io/badge/app-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="app: Streamlit"> <img src="https://img.shields.io/badge/vision-OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="vision: OpenCV"> <img src="https://img.shields.io/badge/stage-prototype-8A3B3B?style=flat-square" alt="stage: prototype">

> [!IMPORTANT]
> Tested only on synthetic, font-rendered samples, **not on real handwriting**.

## A page from the generator

<p align="center"><img src="assets/readme/generic-sample.png" width="85%" alt="Ruled page produced by the generator in generic mode using the Caveat font with random variation"></p>
<p align="center"><sub>Real output in <b>generic mode</b>: the Caveat font with variation. It is not anyone's handwriting.</sub></p>

## Three modes, chosen by your sample

| Mode | When | What you get |
|:--|:--|:--|
| **Personalised** | The sample passes every check | Your letters are reused; anything missing comes from the generic font |
| **Partly personalised** | The sample fails a check | Your ink, slant, spacing and any labelled letters |
| **Generic** | No sample | Caveat font with variation; not your handwriting |

A sample passes with at least **4** lines, **20** words, **80** ink shapes, **80** labelled letters, **20** different lowercase letters and large enough writing.

## Run it

```sh
git clone --depth 1 https://github.com/blacfangs/ReverseOCR.git
cd ReverseOCR
python3 -m venv ~/.venvs/reverseocr && . ~/.venvs/reverseocr/bin/activate
pip install -r requirements.txt
python main.py
```

Tests: `python -m pytest tests`

## Use it

1. **Upload** PNG, JPG or PDF pages: even lighting, 200 dpi or better, dark pen. Up to 10 pages per file.
2. **Transcribe** what each numbered line says. This is how letters are identified; there is no automatic recognition.
3. **Write:** enter text, choose Low, Medium or High variation and page settings, press Generate, then download PNG or PDF.

## How generation works

```mermaid
flowchart LR
    S["Sample pages"] --> E["Extract letter images"]
    T["Your transcript"] --> E
    E --> R["Recombine"]
    X["Text to write"] --> R
    F["Caveat fallback"] --> R
    R --> V["Vary each letter"] --> P["PNG or PDF"]
```

Each letter gets its own random elastic warp, rotation, size, thickness and darkness change, plus baseline drift and uneven spacing. This is image processing, not machine learning.

<details>
<summary><b>Optional neural mode (untested)</b></summary>

```sh
pip install -r requirements-neural.txt
```

Tick the box in the app. It downloads [Emuru](https://huggingface.co/blowing-up-groundhogs/emuru) (Pippi et al., arXiv 2503.17074), a pretrained zero-shot styled text-line model. The adapter was written against its published `generate` method but has **never been run with the weights**.

It executes code from that model repository, so review it and check its licence on the model page first. The dependency list may need adjusting.
</details>

## Limitations

- Joined (cursive) letters cannot be cut apart and are skipped. Output letters are not connected.
- No deskew: scan pages straight. Ruled-line removal can nick strokes.
- Printed text on the page is treated as handwriting.
- Neural mode ignores page settings and variation.

## Credits

Caveat font under the SIL Open Font License ([assets/OFL.txt](assets/OFL.txt)). PyMuPDF is AGPL-3.0 or commercial.

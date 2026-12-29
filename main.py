"""Single entry point: python main.py"""
import importlib.util, logging, subprocess, sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
NEEDED = {"streamlit": "streamlit", "cv2": "opencv-python-headless", "numpy": "numpy", "PIL": "pillow", "pymupdf": "pymupdf"}

def check():
    missing = [pkg for mod, pkg in NEEDED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        sys.exit(f"Missing packages: {', '.join(missing)}. Run: pip install -r requirements.txt")
    if not (Path(__file__).parent / "assets" / "Caveat.ttf").is_file():
        sys.exit("assets/Caveat.ttf is missing. Re-extract the ZIP.")

def app():
    import streamlit as st
    from hw.analyze import analyze, load
    from hw.render import LEVELS, PAPERS, render, to_pdf, to_png
    from hw import neural

    st.title("Your handwriting")
    files = st.file_uploader("Handwritten pages (PNG, JPG, PDF)", ["png", "jpg", "jpeg", "pdf"], accept_multiple_files=True)
    profile = {"mode": "generic"}
    if files:
        try:
            pages = [p for f in files for p in load(f.getvalue(), f.name)]
            typed = st.text_area("Transcript: type what each numbered line says, one line each", height=160)
            profile = analyze(pages, typed)
        except ValueError as e:
            st.error(str(e)); st.stop()
        st.image(profile["previews"])
        st.write(profile["stats"], {"slant": round(profile["slant"], 2), "ink RGB": profile["ink"]})
        for p in profile["problems"]:
            st.warning(p)
    st.info({"personal": "Personalised: your own letters. Characters you did not supply use the generic font.",
             "partial": "Partly personalised: your ink, slant, spacing and any labelled letters; the rest is a generic font.",
             "generic": "Generic style: this is NOT your handwriting."}[profile["mode"]])

    text = st.text_area("Text to write", height=200)
    c1, c2, c3 = st.columns(3)
    paper = c1.selectbox("Paper", list(PAPERS))
    level = c2.selectbox("Variation", list(LEVELS), index=1)
    style = c3.selectbox("Background", ["ruled", "plain", "grid"])
    align = c1.selectbox("Alignment", ["Left", "Justify", "Centre", "Right"])
    size = c2.slider("Writing size (mm)", 1.8, 4.5, 2.6)
    margin = c3.slider("Margin (mm)", 8, 35, 20)
    spacing = c1.slider("Line spacing", 2.4, 4.5, 3.0)
    colour = c2.selectbox("Ink", ["From sample", "Black", "Blue"])
    seed = c3.number_input("Seed", 0, 999999, 1)
    use_nn = st.checkbox("Experimental neural model (downloads Emuru; slow on CPU; uses its own layout; runs remote model code)")
    if st.button("Generate", type="primary"):
        try:
            if use_nn:
                if "lines" not in profile:
                    raise RuntimeError("Upload a sample first.")
                out, skipped = neural.generate(text, profile), []
            else:
                ink = {"Black": (25, 25, 30), "Blue": (25, 45, 130)}.get(colour)
                out, skipped = render(text, profile, paper, level, size, margin, spacing, align, ink, style, int(seed))
            st.session_state.out = (out, skipped)
        except (ValueError, RuntimeError) as e:
            st.error(str(e))
    if "out" in st.session_state:
        out, skipped = st.session_state.out
        if skipped:
            st.warning(f"Skipped unsupported characters: {' '.join(skipped)}")
        st.image(out)
        data, name, mime = to_png(out)
        st.download_button("Download PNG", data, name, mime)
        st.download_button("Download PDF", to_pdf(out), "handwriting.pdf", "application/pdf")

if __name__ == "__main__":
    check()
    from streamlit import runtime
    if runtime.exists():
        app()
    else:
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", __file__]))

"""Typeset the derivation slides' equations with LaTeX, as transparent PNGs at one shared type size.

Each equation is a standalone document rendered at 600 dpi; manifest.json records its LaTeX and its
natural size in inches, so build_deck.js can place every equation at the same 18 pt. Edit an equation
here, re-run, then rebuild the deck. Notation follows the arXiv version's Table 3 (arXiv:2611.05278).

    python3 -I talk/build/make_equations.py
"""
import json
import struct
import subprocess
import tempfile
from pathlib import Path

OUT = Path(__file__).resolve().parent / "eq"
DPI = 600
PT = 18
INK = "1F2A24"

EQS = {
    # DiffPCA (ours)
    "dpca_obj": r"\max_{V^{\top}V=I_r}\ \sum_{i,\ell}\bigl\lVert V^{\top}\bigl(z^{\ell}_{i}-\bar z\bigr)\bigr\rVert^{2}",
    "dpca_1": r"\bar h_i=\tfrac{1}{L}\textstyle\sum_{\ell} h^{\ell}_{i,k}",
    "dpca_2": r"R^{\ell}_{i}=h^{\ell}_{i,k}-\bar h_i,\qquad z^{\ell}_{i}=\dfrac{R^{\ell}_{i}}{\max\bigl(\lVert R^{\ell}_{i}\rVert,\,\epsilon\bigr)}",
    "dpca_3": r"Z=\bigl[\,z^{\ell}_{i}\,\bigr]\in\mathbb{R}^{nL\times d},\qquad Z_c=Z-\mathbf{1}\bar z^{\top}",
    "dpca_4": r"A\Sigma V^{\top}=\operatorname{SVD}(Z_c)",
    "dpca_5": r"V_r=\text{first } r \text{ columns of } V\in\mathbb{R}^{d\times r}",
    # why residuals
    "why_1": r"v^{s\to t}_{i}=h^{t}_{i,k}-h^{s}_{i,k}=R^{t}_{i}-R^{s}_{i}",
    "why_2": r"\sum_{s<t}\bigl\lVert U^{\top}v^{s\to t}_{i}\bigr\rVert^{2}=L\sum_{\ell}\bigl\lVert U^{\top}R^{\ell}_{i}\bigr\rVert^{2}",
    # Mean-SVD (Zhao et al.)
    "msvd_obj": r"\min_{a,\,U,\,\Gamma}\ \bigl\lVert W-a\mathbf{1}^{\top}-U\Gamma^{\top}\bigr\rVert_F^{2}\quad\text{s.t.}\quad a\perp\operatorname{span}(U)",
    "msvd_1": r"m_\ell=\tfrac{1}{n}\textstyle\sum_{i} h^{\ell}_{i,k},\qquad W=[\,m_1,\dots,m_L\,]\in\mathbb{R}^{d\times L}",
    "msvd_2": r"a_0=\tfrac{1}{L}W\mathbf{1},\qquad U\Sigma V^{\top}=\operatorname{SVD}\bigl(W-a_0\mathbf{1}^{\top}\bigr)",
    "msvd_3": r"\widehat W=a_0\mathbf{1}^{\top}+U_r\Sigma_r V_r^{\top}",
    "msvd_4": r"a=\bigl(\widehat W^{+}\bigr)^{\top}\mathbf{1},\qquad a\leftarrow \dfrac{a}{a^{\top}a}",
    "msvd_5": r"\widetilde U\widetilde\Sigma\widetilde V^{\top}=\operatorname{SVD}\bigl(\widehat W-a\mathbf{1}^{\top}\bigr)",
    "msvd_6": r"\widetilde U_r=\text{first } r \text{ columns of } \widetilde U\in\mathbb{R}^{d\times r}",
}

TEMPLATE = r"""\documentclass[border=1.5pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{amsmath,mathtools,xcolor}
\definecolor{ink}{HTML}{%s}
\begin{document}
\fontsize{%d}{%d}\selectfont\color{ink}$\displaystyle %s$
\end{document}
"""


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    return struct.unpack(">II", head[16:24])


OUT.mkdir(exist_ok=True)
manifest = {}
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for key, latex in EQS.items():
        (tmp / f"{key}.tex").write_text(TEMPLATE % (INK, PT, int(PT * 1.2), latex), encoding="utf-8")
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{key}.tex"],
                       cwd=tmp, check=True, capture_output=True)
        subprocess.run(["pdftocairo", "-png", "-transp", "-singlefile", "-r", str(DPI),
                        str(tmp / f"{key}.pdf"), str(OUT / key)], check=True)
        w, h = png_size(OUT / f"{key}.png")
        manifest[key] = {"file": f"{key}.png", "latex": latex, "w": round(w / DPI, 4), "h": round(h / DPI, 4)}
        (OUT / f"{key}.tex").write_text(TEMPLATE % (INK, PT, int(PT * 1.2), latex), encoding="utf-8")
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
for k, v in manifest.items():
    print(f"{k:9s} {v['w']:5.2f} x {v['h']:4.2f} in")

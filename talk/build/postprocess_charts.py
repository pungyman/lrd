"""Per-series chart styling that pptxgenjs cannot express, applied to the written .pptx in place.

pptxgenjs sets one dash style and one marker symbol for a whole chart, and writes a missing value
as an empty <c:v/>. The deck needs a dashed DiffPCA line beside a solid Mean-SVD line, different
marker shapes per point group, and gaps where a scatter series has no point. build_deck.js records
what each chart needs in chart_styles.json, keyed by the chart's objectName; this script finds each
chart through the slide that holds it and patches only that chart.

    python3 -I talk/build/postprocess_charts.py deck.pptx talk/build/chart_styles.json
"""
import json
import posixpath
import re
import shutil
import sys
import tempfile
import zipfile

from lxml import etree

NS = {
    "c": "http://schemas.openxmlformats.org/drawingml/2006/chart",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
A = "{%s}" % NS["a"]
CC = "{%s}" % NS["c"]
EMU_PT = 12700

deck, styles_path = sys.argv[1], sys.argv[2]
styles = json.load(open(styles_path, encoding="utf-8"))

zin = zipfile.ZipFile(deck)
parts = {n: zin.read(n) for n in zin.namelist()}
zin.close()

# objectName -> chart part, via each slide's graphicFrame and its relationship
chart_of = {}
for name in parts:
    m = re.fullmatch(r"ppt/slides/(slide\d+)\.xml", name)
    if not m:
        continue
    rels = etree.fromstring(parts[f"ppt/slides/_rels/{m.group(1)}.xml.rels"])
    target = {r.get("Id"): r.get("Target") for r in rels.findall("rel:Relationship", NS)}
    root = etree.fromstring(parts[name])
    for gf in root.iter("{%s}graphicFrame" % NS["p"]):
        nv = gf.find("p:nvGraphicFramePr/p:cNvPr", NS)
        ch = gf.find(".//c:chart", NS)
        if nv is None or ch is None:
            continue
        t = target[ch.get("{%s}id" % NS["r"])]
        # pptxgenjs writes absolute part names ("/ppt/charts/chart2.xml"); others write "../charts/..."
        chart_of[nv.get("name")] = t.lstrip("/") if t.startswith("/") else posixpath.normpath(posixpath.join("ppt/slides", t))


def solid(parent, hexcolor):
    f = etree.SubElement(parent, A + "solidFill")
    etree.SubElement(f, A + "srgbClr", val=hexcolor)


done = set()
for obj, spec in styles.items():
    # a bare list styles the series; a dict may also carry chart-level options
    series_styles = spec["series"] if isinstance(spec, dict) else spec
    part = chart_of.get(obj)
    if part is None:
        sys.exit(f"chart {obj!r} not found on any slide")
    root = etree.fromstring(parts[part])
    # 1. gaps: drop points whose cached value is empty (every chart, harmless where none exist)
    for pt in list(root.iter(CC + "pt")):
        v = pt.find("c:v", NS)
        if v is not None and (v.text is None or v.text.strip() == ""):
            pt.getparent().remove(pt)
    # 2. tick labels at the plot edge rather than where the axes cross (pptxgenjs fixes scatter
    #    charts to "nextTo", which puts them along the zero lines)
    if isinstance(spec, dict) and spec.get("tickLblPos"):
        for t in root.iter(CC + "tickLblPos"):
            t.set("val", spec["tickLblPos"])
    sers = root.findall(".//c:ser", NS)
    if len(sers) != len(series_styles):
        sys.exit(f"{obj}: {len(sers)} series in the chart, {len(series_styles)} styles given")
    for ser, st in zip(sers, series_styles):
        color = st["color"]
        sp = ser.find("c:spPr", NS)
        ln = sp.find("a:ln", NS)
        if ln is not None:
            sp.remove(ln)
        ln = etree.Element(A + "ln")
        if st.get("line", True):
            ln.set("w", str(int(st.get("width", 2.25) * EMU_PT)))
            ln.set("cap", "rnd")
            solid(ln, color)
            etree.SubElement(ln, A + "prstDash", val=st.get("dash", "solid"))
            etree.SubElement(ln, A + "round")
        else:
            etree.SubElement(ln, A + "noFill")
        # a:ln must follow the fill inside spPr
        fill = sp.find("a:solidFill", NS)
        if fill is not None:
            fill.addnext(ln)
        else:
            sp.insert(0, ln)
        # marker
        mk = ser.find("c:marker", NS)
        if mk is not None:
            for child in list(mk):
                mk.remove(child)
            sym = st.get("symbol", "none")
            etree.SubElement(mk, CC + "symbol", val=sym)
            if sym != "none":
                etree.SubElement(mk, CC + "size", val=str(st.get("size", 8)))
                msp = etree.SubElement(mk, CC + "spPr")
                solid(msp, st.get("fill", color))
                mln = etree.SubElement(msp, A + "ln", w=str(int(st.get("edgeWidth", 0.75) * EMU_PT)))
                solid(mln, st.get("edge", "FFFFFF"))
    parts[part] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    done.add(obj)

tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pptx")
tmp.close()
with zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zout:
    for n, b in parts.items():
        zout.writestr(n, b)
shutil.move(tmp.name, deck)
print(f"styled {len(done)} charts")

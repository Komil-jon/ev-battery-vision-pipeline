"""VISAPP 2027, paper 42: A0 portrait poster (840 x 1180 mm, the conference maximum).

Prints poster.html to VISAPP2027_Paper42_Poster.pdf with headless Chrome. Every value is
taken from the paper or recomputed here from data/labels_release and data/detector_convshift.
Fonts: Poppins (headings, labels) and Charter (text), both installed locally.

    python paper/detection/poster/make_poster.py --image-dir ~/EV-battery-detection/data/detector
"""
import argparse, base64, pathlib, random, statistics as st, subprocess, sys
import cv2, numpy as np
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from render_convention_figure import parse

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
REPO = "https://github.com/Komil-jon/ev-battery-vision-pipeline"
INK, MUTED, RULE = "#1c1a19", "#5b5653", "#cfc9c4"
FIELD = "#ff7a1f"                                      # high-voltage cable orange
AGREE, DIVERGE = "#008066", "#e2510c"                  # consensus, flagged
MOD, BUS = "#00c2dc", "#ea0a8c"                        # box outlines on photographs
FIG_B = "chevrolet-bolt_13_jpg.rf.e40a08c1d3f13f3fd8ab5be502a881dd"
FIG_C = "chevrolet-bolt_24_jpg.rf.5bea17fabb6ce68474e3b479863c77bc"
PT = 0.352778                                          # 1 pt in mm; SVG units are mm

# source, module mAP@50 (None: below the 100-instance floor), mAP after the control
ROWS = [("battery_comp", 1.000, 1.000), ("battery_modules", .999, .989),
        ("final_mobilenet", .985, .985), ("edfw3", .982, .973), ("bmw_i3", .967, .950),
        ("gqljq", .941, .667), ("ue_rav4", None, None), ("ybmvt", None, None),
        ("automated", .641, .591), ("mtech", .097, .097)]
FENCE, FENCE_CTRL = .864, .815
PREFIX = {"mtech": ("aug_", "nissan-leaf", "chevrolet-bolt", "tesla_model"),
          "gqljq": ("roboflow_ev-battery-component-detection-gqljq",),
          "edfw3": ("roboflow_ev-battery-components-edfw3",), "battery_comp": ("battery_comp",),
          "final_mobilenet": ("final_mobilenet",), "automated": ("automated-disassembly",),
          "bmw_i3": ("bmw_i3",), "ue_rav4": ("ue_rav4",), "ybmvt": ("ev-battery-sample-ybmvt",),
          "battery_modules": ("battery-modules",)}

def load(root):
    """Module boxes and image counts per source."""
    box, n = {k: [] for k in PREFIX}, {k: [] for k in PREFIX}
    for p in sorted(pathlib.Path(root).rglob("*.txt")):
        k = next((k for k, v in PREFIX.items() if p.name.lower().startswith(v)), None)
        if k: m = [b[1:] for b in parse(p) if b[0] == 0]; n[k].append(m); box[k] += m
    return box, n

side = lambda b: (b[2] * b[3]) ** .5
def index(box, n): return {k: len(box[k]) / len(n[k]) / st.median(map(side, box[k])) for k in box}
def upper_fence(v):
    m = st.median(v); return m + 3 * 1.4826 * st.median(abs(x - m) for x in v)

def t(x, y, s, size=26, fill=INK, w=500, a="start", extra=""):
    return (f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size*PT:.2f}" fill="{fill}" '
            f'font-weight="{w}" text-anchor="{a}" {extra}>{s}</text>')
def bar(x, y, w, h, fill): return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h}" fill="{fill}"/>'
def line(x1, y1, x2, y2, c=RULE, w=.35, extra=""): return f'<path d="M{x1:.2f},{y1:.2f}L{x2:.2f},{y2:.2f}" stroke="{c}" stroke-width="{w}" {extra}/>'
def svg(w, h, body, label): return f'<svg viewBox="0 0 {w} {h}" style="width:{w}mm;height:{h}mm" role="img" aria-label="{label}">{body}</svg>'
DASH = 'stroke-dasharray="3.4 2.4"'

# ---- artwork: the real module boxes of every source ---------------------------------
def panels(images, W=776, count=15):
    n, gap = len(ROWS), 8; S = (W - gap * (n - 1)) / n; b = ""
    rnd = random.Random(42)
    for i, (k, a, _) in enumerate(ROWS):
        x0 = i * (S + gap); hot = k == "mtech"
        pick = [q for m in rnd.sample(images[k], count) for q in m]
        b += f'<rect x="{x0:.2f}" y=".5" width="{S:.2f}" height="{S:.2f}" fill="{INK if hot else "#ff8f42"}"/>'
        d = ""
        for x, y, w, h in pick:
            xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, 1), min(y + h, 1)
            d += f"M{x0+xa*S:.2f},{.5+ya*S:.2f}H{x0+xb*S:.2f}V{.5+yb*S:.2f}H{x0+xa*S:.2f}z"
        b += f'<path d="{d}" fill="{FIELD if hot else INK}" fill-opacity="{.10 if hot else .035}" stroke="{FIELD if hot else INK}" stroke-width=".38"/>'
        b += t(x0, S + 10, k, 21, INK, 500, extra='letter-spacing="-.12"')
        b += t(x0, S + 24, f"{a:.3f}" if a is not None else "not scored", 40 if a is not None else 25, INK, 600, extra='letter-spacing="-.4"' if a is not None else "")
    return svg(W, round(S + 26, 1), b, "Module labels of fifteen images from each source")

def photo(key, imgs, rot=False, crop=(0, 1)):
    im = cv2.imread(str(imgs[key]))
    if rot: im = cv2.rotate(im, cv2.ROTATE_180)
    H, W = im.shape[:2]; y0, y1 = crop
    im = im[int(y0 * H):int(y1 * H)]
    big = cv2.resize(im, None, fx=3, fy=3, interpolation=cv2.INTER_LANCZOS4)   # smooth, no new detail
    uri = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", big, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]).decode()
    lab = next(p for s in ("train", "val", "test") if (p := ROOT / "data/labels_release/detector" / s / f"{key}.txt").exists())
    b = parse(lab)
    if rot: b = [(c, 1 - x - w, 1 - y - h, w, h) for c, x, y, w, h in b]
    S, V = 100, (y1 - y0) * 100
    r = "".join(f'<rect x="{x*S:.2f}" y="{(y-y0)*S:.2f}" width="{w*S:.2f}" height="{h*S:.2f}" fill="none" '
                f'stroke="{MOD if c == 0 else BUS}" stroke-width=".5"/>' for c, x, y, w, h in b)
    return f'<svg class="ph" viewBox="0 0 {S} {V:g}"><image href="{uri}" width="{S}" height="{V:g}"/>{r}</svg>', sum(c == 0 for c, *_ in b)

def schematic(W=172, H=92):
    b = f'<rect x=".6" y="17" width="{W-1.2}" height="58" fill="#efebe8" stroke="{INK}" stroke-width=".8"/>'
    mw, mh, gx, gy, x0, y0 = 46, 21, 9, 6, 8, 22
    for r in range(2):
        for c in range(3):
            x, y = x0 + c * (mw + gx), y0 + r * (mh + gy)
            b += f'<rect x="{x}" y="{y}" width="{mw}" height="{mh}" fill="#fff" stroke="{MOD}" stroke-width="1.3"/>'
            b += "".join(bar(x + 3.4 + i * 5, y + 7.5, 3.7, mh - 10.5, "#a39c97") for i in range(8))
        for c in range(2):
            b += f'<rect x="{x0+c*(mw+gx)+mw-5}" y="{y0+r*(mh+gy)+1.8}" width="{gx+10}" height="3.6" fill="{FIELD}" stroke="{BUS}" stroke-width=".9"/>'
    b += line(26, 10, 26, 22, INK, .6) + line(66, 10, 60, 23.6, INK, .6) + line(146, 10, 141, 32, INK, .6)
    b += t(26, 8, "module", 26, INK, 600, "middle") + t(70, 8, "busbar", 26, INK, 600, "middle") + t(148, 8, "cell", 26, INK, 600, "middle")
    return svg(W, H, b + t(W / 2, 87, "battery pack", 26, INK, 600, "middle"), "Battery pack: cells form modules, busbars connect modules")

def sizes(box, W=182, H=136):
    """Distribution of module box size, divergent source against all others (real labels)."""
    edges = np.linspace(0, .8, 33); base = 114; b = ""
    a = np.histogram([side(x) for x in box["mtech"]], edges)[0] / len(box["mtech"])
    oth = [side(x) for k in box if k != "mtech" for x in box[k]]; o = np.histogram(oth, edges)[0] / len(oth)
    top = max(a.max(), o.max()); X = lambda v: v / .8 * W; Y = lambda v: base - v / top * 102
    for h, c, op in ((o, AGREE, .85), (a, DIVERGE, .85)):
        d = f"M0,{base}" + "".join(f"L{X(edges[i]):.2f},{Y(v):.2f}L{X(edges[i+1]):.2f},{Y(v):.2f}" for i, v in enumerate(h)) + f"L{W},{base}"
        b += f'<path d="{d}" fill="{c}" fill-opacity=".16" stroke="{c}" stroke-width="1.1"/>'
    b += line(0, base, W, base, INK, .5)
    for v in (0, .2, .4, .6): b += t(X(v), base + 9, f"{v:g}", 24, MUTED, 400, "start" if v == 0 else "middle")
    b += t(0, base + 19.5, "box side as a fraction of the image", 24, MUTED, 400)
    b += t(62, 20, "mtech", 28, DIVERGE, 600) + t(62, 30, "median 0.14", 24, INK, 400) + t(106, 62, "other sources", 28, AGREE, 600) + t(106, 72, "median 0.23", 24, INK, 400)
    return svg(W, H, b, "Module box size by source")

def twin(g, gf, W=590):
    H, top, pitch, bh = 143, 16, 10.6, 6.4
    x1, w1, x2, w2 = 88, 208, 368, 182
    X1, X2 = (lambda v: x1 + v * w1), (lambda v: x2 + v / 42 * w2)
    bottom = top + pitch * len(ROWS); b = ""
    for i in range(len(ROWS) + 1): b += line(0, top + i * pitch, W, top + i * pitch, RULE, .3)
    for i, (k, a, _) in enumerate(ROWS):
        y = top + i * pitch + (pitch - bh) / 2; ty = y + bh - .1
        h1, h2 = a is not None and a < FENCE, g[k] > gf
        b += t(0, ty, k, 25, INK, 600 if h1 else 400)
        b += t(x1 + 1, ty, "fewer than 100 modules, not scored", 24, MUTED, 400) if a is None else bar(x1, y, a * w1, bh, DIVERGE if h1 else AGREE) + t(X1(a) + 3, ty, f"{a:.3f}", 25, INK, 600 if h1 else 400)
        b += bar(x2, y, g[k] / 42 * w2, bh, DIVERGE if h2 else AGREE) + t(X2(g[k]) + 3, ty, f"{g[k]:.1f}", 25, INK, 600 if h2 else 400)
    for x, lab in ((X1(FENCE), f"threshold {FENCE:.2f}"), (X2(gf), f"threshold {gf:.0f}")):
        b += line(x, top - 5, x, bottom, INK, .9, DASH) + t(x, top - 8, lab, 25, INK, 600, "middle")
    b += t(x1, bottom + 12, "module accuracy, mAP@50 (1 is perfect)", 24, MUTED, 400)
    b += t(x2, bottom + 12, "boxes per image &#247; median box side", 24, MUTED, 400)
    return svg(W, H, b, "Both screens, per source")

def regrid(W=176):
    """What the control does to one label: a box becomes a 3 x 2 grid of inset boxes."""
    def pack(x, y, w, h, split):
        b = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#efebe8"/>'
        for r in range(2):
            for c in range(2):
                bx, by, bw, bh = x + 5 + c * (w / 2 - 2.5), y + 5 + r * (h / 2 - 2.5), w / 2 - 7.5, h / 2 - 7.5
                if not split: b += f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#fff" stroke="{AGREE}" stroke-width="1.2"/>'
                else:
                    b += f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" fill="#fff"/>'
                    b += "".join(f'<rect x="{bx+i*bw/3+1.3:.2f}" y="{by+j*bh/2+1.3:.2f}" width="{bw/3-2.6:.2f}" height="{bh/2-2.6:.2f}" fill="none" stroke="{DIVERGE}" stroke-width=".9"/>' for i in range(3) for j in range(2))
        return b
    b = pack(0, 0, 76, 60, False) + pack(100, 0, 76, 60, True)
    b += line(81, 30, 94, 30, INK, 1) + f'<path d="M91,26.5L95.5,30L91,33.5" fill="none" stroke="{INK}" stroke-width="1"/>'
    b += t(0, 71, "original labels", 24, INK, 600) + t(0, 81.5, "index 11", 24, MUTED, 400)
    return svg(W, 84, b + t(100, 71, "after relabelling", 24, INK, 600) + t(100, 81.5, "index 186", 24, MUTED, 400), "The relabelling used in the control")

def control(W=386, H=90):
    top, h, xa, xb = 4, 72, 74, 236; Y = lambda v: top + (1 - v) * h; b = ""
    for x, l in ((xa, "original"), (xb, "after relabelling")): b += line(x, top - 2, x, top + h + 2, RULE, .5) + t(x, top + h + 11.5, l, 24, MUTED, 400, "middle")
    b += line(xa, Y(FENCE), xb + 6, Y(FENCE_CTRL), INK, .9, DASH)
    for hot in (False, True):
        for k, a, c in ROWS:
            if a is None or (k == "gqljq") != hot: continue
            lw, r = (2.6, 3.5) if hot else (1, 1.9); c0, c1 = (AGREE if a >= FENCE else DIVERGE), (AGREE if c >= FENCE_CTRL else DIVERGE)
            b += line(xa, Y(a), xb, Y(c), c1, lw)
            for x, v, f in ((xa, a, c0), (xb, c, c1)): b += f'<circle cx="{x}" cy="{Y(v):.2f}" r="{r}" fill="{f}" stroke="#fff" stroke-width=".8"/>'
    b += t(xa - 7, Y(.941) + 3.2, "gqljq 0.941", 26, INK, 600, "end") + t(xb + 8, Y(.667) + 1, "gqljq 0.667", 26, INK, 600)
    b += t(xb + 8, Y(.985) + 3, "five others, change under 0.02", 24, MUTED, 400) + t(xb + 8, Y(FENCE_CTRL) + 2, "threshold", 24, INK, 600)
    b += t(xb + 8, Y(.591) + 7, "automated", 24, MUTED, 400) + t(xb + 8, Y(.097) + 3, "mtech", 24, MUTED, 400)
    return svg(W, H, b, "Control: accuracy before and after relabelling")

def pair(rows, W=184, H=47, vmax=1.0, sd=None):
    """Two labelled bars: name above, value at the tip."""
    b = ""
    for i, (l, v, c) in enumerate(rows):
        y = i * 24; w = v / vmax * (W - (78 if sd else 42))
        b += t(0, y + 7.5, l, 24, INK, 400) + bar(0, y + 10.5, w, 8.4, c)
        b += t(w + 4, y + 18.6, f"{v:.3f}" + (f'<tspan font-size="{24*PT:.2f}" font-weight="400" fill="{MUTED}" dx="2">&#177; {sd[i]:.3f}</tspan>' if sd else ""), 32, INK, 600)
    return svg(W, H, b, "; ".join(f"{l} {v:.3f}" for l, v, _ in rows))

def qr(url, mm):
    p = cv2.QRCodeEncoder_Params(); p.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    m = cv2.QRCodeEncoder_create(p).encode(url); m = m[np.ix_((m < 128).any(1), (m < 128).any(0))]; n = m.shape[0]
    return f'<svg viewBox="-3 -3 {n+6} {n+6}" style="width:{mm}mm;height:{mm}mm;background:#fff" shape-rendering="crispEdges"><path fill="{INK}" d="' + "".join(f"M{x},{y}h1v1h-1z" for y in range(n) for x in range(n) if m[y, x] < 128) + '"/></svg>'

CSS = f"""
@page {{ size: 840mm 1180mm; margin: 0 }}
* {{ box-sizing: border-box; margin: 0; padding: 0 }}
html, body {{ width: 840mm; height: 1180mm; background: #fff; -webkit-print-color-adjust: exact; print-color-adjust: exact }}
body {{ font: 400 31pt/1.34 Charter, Georgia, serif; color: {INK}; display: flex; flex-direction: column; overflow: hidden }}
svg {{ display: block }} svg text, h1, h2, h3, .by, .venue, .say, .cap, .tag, .fact b, .mail {{ font-family: Poppins, "Helvetica Neue", Arial, sans-serif }}
svg text {{ font-variant-numeric: tabular-nums }}
.pad {{ padding-left: 32mm; padding-right: 32mm }}
header {{ padding-top: 23mm; padding-bottom: 11mm; display: grid; grid-template-columns: 1fr 172mm; column-gap: 24mm; align-items: start }}
h1 {{ font-size: 55pt; line-height: 1.17; font-weight: 600; letter-spacing: -.022em; text-wrap: balance }}
.by {{ font-size: 34pt; font-weight: 500; margin-top: 4.5mm }} sup {{ font-size: .6em; line-height: 0 }}
.aff {{ font-size: 27pt; color: {MUTED}; margin-top: 1.5mm; grid-column: 1 / -1 }}
.logo img {{ width: 172mm; display: block }} .venue {{ font-size: 29pt; font-weight: 500; margin-top: 8mm; text-align: right; line-height: 1.3 }}
.field {{ background: {FIELD}; padding-top: 13mm; padding-bottom: 12mm }}
.say {{ font-size: 124pt; line-height: 1.08; font-weight: 600; letter-spacing: -.035em; margin-bottom: 12mm; white-space: nowrap }}
.lead {{ display: block; font-size: 66pt; line-height: 1.15; font-weight: 500; letter-spacing: -.025em; margin-bottom: 4mm }}
.boxed {{ position: relative; display: inline-block; padding: 0 5mm; margin: 0 1mm; line-height: 1.08; box-shadow: inset 0 0 0 1.3mm {INK} }}
.boxed i {{ position: absolute; width: 4.4mm; height: 4.4mm; background: #fff; border: 1mm solid {INK} }}
.boxed i:nth-of-type(1) {{ left: -1.6mm; top: -1.6mm }} .boxed i:nth-of-type(2) {{ right: -1.6mm; top: -1.6mm }}
.boxed i:nth-of-type(3) {{ left: -1.6mm; bottom: -1.6mm }} .boxed i:nth-of-type(4) {{ right: -1.6mm; bottom: -1.6mm }}
.cap {{ font-size: 25pt; line-height: 1.4; font-weight: 500; margin-top: 4mm }}
main {{ flex: 1; display: flex; flex-direction: column; justify-content: space-between; padding-top: 12mm; padding-bottom: 11mm }}
section {{ display: grid; grid-template-columns: 172mm 590mm; column-gap: 14mm; border-top: .9mm solid {INK}; padding-top: 5mm }}
h2 {{ font-size: 41pt; line-height: 1.14; font-weight: 600; letter-spacing: -.02em; margin-bottom: 4mm }}
section > div:first-child p + p {{ margin-top: 3.5mm }} strong {{ font-weight: 700 }}
.photos {{ display: grid; grid-template-columns: 190mm 190mm 182mm; column-gap: 14mm; font-size: 28pt; line-height: 1.3 }}
section > div:first-child svg {{ margin-top: 6mm }} .ph {{ width: 100% }}
h3 {{ font-size: 31pt; line-height: 1.25; font-weight: 600; letter-spacing: -.01em; margin: 3mm 0 .5mm }}
.key {{ display: inline-block; width: 10mm; height: 6.4mm; border: 1.2mm solid; vertical-align: -.4mm; margin-right: 2.5mm }}
.facts {{ display: grid; grid-template-columns: repeat(4, 1fr); column-gap: 14mm }} .fact {{ font-size: 27pt; line-height: 1.3 }}
.fact b {{ display: block; font-size: 44pt; line-height: 1.1; font-weight: 600; letter-spacing: -.02em; margin-bottom: 1.5mm }}
.ctl {{ display: grid; grid-template-columns: 176mm 386mm; column-gap: 28mm }}
.three {{ display: grid; grid-template-columns: repeat(3, 1fr); column-gap: 19mm }} .three h3 {{ font-size: 29pt; margin: 0 0 2mm; white-space: nowrap }} .three p {{ font-size: 26pt; line-height: 1.3; margin-top: 2.5mm; color: {MUTED} }}
footer {{ background: {INK}; color: #fff; padding-top: 11mm; padding-bottom: 11mm; display: grid; grid-template-columns: 1fr 1fr 186mm; column-gap: 24mm }}
footer h3 {{ margin: 0 0 2.5mm; color: {FIELD} }} footer li, footer p {{ font-size: 28pt; line-height: 1.33 }} ol, ul {{ padding-left: 10mm }}
.qr {{ display: grid; grid-template-columns: 62mm 1fr; column-gap: 8mm; align-items: center }} .mail {{ font-size: 24pt; font-weight: 500; line-height: 1.4 }}
.fine {{ grid-column: 1 / -1; font-size: 24pt !important; color: #cdc6c1; margin-top: 5mm; padding-top: 3.5mm; border-top: .3mm solid #5b5653 }}
"""

def build(imgs):
    box, n = load(ROOT / "data/labels_release/detector"); g = index(box, n); gf = upper_fence(list(g.values()))
    assert round(g["mtech"], 1) == 40.7 and round(gf) == 29 and round(index(*load(ROOT / "data/detector_convshift"))["gqljq"]) == 186
    pb, nb = photo(FIG_B, imgs); pc, nc = photo(FIG_C, imgs, rot=True)
    logo = "data:image/svg+xml;base64," + base64.b64encode((HERE / "uob_logo.svg").read_bytes()).decode()
    handles = "<i></i>" * 4
    return f"""<!doctype html><html lang="en-GB"><head><meta charset="utf-8"><title>VISAPP 2027 paper 42 poster</title><style>{CSS}</style></head><body>
<header class="pad"><div><h1>Screening Multi-Source Corpora for Annotation Divergence: A Cross-Facility Benchmark for EV Battery Component Detection</h1>
<p class="by">Komiljon Kosimov<sup>1</sup> and Shiv Ashutosh Katiyar<sup>2</sup></p></div>
<div class="logo"><img src="{logo}" alt="University of Birmingham"><p class="venue">VISAPP 2027, paper 42</p></div>
<p class="aff"><sup>1</sup>Department of Electronic, Electrical and Systems Engineering, <sup>2</sup>Department of Mechanical Engineering, University of Birmingham, United Kingdom</p></header>

<div class="field pad"><p class="say"><span class="lead">One detector scores 1.00 on one dataset and 0.10 on another.</span>They disagree on what a <span class="boxed">module{handles}</span> is.</p>
{panels(n)}
<p class="cap">Every module label in 15 images drawn at random from each public dataset, above the accuracy of the same detector on it.</p></div>

<main class="pad">
<section><div><h2>One label, two meanings</h2><p>A robot dismantles a battery pack by unbolting the busbars and lifting out the modules, so a detector has to locate both.</p><p>Each public dataset has its own labelling rules. Most of them label whole modules.</p>{schematic()}</div>
<div class="photos"><figure>{pb}<h3>Whole modules labelled</h3><i class="key" style="border-color:{MOD}"></i>{nb} module boxes, one per module<br><i class="key" style="border-color:{BUS}"></i>busbars have a class of their own</figure>
<figure>{pc}<h3>Small parts labelled as modules</h3><i class="key" style="border-color:{MOD}"></i>{nc} module boxes, several on busbars<br>the busbar class is not used here</figure>
<div>{sizes(box)}<h3>The boxes are also smaller</h3>In mtech, 77% of the module boxes are below 0.2 of the image side, against 41% in the other sources.</div></div></section>

<section><div><h2>The benchmark</h2></div><div class="facts">
<div class="fact"><b>13</b>public sources, ten named vehicle models</div>
<div class="fact"><b>4,440</b>candidate images hashed; 15 near-duplicates removed</div>
<div class="fact"><b>19,522</b>annotations audited, polygons converted to boxes</div>
<div class="fact"><b>225</b>images held out for testing, with 780 instances</div></div></section>

<section><div><h2>Two independent screens</h2><p><strong>Model-based.</strong> One detector is trained on all sources and scored on each. It flags mtech and a milder case, automated.</p><p><strong>Label files only.</strong> Many small boxes give a high index. It flags mtech, without images or training.</p></div>{twin(g, gf)}</section>

<section><div><h2>Positive control</h2><p>Every module box of one consensus source, gqljq, was split into six. The source is then flagged. No other verdict changes.</p></div><div class="ctl">{regrid()}{control()}</div></section>

<section><div><h2>Consequences</h2><p>Undetected divergence affects training, validation and the choice of architecture. Values are mAP@50.</p></div><div class="three">
<div><h3>One source does not transfer</h3>{pair([("tested on its own source", .818, INK), ("tested on the benchmark", .277, DIVERGE)])}<p>YOLOv8n, trained on mtech alone.</p></div>
<div><h3>Divergent validation costs 34%</h3>{pair([("final checkpoint", .696, INK), ("checkpoint selected on mtech", .461, DIVERGE)], sd=[.003, .018])}<p>YOLO11n, three seeds, all sources.</p></div>
<div><h3>Pretraining softens the drop</h3>{pair([("RF-DETR, self-supervised", .337, INK), ("YOLO11n", .097, DIVERGE)])}<p>RF-DETR is lower on the six consensus sources, 0.955 against 0.979.</p></div></div></section>
</main>

<footer class="pad"><div><h3>Recommendations</h3><ol><li>Agree class definitions before annotation begins.</li><li>Screen the label files of every source first.</li><li>Report test and validation accuracy per source.</li></ol></div>
<div><h3>Limitations</h3><ul><li>Screens run on corpus images, so only the ordering of sources is interpreted.</li><li>Divergent sources must be a minority.</li><li>RF-DETR was trained once, YOLO11n three times.</li></ul></div>
<div class="qr">{qr(REPO, 62)}<p class="mail">Code, labels<br>and paper source</p></div>
<p class="fine">Contact: kxk445@student.bham.ac.uk. Threshold: three scaled median absolute deviations from the median. The authors thank the RESCu-M2 research hub at the University of Birmingham, and Prof. Samia Nefti-Meziani for her leadership of it, for supporting this work. Photographs: EV Battery Pack dataset, mtech-project, Roboflow Universe, CC BY 4.0. Both are from mtech; the right one is rotated by 180&#176;.</p></footer>
</body></html>"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--image-dir", required=True); a = ap.parse_args()
    imgs = {p.stem: p for p in pathlib.Path(a.image_dir).expanduser().rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    html, pdf = HERE / "poster.html", HERE / "VISAPP2027_Paper42_Poster.pdf"
    html.write_text(build(imgs), encoding="utf-8")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=110)
    import pikepdf
    with pikepdf.open(pdf, allow_overwriting_input=True) as d:
        for k in list(d.docinfo.keys()): del d.docinfo[k]
        d.docinfo["/Title"] = "Screening Multi-Source Corpora for Annotation Divergence (VISAPP 2027, paper 42, poster)"
        d.docinfo["/Author"] = "Komiljon Kosimov, Shiv Ashutosh Katiyar"
        pages = len(d.pages); d.save(pdf)
    print(pdf, f"{pdf.stat().st_size/1e6:.1f} MB, {pages} page(s)")

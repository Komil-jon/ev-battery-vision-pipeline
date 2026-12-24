"""Camera-ready figures for VISAPP 2027 paper 42 (addresses reviewer comments).

fig_intro.pdf     : (a) schematic of cell -> module -> pack with busbars,
                    (b)(c) two real frames of the same Chevrolet Bolt pack from the
                    flagged source, annotated at sub-component and at pack-module level.
                    Thin outlines; busbars in magenta, never yellow (R1).
fig_pipeline.pdf  : the two screening procedures with every component named in the text.

    python paper/detection/make_camera_figures.py --image-dir ~/EV-battery-detection/data/detector
"""
import argparse, pathlib, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from render_convention_figure import parse, LAB

plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "pdf.fonttype": 42})
OUT = pathlib.Path(__file__).parent / "figures"
MOD, BUS = "#00b8d9", "#e6007e"          # module cyan, busbar magenta
DIV = "chevrolet-bolt_24_jpg.rf.5bea17fabb6ce68474e3b479863c77bc"
CON = "chevrolet-bolt_13_jpg.rf.e40a08c1d3f13f3fd8ab5be502a881dd"

def schematic(ax):
    ax.set_xlim(0, 10); ax.set_ylim(-0.5, 6.6); ax.axis("off"); ax.set_aspect("equal")
    # pack tray
    ax.add_patch(FancyBboxPatch((0.2, 0.25), 9.6, 4.85, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc="#eeeeee", ec="#555555", lw=0.9))
    ax.text(5.0, 0.0, "pack (tray holding modules)", fontsize=8, fontweight="bold", ha="center", va="top")
    mods = [(0.7 + i * 3.05, 2.85) for i in range(3)] + [(0.7 + i * 3.05, 0.55) for i in range(3)]
    for k, (x, y) in enumerate(mods):
        ax.add_patch(mp.Rectangle((x, y), 2.6, 1.85, fc="#d9d9d9", ec=MOD, lw=1.4))
        for j in range(8):                                    # cells inside a module
            ax.add_patch(mp.Rectangle((x + 0.14 + j * 0.3, y + 0.32), 0.24, 1.2,
                                      fc="#9e9e9e", ec="#6d6d6d", lw=0.3))
        ax.add_patch(mp.Rectangle((x + 0.08, y + 1.6), 0.28, 0.16, fc="#c0392b", lw=0))
        ax.add_patch(mp.Rectangle((x + 2.24, y + 1.6), 0.28, 0.16, fc="#2c3e50", lw=0))
    for i in range(2):                                        # busbars between modules
        for y in (2.85, 0.55):
            x = 0.7 + i * 3.05 + 2.24
            ax.add_patch(mp.Rectangle((x, y + 1.58), 1.05, 0.2, fc="#d4a017", ec=BUS, lw=1.1))
    # call-outs
    ax.annotate("module", xy=(3.75 + 1.3, 4.7), xytext=(5.0, 6.1), ha="center", color=MOD,
                fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=MOD, lw=0.8))
    ax.annotate("busbar", xy=(3.4, 4.53), xytext=(1.8, 6.1), ha="center", color=BUS,
                fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=BUS, lw=0.8))
    ax.annotate("cell", xy=(8.0, 3.8), xytext=(8.6, 6.1), ha="center", color="#333333",
                fontsize=8, fontweight="bold", arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8))
    ax.set_title("(a) Battery pack structure", fontsize=8)

def frame(ax, key, title, imgs, rot180=False):
    img = Image.open(imgs[key]).convert("RGB"); W, H = img.size
    if rot180: img = img.rotate(180)
    ax.imshow(img, interpolation="none")   # embed native pixels, no resampling
    boxes = parse(next((LAB / s / f"{key}.txt") for s in ("train", "val", "test")
                       if (LAB / s / f"{key}.txt").exists()))
    if rot180: boxes = [(c, 1 - x - w, 1 - y - h, w, h) for c, x, y, w, h in boxes]
    for c, x, y, w, h in boxes:
        ax.add_patch(mp.Rectangle((x * W, y * H), w * W, h * H, fill=False,
                                  edgecolor=MOD if c == 0 else BUS, lw=0.75))
    m = [b for b in boxes if b[0] == 0]
    ax.set_title(f"{title}\n{len(m)} module boxes, median scale "
                 f"{st.median([(b[3]*b[4])**0.5 for b in m]):.2f}", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])

def fig_intro(imgs):
    fig = plt.figure(figsize=(7.0, 2.12))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1], wspace=0.06)
    schematic(fig.add_subplot(gs[0]))
    frame(fig.add_subplot(gs[1]), CON, "(b) Pack-level convention", imgs)
    frame(fig.add_subplot(gs[2]), DIV, "(c) Sub-component convention", imgs, rot180=True)
    h = [mp.Patch(fc="none", ec=MOD, lw=1.2, label="module"),
         mp.Patch(fc="none", ec=BUS, lw=1.2, label="busbar")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.66, -0.02), fontsize=7)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.85, bottom=0.11)
    fig.savefig(OUT / "fig_intro.pdf", dpi=600); plt.close(fig)

def box(ax, x, y, w, h, text, fc, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec="#444444", lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6,
            fontweight="bold" if bold else "normal", linespacing=1.15)

def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#444444"))

def fig_pipeline():
    fig, ax = plt.subplots(figsize=(3.4, 2.95)); ax.set_xlim(-0.1, 10.1); ax.set_ylim(-0.25, 9.4); ax.axis("off")
    G, B, Y, R = "#e8f1fb", "#eef7ea", "#fdf3e1", "#fbe5e5"
    box(ax, 0.6, 8.05, 8.8, 1.1, "1. Corpus: public sources, labels harmonised\nto module and busbar, deduplicated", G, True)
    arrow(ax, (3.0, 8.1), (3.0, 7.35)); arrow(ax, (7.0, 8.1), (7.0, 7.35))
    ax.text(1.6, 7.62, "model-based", ha="center", fontsize=6.3, style="italic")
    ax.text(8.4, 7.62, "training-free", ha="center", fontsize=6.3, style="italic")
    box(ax, 0.2, 6.15, 4.6, 1.2, "2. Train one detector\non the merged corpus", B)
    box(ax, 5.2, 6.15, 4.6, 1.2, "2. Read label files only\n(no images, no model)", Y)
    arrow(ax, (2.5, 6.15), (2.5, 5.4)); arrow(ax, (7.5, 6.15), (7.5, 5.4))
    box(ax, 0.2, 4.0, 4.6, 1.4, "3. Per-source score\n$a_i$ = module mAP@50\non source $S_i$", B)
    box(ax, 5.2, 4.0, 4.6, 1.4, "3. Per-source score\n$g_i = n_i / s_i$\n(granularity index)", Y)
    arrow(ax, (2.5, 4.0), (2.5, 3.25)); arrow(ax, (7.5, 4.0), (7.5, 3.25))
    box(ax, 0.2, 1.85, 4.6, 1.4, "4. Robust lower fence\n$a_i < \\mathrm{med} - 3c\\,\\mathrm{MAD}$", B)
    box(ax, 5.2, 1.85, 4.6, 1.4, "4. Robust upper fence\n$g_i > \\mathrm{med} + 3c\\,\\mathrm{MAD}$", Y)
    arrow(ax, (2.5, 1.85), (4.2, 1.2)); arrow(ax, (7.5, 1.85), (5.8, 1.2))
    box(ax, 0.6, 0.0, 8.8, 1.25, "5. Flagged source: reported separately,\nexcluded from validation", R, True)
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(OUT / "fig_pipeline.pdf"); plt.close(fig)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--image-dir", required=True); a = ap.parse_args()
    imgs = {p.stem: p for p in pathlib.Path(a.image_dir).expanduser().rglob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    fig_intro(imgs); fig_pipeline(); print("written fig_intro.pdf, fig_pipeline.pdf")

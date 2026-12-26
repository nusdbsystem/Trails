"""Draws docs/architecture.png, the system diagram of the README:

    python docs/architecture.py docs/architecture.png [folder with the Fira Sans and Fira Mono fonts]

Without the fonts (https://github.com/google/fonts, ofl/firasans and ofl/firamono) the default font is used.
One unit of the drawing is a tenth of an inch. Every text is checked against the right edge of its box."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["mathtext.fontset"] = "stix"
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

W, H, DPI = 110, 87, 200
INK, NAVY, TEAL = "#14213D", "#1E3A6E", "#0B8A8A"
BLUE = dict(edge="#7BA7E0", fill="#EEF4FC", title="#2456A6", card="#C5D8F2", tint="#DCE8F9")
ORANGE = dict(edge="#E7A965", fill="#FEF7EE", title="#B4580F", card="#EFCFA6", tint="#FBE6CC")
PURPLE = dict(edge="#A893E0", fill="#F5F2FC", title="#5A3EA6", card="#D3C8F0", tint="#E6DFF8")
GREEN = dict(edge="#86C79B", fill="#EAF6ED", title="#1F7A45", card="#86C79B", tint="#D3EDDA")
GREY = dict(edge="#C3CFE2", fill="#F6F8FC", title=INK, card="#C3CFE2", tint="#E6ECF5")
DOT = {"Rust": "#DEA584", "pgrx": "#E0763C", "Python": "#3572A5", "PyTorch": "#EE4C2C", "Sanic": "#FF0D68",
       "PostgreSQL 14": "#336791", "CPU": "#64748B", "GPU": "#76B900", "psql or any PostgreSQL client": "#336791"}

FONT_DIR = sys.argv[2] if len(sys.argv) > 2 else ""


def font(name, fallback_weight, family="DejaVu Sans"):
    path = os.path.join(FONT_DIR, name)
    if FONT_DIR and os.path.exists(path):
        return FontProperties(fname=path)
    return FontProperties(family=family, weight=fallback_weight)


FONTS = {"regular": font("FiraSans-Regular.ttf", "normal"), "medium": font("FiraSans-Medium.ttf", "normal"),
         "semibold": font("FiraSans-SemiBold.ttf", "bold"), "bold": font("FiraSans-Bold.ttf", "bold"),
         "mono": font("FiraMono-Regular.ttf", "normal", "DejaVu Sans Mono"),
         "monobold": font("FiraMono-Medium.ttf", "bold", "DejaVu Sans Mono")}

fig = plt.figure(figsize=(W / 10, H / 10), dpi=DPI)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
checks = []  # (text, right edge it must not pass)


def extent(t):
    b = t.get_window_extent(fig.canvas.get_renderer())
    return b.x0 / DPI * 10, b.x1 / DPI * 10


def width(t) -> float:
    x0, x1 = extent(t)
    return x1 - x0


def write(x, y, s, size=11, style="regular", color=INK, ha="left", va="center", limit=None, z=6, spacing=1.28):
    t = ax.text(x, y, s, color=color, ha=ha, va=va, zorder=z, linespacing=spacing)
    t.set_fontproperties(FONTS[style]); t.set_fontsize(size)
    if limit is not None:
        checks.append((t, limit))
    return t


def rounded(x, y, w, h, face, edge, lw=1.4, r=1.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=face, ec=edge, lw=lw,
                                zorder=z))


def panel(x, y, w, h, look):
    rounded(x, y, w, h, look["fill"], look["edge"], lw=2.0, r=2.0, z=1)


def tag(x, y, label, anchor="left"):
    """A small label for what a part is built with or runs on, with a coloured dot. Returns its other end."""
    t = write(0, y, label, size=9.6, style="medium", z=7)
    w = width(t) + 3.1
    left = x if anchor == "left" else x - w
    rounded(left, y - 1.15, w, 2.3, "white", "#C3CFE2", lw=1.0, r=1.1, z=6)
    ax.add_patch(plt.Circle((left + 1.15, y), 0.5, fc=DOT[label], ec="none", zorder=7))
    t.set_position((left + 2.2, y - 0.03))
    return left + w if anchor == "left" else left


def tags(x, y, labels, anchor="left"):
    for label in (labels if anchor == "left" else reversed(labels)):
        x = tag(x, y, label, anchor) + (0.7 if anchor == "left" else -0.7)


def wire(x, y, s, ha="center", limit=None):
    """How two parts talk to each other, at the arrow between them."""
    t = write(x, y, s, size=9.2, style="mono", ha=ha, z=7, limit=limit)
    x0, x1 = extent(t)
    rounded(x0 - 0.7, y - 1.05, x1 - x0 + 1.4, 2.1, "#E7ECF4", "none", lw=0, r=0.8, z=6)


def arrow(p, q, color=NAVY, lw=2.3, scale=18):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=scale, lw=lw, color=color, shrinkA=0,
                                 shrinkB=0, zorder=5, capstyle="round", joinstyle="round"))


def numbered(x, y, n, s, color=NAVY, centre=False, limit=None, size=11.2):
    """The n-th step of a call: a numbered dot and what travels. With centre, x is the middle of the label."""
    t = write(x + 3.1, y, s, size=size, style="medium", limit=limit, z=7)
    if centre:
        x = x - (3.1 + width(t)) / 2
        t.set_position((x + 3.1, y))
    ax.add_patch(plt.Circle((x + 1.25, y), 1.25, fc=color, ec="none", zorder=7))
    write(x + 1.25, y - 0.03, str(n), size=9.6, style="bold", color="white", ha="center", z=8)
    return t


# ------------------------------------------------------------------------------------------ icons
def tile(x, y, look, s=4.2):
    rounded(x, y, s, s, look["tint"], "none", lw=0, r=0.9, z=4)


def icon_network(x, y, look):
    tile(x, y, look)
    nodes = [(x + 1.0, y + 3.0), (x + 1.0, y + 1.2), (x + 2.1, y + 3.3), (x + 2.1, y + 2.1), (x + 2.1, y + 0.9),
             (x + 3.2, y + 2.1)]
    for a in (0, 1):
        for b in (2, 3, 4):
            ax.plot(*zip(nodes[a], nodes[b]), color=look["title"], lw=0.7, zorder=5)
    for b in (2, 3, 4):
        ax.plot(*zip(nodes[b], nodes[5]), color=look["title"], lw=0.7, zorder=5)
    for i, p in enumerate(nodes):
        ax.add_patch(plt.Circle(p, 0.36, fc=look["title"] if i != 5 else "#E8833A", ec="none", zorder=6))


def icon_text(x, y, look, s, style="monobold", size=10.5):
    tile(x, y, look)
    write(x + 2.1, y + 2.05, s, size=size, style=style, color=look["title"], ha="center")


def icon_stack(x, y, look):
    tile(x, y, look)
    for i, shade in enumerate([look["edge"], look["title"], look["edge"]]):
        rounded(x + 0.85, y + 0.75 + i * 1.0, 2.5, 0.75, shade if i != 1 else look["title"], "none", lw=0, r=0.3,
                z=5)


def icon_chip(x, y, look, s=4.2, tiled=True):
    if tiled:
        tile(x, y, look, s)
    c = look["title"]
    rounded(x + 1.05, y + 1.05, s - 2.1, s - 2.1, "white", c, lw=1.3, r=0.35, z=5)
    rounded(x + 1.6, y + 1.6, s - 3.2, s - 3.2, c, "none", lw=0, r=0.2, z=6)
    for k in (1.5, 2.1, 2.7):
        ax.plot([x + k, x + k], [y + 0.55, y + 1.05], color=c, lw=1.1, zorder=5)
        ax.plot([x + k, x + k], [y + s - 1.05, y + s - 0.55], color=c, lw=1.1, zorder=5)
        ax.plot([x + 0.55, x + 1.05], [y + k, y + k], color=c, lw=1.1, zorder=5)
        ax.plot([x + s - 1.05, x + s - 0.55], [y + k, y + k], color=c, lw=1.1, zorder=5)


def cylinder(x, y, w, h, face, edge, ry=1.5, lw=1.5, z=2.0):
    ax.add_patch(Ellipse((x + w / 2, y + ry), w, 2 * ry, fc=face, ec=edge, lw=lw, zorder=z))
    ax.add_patch(Rectangle((x, y + ry), w, h - 2 * ry, fc=face, ec="none", zorder=z + 0.1))
    ax.plot([x, x], [y + ry, y + h - ry], color=edge, lw=lw, zorder=z + 0.2)
    ax.plot([x + w, x + w], [y + ry, y + h - ry], color=edge, lw=lw, zorder=z + 0.2)
    ax.add_patch(Ellipse((x + w / 2, y + h - ry), w, 2 * ry, fc=face, ec=edge, lw=lw, zorder=z + 0.3))


# ------------------------------------------------------------------------------------- components
def component(x, y, w, h, look, icon, title, built_with, lines=(), path=None):
    """A part of the system: icon, name, what it is built with, what it does, where its code is."""
    rounded(x, y, w, h, "white", look["card"], lw=1.4, r=1.3)
    icon(x + 1.4, y + h - 5.6, look)
    right = x + w - 0.9
    write(x + 6.5, y + h - 2.6, title, size=12.8, style="semibold", limit=right)
    tags(x + 6.5, y + h - 5.5, built_with)
    for i, text in enumerate(lines):
        write(x + 1.5, y + h - 8.9 - 3.0 * i, text, size=11, limit=right)
    if path:
        write(x + 1.5, y + h - 8.9 - 3.0 * len(lines), path, size=10.2, style="mono", limit=right)


def step(x, y, w, h, look, title, caption):
    """One step of a model selection, inside the part that runs it. The picture is drawn by the caller."""
    rounded(x, y, w, h, look["fill"], look["card"], lw=1.3, r=1.0, z=3)
    write(x + 1.2, y + h - 2.5, title, size=12, style="semibold", color=look["title"], limit=x + w - 0.6)
    write(x + 1.2, y + 4.9, caption, size=10.4, limit=x + w - 0.5)


def bar(x, y, w, h, color, r=0.25, z=5):
    rounded(x, y, w, h, color, "none", lw=0, r=min(r, w / 2, h / 2), z=z)


# =========================================================================================== client
panel(2, 76, 106, 9.2, BLUE)
icon_text(4.3, 80.9, BLUE, ">_", size=8.6)
ax.patches[-1].set_width(3.4); ax.patches[-1].set_height(3.4)
ax.texts[-1].set_position((6.0, 82.55))
write(8.8, 82.6, "SQL client", size=13.4, style="semibold", color=BLUE["title"])
tags(105.6, 82.6, ["psql or any PostgreSQL client"], anchor="right")
rounded(4.3, 77.0, 101.4, 3.5, "white", BLUE["card"], lw=1.2, r=0.9)
x = 5.7
for text, style, color in [("CALL", "monobold", "#2456A6"), (" model_selection_end2end_gpu(", "mono", INK),
                           ("'frappe'", "mono", "#1F7A45"), (", ARRAY[", "mono", INK),
                           ("'col1'", "mono", "#1F7A45"), (", ..., ", "mono", INK), ("'label'", "mono", "#1F7A45"),
                           ("], ", "mono", INK), ("'60'", "mono", "#B4580F"), (", ", "mono", INK),
                           ("'trails.ini'", "mono", "#1F7A45"), (");", "mono", INK)]:
    t = write(x, 78.72, text.replace(" ", "\u00a0"), size=10.4, style=style, color=color, limit=105.0)
    x += width(t)

# ================================================================================== database server
panel(2, 2, 62, 67, ORANGE)
cylinder(4.6, 63.9, 2.9, 3.1, ORANGE["tint"], ORANGE["title"], ry=0.55, lw=1.3)
ax.add_patch(Ellipse((6.05, 65.45), 2.9, 1.1, fc="none", ec=ORANGE["title"], lw=1.0, zorder=2.4))
write(8.6, 65.4, "Database server", size=14, style="semibold", color=ORANGE["title"])
tags(61.4, 65.4, ["PostgreSQL 14", "CPU"], anchor="right")

component(4.5, 46.5, 32, 15, ORANGE, lambda x, y, look: icon_text(x, y, look, "fn"),
          "TRAILS extension", ["Rust", "pgrx"], ["database functions (UDFs)"], "pg_extension/")

cylinder(45, 46.5, 16.5, 15, "#FFF8DC", "#D2A52C")
write(53.25, 56.3, "Tables", size=12.6, style="semibold", ha="center")
for i, name in enumerate(["frappe_train", "frappe_valid", "frappe_test"]):
    write(53.25, 53.4 - 2.3 * i, name, size=9.6, style="mono", ha="center")

component(4.5, 4.5, 57, 34, ORANGE, icon_network, "Model selection engine", ["Python", "PyTorch"],
          path="model_selection/")

# --- profiling: the two times that are measured
sx, sy, sw, sh = 5.75, 6.0, 16.9, 21.0
step(sx, sy, sw, sh, GREY, "Profiling", "measures the time\nto score one model\nand train one epoch")
write(sx + 1.2, sy + 16.0, "seconds", size=9.6, style="medium")
write(sx + 1.2, sy + 13.6, "$t_1$", size=12)
bar(sx + 3.9, sy + 12.95, 3.0, 1.3, "#4F86E8")
write(sx + 1.2, sy + 10.9, "$t_2$", size=12)
bar(sx + 3.9, sy + 10.25, 11.3, 1.3, "#8468D0")

# --- coordinator: the time budget, split between the two phases
sx = 24.55
step(sx, sy, sw, sh, GREY, "Coordinator", "splits the budget:\nscore $N$ models, train\n$K$ of them, $U$ epochs")
write(sx + 1.2, sy + 16.0, "time budget", size=9.6, style="medium")
bar(sx + 1.2, sy + 11.2, 5.6, 2.7, "#35A064", r=0.6)
bar(sx + 7.0, sy + 11.2, 8.7, 2.7, "#8468D0", r=0.6)
write(sx + 4.0, sy + 12.55, "$N$", size=11.5, color="white", ha="center")
write(sx + 11.35, sy + 12.55, r"$K \times U$", size=11.5, color="white", ha="center")

# --- filtering phase: scores of N models, the best K kept
sx = 43.35
step(sx, sy, sw, sh, GREEN, "Filtering phase", "scores $N$ models\nwithout training,\nkeeps the best $K$")
heights = [1.6, 3.6, 1.2, 2.6, 4.5, 2.1, 0.9, 4.0, 2.3, 1.5, 2.9]
keep = sorted(range(len(heights)), key=lambda i: -heights[i])[:3]
for i, h in enumerate(heights):
    bar(sx + 1.3 + i * 1.3, sy + 9.9, 0.85, h, "#1F9D55" if i in keep else "#B9C9DE", r=0.2)
ax.plot([sx + 1.0, sx + 15.8], [sy + 9.8, sy + 9.8], color="#7C8DA6", lw=0.9, zorder=5)
write(sx + 1.2, sy + 16.0, "JacFlow scores", size=9.6, style="medium")

# ================================================================================== training server
panel(76, 2, 32, 67, PURPLE)
icon_chip(78.2, 63.4, PURPLE, s=4.0, tiled=False)
write(82.6, 65.4, "Training server", size=14, style="semibold", color=PURPLE["title"])
tags(105.4, 65.4, ["GPU"], anchor="right")

component(78.5, 46.5, 27, 15, PURPLE, icon_stack, "Cache service", ["Python", "Sanic"],
          ["keeps batches ready"], "cache_service/")
component(78.5, 4.5, 27, 34, PURPLE, icon_chip, "Refinement service", ["Python", "PyTorch"],
          path="refinement_service.py")

# --- refinement phase: successive halving
sx, sw = 79.75, 24.5
step(sx, sy, sw, sh, GREEN, "Refinement phase", "trains the $K$ models by\nsuccessive halving,\nreturns the best one")
write(sx + 1.2, sy + 16.0, "successive halving", size=9.6, style="medium")
base = sy + 9.9
for i, h in enumerate([1.5, 2.1, 1.2, 1.8, 2.4, 1.4]):
    bar(sx + 1.6 + i * 1.15, base, 0.8, h, "#1F9D55" if i in (1, 4) else "#B9C9DE", r=0.2)
for i, h in enumerate([3.4, 4.0]):
    bar(sx + 12.0 + i * 1.3, base, 0.9, h, "#1F9D55" if i == 1 else "#B9C9DE", r=0.2)
bar(sx + 19.6, base, 1.0, 5.2, "#1F9D55", r=0.2)
ax.plot([sx + 1.2, sx + 21.8], [base - 0.1, base - 0.1], color="#7C8DA6", lw=0.9, zorder=5)
arrow((sx + 8.9, base + 2.0), (sx + 11.2, base + 2.0), color="#5F6F8A", lw=1.3, scale=10)
arrow((sx + 15.6, base + 2.0), (sx + 18.6, base + 2.0), color="#5F6F8A", lw=1.3, scale=10)
ax.plot(sx + 20.1, base + 6.3, marker="*", ms=11, color="#F2A93B", mec="none", zorder=6)

# ============================================================================= the path of one call
arrow((27, 76), (27, 61.5), lw=2.7, scale=21)
numbered(17.6, 72.5, 1, "CALL")
arrow((45, 54), (36.5, 54), color=TEAL)
numbered(40.75, 56.8, 2, "rows", color=TEAL, centre=True)
wire(40.75, 51.2, "SPI")
arrow((17, 46.5), (17, 38.5))
numbered(18.8, 44.1, 3, "task and rows")
wire(21.9, 41.0, "PyO3", ha="left")
arrow((61.5, 23), (78.5, 23))
numbered(70, 25.7, 4, "$K$ models", centre=True)
wire(70, 20.3, "HTTP :8095")
arrow((61.5, 54), (78.5, 54), color=TEAL)
numbered(70, 56.8, 5, "rows", color=TEAL, centre=True)
wire(70, 51.2, "SQL :28814")
arrow((92, 46.5), (92, 38.5), color=TEAL)
numbered(93.8, 44.1, 6, "batches", color=TEAL, limit=107.3)
wire(96.9, 41.0, "HTTP :8093", ha="left", limit=106.6)
arrow((78.5, 12), (61.5, 12))
numbered(70, 14.7, 7, "best model", centre=True, size=10.8)
arrow((32.5, 61.5), (32.5, 76), lw=2.7, scale=21)
t = numbered(34.3, 72.5, 8, "result")
x = extent(t)[1] + 1.6
for name in ["best_arch", "AUC", "seconds"]:
    t = write(x, 72.5, name, size=9.2, style="mono", z=7)
    x0, x1 = extent(t)
    rounded(x0 - 0.7, 71.45, x1 - x0 + 1.4, 2.1, "#E7ECF4", "none", lw=0, r=0.8, z=6)
    x = x1 + 2.0

# what the two colours of the arrows mean
arrow((88.5, 72.5), (92.5, 72.5), lw=2.0, scale=14)
write(93.3, 72.5, "call", size=10.4, style="medium")
arrow((98.2, 72.5), (102.2, 72.5), color=TEAL, lw=2.0, scale=14)
write(103.0, 72.5, "data", size=10.4, style="medium")

fig.canvas.draw()
for t, limit in checks:
    if extent(t)[1] > limit:
        print(f"TOO WIDE by {extent(t)[1] - limit:.1f}: {t.get_text()!r}")
fig.savefig(sys.argv[1], facecolor="white")

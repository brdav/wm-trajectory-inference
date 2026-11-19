#!/usr/bin/env python3
"""Camera rig figure: top-down car schematic with the approximate camera placement and viewing directions, and one example
frame per camera, for a four-view and a six-view NATIX recording.

usage: make_camera_rig_figure.py --frames DIR --out camera_rig.pdf
DIR holds <n>view_<CAMERA>.jpg for n in 4, 6 (extract_camera_rig_frames.py).
The viewing directions and fields of view of the schematic are approximate (yaw from the vehicle's forward axis, positive to the right).
"""
import argparse
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle, Wedge
from matplotlib import font_manager
from PIL import Image

INK = "#1F2937"   # rgInk of the paper's figure palette
FONTS = {"sans": "DejaVu Sans", "serifbold": "DejaVu Sans"}


def load_fonts():
    """Fonts of the paper's other figures: Source Sans 3 for labels (\\sffamily under \\rgfigfont), a Times clone for panel titles.
    Found through kpsewhich (TeX Live); falls back to DejaVu Sans."""
    names = {}
    for key, fn, fam in (("sans", "SourceSans3-Regular.otf", "Source Sans 3"), ("serifbold", "texgyretermes-bold.otf", "TeX Gyre Termes")):
        try:
            path = subprocess.run(["kpsewhich", fn], capture_output=True, text=True, check=True).stdout.strip()
            font_manager.fontManager.addfont(path)
            names[key] = fam
        except Exception:
            names[key] = "DejaVu Sans"
    return names

# Okabe-Ito: one color per camera type
COL = dict(front="#0072B2", rear="#D55E00", pillar="#009E73", repeater="#CC79A7")
# name -> (x, y) in meters (x right, y forward, origin at the car center), yaw in degrees (0 = forward, clockwise), type, fov, reach
CAMS = dict(
    FRONT=((0.0, 0.55), 0, "front", 90, 2.7),
    REAR=((0.0, -2.30), 180, "rear", 110, 1.5),
    LEFT_PILLAR=((-0.93, -0.05), -72, "pillar", 80, 2.0),
    RIGHT_PILLAR=((0.93, -0.05), 72, "pillar", 80, 2.0),
    LEFT_REPEATER=((-0.97, 1.05), -150, "repeater", 80, 2.2),
    RIGHT_REPEATER=((0.97, 1.05), 150, "repeater", 80, 2.2),
)
NAMES = dict(FRONT="Front", REAR="Rear", LEFT_PILLAR="Left pillar", RIGHT_PILLAR="Right pillar",
             LEFT_REPEATER="Left repeater", RIGHT_REPEATER="Right repeater", LEFT="Left", RIGHT="Right")
# 4-view recordings name the side cameras LEFT/RIGHT; they sit at the repeater positions and look backward
ALIAS4 = dict(LEFT="LEFT_REPEATER", RIGHT="RIGHT_REPEATER")
GRID = [["LEFT_PILLAR", "FRONT", "RIGHT_PILLAR"], ["LEFT_REPEATER", "REAR", "RIGHT_REPEATER"]]


def draw_car(ax):
    L, W = 4.75, 1.85
    ax.add_patch(FancyBboxPatch((-W / 2, -L / 2), W, L, boxstyle="round,pad=0,rounding_size=0.55", fc="#d9d9d9", ec="#555", lw=1.0, zorder=2))
    for sx in (-1, 1):                                            # wheels
        for y in (1.45, -1.45):
            ax.add_patch(Rectangle((sx * (W / 2 + 0.02) - 0.14, y - 0.36), 0.28, 0.72, fc="#444", ec="none", zorder=1))
        ax.add_patch(Polygon([(sx * W / 2, 0.55), (sx * (W / 2 + 0.2), 0.45), (sx * (W / 2 + 0.2), 0.3), (sx * W / 2, 0.3)], fc="#bbb", ec="#555", lw=0.6, zorder=2))  # mirror
    ax.add_patch(Polygon([(-0.68, 0.72), (0.68, 0.72), (0.78, 0.12), (-0.78, 0.12)], fc="#9fb7c9", ec="#555", lw=0.6, zorder=3))      # windshield
    ax.add_patch(FancyBboxPatch((-0.72, -1.55), 1.44, 0.85, boxstyle="round,pad=0,rounding_size=0.2", fc="#9fb7c9", ec="#555", lw=0.6, zorder=3))  # rear window
    ax.add_patch(FancyBboxPatch((-0.74, -0.62), 1.48, 0.7, boxstyle="round,pad=0,rounding_size=0.15", fc="#c4c4c4", ec="#777", lw=0.5, zorder=3))  # roof


def schematic(ax, cams):
    ax.set_aspect("equal")
    ax.axis("off")
    for name in cams:
        (x, y), yaw, typ, fov, reach = CAMS[name]
        # matplotlib angles: 0 = +x counter-clockwise; our yaw 0 = +y, clockwise
        mid = 90 - yaw
        ax.add_patch(Wedge((x, y), reach, mid - fov / 2, mid + fov / 2, fc=COL[typ], ec=COL[typ], alpha=0.22, lw=0.8, zorder=0))
    draw_car(ax)
    for name in cams:
        (x, y), yaw, typ, fov, reach = CAMS[name]
        ax.add_patch(Circle((x, y), 0.17, fc=COL[typ], ec="white", lw=0.8, zorder=5))
    ax.annotate("", xy=(0, 3.5), xytext=(0, 2.65), arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.0), zorder=6)
    ax.text(0.0, 3.6, "forward", ha="center", va="bottom", fontsize=6.5, color=INK, family=FONTS["sans"])
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-3.9, 4.2)


def frame(ax, path, name, typ):
    ax.imshow(Image.open(path))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(COL[typ])
        s.set_linewidth(2.2)
    ax.text(0.03, 0.05, NAMES[name], transform=ax.transAxes, fontsize=6.5, color="white", ha="left", va="bottom", family=FONTS["sans"],
            bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.6))


def empty(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#bbb")
        s.set_linestyle((0, (3, 2)))
    ax.set_facecolor("#f4f4f4")
    ax.set_xlim(0, 4)
    ax.set_ylim(3, 0)
    ax.set_aspect("equal")
    ax.text(0.5, 0.5, "no camera", transform=ax.transAxes, fontsize=6.5, color="#888", ha="center", va="center", family=FONTS["sans"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    global FONTS
    FONTS = load_fonts()
    plt.rcParams.update({"font.family": FONTS["sans"], "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.0, 4.45))
    outer = fig.add_gridspec(2, 1, hspace=0.12, left=0.01, right=0.99, top=0.96, bottom=0.01)
    for r, n in enumerate((4, 6)):
        inner = outer[r].subgridspec(2, 4, width_ratios=[1.15, 1, 1, 1], wspace=0.04, hspace=0.06)
        cams = ["FRONT", "REAR", "LEFT_REPEATER", "RIGHT_REPEATER"] if n == 4 else list(CAMS)
        sax = fig.add_subplot(inner[:, 0])
        schematic(sax, cams)
        sax.set_title(f"({'ab'[r]}) {n}-view recording", fontsize=8, fontweight="bold", family=FONTS["serifbold"], color=INK, loc="left", pad=2)
        for i, row in enumerate(GRID):
            for j, name in enumerate(row):
                ax = fig.add_subplot(inner[i, j + 1])
                if name not in cams:
                    empty(ax)
                    continue
                fn = {v: k for k, v in ALIAS4.items()}.get(name, name) if n == 4 else name
                frame(ax, os.path.join(a.frames, f"{n}view_{fn}.jpg"), name, CAMS[name][2])
    fig.savefig(a.out, dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()

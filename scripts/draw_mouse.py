"""Dibujo original del montaje de cabeza fija para la Figura 1A (sustituye la ilustración tomada de otro artículo).

Ratón de perfil mirando a la izquierda, con bocina (CS), boquilla de aire y bebedero con gota (US); sin poste ni pata.
Todo en vectores de matplotlib. Salida: docs/figuras/raton_headfixed.png (+ .pdf/.svg)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path

from ach.paths import ROOT

FUR, FUR_D, PINK, LINE = "#8c9099", "#6f737c", "#eaa3ad", "#2b2b2b"
METAL, METAL_D, WATER = "#b9bcc2", "#80848b", "#4aa3df"


def bez(ax, verts, fc, ec=LINE, lw=1.6, z=2, closed=True):
    """verts: lista de puntos; el primero es MOVETO y el resto se agrupan de tres en tres (CURVE4)."""
    codes = [Path.MOVETO] + [Path.CURVE4] * (len(verts) - 1)
    if closed:
        verts = verts + [verts[0]]
        codes = codes + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=fc, ec=ec, lw=lw, zorder=z, joinstyle="round"))


def draw(ax):
    # ---- cuerpo (sale por la derecha) y pata trasera insinuada
    bez(ax, [(64, 60), (80, 68), (100, 64), (108, 50),
             (114, 38), (108, 20), (92, 16),
             (78, 13), (66, 18), (60, 28),
             (56, 38), (57, 52), (64, 60)], FUR, z=1)
    # ---- cabeza
    bez(ax, [(24, 45.5),
             (27, 55), (40, 66), (54, 69),
             (64, 71), (72, 66), (74, 58),
             (76, 48), (70, 38), (60, 35),
             (48, 32), (36, 35), (28, 40.5),
             (25, 42.5), (23.5, 44), (24, 45.5)], FUR, z=3)
    # sombra de la mejilla
    bez(ax, [(40, 40), (48, 36), (60, 37), (66, 43), (58, 41), (48, 40), (40, 40)], FUR_D, ec="none", z=3.1)
    # ---- oreja
    ax.add_patch(Ellipse((68, 71), 16, 22, angle=-25, fc=FUR, ec=LINE, lw=1.6, zorder=2.5))
    ax.add_patch(Ellipse((68.5, 71.5), 9.5, 14.5, angle=-25, fc=PINK, ec="none", zorder=2.6))
    # ---- ojo, nariz, boca
    ax.add_patch(Ellipse((44.5, 55), 5.2, 6.2, angle=-15, fc="#141414", ec="none", zorder=4))
    ax.add_patch(Ellipse((43.5, 56.4), 1.6, 1.9, fc="white", ec="none", zorder=4.1))
    ax.add_patch(Ellipse((24.6, 45.2), 3.4, 3.0, fc=PINK, ec=LINE, lw=1.0, zorder=4))
    ax.plot([28.2, 31.5], [41.0, 39.6], color=LINE, lw=1.1, zorder=4, solid_capstyle="round")
    # lengua hacia el bebedero
    bez(ax, [(28.5, 40.3), (26, 38.5), (23.5, 37.2), (22.2, 38.6), (23.8, 40.2), (26.5, 40.8), (28.5, 40.3)],
        PINK, lw=1.0, z=3.9)
    # ---- bigotes
    for ang, ln in ((166, 12), (177, 14), (189, 12.5), (200, 10)):
        a = np.deg2rad(ang)
        x0, y0 = 26.5, 45.2
        ax.plot([x0, x0 + ln * np.cos(a)], [y0, y0 + ln * np.sin(a)], color=LINE, lw=0.7, alpha=0.85, zorder=4)
    # (sin pata delantera ni poste de cabeza: la fijación se describe en el texto; decisión de los autores, 2026-12-01)
    # ---- bebedero con gota
    ax.add_patch(FancyBboxPatch((-4, 38.4), 25.5, 3.6, boxstyle="round,pad=0,rounding_size=1.4", fc=METAL, ec=METAL_D,
                                lw=1.0, zorder=4.2))
    bez(ax, [(20.2, 37.8), (21.8, 35.6), (23.4, 33.2), (23.4, 31.6), (23.4, 29.6), (20.6, 29.2), (19.8, 31.2),
             (19.2, 33), (19.6, 35.6), (20.2, 37.8)], WATER, ec="#2a7fb8", lw=0.9, z=4.3)
    # ---- boquilla de aire y soplo
    ax.add_patch(Polygon([(-4, 86), (-4, 79), (30, 66.5), (31, 68.5)], closed=True, fc=METAL, ec=METAL_D, lw=1.0, zorder=4))
    for k in range(3):                      # soplo: tres trazos ondulados que salen de la boquilla hacia la cara
        t = np.linspace(0, 1, 40)
        x = 31.5 + 7 * t
        y = 66.5 - 2.6 * k - 3.2 * t + 0.9 * np.sin(2 * np.pi * 1.5 * t)
        ax.plot(x, y, color="#8f99a4", lw=1.1, zorder=4, solid_capstyle="round")
    # ---- bocina
    ax.add_patch(Rectangle((-2, 51), 4, 7, fc="#6b6f76", ec=LINE, lw=1.1, zorder=4))
    ax.add_patch(Polygon([(2, 51), (2, 58), (7.5, 62.5), (7.5, 46.5)], closed=True, fc="#9ea2a9", ec=LINE, lw=1.1, zorder=4))
    for r in (4, 7):
        ax.add_patch(Wedge((7.5, 54.5), r, -45, 45, width=0.01, fc="none", ec=LINE, lw=1.2, zorder=4))
    ax.text(52, 96, "Head-fixed mouse", ha="center", va="center", fontsize=15)


def main():
    fig = plt.figure(figsize=(3.6, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    draw(ax)
    ax.set_xlim(-6, 106)
    ax.set_ylim(12, 101.5)
    ax.set_aspect("equal")
    ax.axis("off")
    out = ROOT / "docs" / "figuras" / "raton_headfixed"
    fig.savefig(out.with_suffix(".png"), dpi=400, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    fig.savefig(out.with_suffix(".svg"), facecolor="white")
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    main()

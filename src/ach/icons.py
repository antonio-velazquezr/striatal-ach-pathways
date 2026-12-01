"""Íconos de estímulo en vector (gota grande, gota chica, nada, aire) para ejes y leyendas de matplotlib.

Reproducen los íconos del panel 1C del manuscrito. Se dibujan en un eje insertado (inset) sin marco, así que escalan
sin pixelarse en PNG, TIFF, SVG o PDF.

    from ach import icons
    icons.xtick_icons(ax, ['big', 'small', 'nothing', 'puff'])        # sustituye las etiquetas del eje x
    icons.legend_icons(ax, ['big', 'small', 'nothing', 'puff'], colors) # leyenda con línea + ícono
    icons.draw(ax, 'big', (0.5, 1.02), size=0.08)                       # en coordenadas de ejes
"""
import numpy as np
from matplotlib.patches import Circle, PathPatch, Polygon
from matplotlib.path import Path
from matplotlib.transforms import blended_transform_factory

DROP = "#5aaae8"      # azul de las gotas del panel 1C
PUFF = "#9a9a9a"

# Tono → ícono en cada fase. Adquisición: Stim1 grande, Stim2 chica, Stim3 nada, Stim4 aire.
ACQ = {"Stim1": "big", "Stim2": "small", "Stim3": "nothing", "Stim4": "puff"}
# Reversa (después de la reversa): Stim1 aire, Stim2 nada, Stim3 chica, Stim4 grande.
REV = {"Stim1": "puff", "Stim2": "nothing", "Stim3": "small", "Stim4": "big"}


def _drop(ax, cx, cy, r, color=DROP):
    """Gota con la punta arriba; (cx, cy) es el centro del círculo inferior, en coordenadas del eje del ícono."""
    d = 2.0 * r                                   # distancia del centro a la punta
    a = np.degrees(np.arccos(r / d))
    th = np.radians(np.linspace(90 + a, 90 - a + 360, 60))
    pts = np.c_[cx + r * np.cos(th), cy + r * np.sin(th)]
    pts = np.vstack([[cx, cy + d], pts])
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none"))


def _nothing(ax, color="black"):
    ax.add_patch(Circle((0.5, 0.5), 0.36, fc="none", ec=color, lw=_lw(ax, 0.11)))
    a = np.radians(135)
    ax.plot([0.5 + 0.36 * np.cos(a), 0.5 - 0.36 * np.cos(a)], [0.5 + 0.36 * np.sin(a), 0.5 - 0.36 * np.sin(a)],
            color=color, lw=_lw(ax, 0.11), solid_capstyle="butt")


def _lw(ax, frac):
    """Grosor de línea (pt) equivalente a una fracción del alto del eje del ícono."""
    h_in = ax.get_position().height * ax.figure.get_figheight()
    return max(frac * h_in * 72, 0.4)


def _puff(ax, color=PUFF):
    lw = _lw(ax, 0.06)
    kw = dict(color=color, lw=lw, solid_capstyle="round")
    # dos trazos horizontales que terminan en rizo, y un tercero corto abajo con un círculo pequeño a la izquierda
    for y0, x0, x1, rr in ((0.66, 0.08, 0.62, 0.15), (0.40, 0.30, 0.80, 0.11)):
        ax.plot([x0, x1], [y0, y0], **kw)
        th = np.linspace(-np.pi / 2, np.pi * 1.25, 40)
        ax.plot(x1 + rr * np.cos(th), y0 + rr + rr * np.sin(th), **kw)
    ax.plot([0.20, 0.55], [0.22, 0.22], **kw)
    ax.add_patch(Circle((0.12, 0.30), 0.06, fc="none", ec=color, lw=lw))


def _render(ax, kind, color=None):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    if kind == "big":
        _drop(ax, 0.34, 0.36, 0.20, color or DROP)
        _drop(ax, 0.62, 0.28, 0.24, color or DROP)
    elif kind == "small":
        _drop(ax, 0.5, 0.30, 0.22, color or DROP)
    elif kind == "nothing":
        _nothing(ax, color or "black")
    elif kind == "puff":
        _puff(ax, color or PUFF)
    else:
        raise ValueError(kind)


def draw(ax, kind, xy, size=0.08, transform=None, color=None):
    """Dibuja un ícono centrado en `xy` (por omisión en coordenadas de ejes). `size` = lado, en las mismas unidades."""
    tr = transform or ax.transAxes
    x, y = xy
    ins = ax.inset_axes([x - size / 2, y - size / 2, size, size], transform=tr, zorder=10)
    ins.patch.set_alpha(0)
    _render(ins, kind, color)
    return ins


def xtick_icons(ax, kinds, size=0.09, y=-0.07, keep_ticks=True):
    """Sustituye las etiquetas del eje x por íconos (uno por tick, en el orden de `ax.get_xticks()`)."""
    ticks = ax.get_xticks()
    ax.set_xticklabels([""] * len(ticks))
    if not keep_ticks:
        ax.tick_params(axis="x", length=0)
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    fig_w, fig_h = ax.figure.get_size_inches()
    pos = ax.get_position()
    aspect = (pos.height * fig_h) / (pos.width * fig_w)      # para que el ícono sea cuadrado
    xr = np.diff(ax.get_xlim())[0]
    out = []
    for t, k in zip(ticks, kinds):
        w = size * aspect * xr
        ins = ax.inset_axes([t - w / 2, y - size / 2, w, size], transform=tr, zorder=10)
        ins.patch.set_alpha(0)
        ins.set_in_layout(False)
        _render(ins, k)
        ins.set_aspect("auto")
        out.append(ins)
    return out


def ytick_icons(ax, ys, kinds, size=0.08, x=-0.05):
    """Íconos a la izquierda del eje y, centrados en los valores `ys` (coordenadas de datos)."""
    ax.set_yticks([])
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    fig_w, fig_h = ax.figure.get_size_inches()
    pos = ax.get_position()
    yr = np.diff(ax.get_ylim())[0]
    hgt = size * (pos.width * fig_w) / (pos.height * fig_h) * abs(yr)
    for yy, k in zip(ys, kinds):
        ins = ax.inset_axes([x - size / 2, yy - hgt / 2, size, hgt], transform=tr, zorder=10)
        ins.patch.set_alpha(0)
        _render(ins, k)
        ins.set_aspect("auto")


def legend_icons(ax, kinds, colors, loc=(0.03, 0.97), dy=0.085, line_len=0.10, size=0.075, lw=2):
    """Leyenda manual: segmento de línea del color de cada serie seguido de su ícono (coordenadas de ejes)."""
    x0, y0 = loc
    for i, (k, c) in enumerate(zip(kinds, colors)):
        y = y0 - i * dy
        ax.plot([x0, x0 + line_len], [y, y], color=c, lw=lw, transform=ax.transAxes, clip_on=False, zorder=10)
        fig_w, fig_h = ax.figure.get_size_inches()
        pos = ax.get_position()
        w = size * (pos.height * fig_h) / (pos.width * fig_w)
        ins = ax.inset_axes([x0 + line_len + 0.02, y - size / 2, w, size], transform=ax.transAxes, zorder=10)
        ins.patch.set_alpha(0)
        ins.set_in_layout(False)
        _render(ins, k)
        ins.set_aspect("auto")

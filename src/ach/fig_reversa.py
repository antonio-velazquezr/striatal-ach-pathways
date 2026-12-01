"""Figuras 2 y 3 (reversa) con la composición del borrador enviado al Dr. Tecuapetla (2026-10-28).

Paneles A–C (esquema, curva de aprendizaje, índice de reversa) se toman de la figura del Word: sólo usan conducta, que no
cambia con la corrección de etiquetas. D–F se rehacen con Data_corregido.pkl:
  D  trazos promedio por contingencia, un color por sesión UP (1, 2, 3, 4, 6, 8)
  E  señal integrada en CS (0–2 s) y US (2–4 s) por sesión; barras con los mismos colores de sesión que D
     (pedido del Dr. Tecuapetla); estadística de la libreta original (LMM, Bonferroni ×8; post hoc vs UP 1, ×5).
     Desde 2026-11-30 sin la línea de la media de las sesiones y con contorno negro en las sesiones con asterisco.
  F  correlación de la señal por sesión con ΔRI (A2a) o con los días desde la reversa (D1); r encima de cada panel
"""
import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from . import icons
from . import reversal_panels as rp

DAYS = rp.DAYS
CMAP = {"A2a": "Blues", "D1": "Reds"}
GENO_TITLE = {"A2a": "A2a-Cre", "D1": "D1-Cre"}
COLS = rp.ROWS          # (clave de tono en UP, etiqueta), en el orden del manuscrito: Puff→Big, None→Small, Small→None, Big→Puff
TRACE_BASE = rp.TRACE_BASE
T = rp.T


def session_colors(genotype):
    """Los mismos colores por sesión en D, E y F."""
    return mpl.colormaps[CMAP[genotype]](np.linspace(0.2, 0.95, len(DAYS)))


def _header(ax, stim, y=1.16, size=0.17):
    icons.draw(ax, icons.ACQ[stim], (0.36, y), size=size)
    ax.text(0.5, y, "→", transform=ax.transAxes, ha="center", va="center", fontsize=15, fontweight="bold")
    icons.draw(ax, icons.REV[stim], (0.64, y), size=size)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---- D -------------------------------------------------------------------------------------------------------
def plot_d(Data, genotype, animals, fname, sig=None):
    """sig: {stim: máscara booleana sobre T} con los puntos que difieren entre sesiones (cuadros negros arriba)."""
    cols = session_colors(genotype)
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6), sharey=True)
    for ax, (stim, _) in zip(axes, COLS):
        for d, c in zip(DAYS, cols):
            per_animal = []
            for a in animals:
                s = Data[genotype].get(a, {}).get(f"UP_{d}", {})
                tr = s.get("aligned_470", {}).get(stim) if "aligned_470" in s else None
                if tr is not None and len(tr):
                    per_animal.append(np.nanmean(rp._z(np.asarray(tr, float), TRACE_BASE), 0))
            if not per_animal:
                continue
            m = np.nanmean(per_animal, 0)
            se = np.nanstd(per_animal, 0) / np.sqrt(len(per_animal))
            ax.plot(T, m, color=c, lw=2)
            ax.fill_between(T, m - se, m + se, color=c, alpha=0.12, lw=0)
        ax.axvspan(0, 1, color="gray", alpha=0.1, zorder=0)
        ax.axvline(2, color="k", lw=1, ls="--", alpha=0.5)
        ax.axvline(0, color="k", lw=0.8, alpha=0.4)
        ax.axhline(0, color="k", lw=0.5, alpha=0.3)
        ax.set_xlabel("Time from CS onset (s)")
        ax.set_xticks([-2, 0, 2, 4])
        _style(ax)
        _header(ax, stim)
    if sig is not None:
        lo, hi = axes[0].get_ylim()
        y = hi + 0.02 * (hi - lo)
        for ax, (stim, _) in zip(axes, COLS):
            m = np.asarray(sig.get(stim, np.zeros(len(T), bool)))
            if m.any():
                ax.scatter(T[m], np.full(m.sum(), y), s=9, marker="s", color="k", lw=0, zorder=5, clip_on=False)
        axes[0].set_ylim(lo, hi + 0.06 * (hi - lo))
    axes[0].set_ylabel("z-score")
    fig.subplots_adjust(left=0.05, right=0.90, top=0.78, bottom=0.2, wspace=0.25)
    cax = fig.add_axes([0.925, 0.2, 0.012, 0.58])
    sm = mpl.cm.ScalarMappable(cmap=ListedColormap(cols), norm=BoundaryNorm(np.arange(len(DAYS) + 1) - 0.5, len(DAYS)))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks(range(len(DAYS)))
    cb.set_ticklabels([str(d) for d in DAYS])
    cb.set_label("Post-reversal session")
    fig.savefig(fname, dpi=300)
    return fig


# ---- E -------------------------------------------------------------------------------------------------------
def plot_e(stats, genotype, fname):
    cols = session_colors(genotype)
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.6))
    x = np.arange(len(DAYS))
    for r, (w, wlab) in enumerate((("CS", "CS window (0–2 s)"), ("US", "US window (2–4 s)"))):
        for c, (stim, _) in enumerate(COLS):
            ax = axes[r, c]
            s = stats[(stim, w)]
            m, se = s["mean"], s["sem"]
            ok = ~np.isnan(m)
            sig = s["posthoc_bonf"]
            # contorno negro en las sesiones que difieren de la primera (post hoc con Bonferroni); sin línea de la media
            hit = np.array([d in sig and sig[d] < 0.05 for d in DAYS])
            ax.bar(x[ok], m[ok], width=0.65, color=cols[ok], edgecolor=np.where(hit[ok], "k", "none"),
                   linewidth=np.where(hit[ok], 1.6, 0), zorder=2)
            ax.errorbar(x[ok], m[ok], yerr=se[ok], fmt="none", color="k", capsize=2.5, lw=0.8, capthick=0.8, zorder=4)
            ax.axhline(0, color="k", lw=0.5, alpha=0.3, zorder=1)
            top = np.nanmax(np.maximum(m, 0) + np.nan_to_num(se))
            bot = np.nanmin(np.minimum(m - np.nan_to_num(se), 0))
            rng = top - bot
            for i, d in enumerate(DAYS):
                st = rp._stars(sig.get(d, 1.0)) if d in sig else None
                if st and ok[i]:
                    ax.text(i, max(m[i], 0) + se[i] + 0.04 * rng, st, ha="center", va="bottom", fontsize=10)
            p = s["p_main_bonf"]
            ax.text(0.98, 1.0, "p < 0.001" if p < 0.001 else f"p = {p:.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9, fontweight="bold" if p < 0.05 else "normal")
            ax.set_ylim(bot - 0.05 * rng, top + 0.22 * rng)
            ax.set_xticks(x)
            ax.set_xticklabels([str(d) for d in DAYS])
            _style(ax)
            if r == 1:
                ax.set_xlabel("Post-reversal session")
            if c == 0:
                ax.set_ylabel(f"{wlab}\nz-score")
    fig.tight_layout(h_pad=1.6)
    fig.savefig(fname, dpi=300)
    return fig


# ---- F -------------------------------------------------------------------------------------------------------
def plot_f(panels, genotype, ylabel, fname):
    """panels: lista de 8 dict (orden COLS × CS/US) con stim, window, x, xerr, y, yerr, r, q."""
    cols = session_colors(genotype)        # mismos colores de sesión que D y E
    fig, axes = plt.subplots(1, 8, figsize=(16, 2.9))
    for ax, pn in zip(axes, panels):
        x, y, xe, ye = (np.asarray(pn[k], float) for k in ("x", "y", "xerr", "yerr"))
        ok = ~np.isnan(x) & ~np.isnan(y)
        sig = pn["q"] < 0.05
        ax.errorbar(x[ok], y[ok], xerr=xe[ok], yerr=ye[ok], fmt="none", ecolor="0.65", elinewidth=0.8, zorder=2)
        ax.scatter(x[ok], y[ok], c=cols[ok], s=30, edgecolor="k", linewidth=0.4, zorder=3)
        if ok.sum() >= 3:
            b = np.polyfit(x[ok], y[ok], 1)
            xx = np.linspace(x[ok].min(), x[ok].max(), 50)
            ax.plot(xx, np.polyval(b, xx), "--", color="0.2" if sig else "0.7", lw=1.3 if sig else 0.8, zorder=1.5)
        st = rp._stars(pn["q"]) or ""
        # r encima del panel, fuera del área de datos, para que no tape puntos ni barras de error
        ax.set_title(f"{pn['window']}\nr = {pn['r']:.2f}{st}", fontsize=10, color="k" if sig else "0.45",
                     fontweight="bold" if sig else "normal", pad=4)
        ax.axhline(0, color="k", lw=0.5, alpha=0.25, zorder=1)
        ax.axvline(0, color="k", lw=0.5, alpha=0.25, zorder=1)
        ax.locator_params(axis="x", nbins=3)
        ax.tick_params(labelsize=8)
        _style(ax)
        ax.set_xlabel("ACh (z-score)", fontsize=9)
    axes[0].set_ylabel(ylabel)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.62, bottom=0.2, wspace=0.55)
    for k, (stim, _) in enumerate(COLS):
        p0, p1 = axes[2 * k].get_position(), axes[2 * k + 1].get_position()
        xc = (p0.x0 + p1.x1) / 2
        hax = fig.add_axes([xc - 0.06, 0.82, 0.12, 0.16])
        hax.axis("off")
        hax.set_xlim(0, 1); hax.set_ylim(0, 1)
        icons.draw(hax, icons.ACQ[stim], (0.3, 0.5), size=0.55)
        hax.text(0.5, 0.5, "→", ha="center", va="center", fontsize=14, fontweight="bold")
        icons.draw(hax, icons.REV[stim], (0.7, 0.5), size=0.55)
    fig.savefig(fname, dpi=300)
    return fig


# ---- Armado ----------------------------------------------------------------------------------------------------
W, H = 2000, 1600     # coordenadas de la figura del Word


def assemble(genotype, fig_dir, abc_png, out_stem):
    """A–C del Word arriba; D, E, F (PNG de esta libreta) abajo. Guarda PNG y PDF a 300 dpi del lienzo de 20 × 16 in."""
    boxes = {"ABC": (200, 40, 1880, 372), "D": (170, 385, 1880, 700), "E": (170, 715, 1880, 1255),
             "F": (170, 1270, 1880, 1590)}
    files = {"ABC": abc_png, "D": fig_dir / "panel_D_envio.png", "E": fig_dir / "panel_E_envio.png",
             "F": fig_dir / "panel_F_envio.png"}
    letters = {"D": (205, 395), "E": (205, 725), "F": (205, 1280)}
    fig = plt.figure(figsize=(W / 100, H / 100))
    for k, (x0, y0, x1, y1) in boxes.items():
        img = mpimg.imread(files[k])
        h, w = img.shape[:2]
        s = min((x1 - x0) / w, (y1 - y0) / h)
        bw, bh = w * s, h * s
        cx, cy = x0 + ((x1 - x0) - bw) / 2, y0
        ax = fig.add_axes([cx / W, 1 - (cy + bh) / H, bw / W, bh / H])
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")
    for t, (x, y) in letters.items():
        fig.text(x / W, 1 - y / H, t, fontsize=26, fontweight="bold", va="center", ha="center")
    fig.savefig(fig_dir / f"{out_stem}.png", dpi=300)
    fig.savefig(fig_dir / f"{out_stem}.pdf")
    return fig

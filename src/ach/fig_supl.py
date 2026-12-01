"""Figuras suplementarias de la versión de envío (J Neurosci), con el estilo de las Figs. 1–3.

S1  señal alineada al CS y al resultado en adquisición (A2a, D1) y ventanas 0–1 s, A2a vs D1 (LMM)
S2  regresión de la señal por sesión contra días desde la reversa, RI y ΔRI (técnica de las Figs. 2F/3F)
S3  A2a vs D1 por sesión de reversa (LMM por sesión, BH entre 48)
"""
import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from . import fig_reversa as fr
from . import icons

GENO_COLOR = {"A2a": "#2f62a8", "D1": "#a8302f"}
ACQ_ORDER = ["Stim1", "Stim2", "Stim3", "Stim4"]          # gota grande, chica, nada, aire
# colores por estímulo en adquisición (los de la Fig. 1)
STIM_COLORS = {"A2a": {"Stim1": "#14325e", "Stim2": "#2f62a8", "Stim3": "#5f95d0", "Stim4": "#a3c6ea"},
               "D1": {"Stim1": "#5e1414", "Stim2": "#a8302f", "Stim3": "#d0645f", "Stim4": "#eaa6a3"}}


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


# ---- S1 --------------------------------------------------------------------------------------------------------
def s1_traces(ax, t, traces_by_stim, g, sig_t=None, xlabel="", vline=None, span=None):
    """traces_by_stim: {stim: (n_animales, n_t)} medias por animal; media ± SEM entre animales."""
    for st in ACQ_ORDER:
        x = traces_by_stim[st]
        m, se = np.nanmean(x, 0), np.nanstd(x, 0) / np.sqrt(len(x))
        ax.plot(t, m, color=STIM_COLORS[g][st], lw=1.8)
        ax.fill_between(t, m - se, m + se, color=STIM_COLORS[g][st], alpha=0.18, lw=0)
    if span:
        ax.axvspan(*span, color="gray", alpha=0.1, zorder=0)
    if vline is not None:
        ax.axvline(vline, color="k", lw=1, ls="--", alpha=0.5)
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    if sig_t is not None and len(sig_t):
        y = ax.get_ylim()[1]
        ax.scatter(sig_t, np.full(len(sig_t), y * 0.97), s=6, color="k", lw=0, zorder=5)
    ax.set_xlabel(xlabel)
    ax.set_xticks([-1, 0, 1, 2])
    _style(ax)


def s1_bars(ax, means, sems, q, g_order=("A2a", "D1"), width=0.36):
    """means/sems: {(g, stim): valor} entre animales; q: {stim: q de A2a vs D1}."""
    x = np.arange(4)
    top = 0
    for k, g in enumerate(g_order):
        off = (-0.5 + k) * width
        for i, st in enumerate(ACQ_ORDER):
            m, s = means[(g, st)], sems[(g, st)]
            ax.bar(i + off, m, width=width, color=STIM_COLORS[g][st], edgecolor="none", zorder=2)
            ax.errorbar(i + off, m, yerr=s, fmt="none", color="k", capsize=2.5, lw=0.8, zorder=3)
            top = max(top, m + s)
    lo = min(0, min(means[k] - sems[k] for k in means))
    rng = top - lo
    for i, st in enumerate(ACQ_ORDER):
        stt = stars(q[st])
        if stt:
            y = max(means[("A2a", st)] + sems[("A2a", st)], means[("D1", st)] + sems[("D1", st)], 0) + 0.06 * rng
            ax.plot([i - width / 2, i + width / 2], [y, y], color="k", lw=0.8)
            ax.text(i, y, stt, ha="center", va="bottom", fontsize=9)
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    ax.set_xticks(x)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(lo - 0.05 * rng, top + 0.25 * rng)
    _style(ax)


# ---- S2 --------------------------------------------------------------------------------------------------------
def s2_grid(rows, g, fname, xlabel="ACh (z-score)"):
    """rows: lista de (etiqueta y, 8 paneles) con x, xerr, y, yerr, r, q, window; orden de columnas = fr.COLS × CS/US."""
    cols = fr.session_colors(g)
    nr = len(rows)
    fig, axes = plt.subplots(nr, 8, figsize=(16, 2.55 * nr + 0.9))
    for r, (ylab, panels) in enumerate(rows):
        for c, pn in enumerate(panels):
            ax = axes[r, c]
            x, y, xe, ye = (np.asarray(pn[k], float) for k in ("x", "y", "xerr", "yerr"))
            ok = ~np.isnan(x) & ~np.isnan(y)
            sig = pn["q"] < 0.05
            ax.errorbar(x[ok], y[ok], xerr=xe[ok], yerr=np.nan_to_num(ye[ok]), fmt="none", ecolor="0.65",
                        elinewidth=0.8, zorder=2)
            ax.scatter(x[ok], y[ok], c=cols[ok], s=26, edgecolor="k", linewidth=0.4, zorder=3)
            if ok.sum() >= 3:
                b = np.polyfit(x[ok], y[ok], 1)
                xx = np.linspace(x[ok].min(), x[ok].max(), 50)
                ax.plot(xx, np.polyval(b, xx), "--", color="0.2" if sig else "0.7", lw=1.3 if sig else 0.8, zorder=1.5)
            head = f"{pn['window']}\n" if r == 0 else ""
            ax.set_title(f"{head}r = {pn['r']:.2f}{stars(pn['q'])}", fontsize=9, color="k" if sig else "0.45",
                         fontweight="bold" if sig else "normal", pad=3)
            ax.axhline(0, color="k", lw=0.5, alpha=0.25, zorder=1)
            ax.axvline(0, color="k", lw=0.5, alpha=0.25, zorder=1)
            ax.locator_params(axis="x", nbins=3)
            ax.locator_params(axis="y", nbins=4)
            ax.tick_params(labelsize=8)
            _style(ax)
            if r == nr - 1:
                ax.set_xlabel(xlabel, fontsize=9)
            if c == 0:
                ax.set_ylabel(ylab, fontsize=10)
    top = 1 - 0.75 / fig.get_figheight()
    fig.subplots_adjust(left=0.06, right=0.93, top=top - 0.02, bottom=0.08, wspace=0.55, hspace=0.55)
    for k, (stim, _) in enumerate(fr.COLS):
        p0, p1 = axes[0, 2 * k].get_position(), axes[0, 2 * k + 1].get_position()
        xc = (p0.x0 + p1.x1) / 2
        hh = 0.5 / fig.get_figheight()
        hax = fig.add_axes([xc - 0.06, top + 0.005, 0.12, hh])
        hax.axis("off"); hax.set_xlim(0, 1); hax.set_ylim(0, 1)
        icons.draw(hax, icons.ACQ[stim], (0.3, 0.5), size=0.6)
        hax.text(0.5, 0.5, "→", ha="center", va="center", fontsize=14, fontweight="bold")
        icons.draw(hax, icons.REV[stim], (0.7, 0.5), size=0.6)
    cax = fig.add_axes([0.945, 0.25, 0.01, 0.5])
    sm = mpl.cm.ScalarMappable(cmap=ListedColormap(cols), norm=BoundaryNorm(np.arange(len(fr.DAYS) + 1) - 0.5, len(fr.DAYS)))
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks(range(len(fr.DAYS))); cb.set_ticklabels([str(d) for d in fr.DAYS])
    cb.set_label("Post-reversal session")
    fig.savefig(fname, dpi=300)
    return fig


# ---- S3 --------------------------------------------------------------------------------------------------------
def s3_grid(stats, fname):
    """stats[(stim, ventana)] = dict(mean={g: array 6}, sem={g: array 6}, q=array 6). Barras A2a/D1 por sesión."""
    fig, axes = plt.subplots(2, 4, figsize=(16, 5.8))
    x = np.arange(len(fr.DAYS))
    w = 0.38
    for r, (win, wlab) in enumerate((("CS", "CS window (0–2 s)"), ("US", "US window (2–4 s)"))):
        for c, (stim, _) in enumerate(fr.COLS):
            ax = axes[r, c]
            s = stats[(stim, win)]
            top, lo = 0, 0
            for k, g in enumerate(("A2a", "D1")):
                m, se = s["mean"][g], s["sem"][g]
                ax.bar(x + (k - 0.5) * w, m, width=w, color=GENO_COLOR[g], edgecolor="none", zorder=2,
                       label=f"{g}-Cre" if (r == 0 and c == 0) else None)
                ax.errorbar(x + (k - 0.5) * w, m, yerr=se, fmt="none", color="k", capsize=2, lw=0.7, zorder=3)
                top = max(top, np.nanmax(m + np.nan_to_num(se)))
                lo = min(lo, np.nanmin(m - np.nan_to_num(se)))
            rng = top - lo
            for i in range(len(fr.DAYS)):
                st = stars(s["q"][i]) if np.isfinite(s["q"][i]) else ""
                if st:
                    y = np.nanmax([s["mean"][g][i] + np.nan_to_num(s["sem"][g][i]) for g in ("A2a", "D1")] + [0]) + 0.05 * rng
                    ax.plot([i - w / 2, i + w / 2], [y, y], color="k", lw=0.8)
                    ax.text(i, y, st, ha="center", va="bottom", fontsize=9)
            ax.axhline(0, color="k", lw=0.5, alpha=0.3)
            ax.set_ylim(lo - 0.05 * rng, top + 0.22 * rng)
            ax.set_xticks(x); ax.set_xticklabels([str(d) for d in fr.DAYS])
            _style(ax)
            if r == 1:
                ax.set_xlabel("Post-reversal session")
            if c == 0:
                ax.set_ylabel(f"{wlab}\nz-score")
            if r == 0:
                fr._header(ax, stim, y=1.18, size=0.17)
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=1.8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0.005, 0.995), ncol=1)
    fig.savefig(fname, dpi=300)
    return fig


def stack(pngs, letters, out_png, out_pdf=None, gap=40, width_px=6000):
    """Apila PNGs (mismo ancho final) con letras de panel en la esquina superior izquierda."""
    imgs = [mpimg.imread(p) for p in pngs]
    hs = [im.shape[0] * width_px / im.shape[1] for im in imgs]
    H = sum(hs) + gap * (len(imgs) - 1)
    fig = plt.figure(figsize=(width_px / 300, H / 300))
    y = 0
    for im, h, L in zip(imgs, hs, letters):
        ax = fig.add_axes([0, 1 - (y + h) / H, 1, h / H])
        ax.imshow(im, interpolation="lanczos"); ax.axis("off")
        if L:
            fig.text(0.008, 1 - (y + 20) / H, L, fontsize=22, fontweight="bold", va="top", ha="left")
        y += h + gap
    fig.savefig(out_png, dpi=300)
    if out_pdf:
        fig.savefig(out_pdf)
    plt.close(fig)

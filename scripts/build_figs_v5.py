"""Versión de 5 figuras (decisión de los autores, 2026-11-30).

Se quitan el reversal index (paneles C) y las regresiones (paneles F) de las figuras de reversa, y la Figura 1 se divide en
conducta y señal. Se reacomodan los paneles ya generados por las libretas; no se recalcula nada.
  Figura 1  antigua 1C–F → A–D (tarea, raster, lamidas anticipatorias, volumen)
  Figura 2  antigua 1A–B y 1G–K → A–G (expresión, fibras, trazos, ventanas CS/US, 470 vs 410, partición de varianza)
  Figura 3  antigua 2A, 2B, 2D, 2E → A–D (A2a)
  Figura 4  antigua 3A, 3B, 3D, 3E → A–D (D1)
  Figura 5  antigua Figura 4 (optogenética), sin cambios
  Supl. 1   sin cambios; Supl. 2 = antigua Supl. 3 (la de regresiones se quita)
Salida: results/figures/v5/ (PNG a 300 dpi del lienzo y PDF).
"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
OUT = FIG / "v5"
ESQ = ROOT / "docs" / "figuras"


def compose(W, H, items, letters, out, texts=(), lines=(), align="center"):
    """items: lista de (archivo, (x0, y0, x1, y1), recorte opcional (x0, y0, x1, y1) en píxeles de la imagen)."""
    fig = plt.figure(figsize=(W / 100, H / 100))
    for path, (x0, y0, x1, y1), crop in items:
        img = mpimg.imread(path)
        if crop is not None:
            a, b, c, d = crop
            img = img[b:d, a:c]
        h, w = img.shape[:2]
        s = min((x1 - x0) / w, (y1 - y0) / h)
        bw, bh = w * s, h * s
        cx = x0 if align == "left" else x0 + ((x1 - x0) - bw) / 2
        cy = y0 + ((y1 - y0) - bh) / 2
        ax = fig.add_axes([cx / W, 1 - (cy + bh) / H, bw / W, bh / H])
        ax.imshow(img, interpolation="lanczos")
        ax.axis("off")
    for t, (x, y) in letters.items():
        fig.text(x / W, 1 - y / H, t, fontsize=26, fontweight="bold", va="center", ha="center")
    for t, (x, y), kw in texts:
        fig.text(x / W, 1 - y / H, t, va="center", ha="center", **kw)
    for (xa, xb, y) in lines:
        fig.add_artist(plt.Line2D([xa / W, xb / W], [1 - y / H] * 2, color="k", lw=1))
    fig.savefig(OUT / f"{out}.png", dpi=300)
    fig.savefig(OUT / f"{out}.pdf")
    plt.close(fig)
    print(out, "ok")


def row(y, h, specs, W=2000, gap=60, margin=130):
    """Coloca paneles en una fila centrada con alto común h. specs: (archivo, recorte, letra, alto relativo).
    Devuelve (items, letras, cajas)."""
    from PIL import Image
    widths = []
    for path, crop, _, hr in specs:
        if crop is not None:
            w0, h0 = crop[2] - crop[0], crop[3] - crop[1]
        else:
            w0, h0 = Image.open(path).size
        widths.append(h * hr * w0 / h0)
    total = sum(widths) + gap * (len(specs) - 1)
    assert total <= W - 2 * margin + 1, f"fila demasiado ancha: {total:.0f}"
    x = (W - total) / 2
    items, letters, boxes = [], {}, []
    for (path, crop, letter, hr), w in zip(specs, widths):
        hh = h * hr
        y0 = y + (h - hh)
        items.append((path, (x, y0, x + w, y0 + hh), crop))
        boxes.append((x, y0, x + w, y0 + hh))
        if letter:
            letters[letter] = (x - 8, y + 10)
        x += w + gap
    return items, letters, boxes


ESQ1 = OUT / "_Fig1_esquemas_sin_letras.png"   # 1710 × 360; columnas en blanco en x ≈ 647–667 (A|B) y 1015–1025 (B|C)
LETTERS_ESQ1 = [(9, 18, 35, 43), (672, 11, 692, 36), (1030, 9, 1051, 34)]   # letras A, B, C del Word (x0, y0, x1, y1)


def clean_esq1():
    """Copia del esquema de la Fig. 1 del Word sin sus letras de panel (se reetiquetan al armar)."""
    from PIL import Image, ImageDraw
    OUT.mkdir(parents=True, exist_ok=True)
    im = Image.open(ESQ / "Fig1_A-C_esquemas.png").convert("RGB")
    dr = ImageDraw.Draw(im)
    for x0, y0, x1, y1 in LETTERS_ESQ1:
        dr.rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), fill="white")
    im.save(ESQ1)
CROP_A, CROP_B, CROP_TASK = (0, 0, 652, 360), (662, 0, 1018, 360), (1022, 0, 1710, 360)
CROP_TASK_TABLA = (1022, 0, 1395, 360)          # sin la ilustración del ratón
MOUSE = ROOT / "docs" / "figuras" / "raton_headfixed.png"


def fig1():
    """Conducta en adquisición: A tarea (antigua 1C), B raster (1D), C lamidas (1E), D volumen (1F)."""
    d = FIG / "fig1"
    clean_esq1()
    # 1A: línea de tiempo y tabla del esquema del Word + dibujo propio del montaje (scripts/draw_mouse.py), que sustituye
    # la ilustración del ratón tomada de otro artículo
    i1, l1, _ = row(20, 480, [(ESQ1, CROP_TASK_TABLA, "A", 1), (MOUSE, None, None, 0.76), (d / "panel_D.png", None, "B", 1)],
                    gap=40)
    i2, l2, _ = row(540, 560, [(d / "panel_E.png", None, "C", 1), (d / "panel_F.png", None, "D", 1)])
    compose(2000, 1120, i1 + i2, {**l1, **l2}, "Figura1")


def fig2():
    """Señal en adquisición: A expresión e histología (antigua 1A), B fibras (1B), C trazos (1G), D ventanas (1H),
    E 470 vs 410 (1I), F partición de varianza (1J), G desempeño del modelo (1K)."""
    d = FIG / "fig1"
    clean_esq1()
    i1, l1, bx = row(20, 300, [(ESQ1, CROP_A, "A", 1), (ESQ1, CROP_B, "B", 1),
                               (d / "panel_G_A2a_v5.png", None, "C", 0.85), (d / "panel_G_D1_v5.png", None, None, 0.85)],
                     gap=45)
    i2, l2, _ = row(360, 420, [(d / "panel_H_v5.png", None, "D", 1), (d / "panel_I_v5.png", None, "E", 1)])
    i3, l3, _ = row(810, 440, [(d / "panel_J.png", None, "F", 1), (d / "panel_K.png", None, "G", 1)], gap=80)
    texts, lines = [], []
    for t, (x0, y0, x1, y1) in zip(("A2a - Cre", "D1 - Cre"), bx[2:]):
        texts.append((t, ((x0 + x1) / 2 + 20, y0 - 26), dict(fontsize=15, fontweight="bold")))
        lines.append((x0 + 40, x1, y0 - 8))
    compose(2000, 1270, i1 + i2 + i3, {**l1, **l2, **l3}, "Figura2", texts, lines)


def reversal(src_dir, esq, out, cut):
    """A–B del esquema del Word (sin C), y debajo los paneles D y E de la versión de envío, como C y D."""
    abc = mpimg.imread(esq)
    # cut: columna en blanco entre B y C del esquema (A2a: 1105–1163; D1: 1087–1141)
    items = [(esq, (170, 30, 1880, 450), (0, 0, cut, abc.shape[0])),
             (src_dir / "panel_D_envio.png", (170, 465, 1880, 850), None),
             (src_dir / "panel_E_envio.png", (170, 865, 1880, 1465), None)]
    letters = {"C": (185, 478), "D": (185, 878)}
    compose(2000, 1475, items, letters, out)


def export():
    """TIFF LZW a 17.6 cm de ancho (results/figures/v5/tiff), vistas previas a 300 dpi y un PDF con todas (v5/preview)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    W_CM = 17.6
    (OUT / "tiff").mkdir(exist_ok=True)
    (OUT / "preview").mkdir(exist_ok=True)
    names = {"Figure1": "Figura1", "Figure2": "Figura2", "Figure3": "Figura3", "Figure4": "Figura4", "Figure5": "Figura5",
             "FigureS1": "FigS1", "FigureS2": "FigS2", "FigureS3": "FigS3"}
    pages = []
    for k, src in names.items():
        im = Image.open(OUT / f"{src}.png").convert("RGB")
        dpi = im.size[0] / (W_CM / 2.54)
        im.save(OUT / "tiff" / f"{k}.tif", compression="tiff_lzw", dpi=(dpi, dpi))
        w = round(W_CM / 2.54 * 300)
        pv = im.resize((w, round(im.size[1] * w / im.size[0])), Image.LANCZOS)
        pv.save(OUT / "preview" / f"{k}_17.6cm_300dpi.png", dpi=(300, 300))
        pages.append(pv)
        print(k, im.size, f"{dpi:.0f} dpi; alto {im.size[1] / dpi * 2.54:.1f} cm")
    pages[0].save(OUT / "preview" / "Figuras_envio_v5.pdf", save_all=True, append_images=pages[1:], resolution=300)


def main(which=None):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"1": fig1, "2": fig2,
            "3": lambda: reversal(FIG / "fig2", ESQ / "Fig2_A-C_esquemas.png", "Figura3", 1125),
            "4": lambda: reversal(FIG / "fig3", ESQ / "Fig3_A-C_esquemas.png", "Figura4", 1100)}
    for k, f in jobs.items():
        if which in (None, k):
            f()
    if which in (None, "5", "S"):
        shutil.copy(FIG / "fig4" / "Figura4.png", OUT / "Figura5.png")
        shutil.copy(FIG / "figS" / "FigS1.png", OUT / "FigS1.png")
        shutil.copy(FIG / "figS" / "FigS2_coseno.png", OUT / "FigS2.png")     # coseno (vuelve el 2026-12-01)
        shutil.copy(FIG / "figS" / "FigS3.png", OUT / "FigS3.png")            # genotipo por sesión
        print("Figura5, FigS1–S3 copiadas")
    if which in (None, "export"):
        export()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

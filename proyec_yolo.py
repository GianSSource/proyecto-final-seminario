# Instala lo necesario solo si falta (funciona en Colab y en un .py normal)
import importlib.util
import subprocess
import sys

for _mod, _pkg in (("ultralytics", "ultralytics"), ("gradio", "gradio"),
                   ("matplotlib", "matplotlib"), ("openpyxl", "openpyxl"),
                   ("reportlab", "reportlab"), ("imageio_ffmpeg", "imageio-ffmpeg")):
    if importlib.util.find_spec(_mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

import colorsys
import html
import io
import os
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from ultralytics import YOLO

_EN_COLAB = "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules
if _EN_COLAB:
    try:
        gr.close_all()
    except Exception:
        pass

USE_HALF = torch.cuda.is_available()
DEVICE = 0 if USE_HALF else "cpu"

# ---------------------------------------------------------------- Modelos
MODELOS_BASE = ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"]
PERSONALIZADO = "Personalizado (.pt)"
OPCIONES_MODELO = MODELOS_BASE + [PERSONALIZADO]

# Formatos que aparecen en el menú de descargas
ET_CSV = "CSV (.csv)"
ET_XLSX = "Excel (.xlsx)"
ET_PDF = "PDF (.pdf)"
ET_ZIP = "ZIP con imágenes (.zip)"
OPCIONES_DESCARGA = [ET_XLSX, ET_PDF, ET_CSV, ET_ZIP]


@lru_cache(maxsize=3)
def _cargar(ref):
    return YOLO(ref)


def obtener_modelo(nombre, archivo_pt=None):
    if nombre == PERSONALIZADO:
        if not archivo_pt:
            raise gr.Error("Sube tu archivo .pt para usar un modelo personalizado.")
        ref = archivo_pt
    else:
        ref = nombre
    try:
        return _cargar(ref)
    except Exception as e:
        raise gr.Error(f"No se pudo cargar el modelo: {e}")

# ---------------------------------------------------------------- Paleta (RGB)
TINTA = (23, 23, 23)       # #171717
PAPEL = (250, 250, 250)    # #FAFAFA
ACENTO = (37, 99, 235)     # #2563EB
ALERTA = (220, 38, 38)     # #DC2626


def _color_de_clase(cid):
    """Color fijo por clase: el mismo id siempre da el mismo color."""
    h = (int(cid) * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.75, 0.85)
    return (int(r * 255), int(g * 255), int(b * 255))


COLUMNAS = ["Imagen", "Total objetos", "Conf. promedio", "Alerta cupo", "Detalle por clase"]

# ---------------------------------------------------------------- Tema
tema = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_lg,
    spacing_size=gr.themes.sizes.spacing_md,
).set(
    body_background_fill="#F8FAFC", body_text_color="#0F172A",
    body_text_color_subdued="#64748B",
    block_background_fill="#FFFFFF", block_border_color="#E2E8F0",
    block_border_width="1px", block_shadow="none",
    block_label_text_color="#475569", block_title_text_color="#0F172A",
    input_background_fill="#F8FAFC", input_border_color="#E2E8F0",
    button_primary_background_fill="#2563EB",
    button_primary_background_fill_hover="#1D4ED8",
    button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#FFFFFF",
    button_secondary_background_fill_hover="#F1F5F9",
    button_secondary_text_color="#0F172A",
    button_secondary_border_color="#E2E8F0",
    table_even_background_fill="#FFFFFF", table_odd_background_fill="#F8FAFC",
    table_border_color="#E2E8F0",
    body_background_fill_dark="#0B0F17", body_text_color_dark="#F8FAFC",
    body_text_color_subdued_dark="#94A3B8",
    block_background_fill_dark="#131824", block_border_color_dark="#232B3D",
    block_label_text_color_dark="#94A3B8", block_title_text_color_dark="#F8FAFC",
    input_background_fill_dark="#0F141F", input_border_color_dark="#232B3D",
    button_primary_background_fill_dark="#3B82F6",
    button_primary_background_fill_hover_dark="#2563EB",
    button_primary_text_color_dark="#FFFFFF",
    button_secondary_background_fill_dark="#1B2232",
    button_secondary_background_fill_hover_dark="#232B3D",
    button_secondary_text_color_dark="#F8FAFC",
    button_secondary_border_color_dark="#232B3D",
    table_even_background_fill_dark="#131824", table_odd_background_fill_dark="#0F141F",
    table_border_color_dark="#232B3D",
)

css = """
:root {
    --fondo: #F8FAFC;
    --superficie: #FFFFFF;
    --superficie-2: #F1F5F9;
    --texto: #0F172A;
    --suave: #64748B;
    --linea: #E2E8F0;
    --acento: #2563EB;
    --acento-suave: rgba(37, 99, 235, 0.10);
    --sombra: 0 1px 2px rgba(15, 23, 42, 0.04), 0 6px 18px rgba(15, 23, 42, 0.03);
}
.dark {
    --fondo: #0B0F17;
    --superficie: #131824;
    --superficie-2: #1B2232;
    --texto: #F8FAFC;
    --suave: #94A3B8;
    --linea: #232B3D;
    --acento: #3B82F6;
    --acento-suave: rgba(59, 130, 246, 0.14);
    --sombra: 0 1px 2px rgba(0, 0, 0, 0.30), 0 8px 24px rgba(0, 0, 0, 0.28);
}

.gradio-container {
    max-width: 1220px !important;
    margin: 0 auto !important;
    padding: 0 20px 36px !important;
    background: var(--fondo) !important;
}
footer { display: none !important; }

/* Encabezado */
.barra {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 24px 0 16px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--linea);
}
.encabezado-top {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 6px;
}
.badge-sistema {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.03em;
    color: var(--acento);
    background: var(--acento-suave);
    padding: 3px 10px;
    border-radius: 999px;
}
.badge-sistema .punto {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--acento);
}
.encabezado h1 {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.025em;
    margin: 0;
    color: var(--texto);
    line-height: 1.2;
}
.encabezado p {
    font-size: 14px;
    color: var(--suave);
    margin: 4px 0 0;
}

#btn-tema {
    flex: 0 0 auto;
    width: 40px;
    height: 40px;
    padding: 0;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: var(--superficie);
    color: var(--texto);
    border: 1px solid var(--linea);
    border-radius: 12px;
    box-shadow: var(--sombra);
    transition: border-color .15s, color .15s, transform .15s, background-color .15s;
}
#btn-tema:hover { border-color: var(--acento); color: var(--acento); transform: translateY(-1px); }
#btn-tema svg { width: 19px; height: 19px; display: block; }
#btn-tema .sol { display: none; }
.dark #btn-tema .sol { display: block; }
.dark #btn-tema .luna { display: none; }

/* Tarjeta superior de modelo y parámetros */
.panel-modelo {
    background: var(--superficie) !important;
    border: 1px solid var(--linea) !important;
    border-radius: 16px !important;
    padding: 16px 18px !important;
    margin: 0 0 18px !important;
    box-shadow: var(--sombra) !important;
    gap: 12px !important;
}
.acordeon-ajustes {
    border-radius: 12px !important;
    border: 1px solid var(--linea) !important;
    background: var(--fondo) !important;
}
.panel-lateral {
    background: var(--superficie);
    border: 1px solid var(--linea);
    border-radius: 16px;
    padding: 16px;
    box-shadow: var(--sombra);
    gap: 12px !important;
}
.caja-exportar {
    margin-top: 4px;
    padding-top: 12px;
    border-top: 1px solid var(--linea);
    gap: 10px !important;
}
.subtitulo-seccion {
    font-size: 13px;
    color: var(--suave);
    margin: 0 0 8px;
}

/* Botones principales y de descarga */
button.primary {
    font-weight: 600 !important;
    border-radius: 12px !important;
    transition: transform .12s ease, box-shadow .15s ease, background-color .15s ease !important;
}
button.primary:hover:not([disabled]) {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.22);
}

#btn-descarga, #btn-descarga button {
    background: #059669 !important;
    border-color: #059669 !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    transition: background-color .15s, transform .12s, opacity .15s !important;
}
#btn-descarga:hover:not([disabled]), #btn-descarga button:hover:not([disabled]) {
    background: #047857 !important;
    border-color: #047857 !important;
    transform: translateY(-1px);
}
.dark #btn-descarga, .dark #btn-descarga button {
    background: #10B981 !important;
    border-color: #10B981 !important;
    color: #052E16 !important;
}
.dark #btn-descarga:hover:not([disabled]), .dark #btn-descarga button:hover:not([disabled]) {
    background: #34D399 !important;
    border-color: #34D399 !important;
}
#tab-imagenes:not(:has(#archivo-descarga a[href])) #btn-descarga {
    opacity: 0.42;
    pointer-events: none;
}
#archivo-descarga:not(:has(a[href])) {
    display: none !important;
}

/* Tarjetas KPI */
.metricas {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 0 0 8px;
}
.metrica {
    background: var(--superficie);
    border: 1px solid var(--linea);
    border-radius: 14px;
    padding: 14px 16px;
    min-width: 0;
    box-shadow: var(--sombra);
    transition: border-color .15s ease;
}
.metrica:not(.vacia):hover { border-color: var(--acento); }
.metrica .etiqueta {
    font-size: 11.5px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--suave);
}
.metrica .valor {
    font-size: 26px;
    font-weight: 700;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: var(--texto);
    margin-top: 6px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.metrica .valor.chico { font-size: 15px; font-weight: 600; line-height: 36px; }
.metrica.vacia .valor { color: var(--linea); }
.nota-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 12px;
    font-weight: 500;
    color: var(--suave);
    background: var(--superficie-2);
    border: 1px solid var(--linea);
    border-radius: 999px;
    padding: 3px 10px;
    margin: 0 0 8px;
}

/* Galería y pestañas */
#galeria {
    border-radius: 14px !important;
    background: var(--superficie) !important;
    border: 1px solid var(--linea) !important;
}
#galeria .grid-wrap { max-height: 520px; overflow-y: auto; padding: 8px; }
#galeria .thumbnail-item {
    aspect-ratio: 4 / 3 !important;
    border-radius: 10px !important;
    border: 1px solid var(--linea) !important;
    overflow: hidden !important;
    transition: transform .15s ease, border-color .15s ease !important;
}
#galeria .thumbnail-item:hover {
    border-color: var(--acento) !important;
    transform: translateY(-2px);
}

.tab-nav {
    border-bottom: 1px solid var(--linea) !important;
    gap: 6px !important;
    margin-bottom: 12px !important;
}
button[role="tab"] {
    font-weight: 500 !important;
    font-size: 14px !important;
    padding: 8px 14px !important;
    border-radius: 10px 10px 0 0 !important;
    transition: color .15s, background-color .15s !important;
}
button[role="tab"][aria-selected="true"] {
    color: var(--acento) !important;
    border-color: var(--acento) !important;
    font-weight: 600 !important;
}
button:focus-visible { outline: 2px solid var(--acento); outline-offset: 2px; }

@media (max-width: 820px) { .metricas { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 520px) { .barra { flex-direction: column; align-items: flex-start; } }
"""

JS_INICIO = """
() => {
    const aplicarModo = (oscuro) => {
        document.documentElement.classList.toggle('dark', oscuro);
        document.body.classList.toggle('dark', oscuro);
    };
    const etiqueta = () => {
        const b = document.querySelector('#btn-tema');
        if (!b) return;
        const texto = document.body.classList.contains('dark') ? 'Cambiar a modo día' : 'Cambiar a modo noche';
        b.setAttribute('aria-label', texto); b.title = texto;
    };
    let modo = 'dia';
    try { modo = localStorage.getItem('tema-detector') || 'dia'; } catch (e) {}
    aplicarModo(modo === 'noche');
    etiqueta();

    if (!window.__temaListo) {
        window.__temaListo = true;
        document.addEventListener('click', (ev) => {
            if (!ev.target.closest('#btn-tema')) return;
            const oscuro = !document.body.classList.contains('dark');
            aplicarModo(oscuro);
            try { localStorage.setItem('tema-detector', oscuro ? 'noche' : 'dia'); } catch (e) {}
            etiqueta();
        });
    }
}
"""

BOTON_TEMA = (
    '<button id="btn-tema" type="button" aria-label="Cambiar a modo noche" title="Cambiar a modo noche">'
    '<svg class="luna" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 3c.132 0 .263 0 .393 0a7.5 7.5 0 0 0 7.92 12.446a9 9 0 1 1 -8.313 -12.454z"/></svg>'
    '<svg class="sol" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="4"/>'
    '<path d="M3 12h1m8 -9v1m8 8h1m-9 8v1m-6.4 -15.4l.7 .7m12.1 -.7l-.7 .7m0 11.4l.7 .7m-12.1 -.7l-.7 .7"/></svg>'
    "</button>"
)

# ---------------------------------------------------------------- Utilidades
def _limpiar_viejos(horas=3):
    """Borra carpetas temporales de ejecuciones anteriores."""
    limite = time.time() - horas * 3600
    for p in Path(tempfile.gettempdir()).glob("yolo_*"):
        try:
            if p.is_dir() and p.stat().st_mtime < limite:
                shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass


def _ids_filtro(seleccion, names):
    if not seleccion:
        return None
    elegidas = set(seleccion)
    ids = [cid for cid, n in names.items() if n in elegidas]
    return ids or None


def _leer_imagen_rgb(ruta):
    """Lee una imagen soportando rutas Unicode en Windows y orientación EXIF."""
    try:
        with Image.open(ruta) as im:
            return np.array(ImageOps.exif_transpose(im).convert("RGB"))
    except Exception:
        return None


def _contar(res):
    """Cuenta objetos por clase en un resultado de YOLO."""
    conteo = Counter()
    if res.boxes is not None and len(res.boxes) > 0:
        for cid in res.boxes.cls.int().cpu().tolist():
            conteo[res.names.get(cid, str(cid))] += 1
    return conteo


def _tarjetas(imagenes=None, total=None, promedio=None, mayor=None, nota=""):
    vacia = imagenes is None
    datos = [
        ("Imágenes", "—" if vacia else imagenes, ""),
        ("Objetos detectados", "—" if vacia else total, ""),
        ("Promedio / imagen", "—" if vacia else f"{promedio:.1f}", ""),
        ("Mayor conteo", "—" if vacia else html.escape(str(mayor)), "chico"),
    ]
    clase = "metrica vacia" if vacia else "metrica"
    celdas = "".join(
        f'<div class="{clase}"><div class="etiqueta">{e}</div><div class="valor {c}">{v}</div></div>'
        for e, v, c in datos
    )
    extra = f'<div class="nota-chip">{html.escape(nota)}</div>' if nota else ""
    return f'<div class="metricas">{celdas}</div>{extra}'


_RUTAS_FUENTE = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",
    "arialbd.ttf",
]


@lru_cache(maxsize=16)
def _fuente(tam):
    for ruta in _RUTAS_FUENTE:
        try:
            return ImageFont.truetype(ruta, tam)
        except Exception:
            continue
    return ImageFont.load_default(size=tam)


def _etiqueta(draw, xy, texto, fuente, fondo, pad, radio=4):
    x, y = xy
    l, t, r, b = draw.textbbox((0, 0), texto, font=fuente)
    caja = (x, y, x + (r - l) + pad * 2, y + (b - t) + pad * 2)
    draw.rounded_rectangle(caja, radius=radio, fill=fondo)
    texto_color = TINTA if (0.299 * fondo[0] + 0.587 * fondo[1] + 0.114 * fondo[2]) > 160 else PAPEL
    draw.text((x + pad - l, y + pad - t), texto, font=fuente, fill=texto_color)
    return caja


def _dibujar(img_rgb, res, total, grosor, supera, track_ids=None):
    """Dibuja cajas y etiquetas sobre un arreglo RGB; devuelve RGB.
    Si track_ids no es None, añade el ID de seguimiento a cada etiqueta.
    """
    img = Image.fromarray(img_rgb)
    w, h = img.size
    lado = min(w, h)
    tam = max(14, int(lado * 0.032))
    pad = max(4, tam // 3)
    linea = max(int(grosor), int(round(int(grosor) * lado / 700)))
    radio = max(4, linea * 2)
    fuente = _fuente(tam)
    d = ImageDraw.Draw(img)

    if res.boxes is not None:
        ids_track = (res.boxes.id.int().cpu().tolist()
                     if track_ids is not None and res.boxes.id is not None else None)
        for i, caja in enumerate(res.boxes):
            x1, y1, x2, y2 = map(int, caja.xyxy[0].tolist())
            cid = int(caja.cls)
            color = _color_de_clase(cid)
            nombre_clase = res.names.get(cid, cid)
            conf_txt = f"{float(caja.conf):.2f}"
            if ids_track is not None:
                texto = f"#{ids_track[i]} {nombre_clase} {conf_txt}"
            else:
                texto = f"{nombre_clase} {conf_txt}"
            d.rounded_rectangle((x1, y1, x2, y2), radius=radio, outline=color, width=linea)
            l, t, r, b = d.textbbox((0, 0), texto, font=fuente)
            alto_chip = (b - t) + pad * 2
            y_chip = y1 - alto_chip if y1 - alto_chip >= 0 else y1
            _etiqueta(d, (x1, y_chip), texto, fuente, color, pad, radio=max(4, pad))

    borde = ALERTA if supera else ACENTO
    margen = max(10, tam // 2)
    radio_hud = max(6, tam // 3)
    caja = _etiqueta(d, (margen, margen), f"Total: {total}", _fuente(int(tam * 1.25)), TINTA, pad * 2, radio=radio_hud)
    d.rounded_rectangle(caja, radius=radio_hud, outline=borde, width=max(2, linea))
    return np.array(img)


def _grafico(conteo, names, titulo="Objetos por clase"):
    """Barras horizontales con el color de cada clase.

    Devuelve una imagen PIL y cierra la figura de matplotlib para no
    acumular memoria en cada ejecución.
    """
    gris = "#64748B"
    items = sorted(conteo.items(), key=lambda kv: kv[1], reverse=True)[:15]
    fig, ax = plt.subplots(figsize=(7.2, max(2.6, 0.44 * max(len(items), 1) + 1.3)))
    try:
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        if not items:
            ax.text(0.5, 0.5, "Sin detecciones", ha="center", va="center", color=gris, fontsize=13)
            ax.axis("off")
        else:
            inv = {n: c for c, n in names.items()}
            nombres = [k for k, _ in items][::-1]
            valores = [v for _, v in items][::-1]
            colores = [tuple(c / 255 for c in _color_de_clase(inv.get(n, 0))) for n in nombres]
            barras = ax.barh(nombres, valores, color=colores, height=0.58)
            ax.bar_label(barras, padding=6, color=gris, fontsize=10, fontweight="bold")
            ax.set_title(titulo, color=gris, fontsize=12, fontweight="bold", loc="left", pad=12)
            ax.tick_params(axis="y", colors=gris, length=0, labelsize=10)
            ax.tick_params(axis="x", bottom=False, labelbottom=False)
            ax.set_xlim(0, max(valores) * 1.18)
            ax.xaxis.grid(True, linestyle="--", linewidth=0.7, color=gris, alpha=0.18)
            ax.set_axisbelow(True)
            for s in ax.spines.values():
                s.set_visible(False)
            fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=160, transparent=True, bbox_inches="tight")
    finally:
        plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


# ---------------------------------------------------------------- Exportar: Excel y PDF
def _guardar_excel(df, conteo_global, ruta):
    """Crea el Excel con dos hojas: resultados por imagen y total por clase."""
    resumen = pd.DataFrame(
        sorted(conteo_global.items(), key=lambda kv: kv[1], reverse=True),
        columns=["Clase", "Total"],
    )
    with pd.ExcelWriter(ruta, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Resultados", index=False)
        resumen.to_excel(w, sheet_name="Resumen por clase", index=False)
        for hoja in w.sheets.values():
            for col in hoja.columns:
                ancho = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                hoja.column_dimensions[col[0].column_letter].width = min(ancho + 3, 60)


def _guardar_pdf(df, grafico_pil, mapa, ruta, carpeta, nota):
    """Crea un informe PDF: resumen, gráfico, tabla y las imágenes anotadas."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image as RLImage, KeepTogether, PageBreak,
                                    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

    estilos = getSampleStyleSheet()
    celda = ParagraphStyle("celda", parent=estilos["BodyText"], fontSize=8, leading=10)
    cabecera = ParagraphStyle("cabecera", parent=celda, textColor=colors.white, fontName="Helvetica-Bold")

    n = len(df)
    total = int(df["Total objetos"].sum()) if n else 0
    promedio = total / n if n else 0.0

    historia = [
        Paragraph("Informe de detección de objetos", estilos["Title"]),
        Paragraph(html.escape(nota), estilos["Normal"]),
        Spacer(1, 0.3 * cm),
        Paragraph(f"Imágenes: {n} · Objetos detectados: {total} · Promedio por imagen: {promedio:.1f}",
                  estilos["Normal"]),
        Spacer(1, 0.5 * cm),
    ]

    if grafico_pil is not None:
        fondo = Image.new("RGB", grafico_pil.size, (255, 255, 255))
        fondo.paste(grafico_pil, mask=grafico_pil.split()[3])
        buf = io.BytesIO()
        fondo.save(buf, format="PNG")
        buf.seek(0)
        ancho, alto_max = 13 * cm, 9 * cm
        alto = ancho * fondo.height / fondo.width
        if alto > alto_max:
            ancho, alto = ancho * alto_max / alto, alto_max
        historia += [RLImage(buf, width=ancho, height=alto), Spacer(1, 0.5 * cm)]

    filas = [[Paragraph(c, cabecera) for c in COLUMNAS]]
    for _, fila in df.iterrows():
        filas.append([Paragraph(html.escape(str(fila[c])), celda) for c in COLUMNAS])
    tabla = Table(filas, colWidths=[4 * cm, 2 * cm, 2 * cm, 3 * cm, 6 * cm], repeatRows=1)
    tabla.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E5E5E5")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FAFAFA")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    historia.append(tabla)

    if mapa:
        historia += [PageBreak(), Paragraph("Imágenes analizadas", estilos["Heading2"])]
        for i, (clave, p) in enumerate(mapa.items()):
            im = Image.open(p).convert("RGB")
            im.thumbnail((1400, 1400))
            peq = carpeta / f"pdf_{i:03d}.jpg"
            im.save(peq, quality=85)
            esc = min((17 * cm) / im.width, (12 * cm) / im.height)
            historia.append(KeepTogether([
                Paragraph(html.escape(clave), estilos["Heading4"]),
                RLImage(str(peq), width=im.width * esc, height=im.height * esc),
                Spacer(1, 0.5 * cm),
            ]))

    doc = SimpleDocTemplate(str(ruta), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm,
                            title="Informe de detección de objetos")
    doc.build(historia)


def _inferir(model, img_bgr, confianza, iou, imgsz, ids, tracking=False):
    """Ejecuta YOLO sobre un cuadro BGR; con tracking=True asigna IDs persistentes y estables."""
    kw = dict(conf=float(confianza), iou=float(iou), imgsz=int(imgsz),
              classes=ids, device=DEVICE, verbose=False)
    if USE_HALF:
        kw["half"] = True
    if tracking:
        return model.track(img_bgr, persist=True, tracker="bytetrack.yaml", **kw)[0]
    return model(img_bgr, **kw)[0]


def _ffmpeg_exe():
    """Devuelve la ruta al binario ffmpeg del sistema o el incluido en imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


# ---------------------------------------------------------------- Modelo / clases
def al_cambiar_modelo(nombre, archivo_pt):
    es_custom = nombre == PERSONALIZADO
    if es_custom and not archivo_pt:
        return gr.update(visible=True), gr.update(choices=[], value=[])
    gr.Info(f"Cargando {nombre}…")
    m = obtener_modelo(nombre, archivo_pt)
    return gr.update(visible=es_custom), gr.update(choices=sorted(set(m.names.values())), value=[])


# ---------------------------------------------------------------- Imágenes
def procesar_imagenes(archivos, nombre_modelo, archivo_pt, confianza, iou, imgsz,
                      clases_sel, umbral_alerta, grosor, tracking=False, progress=gr.Progress()):
    # Salidas: galería, tabla, rutas de descarga, formato, botón, visor, selector, resumen, gráfico, mapa
    vacio = ([], pd.DataFrame(columns=COLUMNAS), {},
             gr.update(choices=OPCIONES_DESCARGA, value=OPCIONES_DESCARGA[0]),
             None, None,
             gr.update(choices=[], value=None), _tarjetas(), None, {})
    if not archivos:
        gr.Warning("Sube una o más imágenes para procesar.")
        return vacio

    _limpiar_viejos()
    model = obtener_modelo(nombre_modelo, archivo_pt)
    ids = _ids_filtro(clases_sel, model.names)
    umbral = int(umbral_alerta or 0)
    carpeta = Path(tempfile.mkdtemp(prefix="yolo_"))

    galeria, mapa, filas = [], {}, []
    conteo_global = Counter()
    total_general, max_nombre, max_conteo = 0, "N/A", -1

    total_pasos = len(archivos) + 2
    for i, ruta in enumerate(archivos):
        progress((i, total_pasos), desc=f"Analizando imagen {i + 1}/{len(archivos)}…")
        nombre = Path(ruta).name
        img_rgb = _leer_imagen_rgb(ruta)

        if img_rgb is None:
            filas.append({"Imagen": nombre, "Total objetos": 0, "Conf. promedio": 0.0,
                          "Alerta cupo": "Error de lectura", "Detalle por clase": "No se pudo leer"})
            continue

        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        res = _inferir(model, img_bgr, confianza, iou, imgsz, ids, tracking=tracking)

        conteo = _contar(res)
        conf_prom = 0.0
        if res.boxes is not None and len(res.boxes) > 0:
            conf_prom = round(float(np.mean(res.boxes.conf.float().cpu().numpy())), 3)

        total = sum(conteo.values())
        total_general += total
        conteo_global.update(conteo)
        supera = umbral > 0 and total >= umbral
        alerta = ("Supera umbral" if supera else "Dentro de umbral") if umbral > 0 else "Sin umbral"

        clave = nombre if nombre not in mapa else f"{i + 1}_{nombre}"
        if total > max_conteo:
            max_conteo, max_nombre = total, f"{clave} ({total})"

        anotada = _dibujar(img_rgb, res, total, grosor, supera)
        destino = carpeta / f"{i:03d}_{Path(nombre).stem}_det.jpg"
        Image.fromarray(anotada).save(destino, quality=92)

        galeria.append((str(destino), f"{clave} · {total} objetos · conf {conf_prom:.2f}"))
        mapa[clave] = str(destino)
        filas.append({"Imagen": clave, "Total objetos": total, "Conf. promedio": conf_prom,
                      "Alerta cupo": alerta,
                      "Detalle por clase": ", ".join(f"{c}: {n}" for c, n in conteo.items()) or "Sin detecciones"})

    progress((len(archivos), total_pasos), desc="Generando gráfico y tablas…")
    df = pd.DataFrame(filas, columns=COLUMNAS)
    n = len(df)
    nombre_usado = Path(archivo_pt).name if nombre_modelo == PERSONALIZADO else nombre_modelo
    nota = f"Modelo: {nombre_usado} · Dispositivo: {'GPU CUDA' if USE_HALF else 'CPU'}"
    grafico = _grafico(conteo_global, model.names)

    # --- Archivos de descarga (cada uno falla por separado sin romper los demás)
    rutas = {}

    ruta_csv = carpeta / "resultados.csv"
    df.to_csv(ruta_csv, index=False)
    rutas[ET_CSV] = str(ruta_csv)

    ruta_xlsx = carpeta / "resultados.xlsx"
    try:
        _guardar_excel(df, conteo_global, ruta_xlsx)
        rutas[ET_XLSX] = str(ruta_xlsx)
    except Exception as e:
        ruta_xlsx = None
        gr.Warning(f"No se pudo crear el Excel: {e}")

    progress((len(archivos) + 1, total_pasos), desc="Creando informe PDF y ZIP…")
    ruta_pdf = carpeta / "informe.pdf"
    try:
        _guardar_pdf(df, grafico, mapa, ruta_pdf, carpeta, nota)
        rutas[ET_PDF] = str(ruta_pdf)
    except Exception as e:
        ruta_pdf = None
        gr.Warning(f"No se pudo crear el PDF: {e}")

    if mapa:
        ruta_zip = carpeta / "imagenes_anotadas.zip"
        with zipfile.ZipFile(ruta_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for p in mapa.values():
                z.write(p, arcname=Path(p).name)
            z.write(ruta_csv, arcname="resultados.csv")
            if ruta_xlsx:
                z.write(ruta_xlsx, arcname="resultados.xlsx")
            if ruta_pdf:
                z.write(ruta_pdf, arcname="informe.pdf")
        rutas[ET_ZIP] = str(ruta_zip)

    disponibles = [e for e in OPCIONES_DESCARGA if e in rutas]
    elegido = disponibles[0] if disponibles else None

    opciones = list(mapa.keys())
    primera = mapa[opciones[0]] if opciones else None
    return (
        galeria, df, rutas,
        gr.update(choices=disponibles or OPCIONES_DESCARGA, value=elegido),
        rutas.get(elegido),
        primera,
        gr.update(choices=opciones, value=opciones[0] if opciones else None),
        _tarjetas(n, total_general, (total_general / n) if n else 0.0, max_nombre, nota),
        grafico, mapa,
    )


def seleccionar_galeria(evt: gr.SelectData, mapa):
    """Sincroniza el clic en una miniatura de la galería con Vista ampliada."""
    if not mapa or evt is None or evt.index is None:
        return gr.update(), None
    claves = list(mapa.keys())
    if 0 <= evt.index < len(claves):
        clave = claves[evt.index]
        return clave, mapa[clave]
    return gr.update(), None


# ---------------------------------------------------------------- Video
def procesar_video(ruta_video, nombre_modelo, archivo_pt, confianza, iou, imgsz, clases_sel,
                   umbral_alerta, grosor, max_seg, ancho_max, salto_cuadros=1, tracking=False,
                   progress=gr.Progress()):
    if not ruta_video:
        gr.Warning("Sube un video para procesar.")
        return None, "Sube un video para procesar.", None

    _limpiar_viejos()
    model = obtener_modelo(nombre_modelo, archivo_pt)
    ids = _ids_filtro(clases_sel, model.names)
    umbral = int(umbral_alerta or 0)

    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        gr.Warning("No se pudo abrir el video.")
        return None, "No se pudo abrir el video.", None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or not np.isfinite(fps) or fps <= 0 or fps > 120:
        fps = 25.0
    w0, h0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w0 <= 0 or h0 <= 0:
        cap.release()
        gr.Warning("El video no tiene dimensiones válidas.")
        return None, "El video no tiene dimensiones válidas.", None
    escala = min(1.0, float(ancho_max) / w0)
    w, h = max(2, (int(w0 * escala) // 2) * 2), max(2, (int(h0 * escala) // 2) * 2)  # dimensiones pares para H.264
    total_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    limite = max(1, int(fps * float(max_seg)))
    total = min(total_video, limite) if total_video > 0 else limite

    carpeta = Path(tempfile.mkdtemp(prefix="yolo_"))
    crudo = carpeta / "crudo.mp4"
    final = carpeta / "video_anotado.mp4"
    writer = cv2.VideoWriter(str(crudo), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        shutil.rmtree(carpeta, ignore_errors=True)
        gr.Warning("No se pudo inicializar el escritor de video.")
        return None, "No se pudo inicializar el escritor de video.", None

    salto = max(1, int(salto_cuadros or 1))
    picos, suma_objetos, n, analizados = Counter(), 0, 0, 0
    cuadros_alerta, pico_total = 0, 0
    ultimo_res, ultimo_tot, ultimo_supera = None, 0, False
    ids_unicos = {}   # clase -> set de track IDs únicos vistos
    try:
        while n < limite:
            ok, frame = cap.read()
            if not ok:
                break
            if (w, h) != (w0, h0):
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            if ultimo_res is None or n % salto == 0:
                ultimo_res = _inferir(model, frame, confianza, iou, imgsz, ids, tracking=tracking)
                conteo = _contar(ultimo_res)
                # Conteo de IDs únicos por clase (solo cuando tracking activo)
                if tracking and ultimo_res.boxes is not None and ultimo_res.boxes.id is not None:
                    track_ids_frame = ultimo_res.boxes.id.int().cpu().tolist()
                    clases_frame = ultimo_res.boxes.cls.int().cpu().tolist()
                    for tid, cid in zip(track_ids_frame, clases_frame):
                        clase = ultimo_res.names.get(cid, str(cid))
                        ids_unicos.setdefault(clase, set()).add(tid)
                for c, k in conteo.items():
                    picos[c] = max(picos[c], k)
                ultimo_tot = sum(conteo.values())
                suma_objetos += ultimo_tot
                pico_total = max(pico_total, ultimo_tot)
                ultimo_supera = umbral > 0 and ultimo_tot >= umbral
                if ultimo_supera:
                    cuadros_alerta += 1
                analizados += 1
            anotada = _dibujar(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), ultimo_res, ultimo_tot, grosor,
                               ultimo_supera, track_ids=True if tracking else None)
            writer.write(cv2.cvtColor(anotada, cv2.COLOR_RGB2BGR))
            n += 1
            if n % 5 == 0:
                progress((n, max(total, 1)), desc=f"Cuadro {n}/{total}")
    finally:
        cap.release()
        writer.release()

    if n == 0:
        shutil.rmtree(carpeta, ignore_errors=True)
        return None, "No se pudo leer ningún cuadro del video.", None

    progress((n, max(total, 1)), desc="Convirtiendo a H.264")
    salida = crudo
    ffmpeg = _ffmpeg_exe()
    if ffmpeg:
        try:
            subprocess.run(
                [ffmpeg, "-y", "-i", str(crudo), "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                 "-preset", "veryfast", "-movflags", "+faststart", str(final)],
                check=True, capture_output=True)
            salida = final
        except Exception:
            gr.Warning("No se pudo convertir a H.264; el video puede no reproducirse en el navegador.")
    else:
        gr.Warning("ffmpeg no está disponible; el video puede no reproducirse en el navegador.")

    base = max(analizados, 1)
    resumen = (f"Cuadros: {n} (analizados: {analizados}) · Promedio por cuadro: {suma_objetos / base:.1f} · "
               f"Máximo en un cuadro: {pico_total} · ")
    if umbral > 0:
        seg = (cuadros_alerta * salto) / fps
        resumen += f"Cuadros sobre el umbral ({umbral}): ~{cuadros_alerta * salto} (~{seg:.1f} s) · "

    # Objetos únicos (tracking)
    total_unicos = sum(len(v) for v in ids_unicos.values()) if tracking else None
    if tracking and total_unicos is not None:
        detalle_unicos = ", ".join(f"{c}: {len(s)}" for c, s in sorted(ids_unicos.items()))
        resumen += f"Objetos únicos (IDs): {total_unicos} [{detalle_unicos}] · "

    resumen += "Máximo simultáneo por clase: " + (", ".join(f"{c}: {k}" for c, k in picos.items()) or "sin detecciones")

    # KPIs para la pestaña de video
    nombre_usado = Path(archivo_pt).name if nombre_modelo == PERSONALIZADO else nombre_modelo
    modo = "GPU" if USE_HALF else "CPU"
    tracking_txt = " · Tracking ON" if tracking else ""
    nota_vid = f"Modelo: {nombre_usado} · Dispositivo: {modo}{tracking_txt} · {n} cuadros"
    mayor_clase = max(picos.items(), key=lambda kv: kv[1]) if picos else None
    mayor_txt = f"{mayor_clase[0]} ({mayor_clase[1]})" if mayor_clase else "—"

    # Si hay tracking, el KPI principal muestra objetos únicos; si no, suma total
    kpi_total = total_unicos if (tracking and total_unicos is not None) else suma_objetos
    kpi_label_prom = (total_unicos / base) if (tracking and total_unicos is not None) else (suma_objetos / base)
    kpis_vid = _tarjetas(n, kpi_total, kpi_label_prom, mayor_txt, nota_vid)

    return str(salida), resumen, _grafico(picos, model.names, "Máximo simultáneo por clase"), kpis_vid


def analizar_frame_camara(frame, nombre_modelo, archivo_pt, confianza, iou, imgsz,
                          clases_sel, umbral_alerta, grosor, tracking=False):
    """Procesa un cuadro de webcam y devuelve la imagen anotada + KPIs."""
    if frame is None:
        return None, _tarjetas()
    model = obtener_modelo(nombre_modelo, archivo_pt)
    ids = _ids_filtro(clases_sel, model.names)
    umbral = int(umbral_alerta or 0)
    img_bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
    res = _inferir(model, img_bgr, confianza, iou, imgsz, ids, tracking=tracking)
    conteo = _contar(res)
    total = sum(conteo.values())
    supera = umbral > 0 and total >= umbral
    anotada = _dibujar(np.array(frame), res, total, grosor, supera,
                       track_ids=True if tracking else None)
    conf_prom = 0.0
    if res.boxes is not None and len(res.boxes) > 0:
        conf_prom = round(float(np.mean(res.boxes.conf.float().cpu().numpy())), 2)

    # Identificar IDs únicos en el frame actual si hay tracking
    ids_activos = []
    if tracking and res.boxes is not None and res.boxes.id is not None:
        ids_activos = sorted(set(res.boxes.id.int().cpu().tolist()))

    mayor = max(conteo.items(), key=lambda kv: kv[1]) if conteo else None
    mayor_txt = f"{mayor[0]} ({mayor[1]})" if mayor else "—"
    nombre_usado = nombre_modelo if nombre_modelo != PERSONALIZADO else "personalizado"
    tracking_txt = f" · IDs activos: {len(ids_activos)}" if tracking else ""
    nota = f"Modelo: {nombre_usado} · {'GPU' if USE_HALF else 'CPU'}{tracking_txt} · Conf.prom: {conf_prom}"
    kpis = _tarjetas(1, total, float(total), mayor_txt, nota)
    return Image.fromarray(anotada), kpis


def extraer_cuadros_video(ruta_video, cada_n_cuadros=15, max_frames=20, ancho_max=640):
    if not ruta_video:
        gr.Warning("Sube un video para extraer cuadros.")
        return [], "Sube un video para extraer cuadros."
    _limpiar_viejos()
    cap = cv2.VideoCapture(ruta_video)
    if not cap.isOpened():
        gr.Warning("No se pudo abrir el video.")
        return [], "No se pudo abrir el video."

    paso, limite = max(1, int(cada_n_cuadros)), max(1, int(max_frames))
    carpeta = Path(tempfile.mkdtemp(prefix="yolo_frames_"))
    rutas, idx = [], 0
    try:
        while len(rutas) < limite:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % paso == 0:
                h, w = frame.shape[:2]
                if w > ancho_max:
                    e = ancho_max / float(w)
                    frame = cv2.resize(frame, (int(w * e), int(h * e)), interpolation=cv2.INTER_AREA)
                destino = carpeta / f"frame_{idx:05d}.jpg"
                cv2.imwrite(str(destino), frame)
                rutas.append(str(destino))
            idx += 1
    finally:
        cap.release()
    if not rutas:
        gr.Warning("No se pudieron extraer cuadros del video.")
        return [], "No se pudieron extraer cuadros del video."
    return rutas, f"Se extrajeron {len(rutas)} cuadros y se cargaron en la pestaña Imágenes."


# ---------------------------------------------------------------- Interfaz
with gr.Blocks(title="Detector YOLO") as app:
    mapa_estado = gr.State({})
    descargas_estado = gr.State({})

    gr.HTML(
        '<div class="barra"><div class="encabezado">'
        '<div class="encabezado-top">'
        f'<span class="badge-sistema"><span class="punto"></span>YOLO11 · {"GPU CUDA" if USE_HALF else "CPU"}</span>'
        '</div>'
        '<h1>Detector de objetos</h1>'
        "<p>Analiza imágenes o video, filtra clases por umbral y exporta reportes listos para presentar.</p></div>"
        + BOTON_TEMA + "</div>"
    )
    app.load(fn=None, js=JS_INICIO)

    # ----- Panel compartido por todas las pestañas
    _clases_iniciales = sorted(set(obtener_modelo("yolo11n.pt").names.values()))
    with gr.Column(elem_classes="panel-modelo"):
        with gr.Row(equal_height=False):
            dd_modelo = gr.Dropdown(OPCIONES_MODELO, value="yolo11n.pt", label="Modelo", scale=2)
            txt_clases = gr.Dropdown(_clases_iniciales, multiselect=True, label="Filtrar clases (vacío = todas)", scale=4)
            num_umbral = gr.Number(label="Alerta de cupo (0 = sin alerta)", value=0, precision=0, scale=1, min_width=140)
        archivo_pt = gr.File(label="Tu modelo personalizado (.pt)", file_types=[".pt"], visible=False)
        with gr.Accordion("Ajustes de detección", open=False, elem_classes="acordeon-ajustes"):
            with gr.Row():
                slider_conf = gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="Confianza mínima")
                slider_iou = gr.Slider(0.1, 0.95, value=0.45, step=0.05, label="IoU (supresión NMS)")
                slider_imgsz = gr.Slider(320, 960, value=640, step=160, label="Resolución (px)")
                slider_grosor = gr.Slider(1, 5, value=2, step=1, label="Grosor de cajas")
            with gr.Row():
                chk_tracking = gr.Checkbox(
                    value=False,
                    label="Seguimiento de objetos (IDs únicos) — ByteTrack",
                    info="Asigna un ID persistente a cada objeto. En video cuenta objetos únicos; en cámara muestra #ID en tiempo real.",
                )

    for disparador in (dd_modelo.change, archivo_pt.change):
        disparador(al_cambiar_modelo, [dd_modelo, archivo_pt], [archivo_pt, txt_clases])

    with gr.Tabs():
        # ---------- Pestaña 1: imágenes
        with gr.Tab("Imágenes", elem_id="tab-imagenes"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=300, elem_classes="panel-lateral"):
                    entrada_archivos = gr.File(
                        label="Imágenes a analizar",
                        file_count="multiple",
                        file_types=["image"],
                        height=190,
                    )
                    btn_procesar = gr.Button("Analizar imágenes", variant="primary", size="lg")
                    with gr.Column(elem_classes="caja-exportar"):
                        dd_descarga = gr.Dropdown(
                            OPCIONES_DESCARGA,
                            value=OPCIONES_DESCARGA[0],
                            label="Formato de reporte",
                        )
                        btn_descarga = gr.Button("Descargar reporte", elem_id="btn-descarga")
                        archivo_descarga = gr.File(
                            label="Archivo listo",
                            interactive=False,
                            elem_id="archivo-descarga",
                        )

                with gr.Column(scale=8, min_width=420):
                    resumen = gr.HTML(_tarjetas())
                    with gr.Tabs():
                        with gr.Tab("Galería"):
                            galeria_out = gr.Gallery(
                                show_label=False, columns=3, height=500, object_fit="contain",
                                preview=False, elem_id="galeria", buttons=["download"],
                            )
                        with gr.Tab("Vista ampliada"):
                            selector_img = gr.Dropdown(label="Seleccionar imagen", choices=[], interactive=True)
                            visor = gr.Image(show_label=False, interactive=False)
                        with gr.Tab("Gráfico"):
                            grafico_out = gr.Image(show_label=False, interactive=False, type="pil")
                        with gr.Tab("Tabla"):
                            tabla = gr.Dataframe(headers=COLUMNAS, show_label=False, interactive=False, wrap=True)

            galeria_out.select(seleccionar_galeria, [mapa_estado], [selector_img, visor])
            selector_img.change(lambda n, m: (m or {}).get(n), [selector_img, mapa_estado], visor)
            # .input: solo cuando la persona elige un formato (no cuando lo cambia el código)
            dd_descarga.input(lambda f, r: (r or {}).get(f), [dd_descarga, descargas_estado], archivo_descarga)
            # El botón verde hace clic en el enlace de descarga del recuadro (una sola descarga)
            btn_descarga.click(fn=None, js="() => document.querySelector('#archivo-descarga a[href]')?.click()")
            btn_procesar.click(
                procesar_imagenes,
                [entrada_archivos, dd_modelo, archivo_pt, slider_conf, slider_iou, slider_imgsz,
                 txt_clases, num_umbral, slider_grosor, chk_tracking],
                [galeria_out, tabla, descargas_estado, dd_descarga, archivo_descarga, visor,
                 selector_img, resumen, grafico_out, mapa_estado],
                show_progress_on=[galeria_out],
            )

        # ---------- Pestaña 2: video anotado
        with gr.Tab("Video"):
            gr.HTML('<p class="subtitulo-seccion">Detecta objetos cuadro por cuadro y genera un video anotado. Si configuras una alerta de cupo arriba, el indicador se resalta en rojo al superar el umbral.</p>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=300, elem_classes="panel-lateral"):
                    video_in = gr.Video(label="Video de entrada")
                    with gr.Row():
                        max_seg = gr.Slider(2, 60, value=15, step=1, label="Duración máx. (s)")
                        ancho_v = gr.Slider(320, 1280, value=640, step=160, label="Ancho máx. (px)")
                    salto_v = gr.Slider(1, 10, value=1, step=1, label="Detectar cada N cuadros (1 = todos)")
                    with gr.Row():
                        btn_video = gr.Button("Procesar video", variant="primary", size="lg", scale=3)
                        btn_detener_video = gr.Button("Detener", variant="secondary", size="lg", scale=1)
                with gr.Column(scale=8, min_width=420):
                    kpis_video = gr.HTML(_tarjetas())
                    estado_video_det = gr.Textbox(label="Resumen del análisis", interactive=False, lines=2)
                    video_out = gr.Video(label="Video anotado", interactive=False)
                    grafico_video = gr.Image(show_label=False, interactive=False, type="pil")

            ev_video = btn_video.click(
                procesar_video,
                [video_in, dd_modelo, archivo_pt, slider_conf, slider_iou, slider_imgsz, txt_clases,
                 num_umbral, slider_grosor, max_seg, ancho_v, salto_v, chk_tracking],
                [video_out, estado_video_det, grafico_video, kpis_video],
                show_progress_on=[video_out],
            )
            btn_detener_video.click(fn=None, cancels=[ev_video])

        # ---------- Pestaña 3: cámara en vivo
        with gr.Tab("Cámara"):
            gr.HTML('<p class="subtitulo-seccion">Detecta objetos en tiempo real desde la cámara de tu dispositivo. '
                    'Usa los mismos ajustes del panel superior (modelo, confianza, IoU, umbral de alerta).</p>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, min_width=300):
                    camara_in = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        label="Cámara en vivo",
                        type="pil",
                    )
                with gr.Column(scale=7, min_width=380):
                    camara_kpis = gr.HTML(_tarjetas())
                    camara_out = gr.Image(show_label=False, interactive=False, type="pil")

            camara_in.stream(
                analizar_frame_camara,
                inputs=[camara_in, dd_modelo, archivo_pt, slider_conf, slider_iou,
                        slider_imgsz, txt_clases, num_umbral, slider_grosor, chk_tracking],
                outputs=[camara_out, camara_kpis],
                time_limit=60,
                stream_every=0.07,
                show_progress="hidden",
            )

        # ---------- Pestaña 4: extraer cuadros
        with gr.Tab("Cuadros"):
            gr.HTML('<p class="subtitulo-seccion">Extrae fotogramas clave de un video y cárgalos automáticamente en la pestaña <strong>Imágenes</strong> para analizarlos o exportarlos.</p>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, min_width=300):
                    video_cuadros = gr.Video(label="Video fuente")
                with gr.Column(scale=4, min_width=280, elem_classes="panel-lateral"):
                    cada_n = gr.Slider(1, 60, value=15, step=1, label="Capturar 1 cuadro cada N")
                    max_f = gr.Slider(5, 60, value=20, step=5, label="Máximo de cuadros")
                    ancho_f = gr.Slider(320, 960, value=640, step=160, label="Ancho máx. (px)")
                    btn_extraer = gr.Button("Extraer cuadros", variant="primary", size="lg")
                    estado_cuadros = gr.Textbox(label="Estado", interactive=False)
            btn_extraer.click(
                extraer_cuadros_video,
                [video_cuadros, cada_n, max_f, ancho_f],
                [entrada_archivos, estado_cuadros],
            )

# Una sola GPU: procesa de a una solicitud
app.queue(default_concurrency_limit=1)
app.launch(share=(_EN_COLAB or "--share" in sys.argv), theme=tema, css=css)

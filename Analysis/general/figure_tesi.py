"""Stile comune delle figure della tesi (cap. 6).

Le figure si disegnano alla misura di stampa (larghezza del testo, 15,5 cm), in
Figtree, e si salvano in PDF vettoriale in Capitoli/generazione/Figure/.
Testi delle figure in inglese, con il punto decimale (deciso il 04/11).
Regola dei colori (05/11, da dire in prosa nel §6.0):
- COLORE = il modello dell'agente, e si usa solo quando la figura confronta i modelli
  (terna «sobria» del 04/11, validata con la skill dataviz a tutte le coppie);
- dove il modello e' fisso (tutti GPT-4.1) o mescolato, inchiostri neutri (INK, INK2, MUTED);
- SEQ = la scala delle grandezze nelle heatmap (magma), non un modello.
managed = linea piena, Azure = tratteggio, stessi marcatori.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "tesi-lab").exists())
FIGURE = ROOT / "Capitoli" / "generazione" / "Figure"

LARGHEZZA = 15.5 / 2.54  # \textwidth in pollici (A4, inner 3 cm, outer 2,5 cm)

# inchiostri e superfici (palette di riferimento, modo chiaro)
INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"

MODELLI = ["GPT41", "GPT5Chat", "Sonnet46"]
NOME = {"GPT41": "GPT-4.1", "GPT5Chat": "GPT-5 Chat", "Sonnet46": "Sonnet 4.6"}
COLORE = {"GPT41": "#3d5a98", "GPT5Chat": "#c8683a", "Sonnet46": "#1a937c"}  # terna C, validata a tutte le coppie
BACKEND = {"managed": "-", "azure": "--"}  # il backend si legge solo dal tipo di linea
NOME_BACKEND = {"managed": "managed", "azure": "Azure"}
# scala sequenziale delle heatmap (05/11): magma, standard e percettivamente uniforme, dal basso (scuro) all'alto (chiaro);
# senza il primo 12%, cosi' le celle a zero non sono nere piene
SEQ = LinearSegmentedColormap.from_list("magma_tesi", mpl.colormaps["magma"](np.linspace(0.12, 1.0, 256)))


def testo_su(x):
    """Colore del testo leggibile su SEQ(x), x tra 0 e 1, scelto dalla luminosita' della cella."""
    r, g, b, _ = SEQ(x)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK

# ruoli dei neutri (05/11): ogni cella usa questi nomi, non i valori
PIENO = MUTED       # serie neutra piena: barre e punti senza modello
ENFASI = INK        # cio' che va in evidenza: stime, la categoria che conta
CHIARO = "#d6d4cc"  # fondi e barre di base chiare
ROSSO = "#e34948"   # rosso della palette di riferimento: un caso da segnalare (6.14)
ALFA_BARRE = 0.85   # le barre piene di colore usano il colore del modello all'85%
GIUSTO, SBAGLIATO = "#f6f4ef", ROSSO  # esito binario di una risposta (matrice agenti x claim): fondo chiaro, errori in rosso


def tinta(colore, a):
    """Il colore mescolato al bianco con peso a, OPACO: stessa tinta di una trasparenza al livello a, ma la griglia
    non passa attraverso la barra (05/11)."""
    from matplotlib.colors import to_rgb
    return tuple(a * c + (1 - a) for c in to_rgb(colore))


def colore_barra(m):
    """Colore di una barra piena del modello m: tinta opaca all'85%."""
    return tinta(COLORE[m], ALFA_BARRE)

# Figtree (OFL) da Analysis/general/font/: Regular, Italic, SemiBold per i titoli
for _f in (Path(__file__).parent / "font").glob("*.ttf"):
    font_manager.fontManager.addfont(str(_f))

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Figtree"], "axes.titleweight": 600,
    "mathtext.fontset": "custom", "mathtext.rm": "Figtree", "mathtext.it": "Figtree:italic",
    "mathtext.bf": "Figtree:semibold",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.titlepad": 6,
    "axes.edgecolor": BASE, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5,
    "xtick.color": BASE, "ytick.color": BASE, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "legend.frameon": False, "legend.labelcolor": INK2, "legend.handlelength": 2.2,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def salva(fig, nome):
    """Capitoli/generazione/Figure/<nome>.pdf; restituisce il percorso."""
    FIGURE.mkdir(exist_ok=True)
    p = FIGURE / f"{nome}.pdf"
    fig.savefig(p)
    return p

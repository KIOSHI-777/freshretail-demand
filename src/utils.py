"""Fonctions communes : chargement des données, style et sauvegarde des figures."""
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_RAW, FIGURES, RESULTATS, HEURE_DEBUT, HEURE_FIN

BLEU, SARCELLE, OR, BRIQUE, GRIS = "#0E2841", "#1F6F68", "#D3962B", "#B5452F", "#8A949C"
SARCELLE_CLAIR, OR_CLAIR = "#A9CFC9", "#EBC98A"
JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]


def style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
        "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 110,
        "axes.edgecolor": "#5B6670", "axes.titlecolor": BLEU,
    })


def sauver(fig, nom):
    if fig.get_layout_engine() is None:
        fig.tight_layout()
    fig.savefig(FIGURES / f"{nom}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / f"{nom}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def charger(split="train", horaire=True):
    """Charge un split. Si horaire=True, renvoie aussi les matrices (n, 24) des ventes et du stock."""
    df = pd.read_parquet(DATA_RAW / f"{split}.parquet")
    df["dt"] = pd.to_datetime(df["dt"])
    if not horaire:
        return df.drop(columns=["hours_sale", "hours_stock_status"])
    ventes_h = np.stack(df.pop("hours_sale").to_numpy()).astype(np.float32)
    stock_h = np.stack(df.pop("hours_stock_status").to_numpy()).astype(np.int8)
    return df, ventes_h, stock_h


def heures_ouverture():
    return slice(HEURE_DEBUT, HEURE_FIN)


def ecrire_json(obj, nom):
    def conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))
    with open(RESULTATS / nom, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=conv)

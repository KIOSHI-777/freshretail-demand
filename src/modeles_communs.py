"""Outils communs aux scripts de modélisation : chargement de la table, découpage, métriques."""
import json
import time

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, RESULTATS

PLIS = ["V1", "V2", "V3"]
ORDRE = ["apprentissage", "V1", "V2", "V3", "test"]
CIBLES = {"demande": "cible_demande", "ventes": "cible_ventes"}
IDS = ["city_id", "store_id", "product_id", "management_group_id", "first_category_id",
       "second_category_id", "third_category_id"]
HIST = ["d_j1", "d_j2", "d_j7", "d_j14", "d_moy7", "d_moy14", "d_moy28", "d_et7", "d_meme_jour4",
        "v_j1", "v_j7", "v_moy7", "v_moy28", "rupt_j1", "rupt_moy7", "part_perdue_moy7"]
CONNUES = ["ferie_weekend", "promotion", "remise", "remise_manquante",
           "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
TOUTES = HIST + ["jour_semaine"] + CONNUES + IDS


def matrice_arbres(d, categorielle=False):
    """Table des 32 variables pour les modèles à arbres (identifiants en catégories pour XGBoost)."""
    M = d[TOUTES].copy()
    if categorielle:
        for c in IDS + ["jour_semaine"]:
            M[c] = M[c].astype("category")
    return M


def charger_table():
    X = pd.read_parquet(DATA_PROCESSED / "variables.parquet")
    X = X[X.periode != "historique"].reset_index(drop=True)
    X["rang"] = X.periode.map({p: i for i, p in enumerate(ORDRE)}).astype(np.int8)
    return X


def masques(X, pli):
    """Lignes d'apprentissage et d'évaluation : on apprend sur tout ce qui précède la période évaluée."""
    r = ORDRE.index(pli)
    return (X.rang < r).to_numpy(), (X.rang == r).to_numpy()


def metriques(pred, vrai):
    pred, vrai = np.asarray(pred, np.float64), np.asarray(vrai, np.float64)
    e = pred - vrai
    return {"wape": float(np.abs(e).sum() / vrai.sum()), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())), "biais": float(e.sum() / vrai.sum())}


class Journal:
    """Écrit les résultats au fur et à mesure dans un JSON (reprise possible après interruption)."""

    def __init__(self, nom):
        self.chemin = RESULTATS / nom
        self.d = json.loads(self.chemin.read_text()) if self.chemin.exists() else {}

    def __contains__(self, k):
        return k in self.d

    def __getitem__(self, k):
        return self.d[k]

    def ecrire(self, k, v):
        self.d[k] = v
        self.chemin.write_text(json.dumps(self.d, ensure_ascii=False, indent=2))


class Chrono:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t

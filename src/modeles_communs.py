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

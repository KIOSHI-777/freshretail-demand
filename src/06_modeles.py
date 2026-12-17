"""Phase 4 : modèles d'apprentissage (hors LSTM, entraîné sur GPU par 07_lstm.py).

Pour chaque modèle :
  1. chaque combinaison d'hyperparamètres est évaluée sur les trois semaines de validation
     (apprentissage sur tous les jours qui précèdent la semaine évaluée) ;
  2. la combinaison de plus faible WAPE moyen sur la demande est retenue ;
  3. le modèle est réappris sur tout le train avec cette combinaison, pour chacune des deux cibles,
     puis évalué une seule fois sur la semaine de test.

Usage : python src/06_modeles.py [nom_du_modele ...]   (sans argument : tous les modèles)
Sorties : results/06_modeles.json, data/processed/predictions_test.parquet, models/*.joblib
"""
import itertools
import sys

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from config import DATA_PROCESSED, MODELES, SEED
from modeles_communs import CIBLES, IDS, PLIS, Chrono, Journal, charger_table, masques, metriques

X = charger_table()
HIST = ["d_j1", "d_j2", "d_j7", "d_j14", "d_moy7", "d_moy14", "d_moy28", "d_et7", "d_meme_jour4",
        "v_j1", "v_j7", "v_moy7", "v_moy28", "rupt_j1", "rupt_moy7", "part_perdue_moy7"]
CONNUES = ["ferie_weekend", "promotion", "remise", "remise_manquante",
           "precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]
TOUTES = HIST + ["jour_semaine"] + CONNUES + IDS
journal = Journal("06_modeles.json")


# ---------------------------------------------------------------- matrices
def matrice_lineaire(d):
    """Variables numériques, indicatrices du jour et interactions avec le niveau récent.
    Une remise ou un week-end agit en proportion du niveau de la série : d'où les produits avec d_moy7."""
    M = d[HIST + CONNUES].astype(np.float32).copy()
    for j in range(1, 7):
        M[f"jour_{j}"] = (d.jour_semaine == j).astype(np.float32)
        M[f"d_moy7_x_jour_{j}"] = M[f"jour_{j}"] * d.d_moy7
    for c in ["ferie_weekend", "promotion", "remise", "remise_manquante"]:
        M[f"d_moy7_x_{c}"] = d[c] * d.d_moy7
    return M


def matrice_knn(d):
    M = d[["d_moy7", "d_moy28", "d_j1", "d_j7", "d_meme_jour4", "d_et7", "remise", "ferie_weekend", "promotion"]].astype(np.float32).copy()
    M["jour_sin"] = np.sin(2 * np.pi * d.jour_semaine / 7).astype(np.float32)
    M["jour_cos"] = np.cos(2 * np.pi * d.jour_semaine / 7).astype(np.float32)
    return M


def matrice_arbres(d, categorielle=False):
    M = d[TOUTES].copy()
    if categorielle:
        for c in IDS + ["jour_semaine"]:
            M[c] = M[c].astype("category")
    return M


# ---------------------------------------------------------------- modèles
class Lineaire:
    def __init__(self, kind, alpha=None):
        self.kind, self.alpha = kind, alpha

    def fit(self, d, y):
        M = matrice_lineaire(d)
        self.sc = StandardScaler().fit(M)
        Z = self.sc.transform(M)
        if self.kind == "ols":
            self.m = LinearRegression()
        elif self.kind == "ridge":
            self.m = Ridge(alpha=self.alpha)
        else:
            self.m = Lasso(alpha=self.alpha, max_iter=2000, tol=1e-3, selection="random", random_state=SEED)
        self.m.fit(Z, y)
        self.noms = list(M.columns)
        return self

    def predict(self, d):
        return np.maximum(self.m.predict(self.sc.transform(matrice_lineaire(d))), 0)


class KNN:
    N_APP = 300_000

    def __init__(self, k):
        self.k = k

    def fit(self, d, y):
        idx = np.random.default_rng(SEED).choice(len(d), size=min(self.N_APP, len(d)), replace=False)
        M = matrice_knn(d.iloc[idx])
        self.sc = StandardScaler().fit(M)
        self.m = KNeighborsRegressor(n_neighbors=self.k, weights="distance", algorithm="kd_tree", n_jobs=-1)
        self.m.fit(self.sc.transform(M), np.asarray(y)[idx])
        return self

    def predict(self, d):
        return self.m.predict(self.sc.transform(matrice_knn(d)))


class Foret:
    def __init__(self, min_samples_leaf, max_features):
        self.p = dict(min_samples_leaf=min_samples_leaf, max_features=max_features)

    def fit(self, d, y):
        self.m = RandomForestRegressor(n_estimators=100, max_samples=200_000, n_jobs=-1, random_state=SEED, **self.p)
        self.m.fit(matrice_arbres(d), y)
        self.noms = TOUTES
        return self

    def predict(self, d):
        return self.m.predict(matrice_arbres(d))


class Boosting:
    def __init__(self, objectif, profondeur, n_arbres=None):
        self.objectif, self.profondeur, self.n_arbres = objectif, profondeur, n_arbres

    def params(self):
        p = dict(tree_method="hist", learning_rate=0.05, max_depth=self.profondeur, min_child_weight=50,
                 subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, max_cat_to_onehot=1, max_bin=256,
                 nthread=4, seed=SEED, objective={"l2": "reg:squarederror", "l1": "reg:absoluteerror",
                                                  "tweedie": "reg:tweedie"}[self.objectif])
        if self.objectif == "tweedie":
            p["tweedie_variance_power"] = 1.3
        return p

    def fit(self, d, y, d_val=None, y_val=None):
        dm = xgb.DMatrix(matrice_arbres(d, True), label=y, enable_categorical=True)
        if d_val is not None:
            dv = xgb.DMatrix(matrice_arbres(d_val, True), label=y_val, enable_categorical=True)
            self.m = xgb.train({**self.params(), "eval_metric": "mae"}, dm, num_boost_round=3000,
                               evals=[(dv, "val")], early_stopping_rounds=100, verbose_eval=False)
            self.meilleur = self.m.best_iteration + 1
        else:
            self.m = xgb.train(self.params(), dm, num_boost_round=self.n_arbres)
            self.meilleur = self.n_arbres
        self.noms = TOUTES
        return self

    def predict(self, d):
        dm = xgb.DMatrix(matrice_arbres(d, True), enable_categorical=True)
        return np.maximum(self.m.predict(dm, iteration_range=(0, self.meilleur)), 0)


GRILLES = {
    "Régression linéaire": [dict()],
    "Ridge": [dict(alpha=a) for a in [1e2, 1e4, 1e5, 1e6]],
    "Lasso": [dict(alpha=a) for a in [1e-4, 1e-3, 1e-2, 3e-2]],
    "KNN": [dict(k=k) for k in [10, 30, 100, 300]],
    "Random forest": [dict(min_samples_leaf=l, max_features=f) for l, f in [(5, 0.33), (10, 0.33), (50, 0.33), (50, 0.6)]],
    "XGBoost": [dict(objectif=o, profondeur=p) for o, p in itertools.product(["l2", "l1", "tweedie"], [6, 10])],
}


def construire(nom, h):
    if nom == "Régression linéaire":
        return Lineaire("ols")
    if nom in ("Ridge", "Lasso"):
        return Lineaire(nom.lower(), h["alpha"])
    if nom == "KNN":
        return KNN(h["k"])
    if nom == "Random forest":
        return Foret(**h)
    return Boosting(**h)


# ---------------------------------------------------------------- réglage puis test
y_dem = X.cible_demande.to_numpy(np.float64)
modeles = sys.argv[1:] or list(GRILLES)
pred_path = DATA_PROCESSED / "predictions_test.parquet"
P = pd.read_parquet(pred_path) if pred_path.exists() else X.loc[X.periode == "test", ["store_id", "product_id", "dt", "cible_demande", "cible_ventes", "heures_rupture"]].reset_index(drop=True)

for nom in modeles:
    print(f"==== {nom}", flush=True)
    res = journal[nom] if nom in journal else {"reglage": {}}
    for h in GRILLES[nom]:
        cle = ", ".join(f"{k}={v}" for k, v in h.items()) or "défaut"
        if cle in res["reglage"]:
            continue
        r = {"wape": {}, "biais": {}}
        with Chrono() as t:
            for pli in PLIS:
                a, e = masques(X, pli)
                m = construire(nom, h)
                if nom == "XGBoost":
                    m.fit(X[a], y_dem[a], X[e], y_dem[e])
                    r.setdefault("arbres", {})[pli] = m.meilleur
                else:
                    m.fit(X[a], y_dem[a])
                me = metriques(m.predict(X[e]), y_dem[e])
                r["wape"][pli], r["biais"][pli] = me["wape"], me["biais"]
        r["wape_moyen"] = float(np.mean(list(r["wape"].values())))
        r["secondes"] = round(t.s, 1)
        res["reglage"][cle] = r
        journal.ecrire(nom, res)
        print(f"  {cle}: WAPE validation {r['wape_moyen']*100:.2f} % ({t.s:.0f} s)", flush=True)

    meilleur = min(res["reglage"], key=lambda c: res["reglage"][c]["wape_moyen"])
    h = GRILLES[nom][[", ".join(f"{k}={v}" for k, v in g.items()) or "défaut" for g in GRILLES[nom]].index(meilleur)]
    res["retenu"] = meilleur
    if nom == "XGBoost":
        n = int(np.mean(list(res["reglage"][meilleur]["arbres"].values())) * 1.1)
        h = {**h, "n_arbres": n}
        res["arbres_final"] = n
    a, e = masques(X, "test")
    res["test"] = {}
    for cible, col in CIBLES.items():
        y = X[col].to_numpy(np.float64)
        with Chrono() as t:
            m = construire(nom, h).fit(X[a], y[a])
            p = m.predict(X[e])
        P[f"{nom}|{cible}"] = p.astype(np.float32)
        res["test"][cible] = metriques(p, y[e])
        res["test"][cible]["secondes_apprentissage"] = round(t.s, 1)
        sans = (X.heures_rupture[e] == 0).to_numpy()
        res["test"][cible]["wape_jours_sans_rupture_vs_ventes"] = metriques(p[sans], X.cible_ventes.to_numpy()[e][sans])["wape"]
        if cible == "demande":
            if hasattr(m, "m") and hasattr(m.m, "coef_"):
                res["coefficients"] = dict(zip(m.noms, np.round(m.m.coef_, 5).tolist()))
                res["variables_non_nulles"] = int((np.abs(m.m.coef_) > 0).sum())
            if nom == "Random forest":
                res["importance"] = dict(zip(m.noms, np.round(m.m.feature_importances_, 5).tolist()))
            if nom == "XGBoost":
                g = m.m.get_score(importance_type="total_gain")
                tot = sum(g.values())
                res["importance"] = {k: round(v / tot, 5) for k, v in g.items()}
                m.m.save_model(str(MODELES / "xgboost_demande.json"))
        print(f"  TEST {cible}: WAPE {res['test'][cible]['wape']*100:.2f} %", flush=True)
    journal.ecrire(nom, res)
    P.to_parquet(pred_path, index=False)

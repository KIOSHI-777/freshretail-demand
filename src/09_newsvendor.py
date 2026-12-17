"""Phase 5 : de la prévision à la décision de commande (modèle du newsvendor).

Un produit frais commandé la veille et non vendu le jour même est perdu. Si une unité manquante
coûte Cu (marge perdue) et une unité invendue coûte Co (achat jeté), la quantité qui minimise le
coût attendu est le quantile de niveau tau = Cu / (Cu + Co) de la demande du jour. Faute de prix et
de marges dans les données, plusieurs niveaux tau sont étudiés (0,5 à 0,9).

Quatre façons de calculer la commande Q sont comparées, pour chaque niveau tau :
  1. XGBoost quantile appris sur la DEMANDE reconstituée (proposition du projet) ;
  2. XGBoost quantile appris sur les VENTES observées (ce que l'on ferait sans corriger les ruptures) ;
  3. prévision ponctuelle XGBoost + stock de sécurité, quantile des erreurs passées (méthode classique) ;
  4. moyenne des 7 derniers jours + stock de sécurité (référence naïve).
Les stocks de sécurité sont estimés sur les erreurs de la semaine V3, par tranche de niveau de prévision.

Chaque politique est simulée sur la semaine de test, face à la demande reconstituée :
vendu = min(Q, demande), perdu = max(demande - Q, 0), jeté = max(Q - demande, 0).

Sorties : results/09_newsvendor.json, data/processed/commandes_test.parquet, figures N01 à N05.
Usage : python src/09_newsvendor.py [--recalculer]
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from config import DATA_PROCESSED, RESULTATS, SEED
from modeles_communs import Chrono, charger_table, masques, matrice_arbres
from utils import BLEU, BRIQUE, GRIS, OR, SARCELLE, ecrire_json, sauver, style

ap = argparse.ArgumentParser()
ap.add_argument("--recalculer", action="store_true", help="réapprend les modèles même si les commandes existent")
args = ap.parse_args()

TAUX = [0.5, 0.6, 0.7, 0.8, 0.9]
N_TRANCHES = 10
POLITIQUES = ["XGBoost quantile, demande", "XGBoost quantile, ventes", "XGBoost + stock de sécurité",
              "Moyenne 7 jours + stock de sécurité"]
COULEUR = dict(zip(POLITIQUES, [BLEU, BRIQUE, SARCELLE, GRIS]))
MARQUE = dict(zip(POLITIQUES, ["o", "s", "^", "D"]))
CHEMIN = DATA_PROCESSED / "commandes_test.parquet"
R6 = json.loads((RESULTATS / "06_modeles.json").read_text())
res = {"taux": TAUX}


def params_xgb(objectif, lr):
    p = dict(tree_method="hist", learning_rate=lr, max_depth=6, min_child_weight=50, subsample=0.8,
             colsample_bytree=0.8, reg_lambda=1.0, max_cat_to_onehot=1, max_bin=256, nthread=4, seed=SEED)
    if objectif == "quantile":
        p.update(objective="reg:quantileerror", quantile_alpha=np.array(TAUX))
    else:
        p.update(objective="reg:squarederror")
    return p


def dmat(d, y=None):
    return xgb.DMatrix(matrice_arbres(d, True), label=y, enable_categorical=True)


def stock_securite(prev_v, vrai_v, prev_t):
    """Commande = prévision + quantile tau des erreurs passées (vrai - prévision), par tranche de prévision."""
    bornes = np.unique(np.quantile(prev_v, np.linspace(0, 1, N_TRANCHES + 1)[1:-1]))
    tv, tt = np.digitize(prev_v, bornes), np.digitize(prev_t, bornes)
    Q = np.zeros((len(prev_t), len(TAUX)))
    marges = {}
    for b in range(len(bornes) + 1):
        e = vrai_v[tv == b] - prev_v[tv == b]
        q = np.quantile(e, TAUX)
        Q[tt == b] = prev_t[tt == b, None] + q[None, :]
        marges[int(b)] = q.round(4).tolist()
    return np.maximum(Q, 0), {"bornes": bornes.round(4).tolist(), "marges": marges}


# ---------------------------------------------------------------- 1. calcul des commandes
if CHEMIN.exists() and not args.recalculer:
    C = pd.read_parquet(CHEMIN)
    ancien = RESULTATS / "09_newsvendor.json"
    res["apprentissage"] = json.loads(ancien.read_text()).get("apprentissage", {}) if ancien.exists() else {}
else:
    X = charger_table()
    a3, e3 = masques(X, "V3")
    at, et = masques(X, "test")
    C = X.loc[et, ["store_id", "product_id", "dt", "first_category_id", "cible_demande", "cible_ventes",
                   "heures_rupture", "d_moy7"]].reset_index(drop=True)
    appr = {}
    d_test = dmat(X[et])

    # 1 et 2 : XGBoost quantile, nombre d'arbres choisi sur V3, puis réapprentissage sur tout le train
    for cible, col in [("demande", "cible_demande"), ("ventes", "cible_ventes")]:
        y = X[col].to_numpy(np.float32)
        with Chrono() as t:
            m = xgb.train({**params_xgb("quantile", 0.1), "eval_metric": "quantile"}, dmat(X[a3], y[a3]),
                          num_boost_round=2000, evals=[(dmat(X[e3], y[e3]), "V3")],
                          early_stopping_rounds=50, verbose_eval=False)
        n = int((m.best_iteration + 1) * 1.1)
        print(f"{cible} : {m.best_iteration + 1} arbres sur V3 ({t.s:.0f} s), {n} pour le modèle final", flush=True)
        with Chrono() as t2:
            mf = xgb.train(params_xgb("quantile", 0.1), dmat(X[at], y[at]), num_boost_round=n)
            Q = np.sort(np.maximum(mf.predict(d_test), 0), axis=1)   # quantiles rangés dans l'ordre
        appr[f"quantile_{cible}"] = {"arbres_V3": m.best_iteration + 1, "arbres_final": n,
                                     "secondes": round(t.s + t2.s, 1)}
        nom = "XGBoost quantile, demande" if cible == "demande" else "XGBoost quantile, ventes"
        for k, tau in enumerate(TAUX):
            C[f"{nom}|{tau}"] = Q[:, k].astype(np.float32)

    # 3 : prévision ponctuelle XGBoost (réglage de la phase 4) + stock de sécurité estimé sur V3
    yd = X.cible_demande.to_numpy(np.float32)
    n_v3 = R6["XGBoost"]["reglage"][R6["XGBoost"]["retenu"]]["arbres"]["V3"]
    with Chrono() as t:
        m3 = xgb.train(params_xgb("l2", 0.05), dmat(X[a3], yd[a3]), num_boost_round=n_v3)
        prev_v3 = np.maximum(m3.predict(dmat(X[e3])), 0)
    appr["ponctuel_V3"] = {"arbres": n_v3, "secondes": round(t.s, 1)}
    prev_test = pd.read_parquet(DATA_PROCESSED / "predictions_test.parquet",
                                columns=["store_id", "product_id", "dt", "XGBoost|demande"])
    C = C.merge(prev_test, on=["store_id", "product_id", "dt"], how="left", validate="one_to_one")
    Q, info = stock_securite(prev_v3, yd[e3], C["XGBoost|demande"].to_numpy())
    appr["stock_securite_xgboost"] = info
    for k, tau in enumerate(TAUX):
        C[f"XGBoost + stock de sécurité|{tau}"] = Q[:, k].astype(np.float32)

    # 4 : moyenne 7 jours + stock de sécurité estimé sur V3
    Q, info = stock_securite(X.d_moy7.to_numpy()[e3], yd[e3], C.d_moy7.to_numpy())
    appr["stock_securite_moyenne7"] = info
    for k, tau in enumerate(TAUX):
        C[f"Moyenne 7 jours + stock de sécurité|{tau}"] = Q[:, k].astype(np.float32)

    res["apprentissage"] = appr
    C.to_parquet(CHEMIN, index=False)

# ---------------------------------------------------------------- 2. simulation sur la semaine de test
d = C.cible_demande.to_numpy(np.float64)
D = d.sum()
res["situation_observee"] = {"part_demande_perdue": float(1 - C.cible_ventes.sum() / D)}
sim = {}
for pol in POLITIQUES:
    sim[pol] = {}
    for tau in TAUX:
        q = C[f"{pol}|{tau}"].to_numpy(np.float64)
        perdu, jete = np.maximum(d - q, 0), np.maximum(q - d, 0)
        sim[pol][str(tau)] = {
            "commande_sur_demande": float(q.sum() / D),
            "part_demande_servie": float(1 - perdu.sum() / D),
            "part_demande_perdue": float(perdu.sum() / D),
            "jete_sur_demande": float(jete.sum() / D),
            "part_commande_jetee": float(jete.sum() / q.sum()),
            "jours_sans_manque": float((q >= d - 1e-9).mean()),
            "jours_sans_manque_si_demande": float((q[d > 0] >= d[d > 0] - 1e-9).mean()),
            # coût du newsvendor avec Cu = tau et Co = 1 - tau, rapporté à la demande totale
            "cout": float((tau * perdu.sum() + (1 - tau) * jete.sum()) / D),
        }
res["simulation"] = sim

# écart de coût entre la politique « demande » et la politique « ventes », par catégorie de niveau 1
cat = {}
for tau in [0.7, 0.9]:
    for pol in ["XGBoost quantile, demande", "XGBoost quantile, ventes"]:
        q = C[f"{pol}|{tau}"].to_numpy(np.float64)
        g = pd.DataFrame({"c": C.first_category_id, "p": np.maximum(d - q, 0), "j": np.maximum(q - d, 0), "d": d}).groupby("c").sum()
        cat.setdefault(str(tau), {})[pol] = ((tau * g.p + (1 - tau) * g.j) / g.d).round(4).to_dict()
res["cout_par_categorie"] = cat

for pol in POLITIQUES:
    print(pol)
    for tau in TAUX:
        s = sim[pol][str(tau)]
        print(f"  tau {tau}: servie {s['part_demande_servie']*100:5.1f} %  jeté/demande {s['jete_sur_demande']*100:5.1f} %"
              f"  couverture {s['jours_sans_manque']*100:5.1f} %  coût {s['cout']*100:5.2f}")
print("part de la demande perdue observée :", round(res["situation_observee"]["part_demande_perdue"] * 100, 1), "%")

# ---------------------------------------------------------------- 3. figures
style()
# N01 : compromis entre demande perdue et produits jetés
fig, ax = plt.subplots(figsize=(7.4, 4.0))
for pol in POLITIQUES:
    x = [sim[pol][str(t)]["part_demande_perdue"] * 100 for t in TAUX]
    y = [sim[pol][str(t)]["jete_sur_demande"] * 100 for t in TAUX]
    ax.plot(x, y, color=COULEUR[pol], marker=MARQUE[pol], ms=5, lw=1.5, label=pol)
    if pol == POLITIQUES[0]:
        for t, a, b in zip(TAUX, x, y):
            ax.annotate(f"{int(t*100)} %", (a, b), xytext=(6, 4), textcoords="offset points", fontsize=7.5, color=BLEU)
ax.axvline(res["situation_observee"]["part_demande_perdue"] * 100, color=GRIS, lw=0.9, ls=":")
ax.text(res["situation_observee"]["part_demande_perdue"] * 100 - 0.35, ax.get_ylim()[1] * 0.62,
        "demande perdue observée en magasin", fontsize=7, color=GRIS, rotation=90, ha="right", va="center")
ax.set(xlabel="demande perdue (% de la demande)", ylabel="quantité jetée (% de la demande)",
       title="Compromis entre ventes perdues et invendus, selon le niveau de service visé")
ax.legend(fontsize=7.5, loc="upper right")
sauver(fig, "N01_compromis_perdu_jete")

# N02 : coût du newsvendor par niveau
fig, ax = plt.subplots(figsize=(7.4, 3.2))
larg = 0.8 / len(POLITIQUES)
for k, pol in enumerate(POLITIQUES):
    v = [sim[pol][str(t)]["cout"] * 100 for t in TAUX]
    ax.bar(np.arange(len(TAUX)) + (k - 1.5) * larg, v, larg, color=COULEUR[pol], label=pol)
ax.set_xticks(range(len(TAUX)), [f"{int(t*100)} %\n(Cu = {t / (1 - t):.1f} Co)".replace(".", ",") for t in TAUX])
ax.set(xlabel="niveau de service visé tau = Cu / (Cu + Co)", ylabel="coût (% de la demande)",
       title="Coût du newsvendor sur la semaine de test (plus bas = mieux)")
ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.42), frameon=False)
sauver(fig, "N02_cout_par_niveau")

# N03 : calibration, part des jours où la commande couvre la demande
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([45, 95], [45, 95], color=GRIS, lw=0.8, ls="--", label="niveau atteint = niveau visé")
for pol in POLITIQUES:
    ax.plot([t * 100 for t in TAUX], [sim[pol][str(t)]["jours_sans_manque_si_demande"] * 100 for t in TAUX],
            color=COULEUR[pol], marker=MARQUE[pol], ms=5, lw=1.4, label=pol)
ax.set(xlim=(45, 95), xlabel="niveau visé tau (%)", ylabel="jours sans manque (%)",
       title="La commande couvre-t-elle la demande\naussi souvent que prévu ?")
ax.legend(fontsize=6.8, loc="lower right")
sauver(fig, "N03_calibration")

# N04 : une série de la semaine de test, quantiles de la demande
serie = C.groupby(["store_id", "product_id"]).cible_demande.agg(["mean", "std"])
serie = serie[(serie["mean"] > 3) & (serie["mean"] < 8)].sort_values("std").index[len(serie[(serie["mean"] > 3) & (serie["mean"] < 8)]) // 2]
S = C[(C.store_id == serie[0]) & (C.product_id == serie[1])].sort_values("dt")
fig, ax = plt.subplots(figsize=(7.4, 3.0))
xx = np.arange(len(S))
pol = POLITIQUES[0]
ax.fill_between(xx, S[f"{pol}|0.5"], S[f"{pol}|0.9"], color=SARCELLE, alpha=0.18, label="commande entre 50 et 90 %")
ax.plot(xx, S[f"{pol}|0.5"], color=SARCELLE, lw=1.2, ls="--", label="commande à 50 % (médiane)")
ax.plot(xx, S[f"{pol}|0.9"], color=SARCELLE, lw=1.2, label="commande à 90 %")
ax.plot(xx, S.cible_demande, color=BRIQUE, marker="o", ms=4, lw=1.8, label="demande reconstituée")
ax.plot(xx, S.cible_ventes, color=OR, marker="s", ms=3.5, lw=1.0, ls=":", label="ventes observées")
JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]
ax.set_xticks(xx, [f"{JOURS[t.dayofweek]} {t:%d/%m}" for t in pd.to_datetime(S.dt)])
ax.set(ylabel="unités", title=f"Exemple : magasin {serie[0]}, produit {serie[1]}, semaine de test")
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
sauver(fig, "N04_exemple_serie")
res["serie_exemple"] = [int(serie[0]), int(serie[1])]

# N05 : ce que coûte l'oubli des ruptures, par niveau
fig, ax = plt.subplots(figsize=(7.4, 2.9))
a, b = POLITIQUES[0], POLITIQUES[1]
for k, (cle, lab, c) in enumerate([("part_demande_perdue", "demande perdue", BRIQUE), ("jete_sur_demande", "quantité jetée", SARCELLE)]):
    for j, pol in enumerate([a, b]):
        v = [sim[pol][str(t)][cle] * 100 for t in TAUX]
        ax.plot([t * 100 for t in TAUX], v, color=c, lw=1.6, ls="-" if j == 0 else "--", marker=MARQUE[pol], ms=4,
                label=f"{lab}, commande sur la {'demande' if j == 0 else 'base des ventes'}")
ax.set(xlabel="niveau de service visé tau (%)", ylabel="% de la demande",
       title="Commander sur la base des ventes ou de la demande reconstituée")
ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
sauver(fig, "N05_ventes_contre_demande")

ecrire_json(res, "09_newsvendor.json")

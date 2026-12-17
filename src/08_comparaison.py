"""Phase 4 : comparaison des modèles sur la semaine de test.

Rassemble les résultats de 06_modeles.py et 07_lstm.py, ajoute la meilleure référence naïve,
applique le test de Diebold-Mariano et produit les figures M01 à M06.

Test de Diebold-Mariano en panel : pour deux modèles A et B, l'écart de perte
|e_A| - |e_B| est moyenné par série sur la semaine (50 000 moyennes), puis on teste
si sa moyenne est nulle. Regrouper par série tient compte de la corrélation entre
les jours d'une même série.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import DATA_PROCESSED, RESULTATS
from modeles_communs import metriques
from utils import BLEU, BRIQUE, GRIS, OR, OR_CLAIR, SARCELLE, SARCELLE_CLAIR, ecrire_json, sauver, style

style()
R6 = json.loads((RESULTATS / "06_modeles.json").read_text())
R7 = json.loads((RESULTATS / "07_lstm.json").read_text()) if (RESULTATS / "07_lstm.json").exists() else {}
R5 = json.loads((RESULTATS / "05_references.json").read_text())
cles = ["store_id", "product_id", "dt"]
P = pd.read_parquet(DATA_PROCESSED / "predictions_test.parquet")
F_LSTM = [f for f in (DATA_PROCESSED / "predictions_lstm_test.parquet", RESULTATS / "predictions_lstm_test.parquet") if f.exists()]
if F_LSTM:
    L = pd.read_parquet(F_LSTM[0])
    P = P.merge(L, on=cles, how="left", validate="one_to_one")
Xv = pd.read_parquet(DATA_PROCESSED / "variables.parquet", columns=cles + ["periode", "d_moy7", "v_moy7"])
Xv = Xv[Xv.periode == "test"].drop(columns="periode")
P = P.merge(Xv, on=cles, how="left", validate="one_to_one")
P["Moyenne 7 jours|demande"], P["Moyenne 7 jours|ventes"] = P.d_moy7, P.v_moy7

ORDRE = ["Moyenne 7 jours", "Régression linéaire", "Ridge", "Lasso", "KNN", "Random forest", "XGBoost", "LSTM"]
modeles = [m for m in ORDRE if f"{m}|demande" in P]
C = {"modeles": modeles, "tableau": {}}
for m in modeles:
    ligne = {}
    for cible, col in [("demande", "cible_demande"), ("ventes", "cible_ventes")]:
        if f"{m}|{cible}" in P:
            ligne[cible] = metriques(P[f"{m}|{cible}"], P[col])
    if m in R6:
        ligne["validation"] = R6[m]["reglage"][R6[m]["retenu"]]["wape_moyen"]
        ligne["retenu"] = R6[m]["retenu"]
    elif m == "LSTM" and R7.get("LSTM", {}).get("reglage"):
        cfg = min(R7["LSTM"]["reglage"], key=lambda c: R7["LSTM"]["reglage"][c]["wape_moyen"])
        ligne["validation"], ligne["retenu"] = R7["LSTM"]["reglage"][cfg]["wape_moyen"], cfg
    else:
        ligne["validation"] = R5["references"]["demande"]["Moyenne 7 jours"]["validation"]["wape"]
    C["tableau"][m] = ligne

# ---------------------------------------------------------------- Diebold-Mariano
serie = P.store_id.astype(np.int64) * 10_000 + P.product_id
err = {m: np.abs(P[f"{m}|demande"] - P.cible_demande).to_numpy() for m in modeles}
meilleur = min(modeles, key=lambda m: C["tableau"][m]["demande"]["wape"])
C["meilleur"] = meilleur
DM = {}
for a in modeles:
    for b in modeles:
        if a == b:
            continue
        d = pd.Series(err[a] - err[b]).groupby(serie.values).mean()
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
        DM[f"{a} | {b}"] = {"stat": float(t), "p": float(2 * stats.norm.sf(abs(t))),
                            "ecart_wape_points": float((err[a].sum() - err[b].sum()) / P.cible_demande.sum() * 100)}
C["diebold_mariano"] = DM

# ---------------------------------------------------------------- M01 : erreurs de test
fig, ax = plt.subplots(figsize=(7.8, 3.6))
y = np.arange(len(modeles))[::-1]
wd = [C["tableau"][m]["demande"]["wape"] * 100 for m in modeles]
wv = [C["tableau"][m].get("ventes", {}).get("wape", np.nan) * 100 for m in modeles]
cd = [GRIS if m == "Moyenne 7 jours" else (BLEU if m == meilleur else SARCELLE) for m in modeles]
ax.barh(y + 0.19, wd, 0.38, color=cd, label="cible : demande reconstituée")
ax.barh(y - 0.19, wv, 0.38, color=OR_CLAIR, label="cible : ventes observées")
for yi, a, b in zip(y, wd, wv):
    ax.text(a + 0.3, yi + 0.19, f"{a:.1f} %".replace(".", ","), va="center", fontsize=7.5, color=BLEU)
    if np.isfinite(b):
        ax.text(b + 0.3, yi - 0.19, f"{b:.1f} %".replace(".", ","), va="center", fontsize=7, color=GRIS)
ax.axvline(wd[0], color=GRIS, lw=0.8, ls="--")
ax.set_yticks(y, modeles)
ax.set(xlabel="WAPE sur la semaine de test (%)", title="Erreur de chaque modèle sur la semaine de test",
       xlim=(0, max(np.nanmax(wv), max(wd)) * 1.15))
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=SARCELLE, label="cible : demande reconstituée"),
                   Patch(color=OR_CLAIR, label="cible : ventes observées"),
                   plt.Line2D([], [], color=GRIS, ls="--", lw=0.8, label="référence (moyenne 7 jours, demande)")],
          fontsize=7.5, loc="upper center", ncol=3, bbox_to_anchor=(0.45, -0.16))
ax.grid(axis="y", visible=False)
sauver(fig, "M01_erreurs_test")

# ---------------------------------------------------------------- M02 : validation contre test
fig, ax = plt.subplots(figsize=(7.4, 3.2))
ordre_v = sorted(modeles, key=lambda m: -C["tableau"][m]["validation"])
yy = np.arange(len(ordre_v))
v = [C["tableau"][m]["validation"] * 100 for m in ordre_v]
t = [C["tableau"][m]["demande"]["wape"] * 100 for m in ordre_v]
for yi, a, b in zip(yy, v, t):
    ax.plot([a, b], [yi, yi], color=GRIS, lw=1.2, zorder=1)
ax.scatter(v, yy, s=45, color=SARCELLE, zorder=2, label="validation (moyenne V1-V3)")
ax.scatter(t, yy, s=45, color=BRIQUE, zorder=2, label="semaine de test")
for yi, a, b in zip(yy, v, t):
    ax.text(max(a, b) + 0.12, yi, f"{a:.1f} → {b:.1f}".replace(".", ","), va="center", fontsize=7.2, color=BLEU)
ax.set_yticks(yy, ordre_v)
ax.set(xlabel="WAPE sur la demande (%)", title="Le classement de validation se retrouve sur le test",
       xlim=(min(v + t) - 0.6, max(v + t) + 1.6))
ax.legend(fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2), frameon=False)
ax.grid(axis="y", visible=False)
sauver(fig, "M02_validation_test")

# ---------------------------------------------------------------- M03 : ce que les modèles utilisent
LIB = {"d_j1": "demande veille", "d_j2": "demande j-2", "d_j7": "demande j-7", "d_j14": "demande j-14",
       "d_moy7": "demande moy. 7 j", "d_moy14": "demande moy. 14 j", "d_moy28": "demande moy. 28 j",
       "d_et7": "écart-type 7 j", "d_meme_jour4": "même jour 4 sem.", "v_j1": "ventes veille", "v_j7": "ventes j-7",
       "v_moy7": "ventes moy. 7 j", "v_moy28": "ventes moy. 28 j", "rupt_j1": "rupture veille",
       "rupt_moy7": "rupture moy. 7 j", "part_perdue_moy7": "part perdue 7 j", "jour_semaine": "jour de la semaine",
       "ferie_weekend": "week-end / férié", "promotion": "promotion", "remise": "remise",
       "remise_manquante": "remise manquante", "precpt": "pluie", "avg_temperature": "température",
       "avg_humidity": "humidité", "avg_wind_level": "vent", "city_id": "ville", "store_id": "magasin",
       "product_id": "produit", "management_group_id": "groupe de gestion", "first_category_id": "catégorie 1",
       "second_category_id": "catégorie 2", "third_category_id": "catégorie 3"}


def lib(v):
    for k in sorted(LIB, key=len, reverse=True):
        v = v.replace(k, LIB[k])
    return v.replace("_x_", " × ").replace("jour_", "jour ")


fig, ax = plt.subplots(1, 2, figsize=(7.8, 4.2))
imp = pd.Series(R6["XGBoost"]["importance"]).sort_values().tail(12)
ax[0].barh([lib(i) for i in imp.index], imp.values * 100, color=BLEU)
ax[0].set(xlabel="part du gain total (%)", title="XGBoost : importance")
co = pd.Series(R6["Lasso"]["coefficients"])
co = co.reindex(co.abs().sort_values().index).tail(12)
ax[1].barh([lib(i) for i in co.index], co.values, color=[SARCELLE if v > 0 else BRIQUE for v in co.values])
ax[1].axvline(0, color=GRIS, lw=0.8)
ax[1].set(xlabel="coefficient (variables standardisées)", title="Lasso : coefficients")
for a in ax:
    a.tick_params(axis="y", labelsize=7.5)
    a.grid(axis="y", visible=False)
sauver(fig, "M03_importance")
C["lasso_variables_non_nulles"] = R6["Lasso"].get("variables_non_nulles")
C["lasso_nb_variables"] = len(R6["Lasso"]["coefficients"])

# ---------------------------------------------------------------- M04 : Diebold-Mariano
n = len(modeles)
Mx = np.full((n, n), np.nan); Mp = np.full((n, n), np.nan)
for i, a in enumerate(modeles):
    for j, b in enumerate(modeles):
        if a != b:
            Mx[i, j] = DM[f"{a} | {b}"]["ecart_wape_points"]; Mp[i, j] = DM[f"{a} | {b}"]["p"]
fig, ax = plt.subplots(figsize=(6.6, 5.0))
lim = np.nanmax(np.abs(Mx))
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("d", [SARCELLE, "#FFFFFF", BRIQUE])
ax.imshow(Mx, cmap=cm, vmin=-lim, vmax=lim)
for i in range(n):
    for j in range(n):
        if i != j:
            etoile = "" if Mp[i, j] >= 0.05 else ("*" if Mp[i, j] >= 0.01 else ("**" if Mp[i, j] >= 0.001 else "***"))
            ax.text(j, i, (f"{Mx[i, j]:+.1f}" if abs(Mx[i, j]) >= 0.05 else "0,0").replace(".", ",") + etoile, ha="center", va="center", fontsize=7)
ax.set_xticks(range(n), modeles, rotation=40, ha="right", fontsize=7.5)
ax.set_yticks(range(n), modeles, fontsize=7.5)
ax.grid(False)
ax.set_title("Écart de WAPE, ligne moins colonne (points)", fontsize=9.5)
sauver(fig, "M04_diebold_mariano")

# ---------------------------------------------------------------- M05 : erreur selon la rupture du jour
groupes = pd.cut(P.heures_rupture, [-1, 0, 4, 8, 12, 15, 16], labels=["0", "1-4", "5-8", "9-12", "13-15", "16"])
choix = [m for m in ["Moyenne 7 jours", "Ridge", "XGBoost", "LSTM"] if m in modeles]
choix = list(dict.fromkeys(choix))
fig, ax = plt.subplots(figsize=(7.4, 3.0))
larg = 0.8 / len(choix)
for k, m in enumerate(choix):
    w = P.assign(e=err[m]).groupby(groupes, observed=True).apply(lambda g: g.e.sum() / g.cible_demande.sum() * 100, include_groups=False)
    ax.bar(np.arange(len(w)) + (k - (len(choix) - 1) / 2) * larg, w.values, larg,
           color=[GRIS, SARCELLE, BLEU, OR][k], label=m)
    C.setdefault("wape_par_rupture", {})[m] = w.round(2).to_dict()
ax.set_xticks(range(len(w)), w.index.astype(str))
ax.set(xlabel="heures de rupture le jour prévu", ylabel="WAPE (%)", title="Erreur selon la rupture du jour prévu")
ax.legend(fontsize=7.5, ncol=len(choix), loc="upper center")
ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
sauver(fig, "M05_erreur_selon_rupture")

# ---------------------------------------------------------------- M06 : la semaine de test, jour par jour
j = P.groupby("dt")[["cible_demande"] + [f"{m}|demande" for m in choix]].sum()
fig, ax = plt.subplots(figsize=(7.4, 2.9))
ax.plot(j.index, j.cible_demande / 1e3, color=BRIQUE, lw=2, marker="o", ms=4, label="demande reconstituée")
for k, m in enumerate(choix):
    ax.plot(j.index, j[f"{m}|demande"] / 1e3, color=[GRIS, SARCELLE, BLEU, OR][k], lw=1.3, ls=["--", ":", "-", "-."][k], label=m)
ax.set(ylabel="total du jour (milliers)", title="Semaine de test : demande totale et prévisions")
JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]
ax.set_xticks(j.index, [f"{JOURS[d.dayofweek]} {d:%d/%m}" for d in pd.to_datetime(j.index)])
ax.legend(fontsize=7.5, ncol=len(choix) + 1, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
sauver(fig, "M06_semaine_test")
C["semaine_test_totaux"] = {str(k.date()): {c: round(float(v), 1) for c, v in r.items()} for k, r in j.iterrows()}

ecrire_json(C, "08_comparaison.json")
for m in modeles:
    t = C["tableau"][m]
    print(f"{m:22s} val {t['validation']*100:6.2f}  test dem {t['demande']['wape']*100:6.2f} biais {t['demande']['biais']*100:+6.2f}"
          f"  ventes {t.get('ventes', {}).get('wape', np.nan)*100:6.2f}")
print("meilleur", meilleur)
for k, v in DM.items():
    if k.startswith(meilleur + " |"):
        print(k, round(v["ecart_wape_points"], 2), f"p={v['p']:.2g}")

# ---------------------------------------------------------------- M07 : courbes d'apprentissage du LSTM
if R7.get("LSTM", {}).get("reglage"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.9))
    styles = {"cachee=64, epoques=6": (SARCELLE, "-"), "cachee=64, epoques=12": (SARCELLE, "--"),
              "cachee=128, epoques=6": (BLEU, "-"), "cachee=128, epoques=12": (BLEU, "--")}
    for cfg, r in R7["LSTM"]["reglage"].items():
        h = r["historique"]
        ep = [e["epoque"] for e in h["V1"]]
        app = np.mean([[e["mae_apprentissage"] for e in h[p]] for p in h], 0)
        val = np.mean([[e["wape_eval"] for e in h[p]] for p in h], 0) * 100
        c, ls = styles.get(cfg, (GRIS, "-"))
        lab = cfg.replace("cachee=", "").replace(", epoques=", " cellules, ") + " époques"
        a1.plot(ep, app, color=c, ls=ls, lw=1.4, marker="o", ms=2.5, label=lab)
        a2.plot(ep, val, color=c, ls=ls, lw=1.4, marker="o", ms=2.5, label=lab)
    a1.set(xlabel="époque", ylabel="MAE d'apprentissage", title="Erreur sur les jours appris")
    a2.set(xlabel="époque", ylabel="WAPE de validation (%)", title="Erreur sur la semaine évaluée")
    a2.axhline(C["tableau"]["XGBoost"]["validation"] * 100, color=GRIS, lw=0.8, ls=":")
    a2.text(1, C["tableau"]["XGBoost"]["validation"] * 100 + 0.04, "XGBoost (validation)", ha="left", va="bottom", fontsize=7, color=GRIS)
    h_, l_ = a1.get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    sauver(fig, "M07_lstm_apprentissage")

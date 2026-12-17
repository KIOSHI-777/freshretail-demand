"""Phase 3 : variables explicatives sans fuite, découpage temporel et modèles de référence.

Tâche : prévoir, la veille au soir, la demande (ou les ventes) du jour t de chaque série.
Une variable est admise si elle est connue à ce moment-là :
  - historique : uniquement les jours t-1 et avant (décalage d'au moins un jour) ;
  - décisions de l'enseigne connues à l'avance : remise, promotion, calendrier ;
  - météo du jour t, traitée comme une prévision parfaite (hypothèse discutée dans le rapport).

Découpage :
  - 28 premiers jours : historique seulement (nécessaire aux moyennes sur 28 jours) ;
  - validation glissante sur les trois dernières semaines du train (V1, V2, V3) ;
  - test : semaine officielle 26/06 - 02/07, jamais utilisée pour un choix.

Sorties : data/processed/variables.parquet, results/05_references.json, figures V01 à V04.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from config import DATA_PROCESSED
from utils import BLEU, BRIQUE, GRIS, JOURS, OR, OR_CLAIR, SARCELLE, SARCELLE_CLAIR, ecrire_json, sauver, style

style()
C = {}
tr = pd.read_parquet(DATA_PROCESSED / "demande_train.parquet")
ev = pd.read_parquet(DATA_PROCESSED / "demande_eval.parquet")
df = pd.concat([tr.assign(jeu="train"), ev.assign(jeu="test")], ignore_index=True)
df = df.sort_values(["store_id", "product_id", "dt"], kind="mergesort").reset_index(drop=True)
NS = df.groupby(["store_id", "product_id"]).ngroups
NJ = len(df) // NS
assert NJ == 97 and (df.groupby(["store_id", "product_id"]).size() == NJ).all()
dates = df.dt.iloc[:NJ].reset_index(drop=True)
assert (df.dt.to_numpy().reshape(NS, NJ) == dates.to_numpy()[None, :]).all()


def mat(col):
    return df[col].to_numpy(dtype=np.float64).reshape(NS, NJ)


D, Vt, R = mat("demande"), mat("sale_amount"), mat("stock_hour6_22_cnt")


def decale(X, k):
    out = np.full_like(X, np.nan)
    out[:, k:] = X[:, :-k]
    return out


def moyenne_passee(X, n):
    """Moyenne des jours t-n à t-1 (le jour t n'est jamais inclus)."""
    cs = np.concatenate([np.zeros((X.shape[0], 1)), np.cumsum(X, 1)], 1)
    out = np.full_like(X, np.nan)
    out[:, n:] = (cs[:, n:-1] - cs[:, :-n - 1]) / n
    return out


def ecart_type_passe(X, n):
    m1, m2 = moyenne_passee(X, n), moyenne_passee(X ** 2, n)
    return np.sqrt(np.maximum(m2 - m1 ** 2, 0))


V = {
    # historique de la demande reconstituée
    "d_j1": decale(D, 1), "d_j2": decale(D, 2), "d_j7": decale(D, 7), "d_j14": decale(D, 14),
    "d_moy7": moyenne_passee(D, 7), "d_moy14": moyenne_passee(D, 14), "d_moy28": moyenne_passee(D, 28),
    "d_et7": ecart_type_passe(D, 7),
    "d_meme_jour4": (decale(D, 7) + decale(D, 14) + decale(D, 21) + decale(D, 28)) / 4,
    # historique des ventes et des ruptures
    "v_j1": decale(Vt, 1), "v_j7": decale(Vt, 7), "v_moy7": moyenne_passee(Vt, 7), "v_moy28": moyenne_passee(Vt, 28),
    "rupt_j1": decale(R, 1), "rupt_moy7": moyenne_passee(R, 7),
}
V["part_perdue_moy7"] = 1 - moyenne_passee(Vt, 7) / np.where(moyenne_passee(D, 7) > 0, moyenne_passee(D, 7), np.nan)
X = pd.DataFrame({k: v.ravel().astype(np.float32) for k, v in V.items()})
X["part_perdue_moy7"] = X.part_perdue_moy7.fillna(0)

# variables connues à l'avance
X["jour_semaine"] = df.dt.dt.dayofweek.astype(np.int8)
X["ferie_weekend"] = df.holiday_flag.astype(np.int8)
X["promotion"] = df.activity_flag.astype(np.int8)
remise_manquante = (df.discount <= 0) | (df.discount > 1)
X["remise"] = np.where(remise_manquante, 0, 1 - df.discount).astype(np.float32)
X["remise_manquante"] = remise_manquante.astype(np.int8)
for c in ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]:
    X[c] = df[c].astype(np.float32)
for c in ["city_id", "store_id", "product_id", "management_group_id", "first_category_id",
          "second_category_id", "third_category_id"]:
    X[c] = df[c].astype(np.int32)
X["dt"], X["jeu"] = df.dt, df.jeu
X["cible_demande"] = df.demande.astype(np.float32)
X["cible_ventes"] = df.sale_amount.astype(np.float32)
X["heures_rupture"] = df.stock_hour6_22_cnt.astype(np.int8)

# ---------------------------------------------------------------- contrôle anti-fuite
# 1) un décalage d'un jour se lit bien sur la veille de la même série
i = 5 * NJ + 40
assert X.d_j1.iloc[i] == np.float32(df.demande.iloc[i - 1]) and df.store_id.iloc[i] == df.store_id.iloc[i - 1]
# 2) aucune variable d'historique ne change si l'on modifie la cible du jour t et des jours suivants
D2 = D.copy(); D2[:, 60:] += 1000.0
assert np.allclose(moyenne_passee(D2, 28)[:, :61], moyenne_passee(D, 28)[:, :61], equal_nan=True)
assert np.allclose(decale(D2, 1)[:, :61], decale(D, 1)[:, :61], equal_nan=True)
# 3) corrélation de la cible avec la variable « ventes du jour » décalée de 0 jour : interdite, absente
assert "sale_amount" not in X.columns and "demande" not in X.columns
C["controle_fuite"] = "décalages vérifiés : aucune variable d'historique ne dépend du jour prévu ni des jours suivants"

# ---------------------------------------------------------------- découpage temporel
j = pd.Series(np.tile(np.arange(NJ), NS))
debut_modele = dates.iloc[28]
X["periode"] = "historique"
X.loc[(j >= 28).values & (X.jeu == "train").values, "periode"] = "apprentissage"
plis = {"V1": (dates.iloc[69], dates.iloc[75]), "V2": (dates.iloc[76], dates.iloc[82]), "V3": (dates.iloc[83], dates.iloc[89])}
for nom, (a, b) in plis.items():
    X.loc[X.dt.between(a, b).values, "periode"] = nom
X.loc[(X.jeu == "test").values, "periode"] = "test"
C["dates"] = {"historique": [str(dates.iloc[0].date()), str(dates.iloc[27].date())],
              **{k: [str(a.date()), str(b.date())] for k, (a, b) in plis.items()},
              "test": [str(dates.iloc[90].date()), str(dates.iloc[96].date())]}
C["lignes_par_periode"] = X.periode.value_counts().to_dict()
variables = [c for c in X.columns if c not in ("dt", "jeu", "cible_demande", "cible_ventes", "heures_rupture", "periode")]
C["variables"] = variables
C["nb_variables"] = len(variables)
X.to_parquet(DATA_PROCESSED / "variables.parquet", index=False)

# ---------------------------------------------------------------- modèles de référence
def metriques(pred, vrai):
    e = pred - vrai
    return {"wape": float(np.abs(e).sum() / vrai.sum()), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())), "biais": float(e.sum() / vrai.sum())}


refs = {
    "Veille": ("d_j1", "v_j1"),
    "Même jour, semaine passée": ("d_j7", "v_j7"),
    "Moyenne 7 jours": ("d_moy7", "v_moy7"),
    "Moyenne 28 jours": ("d_moy28", "v_moy28"),
    "Même jour, 4 semaines": ("d_meme_jour4", None),
}
X["v_meme_jour4"] = ((decale(Vt, 7) + decale(Vt, 14) + decale(Vt, 21) + decale(Vt, 28)) / 4).ravel()
refs["Même jour, 4 semaines"] = ("d_meme_jour4", "v_meme_jour4")
R_ = {}
for cible, col_c, k in [("demande", "cible_demande", 0), ("ventes", "cible_ventes", 1)]:
    R_[cible] = {}
    for nom, cols in refs.items():
        R_[cible][nom] = {}
        for p in ["V1", "V2", "V3", "test"]:
            s = X.periode == p
            R_[cible][nom][p] = metriques(X.loc[s, cols[k]].to_numpy(np.float64), X.loc[s, col_c].to_numpy(np.float64))
        R_[cible][nom]["validation"] = {m: float(np.mean([R_[cible][nom][p][m] for p in ["V1", "V2", "V3"]]))
                                        for m in ["wape", "mae", "rmse", "biais"]}
# ventes des jours sans rupture : là où ventes et demande coïncident
s = (X.periode == "test") & (X.heures_rupture == 0)
R_["test_jours_sans_rupture"] = {nom: metriques(X.loc[s, cols[0]].to_numpy(np.float64),
                                                X.loc[s, "cible_ventes"].to_numpy(np.float64)) for nom, cols in refs.items()}
C["references"] = R_
meilleure = min(refs, key=lambda n: R_["demande"][n]["validation"]["wape"])
C["meilleure_reference_validation"] = meilleure

# ---------------------------------------------------------------- V01 : découpage temporel
fig, ax = plt.subplots(figsize=(7.8, 2.3))
blocs = [("historique (28 j)", dates.iloc[0], dates.iloc[27], GRIS),
         ("apprentissage", dates.iloc[28], dates.iloc[68], SARCELLE_CLAIR)]
for (k, (a, b)), c in zip(plis.items(), [OR_CLAIR, OR, "#B8801F"]):
    blocs.append((k, a, b, c))
blocs.append(("test", dates.iloc[90], dates.iloc[96], BRIQUE))
for nom, a, b, c in blocs:
    ax.barh(0, (b - a).days + 1, left=a - pd.Timedelta(hours=12), color=c, height=0.5, edgecolor="white")
    ax.text(a + (b - a) / 2, 0, nom, ha="center", va="center", fontsize=7.5,
            color="white" if c in (GRIS, BRIQUE, "#B8801F") else BLEU, fontweight="bold")
for n, (k, (a, b)) in enumerate(plis.items()):
    yk = -0.42 - 0.16 * n
    ax.plot([dates.iloc[28] - pd.Timedelta(hours=12), a - pd.Timedelta(hours=12)], [yk, yk], color=SARCELLE, lw=2.2,
            solid_capstyle="butt")
    ax.plot([a - pd.Timedelta(hours=12), b + pd.Timedelta(hours=12)], [yk, yk], color=OR, lw=2.2, solid_capstyle="butt")
    ax.text(b + pd.Timedelta(hours=30), yk, f"apprentissage puis évaluation sur {k}", va="center", fontsize=6.8, color=BLEU)
ax.set_xlim(dates.iloc[0] - pd.Timedelta(days=1), dates.iloc[96] + pd.Timedelta(days=17))
ax.set_ylim(-0.85, 0.4); ax.set_yticks([]); ax.grid(False)
ax.spines["left"].set_visible(False)
ax.set_title("Découpage dans le temps")
fig.autofmt_xdate()
sauver(fig, "V01_decoupage_temporel")

# ---------------------------------------------------------------- V02 : erreurs des références
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.3), sharey=True)
noms = list(refs)
y = np.arange(len(noms))[::-1]
for a, cible, t in [(ax[0], "demande", "Cible : demande reconstituée"), (ax[1], "ventes", "Cible : ventes observées")]:
    val = [R_[cible][n]["validation"]["wape"] * 100 for n in noms]
    tst = [R_[cible][n]["test"]["wape"] * 100 for n in noms]
    a.barh(y + 0.18, val, 0.36, color=SARCELLE, label="validation (moyenne V1-V3)")
    a.barh(y - 0.18, tst, 0.36, color=BRIQUE, label="semaine de test")
    for yi, v1, v2 in zip(y, val, tst):
        a.text(v1 + 0.5, yi + 0.18, f"{v1:.1f}".replace(".", ","), va="center", fontsize=7)
        a.text(v2 + 0.5, yi - 0.18, f"{v2:.1f}".replace(".", ","), va="center", fontsize=7)
    a.set(title=t, xlabel="WAPE (%)", xlim=(0, max(val + tst) * 1.18))
    a.grid(axis="y", visible=False)
ax[0].set_yticks(y, noms)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.55, -0.04))
fig.tight_layout(rect=(0, 0.07, 1, 1))
sauver(fig, "V02_references")

# ---------------------------------------------------------------- V03 : lien de chaque variable avec la cible
app = X[X.periode == "apprentissage"].sample(1_000_000, random_state=0)
num = [v for v in variables if not v.endswith("_id")]
rho = app[num + ["cible_demande"]].corr(method="spearman")["cible_demande"].drop("cible_demande").sort_values()
C["spearman_variables_cible"] = rho.round(3).to_dict()
fig, ax = plt.subplots(figsize=(7.4, 5.0))
couleur = [BLEU if v.startswith("d_") else SARCELLE if v.startswith(("v_", "rupt", "part")) else OR for v in rho.index]
LIB = {"d_j1": "demande de la veille", "d_j2": "demande à j-2", "d_j7": "demande à j-7", "d_j14": "demande à j-14",
       "d_moy7": "demande moyenne 7 j", "d_moy14": "demande moyenne 14 j", "d_moy28": "demande moyenne 28 j",
       "d_et7": "écart-type de la demande 7 j", "d_meme_jour4": "demande même jour, 4 sem.",
       "v_j1": "ventes de la veille", "v_j7": "ventes à j-7", "v_moy7": "ventes moyennes 7 j",
       "v_moy28": "ventes moyennes 28 j", "rupt_j1": "heures de rupture la veille",
       "rupt_moy7": "heures de rupture, moyenne 7 j", "part_perdue_moy7": "part de demande perdue 7 j",
       "jour_semaine": "jour de la semaine", "ferie_weekend": "week-end ou férié", "promotion": "promotion",
       "remise": "profondeur de remise", "remise_manquante": "remise non renseignée", "precpt": "pluie",
       "avg_temperature": "température", "avg_humidity": "humidité", "avg_wind_level": "vent"}
ax.barh([LIB[v] for v in rho.index], rho.values, color=couleur)
ax.axvline(0, color=GRIS, lw=0.8)
for yi, v in enumerate(rho.values):
    ax.text(v + (0.01 if v >= 0 else -0.01), yi, f"{v:.2f}".replace(".", ","), va="center",
            ha="left" if v >= 0 else "right", fontsize=7)
ax.set(xlabel="corrélation de Spearman avec la demande du jour", title="Lien des variables avec la cible (apprentissage)",
       xlim=(min(rho.min() * 1.4, -0.15), 1.0))
ax.legend(handles=[Patch(color=BLEU, label="historique de la demande"),
                   Patch(color=SARCELLE, label="historique des ventes et ruptures"),
                   Patch(color=OR, label="connues à l'avance")], fontsize=7.5, loc="lower right")
ax.grid(axis="y", visible=False)
sauver(fig, "V03_variables_cible")

# ---------------------------------------------------------------- V04 : erreur de la meilleure référence par jour
col = refs[meilleure][0]
t = X[X.periode.isin(["V1", "V2", "V3", "test"])]
par_jour = t.groupby("dt").apply(lambda g: np.abs(g[col] - g.cible_demande).sum() / g.cible_demande.sum() * 100,
                                 include_groups=False)
fig, ax = plt.subplots(figsize=(7.8, 2.8))
couleurs_j = [BRIQUE if d >= dates.iloc[90] else SARCELLE for d in par_jour.index]
ax.bar(par_jour.index, par_jour.values, color=couleurs_j, width=0.8)
for d, v in par_jour.items():
    ax.text(d, v + 0.6, JOURS[d.dayofweek][:2], ha="center", fontsize=6.5, color=BLEU)
ax.set(ylabel="WAPE (%)", title=f"Erreur quotidienne de la référence « {meilleure} »")
ax.legend(handles=[Patch(color=SARCELLE, label="validation"), Patch(color=BRIQUE, label="test")], fontsize=7.5,
          loc="upper left", ncol=2)
ax.set_ylim(0, par_jour.max() * 1.32)
fig.autofmt_xdate()
sauver(fig, "V04_erreur_par_jour")
C["wape_par_jour_meilleure_reference"] = {str(k.date()): round(float(v), 2) for k, v in par_jour.items()}

ecrire_json(C, "05_references.json")
for k, v in C.items():
    if k not in ("references", "variables", "spearman_variables_cible"):
        print(k, v)
for cible in ["demande", "ventes"]:
    for n in refs:
        print(cible, n, {p: round(R_[cible][n][p]["wape"] * 100, 2) for p in ["V1", "V2", "V3", "validation", "test"]},
              "biais test", round(R_[cible][n]["test"]["biais"] * 100, 2))
print(rho.round(3).to_string())

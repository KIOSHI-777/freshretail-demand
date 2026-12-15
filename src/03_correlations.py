"""Phase 1c : corrélations et dépendances temporelles du train.

Produit les figures figures/E11 à E16 et les chiffres associés
(results/03_correlations.json).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from config import HEURE_DEBUT, HEURE_FIN
from utils import (BLEU, BRIQUE, GRIS, JOURS, OR, SARCELLE, SARCELLE_CLAIR,
                   charger, ecrire_json, sauver, style)

style()
df, V, S = charger("train")
cle = ["store_id", "product_id"]
ordre = np.lexsort((df.dt.values, df.product_id.values, df.store_id.values))
df, V, S = df.iloc[ordre].reset_index(drop=True), V[ordre], S[ordre]
n_series, n_jours = len(df) // 90, 90
assert (df.groupby(cle).size() == n_jours).all()

df["dow"] = df.dt.dt.dayofweek
moy_serie = df.groupby(cle).sale_amount.transform("mean")
df["vente_rel"] = np.where(moy_serie > 0, df.sale_amount / moy_serie, np.nan)
g = df.groupby(cle, sort=False)
df["vente_j1"] = g.sale_amount.shift(1)
df["vente_j7"] = g.sale_amount.shift(7)
df["rupture_j1"] = g.stock_hour6_22_cnt.shift(1)
df["remise"] = np.where(df.discount > 0, 1 - df.discount.clip(upper=1), np.nan)
C = {}

# ---------------------------------------------------------------- E11 matrice de corrélation
noms = {
    "sale_amount": "ventes du jour", "vente_j1": "ventes de la veille", "vente_j7": "ventes à j-7",
    "stock_hour6_22_cnt": "heures en rupture", "rupture_j1": "rupture de la veille",
    "remise": "profondeur de remise", "activity_flag": "promotion", "holiday_flag": "week-end / férié",
    "precpt": "pluie", "avg_temperature": "température", "avg_humidity": "humidité",
    "avg_wind_level": "vent",
}
M = df[list(noms)].rename(columns=noms).corr(method="spearman")
cmap = LinearSegmentedColormap.from_list("div", [BRIQUE, "#F4E3DC", "#FFFFFF", "#D5E8E5", SARCELLE])
masque = np.triu(np.ones_like(M, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(7.4, 6.2))
im = ax.imshow(np.ma.masked_array(M.values, masque), cmap=cmap, vmin=-1, vmax=1)
for i in range(len(M)):
    for j in range(i + 1):
        v = M.values[i, j]
        ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center", fontsize=7,
                color="white" if abs(v) > 0.6 else BLEU)
ax.set_xticks(range(len(M)), M.columns, rotation=45, ha="right")
ax.set_yticks(range(len(M)), M.index)
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02, label="corrélation de Spearman")
ax.set_title("Corrélations entre variables journalières")
sauver(fig, "E11_matrice_correlation")
C["spearman"] = M.round(3).to_dict()

# Corrélations intra-série (variables centrées par série) : effet net de l'hétérogénéité des volumes
cols = ["sale_amount", "stock_hour6_22_cnt", "remise", "activity_flag", "holiday_flag", "precpt", "avg_temperature"]
centre = df[cols] - df.groupby(cle, sort=False)[cols].transform("mean")
C["pearson_intra_serie_avec_ventes"] = centre.corr().sale_amount.round(3).to_dict()

# ---------------------------------------------------------------- E12 autocorrélation
def acf_series(X, lags):
    X = X - X.mean(1, keepdims=True)
    var = (X ** 2).sum(1)
    ok = var > 0
    out = np.stack([(X[:, k:] * X[:, :-k]).sum(1) / np.where(ok, var, 1) for k in lags], 1)
    return out[ok]

lags = np.arange(1, 29)
Xv = df.sale_amount.to_numpy().reshape(n_series, n_jours)
Xr = df.stock_hour6_22_cnt.to_numpy().reshape(n_series, n_jours).astype(float)
A_v, A_r = acf_series(Xv, lags), acf_series(Xr, lags)
borne = 1.96 / np.sqrt(n_jours)
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.1), sharey=True)
for a, A, c, t in [(ax[0], A_v, SARCELLE, "Ventes du jour"), (ax[1], A_r, BRIQUE, "Heures en rupture")]:
    q1, med, q3 = np.percentile(A, [25, 50, 75], axis=0)
    a.fill_between(lags, q1, q3, color=c, alpha=0.18, lw=0, label="écart interquartile")
    a.plot(lags, med, color=c, marker="o", ms=3, lw=1.4, label="médiane des séries")
    a.axhspan(-borne, borne, color=GRIS, alpha=0.15, lw=0, label="zone non significative (5 %)")
    for k in (7, 14, 21, 28):
        a.axvline(k, color=OR, lw=0.8, ls=":")
    a.axhline(0, color=GRIS, lw=0.6)
    a.set(title=t, xlabel="décalage (jours)", xticks=[1, 7, 14, 21, 28])
ax[0].set_ylabel("autocorrélation")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1))
sauver(fig, "E12_autocorrelation")
C["acf_ventes_mediane"] = dict(zip(map(int, lags), np.round(np.median(A_v, 0), 3).tolist()))
C["acf_rupture_mediane"] = dict(zip(map(int, lags), np.round(np.median(A_r, 0), 3).tolist()))
C["acf_borne_5pct"] = round(float(borne), 3)

# ---------------------------------------------------------------- E13 nuages j-1 et j-7
from matplotlib.colors import LogNorm
bords = np.arange(-0.05, 5.06, 0.1)  # les ventes sont arrondies au dixième : une case par valeur
cmap_d = LinearSegmentedColormap.from_list("s", [SARCELLE_CLAIR, SARCELLE, BLEU])
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.5), sharey=True, layout="constrained")
for a, col, t in [(ax[0], "vente_j1", "Ventes du jour et de la veille"), (ax[1], "vente_j7", "Ventes du jour et de j-7")]:
    d = df[[col, "sale_amount"]].dropna()
    Hh, _, _ = np.histogram2d(d[col].clip(upper=5), d.sale_amount.clip(upper=5), bins=[bords, bords])
    pm = a.pcolormesh(bords, bords, np.ma.masked_equal(Hh.T, 0), cmap=cmap_d, norm=LogNorm(vmin=1, vmax=2e5))
    a.plot([0, 5], [0, 5], color=BRIQUE, lw=0.9, ls="--")
    rho = d.corr(method="spearman").iloc[0, 1]
    a.text(0.15, 4.85, f"ρ de Spearman = {rho:.2f}".replace(".", ","), fontsize=8.5, color=BLEU,
           fontweight="bold", va="top", bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    a.set(title=t, xlabel=("ventes de la veille" if col == "vente_j1" else "ventes à j-7") + " (tronquées à 5)",
          xlim=(-0.05, 5.05), ylim=(-0.05, 5.05))
    a.grid(False)
    C[f"spearman_{col}"] = round(float(rho), 3)
ax[0].set_ylabel("ventes du jour (tronquées à 5)")
fig.colorbar(pm, ax=list(ax), pad=0.02, label="couples-jours (échelle log)")
sauver(fig, "E13_nuages_decalages")

# ---------------------------------------------------------------- E14 profil heure × jour
ouv = slice(HEURE_DEBUT, HEURE_FIN)
P = np.stack([V[df.dow.values == j].mean(0) for j in range(7)])
P = P / P[:, ouv].mean()
fig, ax = plt.subplots(figsize=(7.8, 2.9))
im = ax.imshow(P[:, ouv], cmap=LinearSegmentedColormap.from_list("h", ["#FFFFFF", OR, BRIQUE]), aspect="auto",
               extent=[HEURE_DEBUT - 0.5, HEURE_FIN - 0.5, 6.5, -0.5])
ax.set_yticks(range(7), JOURS)
ax.set_xticks(range(HEURE_DEBUT, HEURE_FIN))
ax.set(xlabel="heure de la journée", title="Ventes moyennes par heure et par jour de la semaine")
ax.grid(False)
fig.colorbar(im, ax=ax, pad=0.01, label="indice (1 = moyenne)")
sauver(fig, "E14_profil_heure_jour")
C["indice_heure_jour_max"] = {"jour": JOURS[int(np.unravel_index(P[:, ouv].argmax(), P[:, ouv].shape)[0])],
                              "heure": int(np.unravel_index(P[:, ouv].argmax(), P[:, ouv].shape)[1] + HEURE_DEBUT),
                              "valeur": round(float(P[:, ouv].max()), 3)}
forme = P[:, ouv] / P[:, ouv].sum(1, keepdims=True)
C["correlation_profils_horaires_entre_jours_min"] = round(float(np.corrcoef(forme).min()), 3)

# ---------------------------------------------------------------- E15 distribution par jour de la semaine
sr = df[(df.stock_hour6_22_cnt == 0) & df.vente_rel.notna()]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
data = [sr.vente_rel[sr.dow == j].to_numpy() for j in range(7)]
bp = ax.boxplot(data, widths=0.6, showfliers=False, patch_artist=True, medianprops=dict(color=BLEU, lw=1.4),
                whiskerprops=dict(color=GRIS), capprops=dict(color=GRIS), boxprops=dict(lw=0.8, color=GRIS))
for j, b in enumerate(bp["boxes"]):
    b.set_facecolor(OR if j >= 5 else SARCELLE_CLAIR)
ax.axhline(1, color=GRIS, lw=0.8, ls="--")
ax.set_xticks(range(1, 8), JOURS)
ax.set(ylabel="ventes / moyenne de la série", title="Distribution des ventes relatives par jour (jours sans rupture)")
sauver(fig, "E15_distribution_jour_semaine")
C["quartiles_vente_rel_par_jour"] = {JOURS[j]: np.round(np.percentile(data[j], [25, 50, 75]), 3).tolist() for j in range(7)}

# ---------------------------------------------------------------- E16 promotions, remises et ruptures
df["tranche_remise"] = pd.cut(df.remise * 100, [-0.01, 0, 10, 20, 30, 100], labels=["0", "0-10", "10-20", "20-30", ">30"])
r_rem = df.groupby("tranche_remise", observed=True).stock_hour6_22_cnt.mean() / 16 * 100
r_pro = df.groupby("activity_flag").stock_hour6_22_cnt.mean() / 16 * 100
r_rv = df.assign(r1=df.rupture_j1 > 0).dropna(subset=["rupture_j1"]).groupby("r1").stock_hour6_22_cnt.mean() / 16 * 100
fig, ax = plt.subplots(1, 3, figsize=(7.8, 3.0), sharey=True, gridspec_kw=dict(width_ratios=[2.4, 1, 1]))
ax[0].bar(r_rem.index.astype(str), r_rem.values, color=OR)
ax[0].set(xlabel="remise sur le prix (%)", ylabel="heures en rupture (%)", title="Selon la remise")
ax[1].bar(["sans", "avec"], r_pro.values, color=[GRIS, SARCELLE])
ax[1].set(title="Selon la promotion")
ax[2].bar(["non", "oui"], r_rv.values, color=[GRIS, BRIQUE])
ax[2].set(title="Rupture la veille", xlabel="")
for a in ax:
    for p in a.patches:
        a.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.4, f"{p.get_height():.1f}".replace(".", ","),
               ha="center", fontsize=7.5, color=BLEU)
sauver(fig, "E16_ruptures_remises_promotions")
C["rupture_par_remise_pct"] = r_rem.round(2).to_dict()
C["rupture_par_promo_pct"] = {int(k): round(float(v), 2) for k, v in r_pro.items()}
C["rupture_selon_rupture_veille_pct"] = {str(k): round(float(v), 2) for k, v in r_rv.items()}

ecrire_json(C, "03_correlations.json")
for k, v in C.items():
    if k not in ("spearman", "acf_ventes_mediane", "acf_rupture_mediane"):
        print(f"{k}: {v}")
print("ACF ventes", C["acf_ventes_mediane"])
print("ACF rupture", C["acf_rupture_mediane"])
print(M.round(2).to_string())

"""Phase 1b : analyse exploratoire du train.

Produit les figures figures/E01 à E10 et les chiffres cités dans le rapport
(results/02_exploration.json).
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import HEURE_DEBUT, HEURE_FIN
from utils import (BLEU, BRIQUE, GRIS, JOURS, OR, OR_CLAIR, SARCELLE, SARCELLE_CLAIR,
                   charger, ecrire_json, sauver, style)

style()
df, V, S = charger("train")
ev = charger("eval", horaire=False)
H = np.arange(24)
ouv = slice(HEURE_DEBUT, HEURE_FIN)
df["dow"] = df.dt.dt.dayofweek
df["rupture"] = df.stock_hour6_22_cnt > 0
cle = ["store_id", "product_id"]
moy_serie = df.groupby(cle).sale_amount.transform("mean")
df["vente_rel"] = np.where(moy_serie > 0, df.sale_amount / moy_serie, np.nan)
C = {}

# ---------------------------------------------------------------- E01 profil horaire
part_ventes = V.sum(0) / V.sum()
taux_rupt = S.mean(0)
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.bar(H, part_ventes * 100, color=SARCELLE, width=0.75, label="part des ventes du jour (%)")
ax.set_xlabel("heure de la journée")
ax.set_ylabel("part des ventes (%)", color=SARCELLE)
ax.set_xticks(range(0, 24, 2))
ax2 = ax.twinx()
ax2.plot(H, taux_rupt * 100, color=BRIQUE, lw=2, marker="o", ms=3, label="heures en rupture (%)")
ax2.set_ylabel("couples en rupture (%)", color=BRIQUE)
ax2.spines["right"].set_visible(True)
ax2.grid(False)
ax.axvspan(HEURE_DEBUT - 0.5, HEURE_FIN - 0.5, color=OR, alpha=0.08)
ax.text(13.5, ax.get_ylim()[1] * 0.95, "plage 6 h - 22 h", ha="center", color=OR, fontsize=8, fontweight="bold")
ax.set_title("Profil horaire des ventes et des ruptures")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
sauver(fig, "E01_profil_horaire_ventes_ruptures")
C["part_ventes_6h_22h"] = float(part_ventes[ouv].sum())
C["pic_ventes_heure"] = int(H[np.argmax(part_ventes)])
C["taux_rupture_par_heure"] = dict(zip(map(int, H), np.round(taux_rupt, 4).tolist()))

# ---------------------------------------------------------------- E02 distribution des ventes
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1))
ax[0].hist(df.sale_amount.clip(upper=6), bins=np.arange(-0.05, 6.1, 0.1), color=BLEU)
ax[0].yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v/1e3:.0f}"))
ax[0].set(xlabel="ventes du jour (valeur normalisée, tronquée à 6)", ylabel="couples-jours (milliers)",
          title="Ventes journalières")
moy = df.groupby(cle).sale_amount.mean()
ax[1].hist(np.log10(moy[moy > 0]), bins=60, color=SARCELLE)
ax[1].set(xlabel="moyenne des ventes de la série (log10)", ylabel="nombre de séries",
          title="Moyenne des 50 000 séries")
sauver(fig, "E02_distribution_ventes")
C["ventes_quantiles"] = df.sale_amount.quantile([.25, .5, .75, .9, .99]).round(3).to_dict()
C["part_jours_vente_nulle"] = float((df.sale_amount == 0).mean())
C["moyenne_serie_quantiles"] = moy.quantile([.1, .5, .9]).round(3).to_dict()

# ---------------------------------------------------------------- E03 fréquence des ruptures
cnt = df.stock_hour6_22_cnt
taux_serie = df.groupby(cle).stock_hour6_22_cnt.mean() / 16
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1))
freq = cnt.value_counts(normalize=True).sort_index()
ax[0].bar(freq.index, freq.values * 100, color=[SARCELLE] + [BRIQUE] * (len(freq) - 1))
ax[0].set(xlabel="heures en rupture dans la journée (6 h - 22 h)", ylabel="part des couples-jours (%)",
          title="Durée des ruptures")
ax[0].set_xticks(range(0, 17, 2))
ax[1].hist(taux_serie * 100, bins=50, color=BRIQUE)
ax[1].set(xlabel="part des heures en rupture sur 90 jours (%)", ylabel="nombre de séries",
          title="Ruptures par série")
sauver(fig, "E03_frequence_ruptures")
C["part_jours_avec_rupture"] = float(df.rupture.mean())
C["part_heures_en_rupture_6h_22h"] = float(cnt.sum() / (len(df) * 16))
C["part_jours_rupture_toute_la_journee"] = float((cnt == 16).mean())
C["series_jamais_en_rupture"] = float((taux_serie == 0).mean())
C["series_plus_de_50pct_heures_rupture"] = float((taux_serie > 0.5).mean())

# ---------------------------------------------------------------- E04 heure de début de rupture
Sj = S[:, ouv]
avec = Sj.any(1)
premier = Sj[avec].argmax(1) + HEURE_DEBUT
toujours = Sj[avec].all(1)
debut_journee = (premier == HEURE_DEBUT)
fig, ax = plt.subplots(figsize=(7.2, 3.0))
vals = pd.Series(premier).value_counts(normalize=True).sort_index()
ax.bar(vals.index, vals.values * 100, color=BRIQUE, width=0.75)
ax.set(xlabel="heure de la première rupture du jour", ylabel="part des jours avec rupture (%)",
       title="Heure de la première rupture")
ax.set_xticks(range(HEURE_DEBUT, HEURE_FIN))
sauver(fig, "E04_heure_debut_rupture")
C["jours_rupture_debut_a_6h"] = float(debut_journee.mean())
C["jours_rupture_debut_apres_12h"] = float((premier >= 12).mean())

# ---------------------------------------------------------------- E05 l'effet de censure
grp = df.groupby(pd.cut(cnt, [-1, 0, 4, 8, 12, 15, 16], labels=["0", "1-4", "5-8", "9-12", "13-15", "16"]),
                 observed=True).vente_rel
med = grp.median(); q1 = grp.quantile(.25); q3 = grp.quantile(.75); n = grp.size()
fig, ax = plt.subplots(figsize=(7.2, 3.1))
x = np.arange(len(med))
ax.bar(x, med.values, color=[SARCELLE] + [BRIQUE] * (len(med) - 1), width=0.6)
ax.errorbar(x, med.values, yerr=[med - q1, q3 - med], fmt="none", ecolor=BLEU, capsize=4, lw=1)
ax.axhline(1, color=GRIS, ls="--", lw=1)
ax.set_xticks(x, med.index)
for xi, (m, k) in enumerate(zip(med.values, n.values)):
    ax.text(xi, 0.04, f"{k/1e3:,.0f} k jours".replace(",", " "), ha="center", va="bottom", fontsize=7,
            color="white" if m > 0.2 else BLEU, fontweight="bold")
ax.set_ylim(0, 1.6)
ax.set(xlabel="heures en rupture dans la journée", ylabel="ventes / moyenne de la série",
       title="Ventes relatives selon la durée de rupture")
sauver(fig, "E05_ventes_selon_duree_rupture")
C["vente_relative_mediane_selon_heures_rupture"] = med.round(3).to_dict()

# ---------------------------------------------------------------- E06 calendrier
jour = df.groupby("dt").agg(ventes=("sale_amount", "sum"), rupture=("stock_hour6_22_cnt", "mean"),
                            ferie=("holiday_flag", "max"), promo=("activity_flag", "mean"))
jour_ev = ev.groupby("dt").agg(ventes=("sale_amount", "sum"), ferie=("holiday_flag", "max"))
fig, ax = plt.subplots(figsize=(7.6, 3.2))
for d, f in jour.ferie.items():
    if f:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12), color=OR_CLAIR, alpha=0.45, lw=0)
ax.plot(jour.index, jour.ventes / 1e3, color=BLEU, lw=1.6, label="train")
ax.plot(jour_ev.index, jour_ev.ventes / 1e3, color=BRIQUE, lw=1.6, label="eval (test)")
ax.set(ylabel="ventes totales (milliers, normalisées)", title="Ventes totales par jour")
ax2 = ax.twinx(); ax2.plot(jour.index, jour.rupture / 16 * 100, color=SARCELLE, lw=1, ls="--", label="heures en rupture (%)")
ax2.set_ylabel("heures en rupture (%)", color=SARCELLE); ax2.grid(False); ax2.spines["right"].set_visible(True)
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=8)
fig.autofmt_xdate()
sauver(fig, "E06_ventes_par_jour")
semaine = df[~df.rupture].groupby("dow").vente_rel.mean()
C["vente_relative_par_jour_semaine_sans_rupture"] = dict(zip(JOURS, semaine.round(3).tolist()))
C["ferie_vs_ouvre_sans_rupture"] = df[~df.rupture].groupby("holiday_flag").vente_rel.mean().round(3).to_dict()

# ---------------------------------------------------------------- E07 remises et promotions
sr = df[~df.rupture & (df.discount > 0)].copy()
sr["remise"] = pd.cut(1 - sr.discount, [-0.2, 0.0001, 0.05, 0.10, 0.15, 0.20, 0.30, 1],
                      labels=["0", "0-5", "5-10", "10-15", "15-20", "20-30", ">30"])
rem = sr.groupby("remise", observed=True).vente_rel.agg(["mean", "size"])
promo = sr.groupby("activity_flag").vente_rel.mean()
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [3, 1.3]})
ax[0].bar(rem.index.astype(str), rem["mean"], color=OR)
ax[0].axhline(1, color=GRIS, ls="--", lw=1)
ax[0].set(xlabel="remise sur le prix (%)", ylabel="ventes / moyenne de la série", title="Effet de la remise")
ax[1].bar(["sans", "avec"], promo.values, color=[GRIS, SARCELLE])
ax[1].axhline(1, color=GRIS, ls="--", lw=1)
ax[1].set(title="Promotion", ylabel="ventes / moyenne de la série")
sauver(fig, "E07_remises_promotions")
C["vente_relative_par_remise_sans_rupture"] = rem["mean"].round(3).to_dict()
C["vente_relative_promo_sans_rupture"] = promo.round(3).to_dict()
C["part_jours_avec_remise"] = float((df.discount < 1).mean())
C["series_discount_zero"] = int(df[df.discount == 0].groupby(cle).ngroups)

# ---------------------------------------------------------------- E08 météo
sm = df[~df.rupture].copy()
sm["pluie"] = pd.cut(sm.precpt, [-0.1, 0.1, 2, 10, 25, 1e4], labels=["0", "0-2", "2-10", "10-25", ">25"])
sm["temp"] = pd.cut(sm.avg_temperature, [-50, 10, 15, 20, 25, 30, 60], labels=["<10", "10-15", "15-20", "20-25", "25-30", ">30"])
pl = sm.groupby("pluie", observed=True).vente_rel.mean()
te = sm.groupby("temp", observed=True).vente_rel.mean()
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.0))
ax[0].bar(pl.index.astype(str), pl.values, color=BLEU); ax[0].axhline(1, color=GRIS, ls="--", lw=1)
ax[0].set(xlabel="précipitations du jour (mm)", ylabel="ventes / moyenne de la série", title="Pluie")
ax[1].bar(te.index.astype(str), te.values, color=SARCELLE); ax[1].axhline(1, color=GRIS, ls="--", lw=1)
ax[1].set(xlabel="température moyenne (°C)", title="Température")
for a in ax:
    a.set_ylim(0.8, max(pl.max(), te.max()) * 1.05)
sauver(fig, "E08_meteo")
C["vente_relative_par_pluie_sans_rupture"] = pl.round(3).to_dict()
C["vente_relative_par_temperature_sans_rupture"] = te.round(3).to_dict()

# ---------------------------------------------------------------- E09 catégories et villes
cat = df.groupby("first_category_id").agg(ventes=("sale_amount", "sum"), rupture=("stock_hour6_22_cnt", "mean"))
cat["part"] = cat.ventes / cat.ventes.sum(); cat["rupture"] = cat.rupture / 16
cat = cat.sort_values("part", ascending=False).head(12)
vil = df.groupby("city_id").agg(rupture=("stock_hour6_22_cnt", "mean"), couples=("store_id", "size"))
vil["rupture"] = vil.rupture / 16; vil = vil.sort_values("rupture")
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.4))
ax[0].barh([f"cat. {i}" for i in cat.index][::-1], cat.part[::-1] * 100, color=SARCELLE)
for y, (p, r) in enumerate(zip(cat.part[::-1], cat.rupture[::-1])):
    ax[0].text(cat.part.max() * 100 * 1.42, y, f"{r:.0%}".replace("%", " %"), va="center", ha="right",
               fontsize=7.5, color=BRIQUE, fontweight="bold")
ax[0].text(cat.part.max() * 100 * 1.42, len(cat) - 0.35, "rupture", va="bottom", ha="right", fontsize=7.5, color=BRIQUE)
ax[0].set(xlabel="part des ventes totales (%)", title="12 premières catégories (niveau 1)")
ax[0].set_xlim(0, cat.part.max() * 100 * 1.45)
ax[0].set_ylim(-0.6, len(cat) + 0.2)
ax[1].barh([f"ville {i}" for i in vil.index], vil.rupture * 100, color=BRIQUE)
ax[1].set(xlabel="heures en rupture (%)", title="Ruptures par ville")
sauver(fig, "E09_categories_villes")
C["top_categories"] = {int(k): {"part_ventes": round(float(v.part), 4), "taux_rupture": round(float(v.rupture), 4)} for k, v in cat.iterrows()}
C["rupture_ville_min_max"] = [float(vil.rupture.min()), float(vil.rupture.max())]

# ---------------------------------------------------------------- E10 une série vue de près
cand = df.assign(i=np.arange(len(df))).groupby(cle).agg(m=("sale_amount", "mean"), r=("rupture", "mean"))
cand = cand[(cand.m > 3) & (cand.r.between(0.35, 0.6))]
couple = cand.sort_values("m").index[len(cand) // 2]
idx = df.index[(df.store_id == couple[0]) & (df.product_id == couple[1])].to_numpy()[-21:]
fig, ax = plt.subplots(figsize=(7.8, 3.3))
img = np.where(S[idx][:, ouv] == 1, np.nan, V[idx][:, ouv]).T
ax.imshow(np.ones_like(img), cmap="Greys", vmin=0, vmax=8, aspect="auto",
          extent=[-0.5, len(idx) - 0.5, HEURE_FIN - 0.5, HEURE_DEBUT - 0.5])
im = ax.imshow(img, cmap="YlGnBu", aspect="auto", extent=[-0.5, len(idx) - 0.5, HEURE_FIN - 0.5, HEURE_DEBUT - 0.5])
ry, rx = np.where(S[idx][:, ouv].T == 1)
ax.scatter(rx, ry + HEURE_DEBUT, marker="x", s=10, color=BRIQUE, lw=0.8, label="heure en rupture")
ax.set_xticks(range(len(idx)), df.dt.iloc[idx].dt.strftime("%d/%m"), rotation=90, fontsize=7)
ax.set(ylabel="heure", title=f"Ventes horaires d'un couple magasin × produit sur 3 semaines")
fig.colorbar(im, ax=ax, label="ventes de l'heure", pad=0.01)
sauver(fig, "E10_exemple_serie")
C["serie_exemple"] = {"store_id": int(couple[0]), "product_id": int(couple[1])}

# ---------------------------------------------------------------- comparaison train / eval
C["eval_part_jours_avec_rupture"] = float((ev.stock_hour6_22_cnt > 0).mean())
C["eval_part_heures_en_rupture"] = float(ev.stock_hour6_22_cnt.sum() / (len(ev) * 16))
C["eval_vente_moyenne"] = float(ev.sale_amount.mean())
C["train_vente_moyenne"] = float(df.sale_amount.mean())
C["train_vente_moyenne_7_derniers_jours"] = float(df[df.dt > df.dt.max() - pd.Timedelta(days=7)].sale_amount.mean())

ecrire_json(C, "02_exploration.json")
for k, v in C.items():
    if k != "taux_rupture_par_heure":
        print(f"{k}: {v}")

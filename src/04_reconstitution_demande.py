"""Phase 2 : reconstitution de la demande pendant les heures de rupture.

Principe. Pour chaque série (magasin x produit), un profil horaire w (16 heures, de 6 h à 21 h,
somme 1) est estimé sur les jours sans rupture du train, puis rapproché du profil de sa
catégorie (niveau 3) quand la série a peu de ventes. Un jour de rupture, le niveau du jour L
est estimé à partir des heures restées en stock :

    L = (S_I + m * L0) / (W_I + m)

S_I : ventes des heures en stock, W_I : part du profil couverte par ces heures,
L0 : niveau habituel de la série sur ses jours sans rupture (même type de jour),
m : poids donné à ce niveau habituel. La demande d'une heure en rupture vaut
max(ventes observées, L * w_h), celle d'une heure en stock vaut ses ventes.

Validation. Des masques de rupture réels sont appliqués à des jours sans rupture, dont on
connaît la vraie demande ; les paramètres k et m sont choisis sur la moitié des séries et
les erreurs sont mesurées sur l'autre moitié.

Sorties : data/processed/demande_{train,eval}.parquet, figures R01 à R06,
results/04_reconstitution.json.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from config import DATA_PROCESSED, HEURE_DEBUT, HEURE_FIN, SEED
from utils import (BLEU, BRIQUE, GRIS, OR, OR_CLAIR, SARCELLE, SARCELLE_CLAIR,
                   charger, ecrire_json, sauver, style)

style()
rng = np.random.default_rng(SEED)
ouv = slice(HEURE_DEBUT, HEURE_FIN)
NH = HEURE_FIN - HEURE_DEBUT
HEURES = np.arange(HEURE_DEBUT, HEURE_FIN)
cle = ["store_id", "product_id"]
C = {}


def preparer(split):
    df, V, S = charger(split)
    ordre = np.lexsort((df.dt.values, df.product_id.values, df.store_id.values))
    df, V, S = df.iloc[ordre].reset_index(drop=True), V[ordre], S[ordre]
    return df, V, S


df, V, S = preparer("train")
NS, NJ = len(df) // 90, 90
assert (df.groupby(cle, sort=False).size() == NJ).all()
Vo, So = V[:, ouv].astype(np.float64), S[:, ouv].astype(bool)
plein = ~So.any(1)                              # jour sans aucune heure de rupture (6 h - 21 h)
tot_o = Vo.sum(1)                               # ventes des heures d'ouverture
typ = df.holiday_flag.to_numpy()                # 1 : week-end ou jour férié
sid = np.repeat(np.arange(NS), NJ)
cat_serie = df.third_category_id.to_numpy()[::NJ]
cats, cat_idx = np.unique(cat_serie, return_inverse=True)

# ---------------------------------------------------------------- statistiques des jours sans rupture
Ss = (Vo * plein[:, None]).reshape(NS, NJ, NH).sum(1)          # ventes horaires cumulées par série
Ts = Ss.sum(1)
Pc = np.zeros((len(cats), NH)); np.add.at(Pc, cat_idx, Ss)
Pc = Pc / np.maximum(Pc.sum(1, keepdims=True), 1e-12)
Pg = Ss.sum(0) / Ss.sum()
vides = Pc.sum(1) == 0
Pc[vides] = Pg
A = np.zeros((NS, 2)); N = np.zeros((NS, 2))
np.add.at(A, (sid[plein], typ[plein]), tot_o[plein])
np.add.at(N, (sid[plein], typ[plein]), 1)
C["jours_sans_rupture"] = int(plein.sum())
C["series_sans_jour_plein"] = int((N.sum(1) == 0).sum())
C["jours_sans_rupture_par_serie_median"] = float(np.median(N.sum(1)))


def niveau_habituel(A_, N_, t):
    """Moyenne des ventes d'ouverture des jours sans rupture, même type de jour si possible."""
    tot, n = A_.sum(-1), N_.sum(-1)
    meme = np.take_along_axis(A_, t[:, None], 1)[:, 0], np.take_along_axis(N_, t[:, None], 1)[:, 0]
    return np.where(meme[1] >= 3, meme[0] / np.maximum(meme[1], 1),
                    np.where(n > 0, tot / np.maximum(n, 1), np.nan))


def profil(Ss_, Ts_, ci, k, mode):
    if mode == "global":
        return np.broadcast_to(Pg, Ss_.shape)
    if mode == "categorie":
        return Pc[ci]
    return (Ss_ + k * Pc[ci]) / (Ts_[:, None] + k)


def reconstituer(x, masque, w, L0, m):
    """x : ventes horaires (n,16) ; masque : heures en rupture ; w : profils ; L0 : niveau habituel."""
    en_stock = ~masque
    S_I = (x * en_stock).sum(1)
    W_I = (w * en_stock).sum(1)
    L0 = np.where(np.isnan(L0), np.where(W_I > 0, S_I / np.maximum(W_I, 1e-12), 0.0), L0)
    m_eff = np.where(W_I > 0, m, 1.0)            # jour entièrement en rupture : niveau habituel seul
    L = (S_I + m_eff * L0) / (W_I + m_eff)
    d_h = np.where(masque, np.maximum(x, L[:, None] * w), x)
    return d_h, L, W_I


def niveau_em(k, m, iterations=6):
    """Niveau habituel de chaque série sur TOUS ses jours (et non sur ses seuls jours sans rupture,
    qui sont des jours de demande plus faible) : on alterne reconstitution et moyenne (algorithme EM)."""
    w = profil(Ss, Ts, cat_idx, k, "serie")[sid]
    A_, N_ = A.copy(), N.copy()
    for _ in range(iterations):
        d_h, _, _ = reconstituer(Vo, So, w, niveau_habituel(A_[sid], N_[sid], typ), m)
        A_ = np.zeros((NS, 2)); np.add.at(A_, (sid, typ), d_h.sum(1))
        N_ = np.zeros((NS, 2)); np.add.at(N_, (sid, typ), 1)
    return A_, N_


# ---------------------------------------------------------------- validation par masquage
idx_plein = np.flatnonzero(plein & (tot_o > 0))
idx_val = rng.choice(idx_plein, size=600_000, replace=False)
masques_reels = So[So.any(1)]
M = masques_reels[rng.integers(0, len(masques_reels), size=len(idx_val))]
xv = Vo[idx_val]
s_v, t_v, ci_v = sid[idx_val], typ[idx_val], cat_idx[sid[idx_val]]
vrai = xv.sum(1)
Ss_lo = Ss[s_v] - xv                              # profil de la série sans le jour testé
Ts_lo = Ts[s_v] - vrai


def niveau_lo(A_, N_):
    """Niveau habituel sans le jour testé (validation honnête)."""
    A_lo, N_lo = A_[s_v].copy(), N_[s_v].copy()
    A_lo[np.arange(len(idx_val)), t_v] -= vrai
    N_lo[np.arange(len(idx_val)), t_v] -= 1
    return niveau_habituel(A_lo, N_lo, t_v)


L0_v = niveau_lo(A, N)
x_obs = np.where(M, 0.0, xv)                      # ventes visibles une fois le masque appliqué
reglage = (s_v % 2 == 0)
test = ~reglage


def erreurs(est, sel):
    e = est[sel] - vrai[sel]
    return {"wape": float(np.abs(e).sum() / vrai[sel].sum()), "biais": float(e.sum() / vrai[sel].sum())}


def estimer(mode, k=0.0, m=0.0, L0=None):
    w = profil(Ss_lo, Ts_lo, ci_v, k, mode)
    d_h, _, _ = reconstituer(x_obs, M, w, L0_v if L0 is None else L0, m)
    return d_h.sum(1)


# 1) forme du profil : k choisi sans niveau habituel (m = 0)
grille_k = [0.5, 1, 2, 5, 10, 20, 50, 100]
Gk = {k: erreurs(estimer("serie", k, 0.0), reglage)["wape"] for k in grille_k}
k_opt = k_seul = min(Gk, key=Gk.get)
# 2) poids m du niveau habituel, ce niveau étant estimé par EM sur tous les jours
grille_m = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
Gm, EM = {}, {}
for m in grille_m:
    EM[m] = niveau_em(k_opt, m)
    Gm[m] = erreurs(estimer("serie", k_opt, m, niveau_lo(*EM[m])), reglage)["wape"]
m_opt = min(Gm, key=Gm.get)
# variante : niveau habituel tiré des seuls jours sans rupture (biaisé vers le bas)
Gm_plein = {m: erreurs(estimer("serie", k_opt, m), reglage)["wape"] for m in grille_m}
C["wape_reglage_selon_k"] = {str(k): round(v, 4) for k, v in Gk.items()}
C["wape_reglage_selon_m_em"] = {str(m): round(v, 4) for m, v in Gm.items()}
C["wape_reglage_selon_m_jours_pleins"] = {str(m): round(v, 4) for m, v in Gm_plein.items()}
C["k_retenu"], C["m_retenu"] = k_opt, m_opt
A_em, N_em = EM[m_opt]
L0_v_em = niveau_lo(A_em, N_em)

methodes = {
    "Ventes observées": x_obs.sum(1),
    "Profil global": estimer("global"),
    "Profil de la catégorie": estimer("categorie"),
    "Profil de la série": estimer("serie", k_seul, 0.0),
    "Série + niveau des\njours sans rupture": estimer("serie", k_opt, m_opt),
    "Série + niveau de\ntous les jours (retenu)": estimer("serie", k_opt, m_opt, L0_v_em),
}
res = {nom.replace("\n", " "): erreurs(est, test) for nom, est in methodes.items()}
C["validation_test"] = res
C["validation_n_jours_test"] = int(test.sum())
heures_masquees = M.sum(1)
tranches = [(1, 4), (5, 8), (9, 12), (13, 15), (16, 16)]
lab_tr = ["1-4", "5-8", "9-12", "13-15", "16"]
retenue = methodes["Série + niveau de\ntous les jours (retenu)"]
C["validation_par_heures_masquees"] = {
    lab: {"observees": erreurs(methodes["Ventes observées"], test & (heures_masquees >= a) & (heures_masquees <= b)),
          "reconstituees": erreurs(retenue, test & (heures_masquees >= a) & (heures_masquees <= b)),
          "n": int((test & (heures_masquees >= a) & (heures_masquees <= b)).sum())}
    for lab, (a, b) in zip(lab_tr, tranches)}

# ---------------------------------------------------------------- R03 et R04 : figures de validation
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
noms = list(methodes)
wape = [res[n.replace("\n", " ")]["wape"] * 100 for n in noms]
biais = [res[n.replace("\n", " ")]["biais"] * 100 for n in noms]
couleurs = [GRIS, SARCELLE_CLAIR, SARCELLE_CLAIR, SARCELLE, SARCELLE, BLEU]
y = np.arange(len(noms))[::-1]
ax[0].barh(y, wape, color=couleurs)
for yi, w_, b_ in zip(y, wape, biais):
    ax[0].text(w_ + 0.6, yi, f"{w_:.1f} %  (biais {b_:+.1f} %)".replace(".", ","), va="center", fontsize=7.5, color=BLEU)
ax[0].set_yticks(y, noms, fontsize=8)
ax[0].set_xlim(0, max(wape) * 1.75)
ax[0].set(xlabel="WAPE sur la demande du jour (%)", title="Erreur par méthode")
ax[0].grid(axis="y", visible=False)
xo = np.arange(len(lab_tr))
eo = [C["validation_par_heures_masquees"][l]["observees"]["wape"] * 100 for l in lab_tr]
er = [C["validation_par_heures_masquees"][l]["reconstituees"]["wape"] * 100 for l in lab_tr]
ax[1].bar(xo - 0.2, eo, 0.4, color=GRIS, label="ventes observées")
ax[1].bar(xo + 0.2, er, 0.4, color=BLEU, label="demande reconstituée")
ax[1].set_xticks(xo, lab_tr)
ax[1].set(xlabel="heures masquées dans la journée", ylabel="WAPE (%)", title="Erreur selon la durée masquée")
ax[1].legend(fontsize=7.5, loc="upper left")
sauver(fig, "R03_validation_methodes")

fig, ax = plt.subplots(1, 2, figsize=(7.8, 2.9), sharey=False)
ax[0].plot(list(map(str, grille_k)), [v * 100 for v in Gk.values()], color=SARCELLE, marker="o", ms=4)
ax[0].scatter([str(k_opt)], [Gk[k_opt] * 100], s=60, facecolor="none", edgecolor=BRIQUE, lw=1.5, zorder=3)
ax[0].set(xlabel="k (poids du profil de la catégorie)", ylabel="WAPE (%)", title="Forme du profil (m = 0)")
ax[1].plot(list(map(str, grille_m)), [v * 100 for v in Gm_plein.values()], color=GRIS, marker="s", ms=3.5,
           label="niveau des jours sans rupture")
ax[1].plot(list(map(str, grille_m)), [v * 100 for v in Gm.values()], color=BLEU, marker="o", ms=4,
           label="niveau de tous les jours (EM)")
ax[1].scatter([str(m_opt)], [Gm[m_opt] * 100], s=60, facecolor="none", edgecolor=BRIQUE, lw=1.5, zorder=3)
ax[1].set(xlabel="m (poids du niveau habituel)", title=f"Poids du niveau habituel (k = {k_opt})")
ax[1].legend(fontsize=7.5)
sauver(fig, "R07_reglage_k_m")

fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.5), sharey=True, layout="constrained")
bords = np.linspace(0, 6, 61)
cm = LinearSegmentedColormap.from_list("s", [SARCELLE_CLAIR, SARCELLE, BLEU])
for a, est, t in [(ax[0], methodes["Ventes observées"], "Ventes observées"),
                  (ax[1], retenue, "Demande reconstituée")]:
    Hh, _, _ = np.histogram2d(np.clip(vrai[test], 0, 6), np.clip(est[test], 0, 6), bins=[bords, bords])
    pm = a.pcolormesh(bords, bords, np.ma.masked_equal(Hh.T, 0), cmap=cm, norm=LogNorm(vmin=1, vmax=Hh.max()))
    a.plot([0, 6], [0, 6], color=BRIQUE, lw=0.9, ls="--")
    a.set(title=t, xlabel="vraie demande du jour (tronquée à 6)", xlim=(0, 6), ylim=(0, 6))
    a.grid(False)
ax[0].set_ylabel("valeur estimée (tronquée à 6)")
fig.colorbar(pm, ax=list(ax), pad=0.02, label="jours (échelle log)")
sauver(fig, "R04_validation_nuage")

# ---------------------------------------------------------------- application au train
W_tr = profil(Ss, Ts, cat_idx, k_opt, "serie")
L0_tr = niveau_habituel(A_em[sid], N_em[sid], typ)
d_h_tr, L_tr, WI_tr = reconstituer(Vo, So, W_tr[sid], L0_tr, m_opt)
hors = V.sum(1) - tot_o                             # ventes de nuit, gardées telles quelles
demande_tr = d_h_tr.sum(1) + hors


def tableau(df_, dem, d_h, WI):
    out = df_[["store_id", "product_id", "dt", "city_id", "first_category_id", "second_category_id",
               "third_category_id", "management_group_id", "sale_amount", "stock_hour6_22_cnt",
               "discount", "holiday_flag", "activity_flag", "precpt", "avg_temperature",
               "avg_humidity", "avg_wind_level"]].copy()
    out["demande"] = dem.astype(np.float32)
    out["part_profil_en_stock"] = WI.astype(np.float32)
    return out


DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
tableau(df, demande_tr, d_h_tr, WI_tr).to_parquet(DATA_PROCESSED / "demande_train.parquet", index=False)
np.save(DATA_PROCESSED / "demande_horaire_train.npy", d_h_tr.astype(np.float16))

# ---------------------------------------------------------------- application à la semaine de test
de, Ve, Se = preparer("eval")
NJe = 7
sid_e = np.repeat(np.arange(NS), NJe)
assert (de.store_id.to_numpy()[::NJe] == df.store_id.to_numpy()[::NJ]).all()
assert (de.product_id.to_numpy()[::NJe] == df.product_id.to_numpy()[::NJ]).all()
Voe, Soe = Ve[:, ouv].astype(np.float64), Se[:, ouv].astype(bool)
L0_e = niveau_habituel(A_em[sid_e], N_em[sid_e], de.holiday_flag.to_numpy())
d_h_e, L_e, WI_e = reconstituer(Voe, Soe, W_tr[sid_e], L0_e, m_opt)
demande_e = d_h_e.sum(1) + (Ve.sum(1) - Voe.sum(1))
tableau(de, demande_e, d_h_e, WI_e).to_parquet(DATA_PROCESSED / "demande_eval.parquet", index=False)
np.save(DATA_PROCESSED / "demande_horaire_eval.npy", d_h_e.astype(np.float16))

# ---------------------------------------------------------------- bilan de la correction
rh = df.stock_hour6_22_cnt.to_numpy()
C["train_ventes_totales"] = float(df.sale_amount.sum())
C["train_demande_totale"] = float(demande_tr.sum())
C["train_hausse_pct"] = float(demande_tr.sum() / df.sale_amount.sum() - 1) * 100
C["eval_hausse_pct"] = float(demande_e.sum() / de.sale_amount.sum() - 1) * 100
C["train_hausse_jours_rupture_pct"] = float(demande_tr[rh > 0].sum() / df.sale_amount.to_numpy()[rh > 0].sum() - 1) * 100
C["train_part_demande_perdue_pct"] = float((demande_tr - df.sale_amount.to_numpy()).sum() / demande_tr.sum()) * 100
C["ecart_max_jours_sans_rupture"] = float(np.abs(demande_tr[rh == 0] - df.sale_amount.to_numpy()[rh == 0]).max())
moy_d = pd.Series(demande_tr).groupby(sid).transform("mean").to_numpy()
moy_v = df.groupby(cle, sort=False).sale_amount.transform("mean").to_numpy()
rel_d = np.where(moy_d > 0, demande_tr / moy_d, np.nan)
rel_v = np.where(moy_v > 0, df.sale_amount.to_numpy() / moy_v, np.nan)
groupes = pd.cut(rh, [-1, 0, 4, 8, 12, 15, 16], labels=["0", "1-4", "5-8", "9-12", "13-15", "16"])
med_v = pd.Series(rel_v).groupby(groupes, observed=True).median()
med_d = pd.Series(rel_d).groupby(groupes, observed=True).median()
C["mediane_relative_ventes_par_rupture"] = med_v.round(3).to_dict()
C["mediane_relative_demande_par_rupture"] = med_d.round(3).to_dict()
C["ratio_demande_ventes_par_rupture"] = (pd.Series(demande_tr).groupby(groupes, observed=True).sum()
                                         / pd.Series(df.sale_amount.to_numpy()).groupby(groupes, observed=True).sum()).round(3).to_dict()

# R05 : la censure disparaît
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.2), gridspec_kw=dict(width_ratios=[1.3, 1]))
xg = np.arange(len(med_v))
ax[0].bar(xg - 0.2, med_v.values, 0.4, color=GRIS, label="ventes observées")
ax[0].bar(xg + 0.2, med_d.values, 0.4, color=BLEU, label="demande reconstituée")
ax[0].axhline(1, color=GRIS, lw=0.8, ls="--")
ax[0].set_xticks(xg, med_v.index.astype(str))
ax[0].set(xlabel="heures en rupture dans la journée", ylabel="valeur / moyenne de la série",
          title="Valeur relative selon la durée de rupture")
ax[0].legend(fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
ratio = pd.Series(C["ratio_demande_ventes_par_rupture"]).drop(["0", "16"])
ax[1].bar(np.arange(len(ratio)), (ratio.values - 1) * 100, color=OR)
for i, v in enumerate(ratio.values):
    ax[1].text(i, (v - 1) * 100 + 5, f"+{(v - 1) * 100:.0f} %", ha="center", fontsize=7.5, color=BLEU)
ax[1].set_xticks(np.arange(len(ratio)), ratio.index.astype(str))
ax[1].set_ylim(0, (ratio.max() - 1) * 100 * 1.15)
ax[1].set(xlabel="heures en rupture dans la journée", ylabel="demande ajoutée aux ventes (%)",
          title="Hausse par rapport aux ventes")
sauver(fig, "R05_correction_selon_rupture")

# R06 : série temporelle agrégée
jour_v = pd.concat([df.groupby("dt").sale_amount.sum(), de.groupby("dt").sale_amount.sum()])
jour_d = pd.concat([pd.Series(demande_tr).groupby(df.dt.values).sum(), pd.Series(demande_e).groupby(de.dt.values).sum()])
fig, ax = plt.subplots(figsize=(7.8, 3.0))
ax.fill_between(jour_d.index, jour_v.values / 1e3, jour_d.values / 1e3, color=OR_CLAIR, alpha=0.8, lw=0,
                label="demande perdue en rupture")
ax.plot(jour_v.index, jour_v.values / 1e3, color=GRIS, lw=1.2, label="ventes observées")
ax.plot(jour_d.index, jour_d.values / 1e3, color=BLEU, lw=1.4, label="demande reconstituée")
ax.axvline(de.dt.min() - pd.Timedelta(hours=12), color=BRIQUE, lw=0.9, ls=":")
ax.text(de.dt.min(), ax.get_ylim()[1] * 0.97, "semaine de test", color=BRIQUE, fontsize=7.5, va="top")
ax.set(ylabel="total journalier (milliers)", title="Ventes et demande reconstituée, toutes séries")
ax.legend(fontsize=7.5, loc="upper left", ncol=3)
fig.autofmt_xdate()
sauver(fig, "R06_demande_par_jour")
C["part_perdue_par_jour_min_max_pct"] = [float(((jour_d - jour_v) / jour_d).min() * 100),
                                         float(((jour_d - jour_v) / jour_d).max() * 100)]

# ---------------------------------------------------------------- R01 et R02 : la méthode sur un exemple
s_ex = int(np.flatnonzero((df.store_id.to_numpy()[::NJ] == 281) & (df.product_id.to_numpy()[::NJ] == 300))[0])
lignes = np.arange(s_ex * NJ, (s_ex + 1) * NJ)
cand = [i for i in lignes if 4 <= So[i].sum() <= 8 and So[i][:6].sum() == 0 and So[i][-1]]
i_ex = cand[len(cand) // 2]
C["exemple"] = {"date": str(df.dt.iloc[i_ex].date()), "heures_rupture": int(So[i_ex].sum()),
                "ventes": float(tot_o[i_ex]), "demande": float(d_h_tr[i_ex].sum()), "L": float(L_tr[i_ex]),
                "W_I": float(WI_tr[i_ex])}
fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.2), gridspec_kw=dict(width_ratios=[1, 1.25]))
ci_ex = cat_idx[s_ex]
p_brut = Ss[s_ex] / Ss[s_ex].sum()
ax[0].plot(HEURES, Pg * 100, color=GRIS, lw=1.2, ls="--", label="toutes les séries")
ax[0].plot(HEURES, Pc[ci_ex] * 100, color=OR, lw=1.4, label="sa catégorie")
ax[0].plot(HEURES, p_brut * 100, color=SARCELLE_CLAIR, lw=1.0, marker=".", label="la série seule")
ax[0].plot(HEURES, W_tr[s_ex] * 100, color=BLEU, lw=1.8, label="profil retenu")
ax[0].set(xlabel="heure", ylabel="part de la journée (%)", title="Profils horaires", xticks=range(6, 22, 3))
ax[0].legend(fontsize=6.8, loc="upper right")
x_ex, m_ex = Vo[i_ex], So[i_ex]
ax[1].bar(HEURES[~m_ex], x_ex[~m_ex], color=SARCELLE, width=0.75, label="ventes (heure en stock)")
if x_ex[m_ex].sum() > 0:
    ax[1].bar(HEURES[m_ex], x_ex[m_ex], color=GRIS, width=0.75, label="ventes (heure en rupture)")
ajout = d_h_tr[i_ex] - x_ex
ax[1].bar(HEURES[m_ex], ajout[m_ex], bottom=x_ex[m_ex], color="white", edgecolor=BRIQUE, hatch="////",
          width=0.75, lw=0.8, label="demande reconstituée")
ax[1].plot(HEURES, L_tr[i_ex] * W_tr[s_ex], color=BLEU, lw=1.2, ls="--", label="niveau × profil")
ax[1].axvspan(HEURES[m_ex].min() - 0.5, HEURE_FIN - 0.5, color=BRIQUE, alpha=0.06, lw=0)
ax[1].set(xlabel="heure", ylabel="ventes de l'heure", xticks=range(6, 22, 3),
          title=f"Une journée avec {int(m_ex.sum())} h de rupture ({df.dt.iloc[i_ex]:%d/%m})")
ax[1].set_ylim(0, max(x_ex.max(), (L_tr[i_ex] * W_tr[s_ex]).max()) * 1.12)
h, l = ax[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.55, -0.02))
fig.tight_layout(rect=(0, 0.07, 1, 1))
sauver(fig, "R01_methode_exemple")

# R02 : série de l'exemple sur 90 jours
fig, ax = plt.subplots(2, 1, figsize=(7.8, 3.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
dts = df.dt.iloc[lignes]
ax[0].fill_between(dts, df.sale_amount.iloc[lignes], demande_tr[lignes], color=OR_CLAIR, lw=0,
                   label="demande perdue en rupture")
ax[0].plot(dts, df.sale_amount.iloc[lignes], color=GRIS, lw=1.1, label="ventes observées")
ax[0].plot(dts, demande_tr[lignes], color=BLEU, lw=1.4, label="demande reconstituée")
ax[0].set(ylabel="ventes du jour", title="Magasin 281, produit 300 : ventes et demande sur 90 jours")
ax[0].legend(fontsize=7.5, loc="upper left", ncol=3)
ax[1].bar(dts, rh[lignes], color=BRIQUE, width=0.85)
ax[1].set(ylabel="h en rupture", ylim=(0, 16), yticks=[0, 8, 16])
fig.autofmt_xdate()
sauver(fig, "R02_exemple_serie")

ecrire_json(C, "04_reconstitution.json")
for k_, v_ in C.items():
    if not k_.startswith("wape_reglage"):
        print(f"{k_}: {v_}")

"""Phase 1a : contrôle d'intégrité des deux fichiers.

Vérifie la structure, les valeurs manquantes, les doublons, la complétude des séries,
la cohérence entre ventes journalières et horaires, et la définition des ruptures.
Sortie : results/01_controle.json
"""
import numpy as np
import pandas as pd

from utils import charger, ecrire_json, heures_ouverture

res = {}
splits = {}
for split in ("train", "eval"):
    df, v, s = charger(split)
    splits[split] = df
    r = {
        "lignes": len(df),
        "colonnes": df.shape[1] + 2,
        "valeurs_manquantes": int(df.isna().sum().sum()),
        "doublons_couple_jour": int(df.duplicated(["store_id", "product_id", "dt"]).sum()),
        "date_min": str(df.dt.min().date()),
        "date_max": str(df.dt.max().date()),
        "jours": int(df.dt.nunique()),
        "couples_magasin_produit": int(df.groupby(["store_id", "product_id"]).ngroups),
        "jours_par_couple_min": int(df.groupby(["store_id", "product_id"]).size().min()),
        "jours_par_couple_max": int(df.groupby(["store_id", "product_id"]).size().max()),
        "ecart_max_vente_jour_vs_somme_horaire": float(np.abs(v.sum(1) - df.sale_amount).max()),
        "compteur_rupture_egal_somme_6h_21h": float((s[:, heures_ouverture()].sum(1) == df.stock_hour6_22_cnt).mean()),
        "valeurs_stock_horaire": sorted(np.unique(s).tolist()),
        "ventes_negatives": int((df.sale_amount < 0).sum()),
        "discount_min": float(df.discount.min()),
        "discount_max": float(df.discount.max()),
        "part_ventes_pendant_heures_en_rupture": float(v[s == 1].sum() / v.sum()),
    }
    for col in ["city_id", "store_id", "product_id", "management_group_id",
                "first_category_id", "second_category_id", "third_category_id"]:
        r[f"n_{col}"] = int(df[col].nunique())
    res[split] = r

tr, ev = splits["train"], splits["eval"]
cle = ["store_id", "product_id"]
res["memes_couples_train_eval"] = bool(
    set(map(tuple, tr[cle].drop_duplicates().to_numpy())) == set(map(tuple, ev[cle].drop_duplicates().to_numpy())))
res["meteo_unique_par_ville_et_jour"] = bool(tr.groupby(["city_id", "dt"]).precpt.nunique().max() == 1)
res["meteo_unique_par_magasin_et_jour"] = bool(tr.groupby(["store_id", "dt"]).precpt.nunique().max() == 1)
res["jours_feries_train"] = sorted(tr.loc[tr.holiday_flag == 1, "dt"].dt.strftime("%Y-%m-%d").unique().tolist())
res["holiday_flag_par_jour_constant"] = bool(tr.groupby("dt").holiday_flag.nunique().max() == 1)

ecrire_json(res, "01_controle.json")
for split in ("train", "eval"):
    print(f"\n{split}")
    for k, val in res[split].items():
        print(f"  {k:42s} {val}")
for k in ("memes_couples_train_eval", "meteo_unique_par_ville_et_jour",
          "meteo_unique_par_magasin_et_jour", "holiday_flag_par_jour_constant"):
    print(f"{k:44s} {res[k]}")
print("jours fériés ou week-end (train) :", len(res["jours_feries_train"]))

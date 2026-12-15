# Données

Les fichiers ne sont pas versionnés. Ils se téléchargent avec :

```bash
python src/00_telecharger_donnees.py
```

| Fichier | Lignes | Période | Contenu |
|---|---|---|---|
| `raw/train.parquet` | 4 500 000 | 28 mars - 25 juin 2024 | 50 000 couples magasin × produit, 90 jours |
| `raw/eval.parquet` | 350 000 | 26 juin - 2 juillet 2024 | les 7 jours suivants, mêmes couples |

Source : FreshRetailNet-50K, Dingdong Inc., publié sur Hugging Face
(<https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K>), licence CC BY 4.0.
Article : Wang et al. (2025), *FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset
for Latent Demand Recovery and Forecasting in Fresh Retail*, arXiv:2505.16319.

## Variables

| Variable | Description |
|---|---|
| `city_id`, `store_id`, `product_id` | identifiants anonymisés de la ville, du magasin et du produit |
| `management_group_id` | groupe de gestion du produit |
| `first/second/third_category_id` | catégorie du produit sur trois niveaux |
| `dt` | date du jour |
| `sale_amount` | ventes du jour (valeur normalisée) |
| `hours_sale` | ventes heure par heure (24 valeurs) |
| `hours_stock_status` | état du stock heure par heure (1 = rupture) |
| `stock_hour6_22_cnt` | nombre d'heures en rupture entre 6 h et 22 h |
| `discount`, `activity_flag` | taux de remise, présence d'une promotion |
| `holiday_flag` | jour férié |
| `precpt`, `avg_temperature`, `avg_humidity`, `avg_wind_level` | météo du jour |

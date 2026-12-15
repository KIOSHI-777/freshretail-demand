"""Chemins et paramètres communs à tous les scripts du projet."""
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
DATA_RAW = RACINE / "data" / "raw"
DATA_PROCESSED = RACINE / "data" / "processed"
RESULTATS = RACINE / "results"
FIGURES = RACINE / "figures"
MODELES = RACINE / "models"

DATASET_HF = "Dingdong-Inc/FreshRetailNet-50K"
FICHIERS = {"train": "data/train.parquet", "eval": "data/eval.parquet"}

SEED = 42
HEURE_DEBUT, HEURE_FIN = 6, 22  # heures 6 à 21 incluses : plage de stock_hour6_22_cnt

for dossier in (DATA_RAW, DATA_PROCESSED, RESULTATS, FIGURES, MODELES):
    dossier.mkdir(parents=True, exist_ok=True)

"""Télécharge FreshRetailNet-50K depuis Hugging Face dans data/raw/.

Usage :  python src/00_telecharger_donnees.py
Aucun compte n'est nécessaire (dépôt public, licence CC BY 4.0).
"""
import shutil

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from config import DATA_RAW, DATASET_HF, FICHIERS

ATTENDU = {"train": 4_500_000, "eval": 350_000}

for split, chemin in FICHIERS.items():
    cible = DATA_RAW / f"{split}.parquet"
    if not cible.exists():
        source = hf_hub_download(repo_id=DATASET_HF, filename=chemin, repo_type="dataset")
        shutil.copy(source, cible)
    n = pq.ParquetFile(cible).metadata.num_rows
    statut = "ok" if n == ATTENDU[split] else f"attendu {ATTENDU[split]:,}"
    print(f"{split:5s} : {n:>9,} lignes ({statut})  ->  {cible.relative_to(DATA_RAW.parents[1])}")

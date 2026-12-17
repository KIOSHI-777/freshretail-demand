# Prévoir la vraie demande de produits frais quand les ruptures la cachent

Projet du module *Advanced Analytics and Machine Learning* (Pr. A. Berrado),
École Mohammadia d'Ingénieurs, Génie Industriel option IOL, 2026-2027.

**Auteurs :** JAANINE Mohamed Amine, CHENTOUF Amine, MTIRIF Ilias, BOUKHABZA Abderrahim

## Le problème

Quand un produit frais est en rupture, les clients qui le voulaient repartent sans lui :
les ventes enregistrées sous-estiment la demande (*censored demand*). Un modèle appris sur
ces ventes prévoit trop bas, ce qui conduit à commander trop peu et entretient les ruptures.

**Question :** peut-on prévoir la demande journalière de chaque couple magasin × produit en
corrigeant les ruptures de stock, et quel gain cela apporte-t-il sur la quantité à commander ?

## Données

FreshRetailNet-50K (Dingdong, 2025) : 50 000 couples magasin × produit frais suivis heure par
heure pendant 90 jours, 898 magasins, 18 villes, 865 produits. Détails dans
[`data/README.md`](data/README.md).

## Démarche

1. Contrôle des données et analyse exploratoire
2. Reconstitution de la demande cachée par les ruptures, et validation de cette reconstitution
3. Variables explicatives connues la veille (pas de fuite d'information)
4. Modèles, du plus simple au plus flexible : références naïves, régression linéaire, ridge,
   lasso, KNN, random forest, XGBoost, LSTM
5. Validation dans le temps et comparaison sur la semaine de test officielle
6. Décision de commande (*newsvendor*) et simulation des ruptures et du gaspillage

## Installation

Python 3.10 ou plus récent.

```bash
git clone https://github.com/KIOSHI-777/freshretail-demand.git
cd freshretail-demand
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python src/00_telecharger_donnees.py
python src/01_controle_donnees.py
python src/02_exploration.py
python src/03_correlations.py
python src/04_reconstitution_demande.py
python src/05_variables_et_references.py
python src/06_modeles.py           # linéaires, KNN, random forest, XGBoost (processeur, environ 1 h)
python src/07_lstm.py              # LSTM, sur GPU de préférence (quelques minutes sur une GTX 1660 Ti)
python src/08_comparaison.py
python src/09_newsvendor.py         # quantités à commander et simulation (processeur, environ 1 h)
python src/10_illustrations.py     # arbre, chemin du Lasso, voisins du KNN (figures des rapports)
```

## Organisation du dépôt

```
freshretail-demand/
├── data/            données téléchargées (non versionnées) et dictionnaire des variables
├── src/             scripts numérotés, à exécuter dans l'ordre
│   ├── config.py                  chemins et paramètres communs
│   ├── utils.py                   chargement des données, style des figures
│   ├── 00_telecharger_donnees.py  téléchargement depuis Hugging Face
│   ├── 01_controle_donnees.py     contrôle d'intégrité des données
│   ├── 02_exploration.py          analyse exploratoire (figures E01 à E10)
│   ├── 03_correlations.py         corrélations et autocorrélation (figures E11 à E16)
│   ├── 04_reconstitution_demande.py  demande pendant les ruptures et validation (figures R01 à R07)
│   ├── 05_variables_et_references.py variables sans fuite, découpage temporel, modèles naïfs (V01 à V04)
│   ├── modeles_communs.py         découpage, mesures d'erreur, journal des résultats
│   ├── 06_modeles.py              réglage et test des modèles classiques
│   ├── 07_lstm.py                 réglage et test du LSTM (PyTorch)
│   ├── 08_comparaison.py          comparaison, test de Diebold-Mariano (figures M01 à M07)
│   ├── 09_newsvendor.py           décision de commande, simulation sur la semaine de test (N01 à N05)
│   └── 10_illustrations.py        illustrations des modèles sur nos données (figures I01, I02)
├── results/         résultats chiffrés (JSON)
├── figures/         figures (PDF et PNG)
└── models/          modèles entraînés
```

Les scripts des étapes suivantes sont ajoutés au fur et à mesure de l'avancement.

## Licence

Code sous licence MIT. Les données restent sous licence CC BY 4.0 (Dingdong Inc.).

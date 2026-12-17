"""Illustrations des modèles sur nos données (figures du rapport et des slides).

Ce ne sont pas des modèles de la comparaison : ils montrent, sur les vraies données,
  - les questions posées par un arbre de régression de profondeur 3 et les prévisions de ses feuilles ;
  - le chemin des coefficients du Lasso quand la pénalité augmente (figure I01) ;
  - un jour à prévoir et ses plus proches voisins, sur deux variables (figure I02).
Apprentissage sur 500 000 jours tirés au hasard dans le train final (avant la semaine de test),
feuilles d'au moins 20 000 jours pour que chaque branche concerne un groupe important de jours.
Sorties : results/10_illustrations.json (structure de l'arbre, seuils et valeurs réels), figures I01 et I02.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import lasso_path
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from config import SEED
from modeles_communs import CONNUES, HIST, charger_table, masques, metriques
from utils import BLEU, BRIQUE, GRIS, OR, SARCELLE, ecrire_json, sauver, style

X = charger_table()
a, e = masques(X, "test")
VAR = HIST + ["jour_semaine"] + CONNUES
idx = np.random.default_rng(SEED).choice(np.flatnonzero(a), 500_000, replace=False)
arbre = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20_000, random_state=SEED)
arbre.fit(X.loc[idx, VAR], X.cible_demande.to_numpy()[idx])
t = arbre.tree_


def noeud(i):
    n = {"n": int(t.n_node_samples[i]), "prevision": round(float(t.value[i][0][0]), 3)}
    if t.children_left[i] != -1:
        n.update(variable=VAR[t.feature[i]], seuil=round(float(t.threshold[i]), 3),
                 gauche=noeud(t.children_left[i]), droite=noeud(t.children_right[i]))
    return n


p = arbre.predict(X.loc[e, VAR])
res = {"racine": noeud(0), "echantillon": 500_000,
       "test_demande": metriques(p, X.cible_demande.to_numpy()[e])}

# ---------------------------------------------------------------- chemin des coefficients du Lasso
style()
LIB = {"d_meme_jour4": "même jour 4 sem.", "d_j1": "demande veille", "d_moy7": "demande moy. 7 j",
       "d_moy14": "demande moy. 14 j", "d_moy28": "demande moy. 28 j", "v_moy7": "ventes moy. 7 j",
       "ferie_weekend": "week-end / férié", "remise": "remise"}
i2 = idx[:200_000]
sc = StandardScaler().fit(X.loc[i2, VAR])
Z = sc.transform(X.loc[i2, VAR])
y = X.cible_demande.to_numpy()[i2]
alphas, coefs, _ = lasso_path(Z, y - y.mean(), alphas=np.logspace(0, -3.5, 40))
fig, ax = plt.subplots(figsize=(7.4, 3.4))
couleurs = [BLEU, SARCELLE, BRIQUE, OR, "#6C5B7B", "#5B8C5A", "#C06C84", "#3D7EA6"]
res["lasso_chemin"] = {}
for k, v in enumerate(VAR):
    c = coefs[k]
    if v in LIB:
        col = couleurs[list(LIB).index(v)]
        ax.plot(alphas, c, color=col, lw=1.6, label=LIB[v])
    else:
        ax.plot(alphas, c, color=GRIS, lw=0.6, alpha=0.6)
    res["lasso_chemin"][v] = {"entree_alpha": float(alphas[np.argmax(np.abs(c) > 0)]) if (np.abs(c) > 0).any() else None}
ax.set_xscale("log"); ax.invert_xaxis(); ax.axhline(0, color=GRIS, lw=0.6)
nb = (np.abs(coefs) > 0).sum(0)
for a_ in [0.3, 0.03, 0.003]:
    j = np.argmin(np.abs(alphas - a_))
    ax.text(alphas[j], ax.get_ylim()[1] * 0.97, f"{nb[j]} variables", fontsize=7, color=GRIS, ha="center", va="top")
ax.set(xlabel="pénalité alpha (de forte à faible)", ylabel="coefficient (variables standardisées)",
       title="Lasso : les variables entrent une à une quand la pénalité diminue")
ax.legend(fontsize=7, ncol=2, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
sauver(fig, "I01_lasso_chemin")

# ---------------------------------------------------------------- un jour et ses voisins (KNN, deux variables)
i3 = idx[:4_000]
P2 = X.loc[i3, ["d_moy7", "d_meme_jour4"]].to_numpy()
y3 = X.cible_demande.to_numpy()[i3]
garde = (P2[:, 0] < 6) & (P2[:, 1] < 6)
P2, y3 = P2[garde], y3[garde]
sc2 = StandardScaler().fit(P2)
q = np.array([[2.0, 2.6]])
nn = NearestNeighbors(n_neighbors=30).fit(sc2.transform(P2))
dist, vois = nn.kneighbors(sc2.transform(q))
fig, ax = plt.subplots(figsize=(5.2, 4.0))
from matplotlib.patches import Ellipse
ax.scatter(P2[:, 0], P2[:, 1], s=5, color=GRIS, alpha=0.35, lw=0)
r = dist[0].max()
ax.add_patch(Ellipse(q[0], 2 * r * sc2.scale_[0], 2 * r * sc2.scale_[1], fill=False, ec=SARCELLE, lw=1, ls="--"))
ax.scatter(P2[vois[0], 0], P2[vois[0], 1], s=14, color=SARCELLE, label="les 30 jours les plus proches")
ax.scatter(q[:, 0], q[:, 1], s=90, marker="*", color=BRIQUE, zorder=3, label="jour à prévoir")
prev = float(y3[vois[0]].mean())
ax.set(xlim=(0, 5), ylim=(0, 5), xlabel="demande moyenne des 7 derniers jours",
       ylabel="moyenne du même jour sur 4 semaines",
       title=f"KNN : prévision = moyenne des voisins ({prev:.2f})".replace(".", ","))
ax.legend(fontsize=7.5, loc="upper left")
sauver(fig, "I02_knn_voisins")
res["knn_exemple"] = {"jour": q[0].tolist(), "k": 30, "prevision": prev,
                      "demande_voisins_min_max": [float(y3[vois[0]].min()), float(y3[vois[0]].max())]}

ecrire_json(res, "10_illustrations.json")
print(res["test_demande"], res["knn_exemple"])

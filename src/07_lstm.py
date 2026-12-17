"""Phase 4 : réseau LSTM (PyTorch), sur GPU si disponible.

Entrée : pour le jour t à prévoir, la séquence des 28 jours t-28 ... t-1 de la série
(demande, ventes, heures de rupture, remise, promotion, jour de la semaine), toutes les
quantités étant divisées par l'échelle de la série (demande moyenne des 28 jours) ;
on y ajoute les variables connues du jour t (calendrier, remise, promotion, météo) et
des plongements (embeddings) du magasin, du produit, de la ville et de la catégorie.

Sortie : demande (ou ventes) du jour t / échelle ; la perte est l'écart absolu multiplié
par l'échelle, c'est-à-dire l'erreur absolue sur la valeur d'origine (cohérente avec le WAPE).

Usage : python src/07_lstm.py [--pli V1 V2 V3 test] [--cachee 64] [--epoques 6]
Sorties : results/07_lstm.json, data/processed/predictions_lstm_test.parquet
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import DATA_PROCESSED, MODELES, SEED
from modeles_communs import CIBLES, Journal, metriques

p = argparse.ArgumentParser()
p.add_argument("--pli", nargs="+", default=["V1", "V2", "V3", "test"])
p.add_argument("--cible", nargs="+", default=["demande", "ventes"])
p.add_argument("--cachee", type=int, default=64)
p.add_argument("--epoques", type=int, default=6)
p.add_argument("--lot", type=int, default=4096)
p.add_argument("--essai", action="store_true", help="test rapide sur 2 %% des lignes")
args = p.parse_args()

torch.manual_seed(SEED); np.random.seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, torch.get_num_threads()))
print("calcul sur", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

X = pd.read_parquet(DATA_PROCESSED / "variables.parquet")
NJ = 97
NS = len(X) // NJ
FEN = 28
ORDRE = {"historique": -1, "apprentissage": 0, "V1": 1, "V2": 2, "V3": 3, "test": 4}
rang = X.periode.map(ORDRE).to_numpy().reshape(NS, NJ)


def m(col, dtype=np.float32):
    return X[col].to_numpy(dtype).reshape(NS, NJ)


D, V, R = m("cible_demande"), m("cible_ventes"), m("heures_rupture")
jour = m("jour_semaine")
sin_j, cos_j = np.sin(2 * np.pi * jour / 7), np.cos(2 * np.pi * jour / 7)
remise, promo, ferie, manq = m("remise"), m("promotion"), m("ferie_weekend"), m("remise_manquante")
meteo = np.stack([m(c) for c in ["precpt", "avg_temperature", "avg_humidity", "avg_wind_level"]], -1)
meteo = (meteo - meteo.reshape(-1, 4).mean(0)) / meteo.reshape(-1, 4).std(0)
echelle = np.maximum(m("d_moy28"), 0.1)        # demande moyenne des 28 jours précédents (connue la veille)
echelle = np.where(np.isnan(echelle), 0.1, echelle)

# entrées de séquence, jour par jour (la division par l'échelle se fait au moment de la prévision)
SEQ = torch.tensor(np.stack([D, V, R / 16, remise, promo, ferie, sin_j, cos_j], -1))      # (NS, 97, 8)
EXO = torch.tensor(np.concatenate([np.stack([remise, promo, ferie, manq, sin_j, cos_j], -1), meteo], -1))  # (NS, 97, 10)
ECH = torch.tensor(echelle)
ids = {c: pd.factorize(X[c].to_numpy()[::NJ])[0] for c in ["store_id", "product_id", "city_id", "third_category_id"]}
IDS = torch.tensor(np.stack([ids[c] for c in ids], -1))                                  # (NS, 4)
CARD = [int(ids[c].max()) + 1 for c in ids]
CIB = {"demande": torch.tensor(D), "ventes": torch.tensor(V)}


class Reseau(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.lstm = nn.LSTM(8, h, batch_first=True)
        dims = [8, 8, 4, 8]
        self.emb = nn.ModuleList(nn.Embedding(c, d) for c, d in zip(CARD, dims))
        self.tete = nn.Sequential(nn.Linear(h + 10 + sum(dims), 64), nn.ReLU(), nn.Linear(64, 1), nn.Softplus())

    def forward(self, seq, exo, idx):
        _, (hT, _) = self.lstm(seq)
        e = torch.cat([emb(idx[:, k]) for k, emb in enumerate(self.emb)], 1)
        return self.tete(torch.cat([hT[-1], exo, e], 1)).squeeze(1)


DECAL = torch.arange(-FEN, 0)


def lot(i, t):
    w = t[:, None] + DECAL[None, :]
    s = SEQ[i[:, None], w].clone()
    ech = ECH[i, t]
    s[:, :, 0] /= ech[:, None]; s[:, :, 1] /= ech[:, None]
    return s.to(dev), EXO[i, t].to(dev), IDS[i].to(dev), ech.to(dev)


def predire(net, i, t):
    net.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(i), 16384):
            s, e, d, ech = lot(i[k:k + 16384], t[k:k + 16384])
            out.append((net(s, e, d) * ech).cpu())
    return torch.cat(out).numpy()


def entrainer(cible, r_eval):
    ii, tt = np.nonzero((rang >= 0) & (rang < r_eval))
    ie, te = np.nonzero(rang == r_eval)
    if args.essai:
        k = np.random.default_rng(0).random(len(ii)) < 0.02
        ii, tt = ii[k], tt[k]
    ii, tt, ie, te = map(torch.tensor, (ii, tt, ie, te))
    y = CIB[cible]
    net = Reseau(args.cachee).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epoques)
    hist = []
    for ep in range(args.epoques):
        net.train(); t0 = time.time(); perm = torch.randperm(len(ii)); tot = 0.0
        for k in range(0, len(ii), args.lot):
            b = perm[k:k + args.lot]
            s, e, d, ech = lot(ii[b], tt[b])
            yb = y[ii[b], tt[b]].to(dev)
            perte = (torch.abs(net(s, e, d) - yb / ech) * ech).mean()
            opt.zero_grad(); perte.backward(); opt.step(); tot += perte.item() * len(b)
        sched.step()
        pe = predire(net, ie, te)
        w = metriques(pe, y[ie, te].numpy())["wape"]
        hist.append({"epoque": ep + 1, "mae_apprentissage": tot / len(ii), "wape_eval": w, "secondes": round(time.time() - t0, 1)})
        print(f"  {cible} éval rang {r_eval} époque {ep + 1}: MAE app {tot / len(ii):.4f}, WAPE {w * 100:.2f} % ({time.time() - t0:.0f} s)", flush=True)
    return net, pe, (ie, te), hist


journal = Journal("07_lstm_essai.json" if args.essai else "07_lstm.json")
cle_cfg = f"cachee={args.cachee}, epoques={args.epoques}"
res = journal["LSTM"] if "LSTM" in journal else {"reglage": {}, "test": {}}
res["materiel"] = str(dev) + (" " + torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
for pli in args.pli:
    r_eval = ORDRE[pli]
    for cible in (args.cible if pli == "test" else ["demande"]):
        net, pe, (ie, te), hist = entrainer(cible, r_eval)
        vrai = CIB[cible][ie, te].numpy()
        me = metriques(pe, vrai)
        if pli == "test":
            res["test"][cible] = {**me, "historique": hist, "config": cle_cfg}
            sans = R[ie.numpy(), te.numpy()] == 0
            res["test"][cible]["wape_jours_sans_rupture_vs_ventes"] = metriques(pe[sans], V[ie.numpy(), te.numpy()][sans])["wape"]
            chemin = DATA_PROCESSED / "predictions_lstm_test.parquet"
            P = pd.read_parquet(chemin) if chemin.exists() else pd.DataFrame({
                "store_id": X.store_id.to_numpy()[::NJ][ie.numpy()], "product_id": X.product_id.to_numpy()[::NJ][ie.numpy()],
                "dt": X.dt.to_numpy().reshape(NS, NJ)[ie.numpy(), te.numpy()]})
            P[f"LSTM|{cible}"] = pe.astype(np.float32)
            P.to_parquet(chemin, index=False)
            if cible == "demande":
                torch.save(net.state_dict(), MODELES / "lstm_demande.pt")
        else:
            res["reglage"].setdefault(cle_cfg, {"wape": {}, "biais": {}, "historique": {}})
            res["reglage"][cle_cfg]["wape"][pli] = me["wape"]
            res["reglage"][cle_cfg]["biais"][pli] = me["biais"]
            res["reglage"][cle_cfg]["historique"][pli] = hist
            w = res["reglage"][cle_cfg]["wape"]
            res["reglage"][cle_cfg]["wape_moyen"] = float(np.mean(list(w.values())))
        journal.ecrire("LSTM", res)
        print(f"== {pli} {cible}: WAPE {me['wape'] * 100:.2f} %", flush=True)

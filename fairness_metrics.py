"""Métriques d'équité standardisées (cf. cours).

Conventions :
- ``s`` est l'attribut sensible codé dans {-1, +1} (array-like).
- ``y_pred`` : prédictions binaires {0,1} en classification, réelles en régression.
- ``y_true`` : labels {0,1} en classification.

Toutes les métriques d'unfairness sont à évaluer sur le jeu de TEST.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp


def _as_arrays(*arrays):
    return tuple(np.asarray(a) for a in arrays)


# --------------------------------------------------------------------------
# Demographic Parity
# --------------------------------------------------------------------------
def U_DP_binary(y_pred, s) -> float:
    r"""Demographic Parity gap pour la classification binaire.

    :math:`\mathcal{U}_{DP}(f) = |\mathbb{P}(f=1|S=1) - \mathbb{P}(f=1|S=-1)|`
    En binaire, c'est la différence des taux de prédiction
    positive entre les deux groupes.
    """
    y_pred, s = _as_arrays(y_pred, s)
    return float(abs(y_pred[s == 1].mean() - y_pred[s == -1].mean()))


def U_DP_regression(y_pred, s) -> float:
    r"""Demographic Parity gap pour la régression : distance de Kolmogorov-Smirnov.

    :math:`\mathcal{U}_{DP}(f) = \sup_t |\mathbb{P}(f\le t|S=1)
    - \mathbb{P}(f\le t|S=-1)|`.
    """
    y_pred, s = _as_arrays(y_pred, s)
    return float(ks_2samp(y_pred[s == 1], y_pred[s == -1]).statistic)


# --------------------------------------------------------------------------
# Equal Opportunity / Equalized Odds
# --------------------------------------------------------------------------
def U_EO_binary(y_pred, y_true, s) -> float:
    r"""Equal Opportunity gap = différence des TPR entre groupes.

    :math:`\mathcal{U}_{EO}(f) = |\mathbb{P}(f=1|S=1,Y=1)
    - \mathbb{P}(f=1|S=-1,Y=1)|`.
    """
    y_pred, y_true, s = _as_arrays(y_pred, y_true, s)
    tpr_pos = y_pred[(s == 1) & (y_true == 1)].mean()
    tpr_neg = y_pred[(s == -1) & (y_true == 1)].mean()
    return float(abs(tpr_pos - tpr_neg))


def tpr_fpr_by_group(y_pred, y_true, s) -> dict:
    """Renvoie TPR et FPR par groupe sensible (utile pour le tableau EO)."""
    y_pred, y_true, s = _as_arrays(y_pred, y_true, s)
    out = {}
    for grp in (1, -1):
        m = s == grp
        pos = m & (y_true == 1)
        neg = m & (y_true == 0)
        tpr = y_pred[pos].mean() if pos.any() else np.nan
        fpr = y_pred[neg].mean() if neg.any() else np.nan
        out[grp] = {"TPR": float(tpr), "FPR": float(fpr)}
    return out


def U_EOdds_binary(y_pred, y_true, s) -> float:
    """Equalized Odds gap = max de l'écart de TPR et de l'écart de FPR."""
    g = tpr_fpr_by_group(y_pred, y_true, s)
    d_tpr = abs(g[1]["TPR"] - g[-1]["TPR"])
    d_fpr = abs(g[1]["FPR"] - g[-1]["FPR"])
    return float(max(d_tpr, d_fpr))


# --------------------------------------------------------------------------
# Rapport synthétique
# --------------------------------------------------------------------------
def fairness_report(y_pred, y_true, s, task: str = "classification") -> dict:
    """Renvoie un dict avec performance + toutes les métriques d'équité utiles.

    - classification : accuracy, U_DP, U_EO, U_EOdds, TPR/FPR par groupe,
      taux de prédiction positive par groupe.
    - regression : MSE, U_DP (KS), moyenne des prédictions par groupe.
    """
    y_pred, s = _as_arrays(y_pred, s)

    if task == "classification":
        y_true = np.asarray(y_true)
        rep = {
            "accuracy": float((y_pred == y_true).mean()),
            "U_DP": U_DP_binary(y_pred, s),
            "U_EO": U_EO_binary(y_pred, y_true, s),
            "U_EOdds": U_EOdds_binary(y_pred, y_true, s),
            "pos_rate_S=+1": float(y_pred[s == 1].mean()),
            "pos_rate_S=-1": float(y_pred[s == -1].mean()),
        }
        rep["tpr_fpr"] = tpr_fpr_by_group(y_pred, y_true, s)
        return rep

    if task == "regression":
        y_true = np.asarray(y_true)
        return {
            "MSE": float(np.mean((y_pred - y_true) ** 2)),
            "U_DP": U_DP_regression(y_pred, s),
            "mean_pred_S=+1": float(y_pred[s == 1].mean()),
            "mean_pred_S=-1": float(y_pred[s == -1].mean()),
        }

    raise ValueError(f"task inconnu : {task!r} (attendu 'classification'/'regression')")

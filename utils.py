"""Utilitaires partagés : splits, calibration, randomisation.

Les méthodes plug-in du cours reposent sur un découpage en trois échantillons
disjoints :
- ``labelled``   : pour estimer eta_hat (la probabilité/régression conditionnelle)
- ``unlabelled`` : pour estimer pi_s et lambda_hat
- ``test``       : pour mesurer performance et unfairness
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def xsy_split(df: pd.DataFrame):
    """Sépare un DataFrame normalisé en (X, S, Y).

    X : features (toutes les colonnes sauf S et Y), S et Y : Series.
    """
    s = df["S"].to_numpy()
    y = df["Y"].to_numpy()
    x = df.drop(columns=["S", "Y"])
    return x, s, y


def three_way_split(df: pd.DataFrame, sizes=(0.5, 0.25, 0.25),
                     stratify_on: str | None = "Y",
                     random_state: int = RANDOM_STATE):
    """Découpe en labelled / unlabelled / test (défaut 50/25/25).

    Parameters
    ----------
    sizes : proportions (labelled, unlabelled, test), somme = 1.
    stratify_on : nom de colonne pour la stratification, ou None.

    Returns
    -------
    (df_lab, df_unlab, df_test) : trois DataFrames disjoints, index réinitialisé.
    """
    p_lab, p_unlab, p_test = sizes
    if not np.isclose(p_lab + p_unlab + p_test, 1.0):
        raise ValueError(f"Les proportions doivent sommer à 1, reçu {sizes}")

    strat = df[stratify_on] if stratify_on else None
    df_lab, df_rest = train_test_split(
        df, train_size=p_lab, random_state=random_state, stratify=strat,
    )
    strat_rest = df_rest[stratify_on] if stratify_on else None
    df_unlab, df_test = train_test_split(
        df_rest, train_size=p_unlab / (p_unlab + p_test),
        random_state=random_state, stratify=strat_rest,
    )
    return (df_lab.reset_index(drop=True),
            df_unlab.reset_index(drop=True),
            df_test.reset_index(drop=True))


def four_way_split(df: pd.DataFrame, sizes=(0.4, 0.2, 0.2, 0.2),
                   stratify_on: str | None = None,
                   random_state: int = RANDOM_STATE):
    """Découpe en labelled / unlabelled_A / unlabelled_B / test (transport optimal).

    Le transport optimal exige deux parts non-labellisées disjointes (l'une
    pour les quantiles, l'autre pour la CDF) afin d'éviter le biais de
    réutilisation. Défaut 40/20/20/20.

    Returns
    -------
    (df_lab, df_unlab_A, df_unlab_B, df_test) : quatre DataFrames disjoints.
    """
    p_lab, p_a, p_b, p_test = sizes
    if not np.isclose(sum(sizes), 1.0):
        raise ValueError(f"Les proportions doivent sommer à 1, reçu {sizes}")

    def _strat(d):
        return d[stratify_on] if stratify_on else None

    df_lab, rest = train_test_split(
        df, train_size=p_lab, random_state=random_state, stratify=_strat(df))
    df_a, rest = train_test_split(
        rest, train_size=p_a / (p_a + p_b + p_test),
        random_state=random_state, stratify=_strat(rest))
    df_b, df_test = train_test_split(
        rest, train_size=p_b / (p_b + p_test),
        random_state=random_state, stratify=_strat(rest))
    return (df_lab.reset_index(drop=True), df_a.reset_index(drop=True),
            df_b.reset_index(drop=True), df_test.reset_index(drop=True))


def randomize_eta(eta_hat, u: float = 1e-3, random_state: int = RANDOM_STATE):
    r"""Randomisation pour la continuité (cf. cours).

    :math:`\bar\eta(X,S,\zeta) = \hat\eta(X,S) + \zeta`,
    :math:`\zeta \sim \mathcal{U}_{[0,u]}` avec ``u`` petit. Oublier ce bruit
    casse la garantie de continuité du théorème.
    """
    rng = np.random.default_rng(random_state)
    eta_hat = np.asarray(eta_hat, dtype=float)
    zeta = rng.uniform(0.0, u, size=eta_hat.shape)
    return eta_hat + zeta


def pi_hat(s) -> dict:
    """Fréquences empiriques pi_s = P(S=s) estimées sur l'échantillon fourni."""
    s = np.asarray(s)
    return {grp: float((s == grp).mean()) for grp in np.unique(s)}


# --------------------------------------------------------------------------
# Baselines sans contrainte d'équité
# --------------------------------------------------------------------------
def fit_baseline(df_train: pd.DataFrame, df_test: pd.DataFrame,
                 task: str, awareness: bool, random_state: int = RANDOM_STATE):
    """Entraîne une baseline simple et renvoie (predictions_test, s_test, y_test).

    Parameters
    ----------
    awareness : si True, S est inclus dans les features (« awareness ») ;
        si False, S est retiré (« fairness through unawareness »).
    task : 'classification' (LogReg calibrée) ou 'regression' (régression linéaire).

    La comparaison awareness / unawareness sert à montrer empiriquement que
    retirer S ne suffit pas : les prédictions restent biaisées
    car X est corrélé à S.
    """
    x_tr, s_tr, y_tr = xsy_split(df_train)
    x_te, s_te, y_te = xsy_split(df_test)

    if awareness:
        x_tr = x_tr.assign(S=s_tr)
        x_te = x_te.assign(S=s_te)

    if task == "classification":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=random_state),
        )
        model.fit(x_tr, y_tr)
        y_pred = model.predict(x_te)
    elif task == "regression":
        model = make_pipeline(StandardScaler(), LinearRegression())
        model.fit(x_tr, y_tr)
        y_pred = model.predict(x_te)
    else:
        raise ValueError(f"task inconnu : {task!r}")

    return np.asarray(y_pred), np.asarray(s_te), np.asarray(y_te)

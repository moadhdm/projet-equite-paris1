"""Régression sous Demographic Parity par discrétisation (slides 42-44).

Implémente la méthode des slides 42-44 du cours.

Idée : on discrétise la cible sur une grille G_L = {l/L, l = -L..L} et on
choisit, pour chaque individu, le niveau de grille qui minimise un coût
quadratique pénalisé par des multiplicateurs lambda_l (un par niveau) :

    f_L(x,s) = (1/L) * argmin_l [ pi_s (eta(x,s) - l/L)^2 - s * lambda_l ]

Le vecteur lambda in R^(2L+1) est estimé sur l'echantillon non-labellise en
maximisant la fonction duale concave

    g(lambda) = sum_s (1/N_s) sum_{i:S_i=s} min_l [ pi_s (eta_i - l/L)^2 - s lambda_l ]

(de maniere equivalente : argmin de la somme des max_l de l'oppose).

Choix theorique : L = floor(N_unlab^(1/4)) (cf. slides 42-44). La cible est
normalisee dans [-1, 1] (hypothese |Y| <= 1 des slides).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import GradientBoostingRegressor

RANDOM_STATE = 42


class _AffineScaler:
    """Normalisation affine de Y vers [-1, 1] et inverse."""

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        self.lo_, self.hi_ = float(y.min()), float(y.max())
        self.span_ = max(self.hi_ - self.lo_, 1e-12)
        return self

    def to_unit(self, y):
        return 2.0 * (np.asarray(y, dtype=float) - self.lo_) / self.span_ - 1.0

    def from_unit(self, z):
        return (np.asarray(z, dtype=float) + 1.0) / 2.0 * self.span_ + self.lo_


class DiscretizationDPRegressor:
    """Régresseur plug-in sous Demographic Parity par discrétisation.

    Parameters
    ----------
    base_estimator : régresseur sklearn pour eta_hat = E[Y|X,S]. Defaut :
        GradientBoostingRegressor.
    L : finesse de la grille. Si None, choisi automatiquement comme
        floor(N_unlab^(1/4)) (cf. slides 42-44).
    random_state : graine.
    """

    def __init__(self, base_estimator=None, L: int | None = None,
                 random_state: int = RANDOM_STATE):
        if base_estimator is None:
            base_estimator = GradientBoostingRegressor(random_state=random_state)
        self.base_estimator = base_estimator
        self.L = L
        self.random_state = random_state

    # ------------------------------------------------------------------
    def fit_eta(self, X_lab, y_lab):
        """Estime eta_hat sur le labellise (cible normalisee dans [-1,1])."""
        self.scaler_ = _AffineScaler().fit(y_lab)
        y_unit = self.scaler_.to_unit(y_lab)
        self.base_estimator.fit(X_lab, y_unit)
        return self

    def predict_eta_unit(self, X):
        """eta_hat dans [-1,1] (clippe pour rester dans le support de la grille)."""
        return np.clip(self.base_estimator.predict(X), -1.0, 1.0)

    # ------------------------------------------------------------------
    def _grid(self):
        L = self.L_
        return np.arange(-L, L + 1, dtype=float) / L  # 2L+1 niveaux dans [-1,1]

    def _cost(self, eta, grp, lam):
        """Matrice de cout C[i,l] = pi_s (eta_i - g_l)^2 - s lambda_l (groupe grp)."""
        grid = self._grid()
        d2 = (eta[:, None] - grid[None, :]) ** 2
        return self.pi_[grp] * d2 - grp * lam[None, :]

    def _neg_dual(self, lam):
        """-g(lambda) et son sous-gradient (objectif a minimiser)."""
        val = 0.0
        grad = np.zeros_like(lam)
        for grp in (1, -1):
            eta = self._eta_unlab_[grp]
            if eta.size == 0:
                continue
            C = self._cost(eta, grp, lam)
            jstar = C.argmin(axis=1)
            val += C[np.arange(len(eta)), jstar].mean()
            # d/d lambda_l de min_l C = -s pour l = jstar
            counts = np.bincount(jstar, minlength=len(lam))
            grad += (-grp) * counts / len(eta)
        return -val, -grad

    def fit_lambda(self, X_unlab, s_unlab):
        """Estime pi_s, choisit L, et optimise le vecteur lambda (dual concave)."""
        s_unlab = np.asarray(s_unlab)
        n = len(s_unlab)
        self.pi_ = {grp: float((s_unlab == grp).mean()) for grp in (1, -1)}

        self.L_ = self.L if self.L is not None else max(2, int(np.floor(n ** 0.25)))

        eta = self.predict_eta_unit(X_unlab)
        self._eta_unlab_ = {grp: eta[s_unlab == grp] for grp in (1, -1)}

        dim = 2 * self.L_ + 1
        res = minimize(
            self._neg_dual, x0=np.zeros(dim), jac=True, method="L-BFGS-B",
            bounds=[(-5.0, 5.0)] * dim,
        )
        self.lambda_ = res.x
        del self._eta_unlab_
        return self

    def fit(self, X_lab, y_lab, X_unlab, s_unlab):
        """Pipeline complet : eta_hat sur labellise, pi_s / L / lambda sur non-labellise."""
        self.fit_eta(X_lab, y_lab)
        self.fit_lambda(X_unlab, s_unlab)
        return self

    # ------------------------------------------------------------------
    def predict(self, X, s, lam=None):
        """f_L(x,s) = (1/L) argmin_l [pi_s (eta - l/L)^2 - s lambda_l], echelle Y d'origine."""
        lam = self.lambda_ if lam is None else np.asarray(lam, dtype=float)
        s = np.asarray(s)
        eta = self.predict_eta_unit(X)
        grid = self._grid()
        pred_unit = np.empty(len(eta))
        for grp in (1, -1):
            mask = s == grp
            if not mask.any():
                continue
            C = self._cost(eta[mask], grp, lam)
            pred_unit[mask] = grid[C.argmin(axis=1)]
        return self.scaler_.from_unit(pred_unit)

    def predict_baseline(self, X):
        """Régresseur sans contrainte d'equite : eta_hat re-echelonne."""
        return self.scaler_.from_unit(self.predict_eta_unit(X))


def L_sensitivity(X_lab, y_lab, X_unlab, s_unlab, X_test, s_test, y_test,
                  L_values, base_estimator_factory=None,
                  random_state: int = RANDOM_STATE):
    """Performance (MSE) et equite (U_DP) en fonction de la finesse L de la grille.

    Renvoie un DataFrame (L, MSE, U_DP).
    """
    import pandas as pd

    from src.fairness_metrics import U_DP_regression

    y_test = np.asarray(y_test)
    rows = []
    for L in L_values:
        est = (base_estimator_factory() if base_estimator_factory
               else GradientBoostingRegressor(random_state=random_state))
        reg = DiscretizationDPRegressor(base_estimator=est, L=L,
                                        random_state=random_state)
        reg.fit(X_lab, y_lab, X_unlab, s_unlab)
        y_pred = reg.predict(X_test, s_test)
        rows.append({
            "L": int(L),
            "MSE": float(np.mean((y_pred - y_test) ** 2)),
            "U_DP": U_DP_regression(y_pred, s_test),
        })
    return pd.DataFrame(rows)

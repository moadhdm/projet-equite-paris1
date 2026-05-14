"""Régression sous Demographic Parity par transport optimal (slides 45-47).

Implémente la caractérisation de Chzhen et al. (2020) du cours
(slides 45-47).

Si nu_{eta|s} a une densité, le régresseur optimal sous DP s'écrit

    f*(x,s) = pi_s * eta(x,s) + (1 - pi_s) * t*(x,s)

avec le transport optimal vers l'autre groupe

    t*(x,s) = F^{-1}_{eta|s'}( F_{eta|s}( eta(x,s) ) ),   s' != s.

Intuition : on "pousse" la distribution eta(X,S)|S=s vers le barycentre de
Wasserstein des deux distributions conditionnelles ; geometriquement les deux
groupes finissent avec la meme distribution de predictions.

Procedure plug-in (slide 47) :
  1. eta_hat sur le labellise + randomisation -> eta_bar
  2. pi_hat_s sur tout le non-labellise
  3. on SCINDE le non-labellise en deux parts disjointes (anti-biais) :
       - part A -> estime F^{-1}_{eta_bar|s} (quantiles empiriques par groupe)
       - part B -> estime F_{eta_bar|s}      (CDF empirique par groupe)
  4. f_hat(x,s) = pi_hat_s eta_bar(x,s)
                + (1-pi_hat_s) F^{-1}_{eta_bar|s'}( F_{eta_bar|s}( eta_bar(x,s) ) )
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

RANDOM_STATE = 42


def _plotting_positions(n: int) -> np.ndarray:
    """Positions (k+0.5)/n, k=0..n-1 : evite les probas 0 et 1 aux bords."""
    return (np.arange(n) + 0.5) / n


class _EmpiricalCDF:
    """CDF empirique lissee par interpolation lineaire (continuite)."""

    def __init__(self, values):
        self.sorted_ = np.sort(np.asarray(values, dtype=float))
        self.probs_ = _plotting_positions(len(self.sorted_))

    def cdf(self, z):
        """F(z) : extrapolation constante hors du support observe."""
        return np.interp(z, self.sorted_, self.probs_,
                         left=self.probs_[0], right=self.probs_[-1])

    def quantile(self, u):
        """F^{-1}(u) : extrapolation constante aux bornes."""
        return np.interp(u, self.probs_, self.sorted_,
                         left=self.sorted_[0], right=self.sorted_[-1])


class OTDPRegressor:
    """Régresseur plug-in sous Demographic Parity par transport optimal.

    Parameters
    ----------
    base_estimator : régresseur sklearn pour eta_hat = E[Y|X,S]. Defaut :
        GradientBoostingRegressor.
    u : amplitude du bruit de randomisation zeta ~ U[0,u] (continuite).
    random_state : graine.
    """

    def __init__(self, base_estimator=None, u: float = 1e-3,
                 random_state: int = RANDOM_STATE):
        if base_estimator is None:
            base_estimator = GradientBoostingRegressor(random_state=random_state)
        self.base_estimator = base_estimator
        self.u = u
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    def fit_eta(self, X_lab, y_lab):
        """Estime eta_hat sur l'echantillon labellise."""
        self.base_estimator.fit(X_lab, y_lab)
        return self

    def predict_eta(self, X):
        """eta_hat(x) = E[Y|X=x] estime."""
        return self.base_estimator.predict(X)

    def _randomize(self, eta_hat):
        """eta_bar = eta_hat + zeta, zeta ~ U[0,u] (continuite)."""
        zeta = self._rng.uniform(0.0, self.u, size=np.shape(eta_hat))
        return np.asarray(eta_hat, dtype=float) + zeta

    def fit_transport(self, X_unlab_A, s_unlab_A, X_unlab_B, s_unlab_B):
        """Estime pi_s et les fonctions de transport sur les deux parts disjointes.

        Part A -> quantiles F^{-1}_{eta_bar|s} ; part B -> CDF F_{eta_bar|s}.
        La separation A / B evite le biais de reutilisation.
        """
        s_a = np.asarray(s_unlab_A)
        s_b = np.asarray(s_unlab_B)

        # pi_hat_s sur tout le non-labellise (A + B).
        s_all = np.concatenate([s_a, s_b])
        self.pi_ = {grp: float((s_all == grp).mean()) for grp in (1, -1)}

        eta_bar_a = self._randomize(self.predict_eta(X_unlab_A))
        eta_bar_b = self._randomize(self.predict_eta(X_unlab_B))

        # Quantiles par groupe (part A) et CDF par groupe (part B).
        self.quantile_ = {
            grp: _EmpiricalCDF(eta_bar_a[s_a == grp]) for grp in (1, -1)
        }
        self.cdf_ = {
            grp: _EmpiricalCDF(eta_bar_b[s_b == grp]) for grp in (1, -1)
        }
        return self

    def fit(self, X_lab, y_lab, X_unlab_A, s_unlab_A, X_unlab_B, s_unlab_B):
        """Pipeline complet : eta_hat sur labellise, transport sur non-labellise A/B."""
        self.fit_eta(X_lab, y_lab)
        self.fit_transport(X_unlab_A, s_unlab_A, X_unlab_B, s_unlab_B)
        return self

    # ------------------------------------------------------------------
    def transport(self, eta_bar, s):
        """t*(x,s) = F^{-1}_{eta_bar|s'}( F_{eta_bar|s}( eta_bar ) ), s' != s."""
        eta_bar = np.asarray(eta_bar, dtype=float)
        s = np.asarray(s)
        out = np.empty_like(eta_bar)
        for grp in (1, -1):
            mask = s == grp
            if not mask.any():
                continue
            other = -grp
            cdf_vals = self.cdf_[grp].cdf(eta_bar[mask])
            out[mask] = self.quantile_[other].quantile(cdf_vals)
        return out

    def predict(self, X, s, strength: float = 1.0):
        """f_hat(x,s) = pi_s eta_bar + (1-pi_s) t*(x,s).

        ``strength`` in [0,1] interpole entre la baseline (0, eta_bar seul) et
        le regresseur DP-fair complet (1) : utile pour tracer une frontiere de
        Pareto MSE vs U_DP.
        """
        s = np.asarray(s)
        eta_bar = self._randomize(self.predict_eta(X))
        t_star = self.transport(eta_bar, s)
        pi_s = np.array([self.pi_[grp] for grp in s])
        f_fair = pi_s * eta_bar + (1.0 - pi_s) * t_star
        return eta_bar + strength * (f_fair - eta_bar)

    def predict_baseline(self, X):
        """Régresseur sans contrainte d'equite : eta_hat."""
        return self.predict_eta(X)


def pareto_ot(reg: OTDPRegressor, X_test, s_test, y_test, strengths=None):
    """Frontiere MSE vs U_DP en interpolant entre baseline et OT-fair."""
    import pandas as pd

    from src.fairness_metrics import U_DP_regression

    if strengths is None:
        strengths = np.linspace(0.0, 1.0, 21)
    y_test = np.asarray(y_test)
    rows = []
    for w in strengths:
        y_pred = reg.predict(X_test, s_test, strength=float(w))
        rows.append({
            "strength": float(w),
            "MSE": float(np.mean((y_pred - y_test) ** 2)),
            "U_DP": U_DP_regression(y_pred, s_test),
        })
    return pd.DataFrame(rows)

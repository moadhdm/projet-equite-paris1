"""Post-processing plug-in pour la classification sous Demographic Parity.

Implémente la méthode des slides 29-34 du cours.

Classifieur optimal sous DP (slide 30) :

    f*(x,s) = 1{ eta(x,s) >= 1/2 + s*lambda* / (2*pi_s) }

avec

    lambda* = argmin_lambda  sum_s E_{X|S=s}[ max(pi_s(2 eta(X,s)-1) - s*lambda, 0) ]

Procédure plug-in (slide 32-34) :
  1. echantillon labellise D_n  -> estimer eta_hat
  2. echantillon non-labellise  -> estimer pi_hat_s (frequences) et lambda_hat
  3. randomisation pour la continuite : eta_bar = eta_hat + zeta, zeta ~ U[0,u]
  4. f_hat(x,s) = 1{ eta_bar(x,s) >= 1/2 + s*lambda_hat / (2*pi_hat_s) }

Le decoupage labellise / non-labellise / test est impose par la theorie
: reutiliser le meme echantillon pour eta_hat et lambda_hat
introduit un biais.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42


def _default_estimator():
    """eta_hat par defaut : regression logistique (naturellement calibree)."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    )


def _dp_objective(lam: float, eta_bar, s, pi) -> float:
    """Objectif convexe 1D a minimiser en lambda (cf. slides 29-34).

        sum_s (1/N_s) sum_{i: S_i=s} max(pi_s (2 eta_bar_i - 1) - s*lambda, 0)
    """
    total = 0.0
    for grp in (1, -1):
        mask = s == grp
        if not mask.any():
            continue
        margin = pi[grp] * (2.0 * eta_bar[mask] - 1.0) - grp * lam
        total += np.maximum(margin, 0.0).mean()
    return float(total)


class PluginDPClassifier:
    """Classifieur plug-in post-processing sous Demographic Parity.

    Parameters
    ----------
    base_estimator : estimateur sklearn pour eta_hat. Doit exposer
        ``predict_proba``. Defaut : regression logistique standardisee.
        Pour un GBM, passer ``CalibratedClassifierCV(GBM, method='isotonic')``.
    u : amplitude du bruit de randomisation zeta ~ U[0, u].
    random_state : graine pour la reproductibilite.
    """

    def __init__(self, base_estimator=None, u: float = 1e-3,
                 random_state: int = RANDOM_STATE):
        self.base_estimator = base_estimator or _default_estimator()
        self.u = u
        self.random_state = random_state
        self._rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------
    def fit_eta(self, X_lab, y_lab):
        """Etape 1 : estime eta_hat sur l'echantillon labellise."""
        self.base_estimator.fit(X_lab, y_lab)
        return self

    def predict_eta(self, X):
        """Renvoie eta_hat(x) = P(Y=1 | X=x) estime (probabilite calibree)."""
        return self.base_estimator.predict_proba(X)[:, 1]

    def _randomize(self, eta_hat):
        """Ajoute le bruit zeta ~ U[0,u] (continuite)."""
        zeta = self._rng.uniform(0.0, self.u, size=np.shape(eta_hat))
        return np.asarray(eta_hat, dtype=float) + zeta

    def fit_lambda(self, X_unlab, s_unlab):
        """Etape 2 : estime pi_hat_s (frequences) et lambda_hat sur le non-labellise."""
        s_unlab = np.asarray(s_unlab)
        self.pi_ = {grp: float((s_unlab == grp).mean()) for grp in (1, -1)}

        eta_hat = self.predict_eta(X_unlab)
        eta_bar = self._randomize(eta_hat)

        res = minimize_scalar(
            _dp_objective, bounds=(-2.0, 2.0), method="bounded",
            args=(eta_bar, s_unlab, self.pi_),
        )
        self.lambda_ = float(res.x)
        return self

    def fit(self, X_lab, y_lab, X_unlab, s_unlab):
        """Pipeline complet : eta_hat sur labellise, puis pi_hat et lambda_hat."""
        self.fit_eta(X_lab, y_lab)
        self.fit_lambda(X_unlab, s_unlab)
        return self

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def _threshold(self, s, lam: float):
        """Seuil 1/2 + s*lambda / (2*pi_s) pour chaque individu."""
        pi_s = np.array([self.pi_[grp] for grp in s])
        return 0.5 + np.asarray(s) * lam / (2.0 * pi_s)

    def predict(self, X, s, lam: float | None = None):
        """Etape 4 : f_hat(x,s) = 1{ eta_bar(x,s) >= 1/2 + s*lambda/(2*pi_s) }.

        ``lam`` permet de re-seuiller avec une autre valeur de lambda (utile
        pour tracer la frontiere de Pareto) ; par defaut on utilise lambda_hat.
        """
        lam = self.lambda_ if lam is None else lam
        s = np.asarray(s)
        eta_bar = self._randomize(self.predict_eta(X))
        return (eta_bar >= self._threshold(s, lam)).astype(int)

    def predict_baseline(self, X):
        """Classifieur sans contrainte d'equite : 1{ eta_hat(x) >= 1/2 }."""
        return (self.predict_eta(X) >= 0.5).astype(int)


def calibrated_gbm(random_state: int = RANDOM_STATE):
    """eta_hat alternatif : gradient boosting + calibration isotone."""
    from sklearn.ensemble import GradientBoostingClassifier

    gbm = GradientBoostingClassifier(random_state=random_state)
    return CalibratedClassifierCV(gbm, method="isotonic", cv=3)


def pareto_dp(clf: PluginDPClassifier, X_test, s_test, y_test,
              lambdas=None):
    """Frontiere de Pareto accuracy vs U_DP en faisant varier lambda.

    Renvoie un DataFrame (lambda, accuracy, U_DP). lambda_hat est inclus.
    """
    import pandas as pd

    from src.fairness_metrics import U_DP_binary

    if lambdas is None:
        lambdas = np.linspace(-1.0, 1.0, 41)
    lambdas = np.unique(np.append(np.asarray(lambdas, dtype=float),
                                  clf.lambda_))
    y_test = np.asarray(y_test)
    rows = []
    for lam in lambdas:
        y_pred = clf.predict(X_test, s_test, lam=lam)
        rows.append({
            "lambda": float(lam),
            "accuracy": float((y_pred == y_test).mean()),
            "U_DP": U_DP_binary(y_pred, s_test),
            "is_lambda_hat": np.isclose(lam, clf.lambda_),
        })
    return pd.DataFrame(rows).sort_values("lambda").reset_index(drop=True)

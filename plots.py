"""Fonctions de plot standardisées — toutes les figures sont sauvées en PDF
vectoriel dans ``figures/`` pour la qualité LaTeX.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = PROJECT_ROOT / "figures"

# Étiquettes lisibles pour les deux groupes sensibles.
GROUP_LABELS = {1: "S = +1", -1: "S = -1"}

sns.set_theme(context="notebook", style="whitegrid")


def _save(fig, filename: str | None):
    """Sauvegarde la figure en PDF dans figures/ si un nom est fourni."""
    if filename:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        path = FIGURES_DIR / filename
        fig.savefig(path, bbox_inches="tight")
        print(f"  [fig ] {path}")


def plot_label_distribution(y, s, task: str, dataset: str,
                            filename: str | None = None, group_labels=None):
    """Distribution de Y, globale et par groupe sensible.

    classification : barres des proportions P(Y=1). régression : densités de Y.
    """
    y, s = np.asarray(y), np.asarray(s)
    labels = group_labels or GROUP_LABELS
    fig, ax = plt.subplots(figsize=(6, 4))

    if task == "classification":
        groups = ["global"] + [labels.get(g, str(g)) for g in (1, -1)]
        rates = [y.mean(), y[s == 1].mean(), y[s == -1].mean()]
        bars = ax.bar(groups, rates, color=["grey", "#4c72b0", "#c44e52"])
        ax.bar_label(bars, fmt="%.3f")
        ax.set_ylabel(r"$\mathbb{P}(Y=1)$")
        ax.set_ylim(0, max(rates) * 1.25)
    else:
        sns.kdeplot(y, ax=ax, label="global", color="grey", lw=2)
        sns.kdeplot(y[s == 1], ax=ax, label=labels.get(1), color="#4c72b0")
        sns.kdeplot(y[s == -1], ax=ax, label=labels.get(-1), color="#c44e52")
        ax.set_xlabel("Y")
        ax.legend()

    ax.set_title(f"{dataset} — distribution de Y")
    fig.tight_layout()
    _save(fig, filename)
    return fig, ax


def plot_predictions_by_group(y_pred, s, dataset: str, title: str = "",
                              filename: str | None = None, group_labels=None,
                              binary: bool | None = None):
    """Histogramme / densité des prédictions f(X,S) par groupe sensible."""
    y_pred, s = np.asarray(y_pred), np.asarray(s)
    labels = group_labels or GROUP_LABELS
    fig, ax = plt.subplots(figsize=(6, 4))

    if binary is None:
        binary = set(np.unique(y_pred)) <= {0, 1}

    if binary:
        groups = [labels.get(g, str(g)) for g in (1, -1)]
        rates = [y_pred[s == 1].mean(), y_pred[s == -1].mean()]
        bars = ax.bar(groups, rates, color=["#4c72b0", "#c44e52"])
        ax.bar_label(bars, fmt="%.3f")
        ax.set_ylabel("taux de prédiction positive")
        ax.set_ylim(0, max(rates) * 1.25 + 1e-9)
    else:
        sns.kdeplot(y_pred[s == 1], ax=ax, label=labels.get(1), color="#4c72b0",
                    fill=True, alpha=0.3)
        sns.kdeplot(y_pred[s == -1], ax=ax, label=labels.get(-1), color="#c44e52",
                    fill=True, alpha=0.3)
        ax.set_xlabel(r"$f(X,S)$")
        ax.legend()

    ax.set_title(title or f"{dataset} — prédictions par groupe")
    fig.tight_layout()
    _save(fig, filename)
    return fig, ax


def plot_pareto(pareto_df, dataset: str, x_col: str = "U_DP",
                y_col: str = "accuracy", highlight_col: str | None = None,
                title: str = "", filename: str | None = None):
    """Frontiere de Pareto performance vs unfairness.

    ``pareto_df`` : DataFrame avec au moins les colonnes ``x_col`` et ``y_col``.
    ``highlight_col`` : colonne booleenne marquant le point retenu (ex.
    ``is_lambda_hat``).
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    df = pareto_df.sort_values(x_col)
    ax.plot(df[x_col], df[y_col], "-o", ms=3, color="#4c72b0",
            label="frontiere (lambda varie)")
    if highlight_col and highlight_col in df.columns and df[highlight_col].any():
        pt = df[df[highlight_col]]
        ax.scatter(pt[x_col], pt[y_col], color="#c44e52", zorder=5, s=80,
                   label=r"$\hat\lambda$ (plug-in)")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(title or f"{dataset} — frontiere de Pareto {y_col} vs {x_col}")
    ax.legend()
    fig.tight_layout()
    _save(fig, filename)
    return fig, ax


def plot_correlation_with_S(x, s, dataset: str, top_k: int = 15,
                            filename: str | None = None):
    """Top-k features les plus corrélées (en valeur absolue) à S.

    Illustre pourquoi « fairness through unawareness » échoue : même sans S,
    les features portent l'information de S.
    """
    import pandas as pd

    x = pd.DataFrame(x)
    s = np.asarray(s, dtype=float)
    num = x.select_dtypes(include=[np.number])
    corr = num.apply(lambda col: np.corrcoef(col, s)[0, 1])
    corr = corr.dropna()
    top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:top_k]

    fig, ax = plt.subplots(figsize=(6, max(3, 0.35 * len(top))))
    colors = ["#4c72b0" if v > 0 else "#c44e52" for v in top.values]
    ax.barh(top.index[::-1], top.values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("corrélation de Pearson avec S")
    ax.set_title(f"{dataset} — top {len(top)} features corrélées à S")
    fig.tight_layout()
    _save(fig, filename)
    return fig, ax, top

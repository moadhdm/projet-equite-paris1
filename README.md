# Projet Équité algorithmique — M2 TIDE

Étude empirique de l'**équité algorithmique** (*fairness*) sur trois jeux de
données, couvrant des tâches de classification et de régression.

Université Paris 1 Panthéon-Sorbonne — M2 TIDE.

## Objectif

Comparer plusieurs méthodes garantissant l'équité de groupe et mesurer le
compromis performance / équité :

- **Classification sous Demographic Parity (DP)** — post-processing plug-in
- **Régression sous DP** — discrétisation *et* transport optimal
- **Classification sous Equal Opportunity (EO)** — via `fairlearn`

et vérifier empiriquement le résultat d'impossibilité entre DP et EO.

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

Les notebooks sont numérotés et doivent être exécutés dans l'ordre :

| Notebook | Contenu |
|---|---|
| `00_setup_download_data` | Téléchargement et nettoyage des 3 datasets |
| `01_03_exploration_*` | Analyses exploratoires (biais brut, corrélations) |
| `04_05_classification_DP_*` | Classification sous DP (Adult, COMPAS) |
| `06_classification_EO_fairlearn` | Classification sous EO et comparaison DP vs EO |
| `07_regression_DP_discretization` | Régression sous DP — discrétisation |
| `08_regression_DP_optimal_transport` | Régression sous DP — transport optimal |
| `09_synthesis_DP_vs_EO` | Synthèse consolidée et figures finales |

Le notebook `00` télécharge les données dans `data/raw/` et écrit les versions
nettoyées dans `data/processed/` (les données ne sont pas versionnées, elles
sont régénérées). Toute la logique de chargement est dans
`src/data_loaders.py` :

```python
from src.data_loaders import build_all
build_all()
```

## Structure du dépôt

```
.
├── data/          datasets bruts et nettoyés (régénérés par le notebook 00)
├── src/           modules Python réutilisables
├── notebooks/     notebooks numérotés (ordre d'exécution)
├── figures/       figures générées (PDF vectoriel)
└── report/        rapport LaTeX et PDF
```

Modules `src/` :

- `data_loaders.py` — chargement et nettoyage des 3 datasets
- `fairness_metrics.py` — métriques d'équité (U_DP, U_EO, U_EOdds, distance KS)
- `plugin_classifier.py` — post-processing DP pour la classification
- `discretization_regressor.py` — régression DP par discrétisation
- `ot_regressor.py` — régression DP par transport optimal
- `utils.py` — découpages, randomisation, baselines
- `plots.py` — figures standardisées

## Jeux de données

| Dataset | Tâche | Variable sensible $S$ | Cible $Y$ |
|---|---|---|---|
| Adult / Census Income | classification | sexe | revenu > 50k\$ |
| COMPAS | classification | race | récidive à 2 ans |
| Communities and Crime | régression | composition raciale du quartier | taux de crimes violents |

Convention commune : $S$ est codé dans $\{-1, +1\}$, et chaque dataset nettoyé
contient les *features* + une colonne `S` + une colonne cible `Y`.

## Rapport

Le rapport complet (méthodologie, résultats, discussion) est dans
`report/report.pdf`.

## Reproductibilité

Les graines aléatoires sont fixées (`random_state = 42`). Toutes les figures
sont exportées en PDF vectoriel dans `figures/`.

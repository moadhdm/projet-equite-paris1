"""Téléchargement et nettoyage des trois jeux de données du projet.

Convention commune : chaque DataFrame nettoyé contient
les colonnes de features + une colonne ``S`` codée dans {-1, +1} + une colonne
cible ``Y``. Les versions nettoyées sont sauvegardées en ``.parquet`` dans
``data/processed/``.

Usage typique (depuis la racine du repo) :

    from src.data_loaders import build_all
    build_all()
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

COMPAS_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/"
    "master/compas-scores-two-years.csv"
)
COMMUNITIES_DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "communities/communities.data"
)
COMMUNITIES_NAMES_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "communities/communities.names"
)

RANDOM_STATE = 42


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------
def _ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _download(url: str, dest: Path, force: bool = False) -> Path:
    """Télécharge ``url`` vers ``dest`` (idempotent : skip si déjà présent)."""
    if dest.exists() and not force:
        print(f"  [skip] {dest.name} déjà présent")
        return dest
    print(f"  [get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        dest.write_bytes(resp.read())
    print(f"  [ok  ] -> {dest}")
    return dest


# --------------------------------------------------------------------------
# 1. Adult / Census Income  (classification, S = sexe)
# --------------------------------------------------------------------------
def download_adult(force: bool = False) -> Path:
    """Récupère Adult via ``fairlearn`` et le met en cache CSV dans data/raw."""
    dest = RAW_DIR / "adult.csv"
    if dest.exists() and not force:
        print(f"  [skip] {dest.name} déjà présent")
        return dest
    from fairlearn.datasets import fetch_adult

    print("  [get ] fairlearn.datasets.fetch_adult()")
    bunch = fetch_adult(as_frame=True)
    df = bunch.data.copy()
    df["income"] = bunch.target  # '>50K' / '<=50K'
    df.to_csv(dest, index=False)
    print(f"  [ok  ] -> {dest}")
    return dest


def process_adult(force: bool = False) -> pd.DataFrame:
    """Nettoie Adult : Y = income>50K, S = sexe codé {-1,+1}, features one-hot."""
    raw = download_adult(force=force)
    df = pd.read_csv(raw)

    # Les NA sont codés '?' dans Adult.
    df = df.replace("?", np.nan)
    # 'fnlwgt' est un poids de sondage, non prédictif. 'education-num' duplique
    # 'education' -> on garde la version numérique et on retire la textuelle.
    df = df.drop(columns=["fnlwgt", "education"], errors="ignore")
    df = df.dropna().reset_index(drop=True)

    # Cible Y : revenu > 50k
    income = df["income"].astype(str).str.strip()
    Y = (income.str.startswith(">")).astype(int)

    # Attribut sensible S : sexe -> Male = +1, Female = -1
    sex = df["sex"].astype(str).str.strip().str.lower()
    if not set(sex.unique()) <= {"male", "female"}:
        raise ValueError(f"Valeurs de sexe inattendues : {sorted(sex.unique())}")
    S = np.where(sex == "male", 1, -1).astype(int)

    # Features : on retire la cible et la colonne sensible brute, on one-hot
    # encode les catégorielles restantes.
    feat = df.drop(columns=["income", "sex"])
    feat = pd.get_dummies(feat, drop_first=True)
    feat = feat.astype(float)

    out = feat.copy()
    out["S"] = S
    out["Y"] = Y.to_numpy()
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# 2. COMPAS  (classification, S = race)
# --------------------------------------------------------------------------
def download_compas(force: bool = False) -> Path:
    dest = RAW_DIR / "compas-scores-two-years.csv"
    return _download(COMPAS_URL, dest, force=force)


def process_compas(force: bool = False) -> pd.DataFrame:
    """Nettoie COMPAS avec le filtre ProPublica strict."""
    raw = download_compas(force=force)
    df = pd.read_csv(raw)

    # --- Filtre ProPublica (reproductibilité vs littérature) ---
    df = df[(df["days_b_screening_arrest"] <= 30)
            & (df["days_b_screening_arrest"] >= -30)]
    df = df[df["is_recid"] != -1]
    df = df[df["c_charge_degree"] != "O"]
    df = df[df["score_text"] != "N/A"]

    # Binarisation de S : restreindre aux deux groupes étudiés.
    df = df[df["race"].isin(["African-American", "Caucasian"])]
    df = df.reset_index(drop=True)

    # Cible Y : récidive à 2 ans
    Y = df["two_year_recid"].astype(int)

    # Attribut sensible S : African-American = +1, Caucasian = -1
    S = np.where(df["race"] == "African-American", 1, -1).astype(int)

    # Features retenues (sous-ensemble prédictif standard de la littérature).
    feat = df[[
        "sex",
        "age",
        "age_cat",
        "juv_fel_count",
        "juv_misd_count",
        "juv_other_count",
        "priors_count",
        "c_charge_degree",
    ]].copy()
    feat = pd.get_dummies(feat, columns=["sex", "age_cat", "c_charge_degree"],
                          drop_first=True)
    feat = feat.astype(float)

    out = feat.copy()
    out["S"] = S
    out["Y"] = Y.to_numpy()
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. Communities and Crime  (régression, S = composition raciale)
# --------------------------------------------------------------------------
def download_communities(force: bool = False) -> tuple[Path, Path]:
    data = _download(COMMUNITIES_DATA_URL, RAW_DIR / "communities.data", force)
    names = _download(COMMUNITIES_NAMES_URL, RAW_DIR / "communities.names", force)
    return data, names


def _parse_communities_columns(names_path: Path) -> list[str]:
    """Extrait l'ordre des colonnes depuis le fichier .names de l'UCI."""
    cols: list[str] = []
    for line in names_path.read_text(errors="ignore").splitlines():
        line = line.strip()
        if line.lower().startswith("@attribute"):
            # format : "@attribute <nom> <type>"
            cols.append(line.split()[1])
    if not cols:
        raise ValueError("Impossible de parser les colonnes de communities.names")
    return cols


# Colonnes non prédictives à retirer (identifiants / index de fold).
COMMUNITIES_DROP = ["state", "county", "community", "communityname", "fold"]
COMMUNITIES_TARGET = "ViolentCrimesPerPop"
COMMUNITIES_SENSITIVE = "racepctblack"
NA_THRESHOLD = 0.40  # on supprime les colonnes avec plus de 40 % de NA


def process_communities(force: bool = False) -> pd.DataFrame:
    """Nettoie Communities and Crime : Y continu dans [0,1], S binarisé."""
    data_path, names_path = download_communities(force=force)
    columns = _parse_communities_columns(names_path)

    df = pd.read_csv(data_path, header=None, names=columns, na_values="?")

    target = df[COMMUNITIES_TARGET].astype(float)
    sensitive_raw = df[COMMUNITIES_SENSITIVE].astype(float)

    # Features : on retire identifiants, cible et variable sensible brute.
    feat = df.drop(columns=COMMUNITIES_DROP + [COMMUNITIES_TARGET,
                                              COMMUNITIES_SENSITIVE],
                   errors="ignore")

    # Beaucoup de NA : on supprime les colonnes trop creuses, on impute le reste
    # à la médiane.
    na_frac = feat.isna().mean()
    keep = na_frac[na_frac <= NA_THRESHOLD].index
    dropped = sorted(set(feat.columns) - set(keep))
    if dropped:
        print(f"  [info] colonnes >{NA_THRESHOLD:.0%} NA supprimées : {dropped}")
    feat = feat[keep].copy()
    feat = feat.fillna(feat.median(numeric_only=True))
    feat = feat.astype(float)

    # Lignes où Y ou S manquent : inexploitables.
    valid = target.notna() & sensitive_raw.notna()
    feat, target, sensitive_raw = feat[valid], target[valid], sensitive_raw[valid]

    # Binarisation de S au seuil de la médiane (choix justifié dans le rapport) :
    # quartier "majoritairement noir" (+1) vs "non" (-1).
    threshold = sensitive_raw.median()
    S = np.where(sensitive_raw > threshold, 1, -1).astype(int)
    print(f"  [info] seuil de binarisation racepctblack (médiane) = {threshold:.4f}")

    feat = feat.reset_index(drop=True)
    extra = pd.DataFrame({"S": S, "Y": target.to_numpy()})  # Y déjà dans [0,1]
    out = pd.concat([feat, extra], axis=1)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
_BUILDERS = {
    "adult": process_adult,
    "compas": process_compas,
    "communities": process_communities,
}


def build_all(force: bool = False) -> dict[str, pd.DataFrame]:
    """Télécharge, nettoie et sauvegarde les trois datasets en .parquet.

    Renvoie un dict {nom: DataFrame} pour inspection immédiate dans le notebook.
    """
    _ensure_dirs()
    np.random.seed(RANDOM_STATE)
    frames: dict[str, pd.DataFrame] = {}
    for name, builder in _BUILDERS.items():
        print(f"\n=== {name} ===")
        df = builder(force=force)
        dest = PROCESSED_DIR / f"{name}.parquet"
        df.to_parquet(dest, index=False)
        print(f"  [save] {dest}  shape={df.shape}")
        frames[name] = df
    return frames


def load_processed(name: str) -> pd.DataFrame:
    """Recharge un dataset nettoyé depuis data/processed/."""
    path = PROCESSED_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable — exécuter build_all() d'abord."
        )
    return pd.read_parquet(path)


def summarize(df: pd.DataFrame, name: str, task: str) -> pd.DataFrame:
    """Petit contrôle qualité : taille, pi_s, biais brut, NA résiduels."""
    assert set(np.unique(df["S"])) <= {-1, 1}, "S doit être dans {-1,+1}"
    assert df.isna().sum().sum() == 0, "NA résiduels détectés"
    n = len(df)
    pi_pos = (df["S"] == 1).mean()
    rows = []
    for s in (1, -1):
        sub = df[df["S"] == s]
        if task == "classification":
            bias = sub["Y"].mean()  # P(Y=1 | S=s)
        else:
            bias = sub["Y"].mean()  # E[Y | S=s]
        rows.append({"S": s, "n": len(sub), "part": len(sub) / n,
                     "biais_brut": bias})
    summary = pd.DataFrame(rows)
    print(f"[{name}] n={n}, #features={df.shape[1] - 2}, "
          f"pi(S=+1)={pi_pos:.3f}, tâche={task}")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    build_all()

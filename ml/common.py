"""
Règles communes aux modèles des trois membres : mêmes variables, même séparation
entraînement/test, mêmes scores. Sans cela, on ne peut pas comparer les modèles.
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent
WANDB_PROJECT = "seds-paris-2024"
DATASET_NAME = "paris2024-clean"

CATEGORICAL = ["sport", "gender", "continent"]
NUMERIC = ["age", "delegation_size"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "won_medal"
SEED = 42


def load_athletes():
    return pd.read_csv(ROOT / "data" / "clean" / "athletes.csv")


def team_groups(df):
    """
    Un groupe = même pays, même sport, même sexe.
    Les joueuses d'une même équipe gagnent la même médaille : si une est dans
    l'entraînement et une autre dans le test, le modèle connaît déjà la réponse.
    """
    return df["country_code"] + "/" + df["sport"] + "/" + df["gender"]


def split(df):
    """80 % entraînement, 20 % test, sans séparer les membres d'un même groupe."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_index, test_index = next(folds.split(df, df[TARGET], team_groups(df)))
    return df.iloc[train_index], df.iloc[test_index]


def scores(y_true, probabilities, threshold):
    """Scores adaptés à une cible rare (18 % de médaillés)."""
    predictions = probabilities >= threshold
    return {
        "pr_auc": average_precision_score(y_true, probabilities),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "f1": f1_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions),
    }

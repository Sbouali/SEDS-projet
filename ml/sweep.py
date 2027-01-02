"""
Sweep W&B : essaie automatiquement plusieurs réglages du modèle HistGradientBoosting.

Lancer depuis le dossier du projet :  python -m ml.sweep
Chaque réglage est noté par validation croisée. Les données de test ne sont jamais
utilisées ici : sinon on choisirait le réglage qui a eu de la chance sur le test.
"""
import numpy as np
import wandb
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_sample_weight

from ml.common import (FEATURES, SEED, TARGET, WANDB_PROJECT, load_athletes, split,
                       team_groups)
from ml.train_hist_gradient import CONFIG, make_model

NUMBER_OF_TRIALS = 15

SWEEP = {
    "name": "hist-gradient-sweep",
    "method": "bayes",  # choisit le prochain essai en fonction des précédents
    "metric": {"name": "val/pr_auc", "goal": "maximize"},
    "parameters": {
        "learning_rate": {"distribution": "log_uniform_values", "min": 0.01, "max": 0.2},
        "max_iter": {"values": [25, 50, 100, 200, 300]},
        "max_depth": {"values": [2, 3, 4, 6]},
        "min_samples_leaf": {"values": [10, 20, 30, 50, 80]},
    },
}


def cross_validate(config):
    """Scores moyens et courbes d'erreur (une valeur par arbre ajouté) sur 5 découpages."""
    train_df, _ = split(load_athletes())
    X, y = train_df[FEATURES], train_df[TARGET]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    validation = np.zeros(len(train_df))
    losses = {"train": [], "val": []}

    for fit_index, val_index in folds.split(X, y, team_groups(train_df)):
        model = make_model(config).fit(X.iloc[fit_index], y.iloc[fit_index])
        for name, index in [("train", fit_index), ("val", val_index)]:
            inputs = model.named_steps["prepare"].transform(X.iloc[index])
            weights = compute_sample_weight("balanced", y.iloc[index])
            stages = list(model.named_steps["boosting"].staged_predict_proba(inputs))
            losses[name].append([log_loss(y.iloc[index], p, sample_weight=weights)
                                 for p in stages])
        validation[val_index] = stages[-1][:, 1]  # dernière étape = modèle complet

    results = {"val/pr_auc": average_precision_score(y, validation),
               "val/roc_auc": roc_auc_score(y, validation)}
    return results, np.mean(losses["train"], axis=0), np.mean(losses["val"], axis=0)


def trial():
    """Un essai du sweep : W&B choisit les réglages, on envoie les scores."""
    with wandb.init(job_type="sweep") as run:
        results, train_loss, val_loss = cross_validate(CONFIG | dict(run.config))
        run.define_metric("loss/*", step_metric="trees")
        for i in range(0, len(val_loss), 5):
            run.log({"trees": i + 1, "loss/train": train_loss[i], "loss/val": val_loss[i]})
        run.log(results)


def main():
    sweep_id = wandb.sweep(SWEEP, project=WANDB_PROJECT)
    wandb.agent(sweep_id, function=trial, count=NUMBER_OF_TRIALS, project=WANDB_PROJECT)


if __name__ == "__main__":
    main()

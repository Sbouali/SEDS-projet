"""
Modèle du membre A : Random Forest qui prédit si un athlète gagne une médaille.

Lancer depuis le dossier du projet :  python -m ml.train_random_forest
Il faut avoir lancé une fois python -m ml.upload_dataset avant.
"""
import joblib
import numpy as np
import wandb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml.common import (CATEGORICAL, DATASET_NAME, FEATURES, NUMERIC, ROOT, SEED, TARGET,
                       WANDB_PROJECT, load_athletes, scores, split, team_groups)

CONFIG = {
    "model": "RandomForest",
    "n_estimators": 300,
    "max_depth": 12,
    "min_samples_leaf": 5,
    "class_weight": "balanced",  # donne plus de poids aux médaillés, qui sont rares
}


def make_model(config):
    prepare = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("numbers", "passthrough", NUMERIC),
    ])
    forest = RandomForestClassifier(
        n_estimators=config["n_estimators"], max_depth=config["max_depth"],
        min_samples_leaf=config["min_samples_leaf"], class_weight=config["class_weight"],
        random_state=SEED, n_jobs=2)
    return Pipeline([("prepare", prepare), ("forest", forest)])


def best_threshold(y_true, probabilities):
    """Seuil qui donne le meilleur F1. Calculé sans jamais regarder le test."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[f1[:-1].argmax()])


def train(config):
    train_df, test_df = split(load_athletes())
    model = make_model(config)

    # Validation croisée : chaque athlète est prédit par un modèle qui ne l'a pas vu
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    validation = cross_val_predict(model, train_df[FEATURES], train_df[TARGET], cv=folds,
                                   groups=team_groups(train_df), method="predict_proba")[:, 1]
    threshold = best_threshold(train_df[TARGET], validation)

    model.fit(train_df[FEATURES], train_df[TARGET])
    probabilities = model.predict_proba(test_df[FEATURES])[:, 1]
    results = {f"val/{k}": v for k, v in scores(train_df[TARGET], validation, threshold).items()}
    results |= {f"test/{k}": v
                for k, v in scores(test_df[TARGET], probabilities, threshold).items()}
    results["threshold"] = threshold
    results["test/medal_rate"] = test_df[TARGET].mean()  # PR-AUC d'un modèle au hasard
    return model, results, test_df, probabilities


def main():
    with wandb.init(project=WANDB_PROJECT, job_type="train", name="random-forest",
                    config=CONFIG | {"features": FEATURES, "seed": SEED}) as run:
        if not run.offline:
            run.use_artifact(f"{DATASET_NAME}:latest")  # note quelle version des données a servi
        model, results, test_df, probabilities = train(CONFIG)
        run.log(results)

        both = np.column_stack([1 - probabilities, probabilities])
        predictions = (probabilities >= results["threshold"]).astype(int)
        names = ["No medal", "Medal"]
        run.log({
            "test/pr_curve": wandb.plot.pr_curve(test_df[TARGET].to_numpy(), both, labels=names),
            "test/confusion_matrix": wandb.plot.confusion_matrix(
                y_true=test_df[TARGET].tolist(), preds=predictions.tolist(), class_names=names),
        })

        path = ROOT / "models" / "random_forest.joblib"
        path.parent.mkdir(exist_ok=True)
        joblib.dump({"model": model, "threshold": results["threshold"],
                     "features": FEATURES}, path)
        artifact = wandb.Artifact("medal-random-forest", type="model", metadata=results)
        artifact.add_file(str(path))
        run.log_artifact(artifact)

    for name, value in results.items():
        print(f"{name:18} {value:.3f}")


if __name__ == "__main__":
    main()

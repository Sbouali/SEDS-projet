"""
Modèle du membre C : HistGradientBoosting qui prédit si un athlète gagne une médaille.

Lancer depuis le dossier du projet :  python -m ml.train_hist_gradient
Sans compte W&B :  taper d'abord  set WANDB_MODE=offline  (Mac/Linux : export)
"""
import joblib
import wandb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ml.common import (CATEGORICAL, DATASET_NAME, FEATURES, NUMERIC, ROOT, SEED, TARGET,
                       WANDB_PROJECT, load_athletes, scores, split, team_groups)
from ml.train_random_forest import best_threshold

# Réglages trouvés par le sweep W&B (python -m ml.sweep)
CONFIG = {
    "model": "HistGradientBoosting",
    "learning_rate": 0.011,  # petits pas : apprend lentement mais mieux
    "max_iter": 300,         # nombre d'arbres
    "max_depth": 2,
    "min_samples_leaf": 20,
    "class_weight": "balanced",  # les médaillés sont rares (18 %)
}


def make_model(config):
    # Les textes (sport, genre, continent) sont transformés en numéros
    prepare = ColumnTransformer([
        ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CATEGORICAL),
        ("numbers", "passthrough", NUMERIC),
    ])
    boosting = HistGradientBoostingClassifier(
        learning_rate=config["learning_rate"], max_iter=config["max_iter"],
        max_depth=config["max_depth"], min_samples_leaf=config["min_samples_leaf"],
        class_weight=config["class_weight"], early_stopping=False, random_state=SEED,
        categorical_features=list(range(len(CATEGORICAL))))
    return Pipeline([("prepare", prepare), ("boosting", boosting)])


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
    return model, results


def main():
    with wandb.init(project=WANDB_PROJECT, job_type="train", name="hist-gradient-boosting",
                    config=CONFIG | {"features": FEATURES, "seed": SEED}) as run:
        if not run.offline:
            run.use_artifact(f"{DATASET_NAME}:latest")  # note quelle version des données a servi
        model, results = train(CONFIG)
        run.log(results)

        path = ROOT / "models" / "hist_gradient.joblib"
        path.parent.mkdir(exist_ok=True)
        joblib.dump({"model": model, "threshold": results["threshold"],
                     "features": FEATURES}, path)
        artifact = wandb.Artifact("medal-hist-gradient", type="model", metadata=results)
        artifact.add_file(str(path))
        run.log_artifact(artifact)

    for name, value in results.items():
        print(f"{name:18} {value:.3f}")


if __name__ == "__main__":
    main()

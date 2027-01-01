
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

from ml.common import (
    ROOT, CATEGORICAL, NUMERIC, FEATURES, TARGET,
    load_athletes, split
)
from ml import train_hist_gradient


def main():
    df = load_athletes()
    train, test = split(df)

    X_train = train[FEATURES]
    X_test = test[FEATURES]
    y_train = train[TARGET]
    y_test = test[TARGET]

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=2
        )
    }

    results = []
    trained_models = {}

    # Modèle du membre C : il garde sa propre préparation des données
    models["HistGradientBoosting"] = train_hist_gradient.make_model(train_hist_gradient.CONFIG)

    for name, classifier in models.items():
        preprocessor = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numbers", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), NUMERIC)
        ])

        if name == "HistGradientBoosting":
            pipeline = classifier
        else:
            pipeline = Pipeline([
                ("prepare", preprocessor),
                ("model", classifier)
            ])

        pipeline.fit(X_train, y_train)

        probabilities = pipeline.predict_proba(X_test)[:, 1]
        predictions = probabilities >= 0.5

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1-score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
            "PR-AUC": average_precision_score(y_test, probabilities)
        })

        trained_models[name] = pipeline
        print(f"{name} trained successfully.")

    comparison = pd.DataFrame(results)

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    comparison.to_csv(models_dir / "model_comparison.csv", index=False)

    joblib.dump(
        trained_models,
        models_dir / "comparison_models.joblib"
    )

    print("\nModel comparison:")
    print(comparison.round(4).to_string(index=False))
    print("\nModels and comparison CSV saved successfully!")


if __name__ == "__main__":
    main()

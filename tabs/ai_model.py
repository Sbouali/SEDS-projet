
"""
AI Prediction tab: Olympic medal prediction and model comparison.
"""

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

from ml import monitoring
from ml.common import ROOT

MODEL_PATH = ROOT / "models" / "random_forest.joblib"
COMPARISON_MODELS_PATH = ROOT / "models" / "comparison_models.joblib"
COMPARISON_PATH = ROOT / "models" / "model_comparison.csv"


def build(data, filters):

    artifact = joblib.load(MODEL_PATH)
    rf_model = artifact["model"]
    rf_threshold = artifact["threshold"]
    features = artifact["features"]

    trained_models = joblib.load(COMPARISON_MODELS_PATH)
    athletes = data["athletes"]

    sports = sorted(athletes["sport"].dropna().astype(str).unique())
    genders = sorted(athletes["gender"].dropna().astype(str).unique())
    continents = sorted(athletes["continent"].dropna().astype(str).unique())

    gr.Markdown("## Model Comparison")

    comparison = pd.read_csv(COMPARISON_PATH)

    gr.Dataframe(
        value=comparison.round(4),
        label="Model Performance",
        interactive=False
    )

    gr.Markdown("## Olympic Medal Prediction")

    # MODEL SELECTION - displayed above all prediction inputs
    gr.Markdown("### Choose Your AI Model")

    selected_model = gr.Dropdown(
        choices=[
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "HistGradientBoosting"
        ],
        value="Random Forest",
        label="SELECT MODEL",
        interactive=True
    )

    with gr.Row():

        with gr.Column():

            sport = gr.Dropdown(
                choices=sports,
                value=sports[0],
                label="Sport"
            )

            gender = gr.Dropdown(
                choices=genders,
                value=genders[0],
                label="Gender"
            )

            continent = gr.Dropdown(
                choices=continents,
                value=continents[0],
                label="Continent"
            )

            age = gr.Number(
                value=25,
                label="Age"
            )

            delegation_size = gr.Number(
                value=athletes["delegation_size"].median(),
                label="Delegation Size"
            )

            predict_button = gr.Button(
                "Predict Medal Probability"
            )

        with gr.Column():

            prediction_output = gr.Markdown()
            explanation_output = gr.Markdown()

            shap_plot = gr.Plot(
                label="SHAP Feature Importance"
            )

    def predict(
        model_name,
        sport_value,
        gender_value,
        continent_value,
        age_value,
        delegation_value
    ):

        if not all([
            model_name,
            sport_value,
            gender_value,
            continent_value
        ]):
            return "Complete all fields.", "", None

        if age_value is None or delegation_value is None:
            return "Enter age and delegation size.", "", None

        if age_value <= 0 or delegation_value < 0:
            return "Enter valid numerical values.", "", None

        input_data = pd.DataFrame([{
            "sport": sport_value,
            "gender": gender_value,
            "continent": continent_value,
            "age": age_value,
            "delegation_size": delegation_value
        }])[features]

        if model_name == "Random Forest":
            model = rf_model
            threshold = rf_threshold
        else:
            model = trained_models[model_name]
            threshold = 0.5

        probability = model.predict_proba(input_data)[0, 1]
        prediction = probability >= threshold

        result = (
            "### Medal prediction: YES 🥇"
            if prediction
            else "### Medal prediction: NO"
        )

        result += (
            f"\n\n**Selected model:** {model_name}"
            f"\n\n**Medal probability:** {probability:.2%}"
            f"\n\n**Decision threshold:** {threshold:.2%}"
        )

        if model_name != "Random Forest":
            return (
                result,
                "SHAP explanation is currently available "
                "for Random Forest only.",
                None
            )

        try:
            preprocessor = model.named_steps["prepare"]
            forest = model.named_steps["forest"]

            transformed = preprocessor.transform(input_data)

            if hasattr(transformed, "toarray"):
                transformed = transformed.toarray()

            explainer = shap.TreeExplainer(forest)
            shap_values = explainer.shap_values(transformed)

            if isinstance(shap_values, list):
                values = np.asarray(shap_values[1])[0]
            else:
                values = np.asarray(shap_values)
                values = (
                    values[0, :, 1]
                    if values.ndim == 3
                    else values[0]
                )

            feature_names = preprocessor.get_feature_names_out()
            top_indices = np.argsort(np.abs(values))[::-1][:8]

            explanation = "### SHAP Explanation\n\n"

            for index in top_indices:
                direction = (
                    "increases"
                    if values[index] > 0
                    else "decreases"
                )

                explanation += (
                    f"- **{feature_names[index]}**: "
                    f"{values[index]:.4f} "
                    f"({direction} prediction)\n"
                )

            fig, ax = plt.subplots(figsize=(9, 5))

            indices = top_indices[::-1]

            ax.barh(
                [feature_names[i] for i in indices],
                [values[i] for i in indices]
            )

            ax.set_title("SHAP Feature Contributions")
            ax.set_xlabel("SHAP value")

            fig.tight_layout()

        except Exception as error:
            explanation = f"SHAP unavailable: {error}"
            fig = None

        return result, explanation, fig

    # Prédiction + enregistrement dans W&B + boutons d'avis
    monitoring.attach(
        predict,
        predict_button,
        inputs=[selected_model, sport, gender, continent, age, delegation_size],
        outputs=[prediction_output, explanation_output, shap_plot]
    )

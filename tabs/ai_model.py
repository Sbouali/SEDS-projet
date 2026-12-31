
"""
AI Prediction tab: Olympic medal prediction with Random Forest and SHAP.
"""

from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import shap

from ml.common import ROOT, FEATURES


MODEL_PATH = ROOT / "models" / "random_forest.joblib"


def build(data, filters):
    # Load the trained model, threshold and feature names
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    threshold = artifact["threshold"]
    features = artifact["features"]

    athletes = data["athletes"]

    # Available choices from the dataset
    sports = sorted(athletes["sport"].dropna().astype(str).unique())
    genders = sorted(athletes["gender"].dropna().astype(str).unique())
    continents = sorted(athletes["continent"].dropna().astype(str).unique())

    gr.Markdown("## Olympic Medal Prediction")
    gr.Markdown(
        "Enter athlete information to estimate the probability "
        "of winning a medal at the Paris 2024 Olympic Games."
    )

    with gr.Row():
        with gr.Column():
            sport = gr.Dropdown(
                choices=sports,
                value=sports[0] if sports else None,
                label="Sport"
            )

            gender = gr.Dropdown(
                choices=genders,
                value=genders[0] if genders else None,
                label="Gender"
            )

            continent = gr.Dropdown(
                choices=continents,
                value=continents[0] if continents else None,
                label="Continent"
            )

            age = gr.Number(
                value=25,
                label="Age",
                precision=0
            )

            delegation_size = gr.Number(
                value=athletes["delegation_size"].median(),
                label="Delegation Size",
                precision=0
            )

            predict_button = gr.Button("Predict Medal Probability")

        with gr.Column():
            prediction_output = gr.Markdown()
            explanation_output = gr.Markdown()

    def predict(sport_value, gender_value, continent_value,
                age_value, delegation_value):

        if not all([sport_value, gender_value, continent_value]):
            return "Please complete all categorical fields.", ""

        if age_value is None or delegation_value is None:
            return "Please enter age and delegation size.", ""

        if age_value <= 0 or delegation_value < 0:
            return "Please enter valid numerical values.", ""

        # Create input using exactly the training features
        input_data = pd.DataFrame([{
            "sport": sport_value,
            "gender": gender_value,
            "continent": continent_value,
            "age": age_value,
            "delegation_size": delegation_value
        }])[features]

        # Prediction
        probability = model.predict_proba(input_data)[0, 1]
        prediction = probability >= threshold

        result = (
            "### Medal prediction: YES 🥇"
            if prediction
            else "### Medal prediction: NO"
        )

        result += (
            f"\n\n**Medal probability:** {probability:.2%}"
            f"\n\n**Decision threshold:** {threshold:.2%}"
        )

        # SHAP explanation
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

                if values.ndim == 3:
                    values = values[0, :, 1]
                else:
                    values = values[0]

            feature_names = preprocessor.get_feature_names_out()

            top_indices = np.argsort(np.abs(values))[::-1][:8]

            explanation = "### SHAP Explanation\n"
            explanation += (
                "These features contributed most to this prediction:\n\n"
            )

            for index in top_indices:
                direction = (
                    "increases the prediction"
                    if values[index] > 0
                    else "decreases the prediction"
                )

                explanation += (
                    f"- **{feature_names[index]}**: "
                    f"{values[index]:.4f} "
                    f"({direction})\n"
                )

        except Exception as error:
            explanation = (
                "### SHAP Explanation\n"
                f"Explanation unavailable: {error}"
            )

        return result, explanation

    predict_button.click(
        fn=predict,
        inputs=[
            sport,
            gender,
            continent,
            age,
            delegation_size
        ],
        outputs=[
            prediction_output,
            explanation_output
        ]
    )

"""
Suivi des prédictions de l'application dans W&B : entrées, probabilité,
temps de réponse et avis de l'utilisateur.

Si W&B n'est pas disponible, l'application continue de marcher sans rien enregistrer.
"""
import re
import threading
import time

import gradio as gr
import wandb

from ml.common import WANDB_PROJECT

NAMES = ["model", "sport", "gender", "continent", "age", "delegation_size"]
_run = None
_lock = threading.Lock()


def log(values):
    """Envoie une ligne dans W&B. La run est créée au premier enregistrement."""
    global _run
    try:
        with _lock:
            if _run is None:
                _run = wandb.init(project=WANDB_PROJECT, job_type="inference",
                                  name="app-inference")
            _run.log(values)
        return True
    except Exception as error:  # un problème W&B ne doit jamais bloquer la prédiction
        print(f"W&B logging failed: {error}")
        return False


def attach(predict, button, inputs, outputs):
    """Relie le bouton Predict à la prédiction enregistrée et ajoute les boutons d'avis."""
    last = gr.State(None)  # dernière prédiction de cet utilisateur
    with gr.Row():
        good = gr.Button("👍 Useful")
        bad = gr.Button("👎 Not useful")

    def predict_and_log(*values):
        start = time.perf_counter()
        result, explanation, figure = predict(*values)
        latency = time.perf_counter() - start

        # Pas de probabilité dans le texte = saisie incomplète : rien à enregistrer
        found = re.search(r"Medal probability:\*\* ([\d.]+)%", result)
        if not found:
            return result, explanation, figure, None

        record = dict(zip(NAMES, values))
        record["probability"] = float(found.group(1)) / 100
        log(record | {"latency_seconds": latency})
        return result, explanation, figure, record

    def send_feedback(record, useful):
        if record is None:
            gr.Warning("Make a prediction first.")
            return None
        if log({f"feedback/{name}": value for name, value in record.items()}
               | {"feedback/useful": useful}):
            gr.Info("Thank you for your feedback!")
        return None  # un seul avis par prédiction

    button.click(predict_and_log, inputs=inputs, outputs=outputs + [last])
    good.click(lambda record: send_feedback(record, 1), inputs=last, outputs=last)
    bad.click(lambda record: send_feedback(record, 0), inputs=last, outputs=last)

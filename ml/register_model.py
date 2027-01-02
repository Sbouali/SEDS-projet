"""
Met le meilleur modèle du projet dans le Model Registry de W&B.

Lancer depuis le dossier du projet :  python -m ml.register_model
Le choix se fait avec val/pr_auc (validation croisée), pas avec le score de test.
"""
import wandb

from ml.common import WANDB_PROJECT

MODELS = ["medal-random-forest", "medal-hist-gradient"]
REGISTRY = "wandb-registry-model/medal-prediction"


def main():
    with wandb.init(project=WANDB_PROJECT, job_type="register", name="register-model") as run:
        candidates = [run.use_artifact(f"{name}:latest") for name in MODELS]
        for artifact in candidates:
            print(f"{artifact.name:28} val/pr_auc = {artifact.metadata['val/pr_auc']:.3f}")

        best = max(candidates, key=lambda artifact: artifact.metadata["val/pr_auc"])
        run.link_artifact(best, REGISTRY, aliases=["production"])
        run.summary["registered_model"] = best.name
        print(f"Modèle choisi : {best.name}")


if __name__ == "__main__":
    main()

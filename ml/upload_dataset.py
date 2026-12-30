"""
Envoie les données propres dans W&B sous forme d'artifact versionné (v0, v1, ...).

Lancer depuis le dossier du projet :  python -m ml.upload_dataset
"""
import wandb

from ml.common import DATASET_NAME, ROOT, WANDB_PROJECT


def main():
    clean = ROOT / "data" / "clean"
    rows = {path.stem: sum(1 for _ in path.open(encoding="utf-8")) - 1
            for path in sorted(clean.glob("*.csv"))}
    with wandb.init(project=WANDB_PROJECT, job_type="upload-dataset", name="upload-dataset") as run:
        artifact = wandb.Artifact(
            DATASET_NAME, type="dataset",
            description="Données propres des JO de Paris 2024 (sortie de clean_data.py)",
            metadata={"rows": rows,
                      "source": "kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games"})
        artifact.add_dir(str(clean))
        artifact.add_file(str(ROOT / "clean_data.py"))  # pour savoir comment elles ont été créées
        run.log_artifact(artifact)


if __name__ == "__main__":
    main()

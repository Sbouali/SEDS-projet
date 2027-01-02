# Paris 2024 Olympics: Analytics & Medal Prediction

Team project (SEDS 2026). A Gradio web application that explores the Paris 2024 Olympic Games
and predicts whether an athlete wins a medal, with experiments tracked in Weights & Biases.

- **Live app:** temporary public Gradio link, created with `python app.py --share`
- **W&B project:** https://wandb.ai/s-bouali-cole-sup-rieure-en-informatique-sidi-bel-abbes/seds-paris-2024
- **Video demo:** TODO

## Run the app

```
pip install -r requirements.txt
python app.py
```

The app opens at http://127.0.0.1:7861. The clean data and the trained models are in the repository.
Each prediction is logged to W&B if you are logged in (`wandb login`).

## Application

Global filters (country, sport, medal type) update the analysis tabs.

| Tab | Content | Status |
|---|---|---|
| Overview | KPIs, medal donut, top 10 standings | Done |
| Global Analysis | World map, medal hierarchy, side-by-side comparisons | Done |
| Athletes | Profile cards, age and gender distributions | Done |
| Schedule & Venues | Event timeline, venue map | Done |
| AI Prediction | Medal probability with 4 models, SHAP explanation (Random Forest), user feedback | Done |

## Team

Each member worked on both the Gradio application and the machine learning / W&B part.

| Member | Gradio application | Machine learning and W&B |
|---|---|---|
| Sbouali | Global filters, Overview, Global Analysis | Data cleaning, dataset versioning, Random Forest, sweep, Model Registry |
| Nour | AI Prediction tab with SHAP explanation | Logistic Regression and Decision Tree, model comparison |
| yassamin49 | Athletes, Schedule & Venues | HistGradientBoosting, logging of predictions, latency and feedback |

## Project structure

```
app.py                     global filters and list of tabs
data_utils.py              load_data, apply_filters, medal_table (shared by all tabs)
clean_data.py              builds data/clean from the raw Kaggle files
tabs/                      one file per tab, each with build(data, filters)
ml/common.py               shared features, train/test split and scores
ml/upload_dataset.py       versions the clean data in W&B
ml/train_random_forest.py  Random Forest model
ml/train_hist_gradient.py  HistGradientBoosting model
ml/compare_models.py       trains and compares the 4 models used by the app
ml/sweep.py                W&B hyperparameter sweep
ml/register_model.py       puts the best model in the W&B Model Registry
ml/monitoring.py           logs the app predictions, latency and feedback to W&B
```

## Data

Source: [Paris 2024 Olympic Summer Games (Kaggle)](https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games).
To rebuild the clean files, unzip the dataset into `data/` and run `python clean_data.py`.

Main cleaning choices:

- **Height and weight:** `0` means unknown, so it becomes empty (54% of heights, 97% of weights).
  Heights are not filled with an average because they are missing for entire sports.
- **Medal counts** come from `medals.csv`, where a team counts once. `medals_total.csv` is not
  used because it misses one bronze medal for Indonesia.
- **Removed:** 3 withdrawn athletes, 47 rows flagged as non-medallists, 70 cancelled sessions
  and 2 ceremonies.
- **Added by hand:** continents (Olympic associations) and venue coordinates (approximate).

## Machine learning

Goal: predict `won_medal` (18% of athletes) from sport, gender, continent, age and delegation size.
The medal columns are never given to the model, because they contain the answer.

**Train/test split.** Teammates win the same medal. With a random split they end up on both sides
and the score looks far too good (PR-AUC 0.56). We keep each country/sport/gender group on one
side only, which gives an honest score.

**Sweep.** `ml/sweep.py` tried 15 settings of HistGradientBoosting with W&B. The best ones are
small trees (depth 2) and a low learning rate; deeper trees overfit.

| Model | PR-AUC (validation) | PR-AUC (test) | ROC-AUC (test) |
|---|---|---|---|
| Random guess | 0.18 | 0.18 | 0.50 |
| Logistic Regression | - | 0.270 | 0.656 |
| Decision Tree | - | 0.315 | 0.629 |
| Random Forest | 0.236 | 0.343 | 0.678 |
| HistGradientBoosting, before the sweep | 0.249 | 0.376 | 0.642 |
| **HistGradientBoosting, after the sweep** | **0.262** | 0.318 | 0.650 |

We choose the model with the validation score, never with the test score, so the tuned
HistGradientBoosting is in the W&B Model Registry (`medal-prediction`, alias `production`).
Its test PR-AUC is lower than that of the Random Forest and of its own version before the sweep: the differences between models are small
and depend on the split, so no model is clearly better. All of them beat a random guess,
but predictions remain modest.

To reproduce (the order matters):

```
wandb login
python -m ml.upload_dataset
python -m ml.train_random_forest
python -m ml.sweep
python -m ml.train_hist_gradient
python -m ml.compare_models
python -m ml.register_model
```

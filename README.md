# Paris 2024 Olympics: Analytics & Medal Prediction

Team project (SEDS 2026). A Gradio web application that explores the Paris 2024 Olympic Games
and predicts whether an athlete wins a medal, with experiments tracked in Weights & Biases.

- **Live app:** TODO (Hugging Face Spaces link)
- **W&B project:** TODO (public link)
- **Video demo:** TODO

## Run the app

```
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860. The clean data is already in `data/clean`.

## Application

Global filters (country, sport, medal type) update the analysis tabs.

| Tab | Content | Status |
|---|---|---|
| Overview | KPIs, medal donut, top 10 standings | Done |
| Global Analysis | World map, medal hierarchy, side-by-side comparisons | Done |
| Athletes | Profile cards, age and gender distributions | TODO |
| Schedule & Venues | Event timeline, venue map | TODO |
| AI Prediction | Medal probability with explanation | TODO |

## Project structure

```
app.py                     global filters and list of tabs
data_utils.py              load_data, apply_filters, medal_table (shared by all tabs)
clean_data.py              builds data/clean from the raw Kaggle files
tabs/                      one file per tab, each with build(data, filters)
ml/common.py               shared features, train/test split and scores
ml/upload_dataset.py       versions the clean data in W&B
ml/train_random_forest.py  Random Forest model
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

| Model | PR-AUC (test) | ROC-AUC (test) | F1 (test) |
|---|---|---|---|
| Random guess | 0.18 | 0.50 | - |
| Random Forest | 0.34 | 0.68 | 0.40 |

```
wandb login
python -m ml.upload_dataset
python -m ml.train_random_forest
```

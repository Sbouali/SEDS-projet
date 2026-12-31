"""
Application Gradio : JO de Paris 2024.

Lancer :  python app.py   puis ouvrir http://127.0.0.1:7860

Pour ajouter un onglet :
  1. créer tabs/mon_onglet.py avec une fonction build(data, filters)
     (prendre tabs/overview.py comme modèle) ;
  2. l'importer ici et l'ajouter dans la liste TABS.
"""
import gradio as gr

from data_utils import MEDALS, load_data
from tabs import global_analysis, overview, ai_model
TABS = [
    ("Overview", overview.build),
    ("Global Analysis", global_analysis.build),
    ("AI Prediction", ai_model.build),
    # ("Athletes", athletes.build),                 <- membre C
    # ("Schedule & Venues", schedule.build),        <- membre C
    # ("AI Prediction", ai_model.build),            <- membre B
]

CSS = """
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px;}
.kpi {border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 14px;
      background: var(--background-fill-primary);}
.kpi-value {font-size: 28px; font-weight: 600; color: var(--body-text-color);}
.kpi-label {font-size: 14px; color: var(--body-text-color-subdued);}
"""

# Toujours le thème clair, pour aller avec les graphiques sur fond blanc
LIGHT_MODE = "() => document.body.classList.remove('dark')"

data = load_data()
country_names = sorted(data["athletes"]["country"].unique())
special = {"AIN": "AIN (neutral athletes)", "EOR": "EOR (refugee team)"}
country_choices = [(special.get(name, name), name) for name in country_names]
sport_choices = sorted(data["events"]["sport"].unique())

with gr.Blocks(title="Paris 2024 Olympics") as demo:
    gr.Markdown("# Paris 2024 Olympic Games")

    # Filtres globaux, communs à tous les onglets. Un filtre vide = tout garder.
    with gr.Row():
        countries = gr.Dropdown(country_choices, multiselect=True, label="Country (NOC)",
                                info="Empty = all countries")
        sports = gr.Dropdown(sport_choices, multiselect=True, label="Sport",
                             info="Empty = all sports")
        medals = gr.CheckboxGroup(MEDALS, label="Medal type", info="Empty = all medals")
    filters = [countries, sports, medals]
    gr.Button("Reset filters", size="sm").click(
        lambda: ([], [], []), outputs=filters, show_progress="hidden")

    for name, build in TABS:
        with gr.Tab(name):
            build(data, filters)

if __name__ == "__main__":
    demo.launch(css=CSS, js=LIGHT_MODE)

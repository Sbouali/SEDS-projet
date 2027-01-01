
"""
Paris 2024 Olympics Dashboard.
"""

import sys

import gradio as gr

from data_utils import MEDALS, load_data
from tabs import ai_model, athletes, global_analysis, overview, schedule

TABS = [
    ("Overview", overview.build),
    ("Global Analysis", global_analysis.build),
    ("Athletes", athletes.build),
    ("Schedule & Venues", schedule.build),
    ("AI Prediction", ai_model.build),
]

CSS = """
.kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px;}
.kpi {border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 14px;
      background: var(--background-fill-primary);}
.kpi-value {font-size: 28px; font-weight: 600; color: var(--body-text-color);}
.kpi-label {font-size: 14px; color: var(--body-text-color-subdued);}
"""

LIGHT_MODE = "() => document.body.classList.remove('dark')"

data = load_data()
country_names = sorted(data["athletes"]["country"].unique())

special = {
    "AIN": "AIN (neutral athletes)",
    "EOR": "EOR (refugee team)"
}

country_choices = [
    (special.get(name, name), name)
    for name in country_names
]

sport_choices = sorted(data["events"]["sport"].unique())

with gr.Blocks(title="Paris 2024 Olympics") as demo:
    gr.Markdown("# Paris 2024 Olympic Games")

    with gr.Row():
        countries = gr.Dropdown(
            country_choices,
            multiselect=True,
            label="Country (NOC)",
            info="Empty = all countries"
        )

        sports = gr.Dropdown(
            sport_choices,
            multiselect=True,
            label="Sport",
            info="Empty = all sports"
        )

        medals = gr.CheckboxGroup(
            MEDALS,
            label="Medal type",
            info="Empty = all medals"
        )

    filters = [countries, sports, medals]

    gr.Button("Reset filters", size="sm").click(
        lambda: ([], [], []),
        outputs=filters,
        show_progress="hidden"
    )

    for name, build in TABS:
        with gr.Tab(name):
            build(data, filters)


if __name__ == "__main__":
    demo.launch(
        css=CSS,
        js=LIGHT_MODE,
        server_port=7861,
        inbrowser=True,
        # "python app.py --share" crée un lien public temporaire
        share="--share" in sys.argv,
    )

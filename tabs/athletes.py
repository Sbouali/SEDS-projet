"""
Onglet 3 : fiche d'un athlète, âges et répartition hommes/femmes.

build(data, filters) crée les composants de l'onglet et les relie aux filtres globaux.
"""
from html import escape

import gradio as gr
import pandas as pd
import plotly.express as px

from data_utils import apply_filters
from tabs.overview import style

GENDER_COLORS = {"Male": "#257DE0", "Female": "#F47230"}
MAX_RESULTS = 50

# Le dataset n'a pas de photo : une silhouette dessinée sert d'image par défaut
AVATAR = ('<svg width="110" height="110" viewBox="0 0 110 110">'
          '<circle cx="55" cy="55" r="55" fill="#E4E4E4"/>'
          '<circle cx="55" cy="42" r="20" fill="#9A9A9A"/>'
          '<path d="M18 96 Q55 52 92 96 Q55 122 18 96Z" fill="#9A9A9A"/></svg>')


def text(value, unit=""):
    """Texte à afficher ; "Unknown" si la valeur est vide."""
    if pd.isna(value):
        return "Unknown"
    if unit:
        return f"{value:.0f} {unit}"
    # coach contient parfois "<br>" et events des "|" : on les remplace
    return escape(str(value).replace("<br>", " / ").replace("|", ", "))


def search(athletes, words):
    """Liste (texte affiché, code) des athlètes dont le nom contient tous les mots."""
    for word in (words or "").split():
        athletes = athletes[athletes["name"].str.contains(word, case=False, regex=False)]
    # Le code sert de valeur, car certains noms sont en double
    return [(f"{a.name_} ({a.country_code}, {a.sport})", a.code)
            for a in athletes.rename(columns={"name": "name_"}).head(MAX_RESULTS).itertuples()]


def card(athletes, code):
    """Fiche de l'athlète choisi."""
    if code is None:
        return "<p>No athlete selected.</p>"
    a = athletes[athletes["code"] == code].iloc[0]
    rows = {
        "Country (NOC)": f"{text(a['country'])} ({a['country_code']})",
        "Gender": a["gender"],
        "Age": text(a["age"]),
        "Height": text(a["height"], "cm"),
        "Weight": text(a["weight"], "kg"),
        "Coach": text(a["coach"]),
        "Disciplines": text(a["sports"]),
        "Events": text(a["events"]),
        "Medals": f"Gold {a['gold']}, Silver {a['silver']}, Bronze {a['bronze']}",
    }
    lines = "".join(f"<div><b>{label}:</b> {value}</div>" for label, value in rows.items())
    return (f'<div class="kpi" style="display:flex; gap:20px; flex-wrap:wrap">{AVATAR}'
            f'<div><h3>{text(a["name"])}</h3>{lines}</div></div>')


def age_violin(athletes):
    """Distribution des âges, par genre."""
    fig = px.violin(athletes, x="gender", y="age", color="gender", box=True,
                    color_discrete_map=GENDER_COLORS)
    style(fig, "Age distribution by gender")
    fig.update_layout(showlegend=False)
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Age", gridcolor="#E8E8E8")
    return fig


def gender_donut(athletes):
    """Part des hommes et des femmes (cliquer sur la légende pour masquer un genre)."""
    fig = px.pie(athletes, names="gender", color="gender", hole=0.6,
                 color_discrete_map=GENDER_COLORS)
    fig.update_traces(textinfo="percent+value")
    style(fig, "Gender distribution")
    return fig


def build(data, filters):
    """Crée l'onglet. filters = [pays, sports, médailles] (les menus de app.py)."""
    with gr.Row():
        words = gr.Textbox(label="Search by name", placeholder="Type a name, e.g. Marchand")
        choice = gr.Dropdown([], value=None, label=f"Athlete (first {MAX_RESULTS} matches)",
                             interactive=True)
    profile = gr.HTML()
    with gr.Row():
        ages = gr.Plot(show_label=False, min_width=380)
        genders = gr.Plot(show_label=False, min_width=380)

    def update_list(countries, sports, medals, typed):
        athletes = apply_filters(data["athletes"], countries, sports, medals)
        found = search(athletes, typed)
        first = found[0][1] if found else None
        return gr.Dropdown(choices=found, value=first), card(data["athletes"], first)

    def update_charts(countries, sports, medals):
        athletes = apply_filters(data["athletes"], countries, sports, medals)
        return age_violin(athletes), gender_donut(athletes)

    gr.on(fn=update_list, inputs=filters + [words], outputs=[choice, profile],
          show_progress="hidden")
    gr.on(fn=update_charts, inputs=filters, outputs=[ages, genders], show_progress="hidden")
    # "input" : seulement quand l'utilisateur choisit lui-même dans le menu
    choice.input(lambda code: card(data["athletes"], code), inputs=choice, outputs=profile,
                 show_progress="hidden")

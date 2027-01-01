"""
Onglet 4 : calendrier (Gantt) et carte des sites.

build(data, filters) crée les composants de l'onglet et les relie aux filtres globaux.
"""
import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from data_utils import apply_filters

LABELS = {True: "Medal event", False: "Other session"}
COLORS = {"Medal event": "#E0A800", "Other session": "#338CED"}


def empty_figure(title):
    """Graphique vide avec un message, quand il n'y a rien à montrer."""
    fig = go.Figure()
    fig.update_layout(title=title, height=300, paper_bgcolor="white", plot_bgcolor="white",
                      font_color="#222222")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text="No sessions for this selection. Try another day.", showarrow=False)
    return fig


def timeline(sessions):
    """Diagramme de Gantt : une ligne par sport, une barre par session."""
    title = "Event schedule (Paris time)"
    if sessions.empty:
        return empty_figure(title)

    table = sessions.copy()
    table["type"] = table["is_medal_event"].map(LABELS)
    # Une session très courte serait invisible : on lui donne au moins 10 minutes à l'écran
    table["shown_end"] = table["end"].where(
        table["end"] - table["start"] >= pd.Timedelta(minutes=10),
        table["start"] + pd.Timedelta(minutes=10))
    table["from"] = table["start"].dt.strftime("%H:%M")
    table["to"] = table["end"].dt.strftime("%H:%M")

    fig = px.timeline(
        table, x_start="start", x_end="shown_end", y="sport", color="type",
        color_discrete_map=COLORS, hover_name="event",
        hover_data={"phase": True, "venue": True, "from": True, "to": True,
                    "start": False, "shown_end": False, "sport": False, "type": False})
    # La hauteur dépend du nombre de sports, pour que les noms restent lisibles
    fig.update_layout(title=title, height=max(350, 26 * table["sport"].nunique() + 150),
                      paper_bgcolor="white", plot_bgcolor="white", font_color="#222222",
                      legend=dict(orientation="h", y=1.02, x=0, title=None))
    fig.update_yaxes(title=None, categoryorder="category descending")  # A en haut
    fig.update_xaxes(title="Time", tickformat="%H:%M", gridcolor="#E8E8E8")
    return fig


def venue_map(sessions, venues):
    """Carte des sites utilisés par les sessions choisies."""
    title = "Venues used on this day"
    if sessions.empty:
        return empty_figure(title)

    counts = sessions.groupby("venue_code").size().rename("sessions").reset_index()
    table = venues.merge(counts, on="venue_code")

    fig = px.scatter_map(
        table, lat="lat", lon="lon", size="sessions", size_max=25, hover_name="venue",
        hover_data={"city": True, "sessions": True, "lat": False, "lon": False},
        center={"lat": 48.8566, "lon": 2.3522}, zoom=9, map_style="open-street-map")
    fig.update_layout(title=title, height=550, paper_bgcolor="white", font_color="#222222",
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


def build(data, filters):
    """Crée l'onglet. filters = [pays, sports, médailles] (les menus de app.py)."""
    days = sorted(data["schedule"]["day"].unique())
    choices = [(f"{pd.Timestamp(d):%a %d %b}", f"{pd.Timestamp(d):%Y-%m-%d}") for d in days]
    day = gr.Dropdown(choices, value="2024-07-27", label="Day")
    gantt = gr.Plot(show_label=False)
    gr.Markdown("Scroll or zoom out on the map to see the venues outside Paris. "
                "Venue positions are approximate.")
    map_plot = gr.Plot(show_label=False)

    def update(countries, sports, medals, chosen_day):
        # Le calendrier n'a ni pays ni médaille : seul le filtre sport agit
        sessions = apply_filters(data["schedule"], countries, sports, medals)
        sessions = sessions[sessions["day"] == pd.Timestamp(chosen_day)]
        return timeline(sessions), venue_map(sessions, data["venues"])

    gr.on(fn=update, inputs=filters + [day], outputs=[gantt, map_plot], show_progress="hidden")

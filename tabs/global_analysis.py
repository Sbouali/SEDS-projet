"""
Onglet 2 : analyse mondiale (carte, hiérarchie des médailles, comparaisons).

build(data, filters) crée les composants de l'onglet et les relie aux filtres globaux.
"""
import gradio as gr
import numpy as np
import plotly.graph_objects as go

from data_utils import MEDALS, apply_filters, medal_table
from tabs.overview import COLORS, empty_figure, style

# Une couleur fixe par continent : elle ne change pas quand on filtre
CONTINENT_COLORS = {
    "Europe": "#257DE0", "Asia": "#F47230", "Americas": "#00B894",
    "Oceania": "#F2A600", "Africa": "#EE7FAC", "Independent": "#8A8A85",
}
BLUES = ["#84B9F3", "#338CED", "#1B64BE", "#0E3D7E"]  # clair = peu, foncé = beaucoup
MAX_COUNTRIES = 8


def world_map(won):
    """Carte du monde : plus un pays est foncé, plus il a de médailles."""
    title = "Medals by country"
    table = medal_table(won)
    iso = won.drop_duplicates("country_code").set_index("country_code")["iso3"]
    table["iso3"] = table["country_code"].map(iso)
    table = table.dropna(subset=["iso3"])  # les athlètes neutres ne sont pas sur la carte
    if table.empty:
        return empty_figure(title)

    # Échelle logarithmique : sinon les États-Unis écrasent tous les autres pays
    highest = table["Total"].max()
    ticks = [t for t in [1, 2, 5, 10, 20, 50, 100] if t <= highest]
    fig = go.Figure(go.Choropleth(
        locations=table["iso3"], z=np.log10(table["Total"]), text=table["country"],
        customdata=table[MEDALS + ["Total"]], colorscale=BLUES,
        zmin=0, zmax=max(np.log10(highest), 0.3), marker_line_color="white",
        colorbar=dict(title="Medals", tickvals=np.log10(ticks), ticktext=ticks, thickness=14),
        hovertemplate="<b>%{text}</b><br>Total: %{customdata[3]}<br>Gold: %{customdata[0]}"
                      "<br>Silver: %{customdata[1]}<br>Bronze: %{customdata[2]}<extra></extra>"))
    style(fig, title)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=60, b=10))
    fig.update_geos(projection_type="natural earth", showframe=False, showcoastlines=False,
                    landcolor="#ECECEA", showcountries=True, countrycolor="white",
                    lataxis_range=[-58, 85])
    return fig


def medal_hierarchy(won):
    """Treemap Continent -> Pays -> Sport. La surface représente le nombre de médailles."""
    title = "Medal hierarchy: continent, country, sport (click to zoom in)"
    if won.empty:
        return empty_figure(title)

    ids, labels, parents, values, colors = ["World"], ["World"], [""], [len(won)], ["#FFFFFF"]
    levels = ["continent", "country", "sport"]
    for depth in range(1, 4):
        for keys, count in won.groupby(levels[:depth]).size().items():
            keys = keys if isinstance(keys, tuple) else (keys,)
            ids.append("/".join(("World",) + keys))
            labels.append(keys[-1])
            parents.append("/".join(("World",) + keys[:-1]))
            values.append(count)
            colors.append(CONTINENT_COLORS[keys[0]])

    # Avec peu de pays, il y a la place de montrer directement les sports
    depth_shown = 4 if won["country"].nunique() <= 5 else 3
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total",
        maxdepth=depth_shown, marker=dict(colors=colors, line=dict(color="white", width=2)),
        texttemplate="%{label}<br>%{value}", tiling_pad=2,
        hovertemplate="<b>%{label}</b><br>%{value} medals<extra></extra>"))
    style(fig, title)
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=60, b=10))
    return fig


def grouped_bars(table, column, title):
    """Barres côte à côte : or, argent et bronze pour chaque pays ou continent."""
    if table.empty:
        return empty_figure(title)
    fig = go.Figure()
    for medal in MEDALS:
        if table[medal].sum() == 0:
            continue
        fig.add_bar(name=medal, x=table[column], y=table[medal], marker_color=COLORS[medal],
                    text=table[medal], textposition="outside", cliponaxis=False,
                    hovertemplate="%{x}: %{y} " + medal.lower() + "<extra></extra>")
    style(fig, title)
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, showlegend=True)
    highest = table[MEDALS].max().max()
    fig.update_yaxes(title="Medals", gridcolor="#E8E8E8", tickformat="d",
                     range=[0, highest * 1.12])  # un peu d'espace pour les nombres
    if highest <= 8:
        fig.update_yaxes(dtick=1)
    return fig


def compare_continents(won):
    table = medal_table(won).groupby("continent")[MEDALS + ["Total"]].sum()
    table = table.sort_values("Total", ascending=False).reset_index()
    return grouped_bars(table, "continent", "Continents side by side")


def compare_countries(won):
    table = medal_table(won).sort_values(["Total"] + MEDALS, ascending=False).head(MAX_COUNTRIES)
    return grouped_bars(table, "country", f"Countries side by side (top {MAX_COUNTRIES} by total)")


def build(data, filters):
    """Crée l'onglet. filters = [pays, sports, médailles] (les menus de app.py)."""
    map_plot = gr.Plot(show_label=False)
    gr.Markdown("Grey = no medal in this selection. Neutral athletes (AIN) and the refugee team "
                "(EOR) have no country on the map; their medals appear in the charts below "
                "under *Independent*. Very small territories may not be visible.")
    tree_plot = gr.Plot(show_label=False)
    gr.Markdown("Pick countries in the filter at the top of the page to compare them.")
    with gr.Row():
        continents = gr.Plot(show_label=False, min_width=380)
        countries_plot = gr.Plot(show_label=False, min_width=380)

    def update(countries, sports, medals):
        won = apply_filters(data["medals"], countries, sports, medals)
        return (world_map(won), medal_hierarchy(won),
                compare_continents(won), compare_countries(won))

    gr.on(fn=update, inputs=filters, outputs=[map_plot, tree_plot, continents, countries_plot],
          show_progress="hidden")

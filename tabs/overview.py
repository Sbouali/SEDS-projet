"""
Onglet 1 : vue d'ensemble (KPI, donut des médailles, Top 10 des pays).

build(data, filters) crée les composants de l'onglet et les relie aux filtres globaux.
"""
import gradio as gr
import plotly.graph_objects as go

from data_utils import MEDALS, apply_filters, medal_table

COLORS = {"Gold": "#E0A800", "Silver": "#8A97A8", "Bronze": "#A4532A"}
INK = "#222222"


def compute_kpis(data, countries, sports, medals):
    """Calcule les 5 grands chiffres en tenant compte des filtres."""
    athletes = apply_filters(data["athletes"], countries, sports, medals)
    won = apply_filters(data["medals"], countries, sports, medals)

    if medals:
        # Épreuves où les médailles choisies ont été gagnées
        events = set(zip(won["sport"], won["event"]))
    else:
        # Épreuves où les athlètes choisis étaient inscrits
        official = set(zip(data["events"]["sport"], data["events"]["event"]))
        events = {(sport, event)
                  for all_sports, all_events in zip(athletes["sports"], athletes["events"])
                  for sport in all_sports.split("|")
                  for event in all_events.split("|")} & official
    if sports:
        events = {(sport, event) for sport, event in events if sport in sports}

    return {
        "Athletes": len(athletes),
        "Countries": athletes["country_code"].nunique(),
        "Sports": len({sport for sport, _ in events}),
        "Medals": len(won),
        "Events": len(events),
    }


def kpi_cards(kpis):
    """Affiche les chiffres sous forme de cartes."""
    cards = "".join(
        f'<div class="kpi"><div class="kpi-value">{value:,}</div>'
        f'<div class="kpi-label">{label}</div></div>'
        for label, value in kpis.items())
    return f'<div class="kpis">{cards}</div>'


def style(fig, title):
    """Même style pour tous les graphiques de l'onglet."""
    fig.update_layout(
        title=title, height=440, paper_bgcolor="white", plot_bgcolor="white",
        font=dict(color=INK, size=13), margin=dict(l=20, r=30, t=90, b=30),
        legend=dict(orientation="h", y=1.09, x=0, traceorder="normal"))
    return fig


def empty_figure(title):
    fig = style(go.Figure(), title)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.add_annotation(text="No medals for this selection", showarrow=False, font_size=16)
    return fig


def medal_donut(won):
    title = "Medal distribution"
    if won.empty:
        return empty_figure(title)
    counts = won["medal_type"].value_counts().reindex(MEDALS, fill_value=0)
    counts = counts[counts > 0]
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values, hole=0.6, sort=False, direction="clockwise",
        marker=dict(colors=[COLORS[m] for m in counts.index], line=dict(color="white", width=2)),
        texttemplate="%{label}<br>%{value} (%{percent})", textposition="outside",
        hovertemplate="%{label}: %{value} medals (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{counts.sum():,}</b><br>medals", showarrow=False, font_size=20)
    style(fig, title)
    fig.update_layout(showlegend=False, margin=dict(l=70, r=70, t=90, b=60))
    return fig


def top10_bar(table, rank_by):
    title = f"Top 10 medal standings (ranked by {rank_by.lower()})"
    if table.empty:
        return empty_figure(title)
    if rank_by == "Total medals":
        table = table.sort_values(["Total"] + MEDALS, ascending=False)
    top = table.head(10)

    fig = go.Figure()
    for medal in MEDALS:
        if top[medal].sum() == 0:
            continue
        fig.add_bar(
            name=medal, y=top["country"], x=top[medal], orientation="h",
            marker=dict(color=COLORS[medal], line=dict(color="white", width=2)),
            hovertemplate="%{y}: %{x} " + medal.lower() + "<extra></extra>")
    # Le total est écrit au bout de chaque barre
    fig.add_scatter(
        y=top["country"], x=top["Total"], mode="text", text=top["Total"],
        textposition="middle right", showlegend=False, hoverinfo="skip", cliponaxis=False)
    style(fig, title)
    fig.update_layout(barmode="stack", bargap=0.35, showlegend=True)
    # Le premier pays en haut ; au moins 5 places pour éviter une barre géante
    fig.update_yaxes(range=[max(len(top), 5) - 0.5, -0.5], automargin=True)
    fig.update_xaxes(title="Medals", gridcolor="#E8E8E8", rangemode="tozero", tickformat="d")
    if top["Total"].max() <= 8:
        fig.update_xaxes(dtick=1)  # petits nombres : une graduation par médaille
    return fig


def build(data, filters):
    """Crée l'onglet. filters = [pays, sports, médailles] (les menus de app.py)."""
    kpis = gr.HTML()
    rank_by = gr.Radio(["Gold medals", "Total medals"], value="Gold medals",
                       label="Rank countries by")
    with gr.Row():
        donut = gr.Plot(show_label=False, min_width=380)
        bars = gr.Plot(show_label=False, min_width=380)
    with gr.Accordion("Full medal table", open=False):
        table_view = gr.Dataframe(interactive=False, show_label=False)

    def update(countries, sports, medals, rank):
        won = apply_filters(data["medals"], countries, sports, medals)
        table = medal_table(won)
        return (kpi_cards(compute_kpis(data, countries, sports, medals)),
                medal_donut(won),
                top10_bar(table, rank),
                table[["country", "continent"] + MEDALS + ["Total"]])

    # Sans "triggers", Gradio lance update à l'ouverture et à chaque changement
    gr.on(fn=update, inputs=filters + [rank_by], outputs=[kpis, donut, bars, table_view],
          show_progress="hidden")

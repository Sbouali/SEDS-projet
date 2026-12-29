"""
Fonctions communes à tous les onglets : charger, filtrer, compter les médailles.

Exemple :
    from data_utils import load_data, apply_filters, medal_table
    data = load_data()
    medals = apply_filters(data["medals"], countries=["France"], medals=["Gold"])
"""
from pathlib import Path

import pandas as pd

CLEAN = Path(__file__).resolve().parent / "data" / "clean"
MEDALS = ["Gold", "Silver", "Bronze"]


def load_data():
    """Charge tous les fichiers propres dans un dictionnaire."""
    dates = {"athletes": ["birth_date"], "medals": ["medal_date"],
             "medallists": ["medal_date"], "events": [], "schedule": ["start", "end", "day"],
             "venues": []}
    return {name: pd.read_csv(CLEAN / f"{name}.csv", parse_dates=columns)
            for name, columns in dates.items()}


def apply_filters(df, countries=None, sports=None, medals=None):
    """
    Applique les filtres globaux. Un filtre vide (None ou []) garde tout.

    countries : noms de pays, par exemple ["France", "Japan"]
    sports    : noms de sports, par exemple ["Judo"]
    medals    : parmi "Gold", "Silver", "Bronze"

    Un filtre qui n'a pas de sens pour un tableau est ignoré
    (par exemple, le calendrier n'a pas de colonne pays).
    """
    if countries and "country" in df:
        df = df[df["country"].isin(countries)]

    if sports:
        if "sports" in df:  # plusieurs sports possibles : "Judo|Wrestling"
            wanted = set(sports)
            df = df[[bool(wanted & set(text.split("|"))) for text in df["sports"]]]
        elif "sport" in df:
            df = df[df["sport"].isin(sports)]

    if medals:
        if "medal_type" in df:
            df = df[df["medal_type"].isin(medals)]
        elif "total_medals" in df:  # athlètes ayant gagné au moins une de ces médailles
            df = df[df[[m.lower() for m in medals]].sum(axis=1) > 0]

    return df


def medal_table(medals):
    """Tableau des médailles par pays, trié comme le classement officiel (or d'abord)."""
    keys = ["country_code", "country", "continent"]
    table = medals.groupby(keys + ["medal_type"]).size().unstack(fill_value=0)
    table = table.reindex(columns=MEDALS, fill_value=0)
    table["Total"] = table.sum(axis=1)
    return table.sort_values(MEDALS, ascending=False).reset_index()

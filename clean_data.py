"""
Nettoyage des données des JO de Paris 2024.

Lancer :  python clean_data.py
Lit les CSV de Kaggle placés dans data/ et écrit les versions propres dans data/clean/.
Les fichiers d'origine ne sont jamais modifiés.
"""
import ast
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
CLEAN = DATA / "clean"
OPENING_DAY = pd.Timestamp("2024-07-26")  # l'âge est calculé à cette date

# --- Informations absentes du dataset, ajoutées à la main -------------------

# Continent de chaque pays, selon les 5 associations olympiques
# (par exemple, Israël et la Türkiye sont dans l'association européenne).
CONTINENTS = {
    "Africa": """ALG ANG BDI BEN BOT BUR CAF CGO CHA CIV CMR COD COM CPV DJI EGY ERI ETH
        GAB GAM GBS GEQ GHA GUI KEN LBA LBR LES MAD MAR MAW MLI MOZ MRI MTN NAM NGR NIG
        RSA RWA SEN SEY SLE SOM SSD STP SUD SWZ TAN TOG TUN UGA ZAM ZIM""",
    "Americas": """ANT ARG ARU BAH BAR BER BIZ BOL BRA CAN CAY CHI COL CRC CUB DMA DOM ECU
        ESA GRN GUA GUY HAI HON ISV IVB JAM LCA MEX NCA PAN PAR PER PUR SKN SUR TTO URU
        USA VEN VIN""",
    "Asia": """AFG BAN BHU BRN BRU CAM CHN HKG INA IND IRI IRQ JOR JPN KAZ KGZ KOR KSA KUW
        LAO LBN MAS MDV MGL MYA NEP OMA PAK PHI PLE PRK QAT SGP SRI SYR THA TJK TKM TLS
        TPE UAE UZB VIE YEM""",
    "Europe": """ALB AND ARM AUT AZE BEL BIH BUL CRO CYP CZE DEN ESP EST FIN FRA GBR GEO
        GER GRE HUN IRL ISL ISR ITA KOS LAT LIE LTU LUX MDA MKD MLT MNE MON NED NOR POL
        POR ROU SLO SMR SRB SUI SVK SWE TUR UKR""",
    "Oceania": "ASA AUS COK FIJ FSM GUM KIR MHL NRU NZL PLW PNG SAM SOL TGA TUV VAN",
    "Independent": "AIN EOR",  # athlètes neutres et équipe des réfugiés
}
NOC_TO_CONTINENT = {noc: c for c, nocs in CONTINENTS.items() for noc in nocs.split()}

# La carte du monde Plotly utilise les codes ISO. Ils sont souvent identiques aux
# codes olympiques ; voici seulement ceux qui changent (GER -> DEU, etc.).
NOC_TO_ISO = {
    "ALG": "DZA", "ANG": "AGO", "ANT": "ATG", "ARU": "ABW", "ASA": "ASM", "BAH": "BHS",
    "BAN": "BGD", "BAR": "BRB", "BER": "BMU", "BHU": "BTN", "BIZ": "BLZ", "BOT": "BWA",
    "BRN": "BHR", "BRU": "BRN", "BUL": "BGR", "BUR": "BFA", "CAM": "KHM", "CAY": "CYM",
    "CGO": "COG", "CHA": "TCD", "CHI": "CHL", "CRC": "CRI", "CRO": "HRV", "DEN": "DNK",
    "ESA": "SLV", "FIJ": "FJI", "GAM": "GMB", "GBS": "GNB", "GEQ": "GNQ", "GER": "DEU",
    "GRE": "GRC", "GRN": "GRD", "GUA": "GTM", "GUI": "GIN", "HAI": "HTI", "HON": "HND",
    "INA": "IDN", "IRI": "IRN", "ISV": "VIR", "IVB": "VGB", "KOS": "XKX", "KSA": "SAU",
    "KUW": "KWT", "LAT": "LVA", "LBA": "LBY", "LES": "LSO", "MAD": "MDG", "MAS": "MYS",
    "MAW": "MWI", "MGL": "MNG", "MON": "MCO", "MRI": "MUS", "MTN": "MRT", "MYA": "MMR",
    "NCA": "NIC", "NED": "NLD", "NEP": "NPL", "NGR": "NGA", "NIG": "NER", "OMA": "OMN",
    "PAR": "PRY", "PHI": "PHL", "PLE": "PSE", "POR": "PRT", "PUR": "PRI", "RSA": "ZAF",
    "SAM": "WSM", "SEY": "SYC", "SKN": "KNA", "SLO": "SVN", "SOL": "SLB", "SRI": "LKA",
    "SUD": "SDN", "SUI": "CHE", "TAN": "TZA", "TGA": "TON", "TOG": "TGO", "TPE": "TWN",
    "UAE": "ARE", "URU": "URY", "VAN": "VUT", "VIE": "VNM", "VIN": "VCT", "ZAM": "ZMB",
    "ZIM": "ZWE",
}

# Sites : code -> (nom lisible, ville, latitude, longitude). Coordonnées approximatives.
VENUES = {
    "ALX": ("Pont Alexandre III", "Paris", 48.8639, 2.3136),
    "AQC": ("Aquatics Centre", "Saint-Denis", 48.9240, 2.3553),
    "BCY": ("Bercy Arena", "Paris", 48.8386, 2.3785),
    "BOR": ("Bordeaux Stadium", "Bordeaux", 44.8973, -0.5615),
    "CDM": ("Champ de Mars Arena", "Paris", 48.8530, 2.3025),
    "CPL": ("Porte de La Chapelle Arena", "Paris", 48.8997, 2.3604),
    "CTX": ("Chateauroux Shooting Centre", "Châteauroux", 46.8236, 1.7542),
    "DEF": ("Paris La Defense Arena", "Nanterre", 48.8958, 2.2296),
    "EIF": ("Eiffel Tower Stadium", "Paris", 48.8561, 2.2978),
    "ELA": ("Elancourt Hill", "Élancourt", 48.7886, 1.9650),
    "GRP": ("Grand Palais", "Paris", 48.8661, 2.3125),
    "INV": ("Invalides", "Paris", 48.8606, 2.3129),
    "LBO": ("Le Bourget Sport Climbing Venue", "Le Bourget", 48.9390, 2.4200),
    "LC1": ("La Concorde 1", "Paris", 48.8660, 2.3208),
    "LC2": ("La Concorde 2", "Paris", 48.8660, 2.3216),
    "LC3": ("La Concorde 3", "Paris", 48.8652, 2.3208),
    "LC4": ("La Concorde 4", "Paris", 48.8652, 2.3216),
    "LGN": ("Golf National", "Guyancourt", 48.7540, 2.0750),
    "LIL": ("Pierre Mauroy Stadium", "Lille", 50.6119, 3.1305),
    "LYO": ("Lyon Stadium", "Lyon", 45.7653, 4.9820),
    "MAM": ("Marseille Marina", "Marseille", 43.2680, 5.3710),
    "MRS": ("Marseille Stadium", "Marseille", 43.2698, 5.3959),
    "NAN": ("La Beaujoire Stadium", "Nantes", 47.2560, -1.5247),
    "NIC": ("Nice Stadium", "Nice", 43.7051, 7.1926),
    "NPA": ("North Paris Arena", "Villepinte", 48.9722, 2.5150),
    "PDP": ("Parc des Princes", "Paris", 48.8414, 2.2530),
    "RGA": ("Stade Roland-Garros", "Paris", 48.8470, 2.2490),
    "SP1": ("South Paris Arena 1", "Paris", 48.8322, 2.2880),
    "SP4": ("South Paris Arena 4", "Paris", 48.8300, 2.2875),
    "SP6": ("South Paris Arena 6", "Paris", 48.8285, 2.2890),
    "STA": ("Stade de France", "Saint-Denis", 48.9245, 2.3602),
    "STE": ("Geoffroy-Guichard Stadium", "Saint-Étienne", 45.4608, 4.3903),
    "TAH": ("Teahupo'o", "Tahiti", -17.8470, -149.2670),
    "TRO": ("Trocadéro", "Paris", 48.8620, 2.2885),
    "VE1": ("Saint-Quentin-en-Yvelines Velodrome", "Montigny-le-Bretonneux", 48.7881, 2.0349),
    "VE2": ("Saint-Quentin-en-Yvelines BMX Stadium", "Montigny-le-Bretonneux", 48.7868, 2.0335),
    "VER": ("Château de Versailles", "Versailles", 48.8148, 2.0853),
    "VN1": ("Vaires-sur-Marne - Flat water", "Vaires-sur-Marne", 48.8610, 2.6390),
    "VN2": ("Vaires-sur-Marne - White water", "Vaires-sur-Marne", 48.8625, 2.6440),
    "YDM": ("Yves-du-Manoir Stadium", "Colombes", 48.9290, 2.2480),
}


# --- Petites fonctions utiles -----------------------------------------------

def find_raw_folder():
    """Trouve le dossier qui contient athletes.csv, quel que soit son nom."""
    for path in sorted(DATA.rglob("athletes.csv")):
        if CLEAN not in path.parents:
            return path.parent
    raise FileNotFoundError("athletes.csv introuvable : décompresse le ZIP de Kaggle dans data/")


def clean_list(text):
    """Transforme "['Judo', 'Wrestling']" en "Judo|Wrestling"."""
    try:
        items = ast.literal_eval(text)
    except (ValueError, SyntaxError):  # quelques lignes sans guillemets : [Athletics]
        items = text.strip("[]").split(",")
    return "|".join(str(item).strip() for item in items)


def add_geography(df):
    """Ajoute le continent et le code ISO à partir du code olympique du pays."""
    df["continent"] = df["country_code"].map(NOC_TO_CONTINENT)
    df["iso3"] = df["country_code"].map(lambda noc: NOC_TO_ISO.get(noc, noc))
    df.loc[df["continent"] == "Independent", "iso3"] = None  # pas de pays sur la carte
    unknown = df.loc[df["continent"].isna(), "country_code"].unique()
    if len(unknown):
        raise ValueError(f"Continent manquant pour : {list(unknown)}")
    return df


# --- Nettoyage de chaque fichier --------------------------------------------

def clean_medals(raw):
    """Une ligne = une médaille (une équipe compte pour UNE médaille)."""
    df = pd.read_csv(raw / "medals.csv")
    df["medal_type"] = df["medal_type"].str.replace(" Medal", "")
    df = df.rename(columns={"discipline": "sport"})
    df = df[["medal_type", "medal_date", "name", "gender", "sport", "event",
             "code", "country_code", "country"]]
    return add_geography(df)


def clean_medallists(raw):
    """Une ligne = un athlète médaillé (une équipe compte pour PLUSIEURS lignes)."""
    df = pd.read_csv(raw / "medallists.csv")
    df = df[df["is_medallist"]].copy()
    df["medal_type"] = df["medal_type"].str.replace(" Medal", "")
    df = df.rename(columns={"discipline": "sport", "code_athlete": "code"})
    return df[["code", "name", "medal_type", "medal_date", "sport", "event",
               "country_code", "country"]]


def clean_athletes(raw, medallists):
    df = pd.read_csv(raw / "athletes.csv", low_memory=False)
    df = df[df["current"]].copy()  # enlève les athlètes marqués comme retirés

    # 0 veut dire "inconnu" : on le remplace par une valeur vide
    for column in ["height", "weight"]:
        df[column] = df[column].where(df[column] > 0)

    df["birth_date"] = pd.to_datetime(df["birth_date"])
    df["age"] = ((OPENING_DAY - df["birth_date"]).dt.days / 365.25).astype(int)

    df["sports"] = df["disciplines"].map(clean_list)  # tous les sports, séparés par |
    df["sport"] = df["sports"].str.split("|").str[0]  # le premier sport
    df["events"] = df["events"].map(clean_list)
    df["is_alternate"] = df["function"] == "Alternate Athlete"
    df["delegation_size"] = df.groupby("country_code")["code"].transform("size")

    # Médailles gagnées par chaque athlète
    counts = pd.crosstab(medallists["code"], medallists["medal_type"])
    for medal in ["Gold", "Silver", "Bronze"]:
        df[medal.lower()] = df["code"].map(counts[medal]).fillna(0).astype(int)
    df["total_medals"] = df[["gold", "silver", "bronze"]].sum(axis=1)
    df["won_medal"] = (df["total_medals"] > 0).astype(int)  # ce que l'IA doit prédire

    df = df[["code", "name", "gender", "age", "birth_date", "country_code", "country",
             "height", "weight", "sport", "sports", "events", "coach", "is_alternate",
             "delegation_size", "gold", "silver", "bronze", "total_medals", "won_medal"]]
    return add_geography(df)


def clean_events(raw):
    df = pd.read_csv(raw / "events.csv")
    return df[["event", "sport", "sport_code"]]


def clean_schedule(raw):
    df = pd.read_csv(raw / "schedules.csv").drop_duplicates()
    df = df[df["venue_code"].notna()]       # enlève les 2 cérémonies
    df = df[df["status"] != "CANCELLED"].copy()  # enlève les sessions annulées
    df = df.rename(columns={"discipline": "sport", "start_date": "start", "end_date": "end"})
    # Toutes les heures sont à l'heure de Paris : on enlève juste le "+02:00"
    for column in ["start", "end"]:
        df[column] = pd.to_datetime(df[column]).dt.tz_localize(None)
    df["is_medal_event"] = df["event_medal"] > 0
    df["venue"] = df["venue_code"].map(lambda code: VENUES[code][0])  # mêmes noms partout
    return df[["start", "end", "day", "sport", "event", "phase", "gender",
               "is_medal_event", "venue_code", "venue"]].sort_values("start")


def clean_venues(schedule):
    """Une ligne par site, avec ses coordonnées et ses sports."""
    df = pd.DataFrame.from_dict(VENUES, orient="index", columns=["venue", "city", "lat", "lon"])
    df = df.rename_axis("venue_code").reset_index()
    by_venue = schedule.groupby("venue_code")
    df["sports"] = df["venue_code"].map(by_venue["sport"].agg(lambda s: "|".join(sorted(set(s)))))
    df["nb_sessions"] = df["venue_code"].map(by_venue.size())
    return df


def main():
    raw = find_raw_folder()
    medallists = clean_medallists(raw)
    schedule = clean_schedule(raw)
    tables = {
        "athletes": clean_athletes(raw, medallists),
        "medals": clean_medals(raw),
        "medallists": medallists,
        "events": clean_events(raw),
        "schedule": schedule,
        "venues": clean_venues(schedule),
    }
    CLEAN.mkdir(exist_ok=True)
    for name, df in tables.items():
        df.to_csv(CLEAN / f"{name}.csv", index=False, encoding="utf-8")
        print(f"{name}.csv : {len(df)} lignes, {df.shape[1]} colonnes")


if __name__ == "__main__":
    main()

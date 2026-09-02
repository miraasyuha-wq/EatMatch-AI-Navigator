from math import radians, sin, cos, sqrt, atan2

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate geographical distance between
    two latitude-longitude coordinates in kilometers.
    """
    earth_radius = 6371

    lat1 = radians(lat1)
    lon1 = radians(lon1)
    lat2 = radians(lat2)
    lon2 = radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        sin(dlat / 2) ** 2
        + cos(lat1)
        * cos(lat2)
        * sin(dlon / 2) ** 2
    )

    c = 2 * atan2(
        sqrt(a),
        sqrt(1 - a)
    )

    return earth_radius * c


def create_description(row):
    """
    Convert restaurant attributes into
    a text description for TF-IDF.
    """
    words = []

    if (
        pd.notna(row["cuisine"])
        and row["cuisine"] != "Other/Unspecified"
    ):
        words.append(str(row["cuisine"]))

    if row["spicy_level"] >= 4:
        words.append("spicy")

    if row["sweet_level"] >= 4:
        words.append("sweet")

    if row["sour_level"] >= 4:
        words.append("sour")

    if row["savory_level"] >= 4:
        words.append("savory")

    if row["bitter_level"] >= 4:
        words.append("bitter")

    if row["crispy"] == 1:
        words.append("crispy")

    if row["creamy"] == 1:
        words.append("creamy")

    if row["cheesy"] == 1:
        words.append("cheesy")

    if row["soupy"] == 1:
        words.append("soupy")

    if row["soft"] == 1:
        words.append("soft")

    if row["crunchy"] == 1:
        words.append("crunchy")

    if row["healthy"] == 1:
        words.append("healthy")

    if row["comfort_food"] == 1:
        words.append("comfort food")

    if row["quick_meal"] == 1:
        words.append("quick meal")

    if row["halal"] == 1:
        words.append("halal")

    if row["vegetarian"] == 1:
        words.append("vegetarian")

    if row["vegan"] == 1:
        words.append("vegan")

    return " ".join(words)


def build_tfidf_matrix(restaurant_df):
    """
    Create restaurant descriptions and
    build the TF-IDF matrix.
    """
    restaurant_df = restaurant_df.copy()

    restaurant_df["description"] = restaurant_df.apply(
        create_description,
        axis=1
    )

    tfidf = TfidfVectorizer(
        stop_words="english"
    )

    tfidf_matrix = tfidf.fit_transform(
        restaurant_df["description"]
    )

    return restaurant_df, tfidf, tfidf_matrix
import re
from math import radians, sin, cos, sqrt, atan2

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# HAVERSINE DISTANCE
# =========================================================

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


# =========================================================
# RESTAURANT DESCRIPTION
# =========================================================

def create_description(row):
    """
    Convert restaurant attributes into
    a text description for TF-IDF.
    """
    words = []

    # Cuisine
    if (
        pd.notna(row["cuisine"])
        and row["cuisine"] != "Other/Unspecified"
    ):
        words.append(str(row["cuisine"]))

    # Taste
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

    # Texture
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

    # Lifestyle / mood
    if row["healthy"] == 1:
        words.append("healthy")

    if row["comfort_food"] == 1:
        words.append("comfort food")

    if row["quick_meal"] == 1:
        words.append("quick meal")

    # Dietary
    if row["halal"] == 1:
        words.append("halal")

    if row["vegetarian"] == 1:
        words.append("vegetarian")

    if row["vegan"] == 1:
        words.append("vegan")

    return " ".join(words)


# =========================================================
# TF-IDF
# =========================================================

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


# =========================================================
# COSINE SIMILARITY
# =========================================================

def calculate_craving_similarity(
    craving,
    tfidf,
    tfidf_matrix
):
    """
    Calculate cosine similarity between
    user craving and restaurant descriptions.
    """
    user_vector = tfidf.transform(
        [craving]
    )

    similarity_scores = cosine_similarity(
        user_vector,
        tfidf_matrix
    ).flatten()

    return similarity_scores


# =========================================================
# CRAVING TEXT -> RANDOM FOREST FEATURES
# =========================================================

def craving_to_features(
    craving,
    craving_rules,
    features,
    halal=False,
    vegetarian=False,
    vegan=False
):
    """
    Convert craving keywords into the numerical
    preference features required by Random Forest.
    """

    preference = {
        "price_level": 3,
        "spicy_level": 3,
        "sweet_level": 3,
        "sour_level": 3,
        "savory_level": 3,
        "bitter_level": 3,
        "crispy": 0,
        "creamy": 0,
        "cheesy": 0,
        "soupy": 0,
        "soft": 0,
        "crunchy": 0,
        "healthy": 0,
        "comfort_food": 0,
        "quick_meal": 0,
        "halal": int(halal),
        "vegetarian": int(vegetarian),
        "vegan": int(vegan)
    }

    craving_lower = craving.lower()

    matched_keywords = []

    for _, rule in craving_rules.iterrows():

        keyword = str(
            rule["keyword"]
        ).lower()

        attribute = rule["attribute"]
        target_value = rule["target_value"]

        pattern = (
            r"\b"
            + re.escape(keyword)
            + r"\b"
        )

        if re.search(
            pattern,
            craving_lower
        ):
            if attribute in preference:
                preference[attribute] = target_value
                matched_keywords.append(keyword)

    input_df = pd.DataFrame(
        [preference],
        columns=features
    )

    return input_df, matched_keywords


# =========================================================
# FOOD CATEGORY MAPPING
# =========================================================

FOOD_CATEGORY_MAP = {
    # Cafe & Desserts
    "Cafe": "Cafe & Desserts",
    "Bakery": "Cafe & Desserts",
    "Dessert": "Cafe & Desserts",
    "Sandwich": "Cafe & Desserts",

    # East Asian
    "Chinese": "East Asian",
    "Japanese": "East Asian",
    "Korean": "East Asian",

    # South Asian
    "Indian": "South Asian",
    "Pakistani": "South Asian",

    # Southeast Asian
    "Thai": "Southeast Asian",
    "Malaysian": "Southeast Asian",
    "Indonesian": "Southeast Asian",
    "Vietnamese": "Southeast Asian",

    # Western & European
    "Western": "Western & European",
    "Italian": "Western & European",
    "Mexican": "Western & European"
}


# =========================================================
# FINAL AI EATMATCH RECOMMENDATION
# =========================================================

def recommend_eatmatch_ai(
    craving,
    selected_location,
    restaurant_df,
    model,
    craving_rules,
    features,
    locations,
    tfidf,
    tfidf_matrix,
    max_distance=10,
    min_rating=4.0,
    halal_required=False,
    vegetarian_required=False,
    vegan_required=False,
    preferred_cuisine="Any",
    similarity_weight=0.45,
    rf_weight=0.25,
    rating_weight=0.20,
    distance_weight=0.10
):
    """
    Generate the Top 5 AI-enhanced
    EatMatch restaurant recommendations.
    """

    # -----------------------------------------------------
    # 1. Convert craving into Random Forest features
    # -----------------------------------------------------

    user_features, matched_keywords = craving_to_features(
        craving,
        craving_rules,
        features,
        halal=halal_required,
        vegetarian=vegetarian_required,
        vegan=vegan_required
    )

    # -----------------------------------------------------
    # 2. Random Forest category probabilities
    # -----------------------------------------------------

    rf_probabilities = model.predict_proba(
        user_features
    )[0]

    category_probability_dict = dict(
        zip(
            model.classes_,
            rf_probabilities
        )
    )

    predicted_category = max(
        category_probability_dict,
        key=category_probability_dict.get
    )

    # -----------------------------------------------------
    # 3. TF-IDF cosine similarity
    # -----------------------------------------------------

    similarity_scores = calculate_craving_similarity(
        craving,
        tfidf,
        tfidf_matrix
    )

    # -----------------------------------------------------
    # 4. Copy restaurant data
    # -----------------------------------------------------

    results = restaurant_df.copy()

    results["similarity_score"] = (
        similarity_scores
    )

    # -----------------------------------------------------
    # 5. Map cuisine to broad food category
    # -----------------------------------------------------

    results["food_category"] = (
        results["cuisine"]
        .map(FOOD_CATEGORY_MAP)
    )

# Keep only restaurants that can be mapped
# to the five Random Forest food categories
    results = results[
    results["food_category"].notna()
    ].copy()

    # -----------------------------------------------------
    # 6. Random Forest category score
    # -----------------------------------------------------

    results["rf_category_score"] = (
        results["food_category"]
        .map(category_probability_dict)
        .fillna(0)
    )

    # -----------------------------------------------------
    # 7. Get user coordinates
    # -----------------------------------------------------

    user_latitude, user_longitude = (
        locations[selected_location]
    )

    # -----------------------------------------------------
    # 8. Calculate Haversine distance
    # -----------------------------------------------------

    results["distance_km"] = results.apply(
        lambda row: haversine_distance(
            user_latitude,
            user_longitude,
            row["latitude"],
            row["longitude"]
        ),
        axis=1
    )

    # -----------------------------------------------------
    # 9. Distance and rating filters
    # -----------------------------------------------------

    results = results[
        (results["distance_km"] <= max_distance)
        & (results["rating"] >= min_rating)
    ].copy()

    # -----------------------------------------------------
    # 10. Dietary hard filters
    # -----------------------------------------------------

    if halal_required:
        results = results[
            results["halal"] == 1
        ]

    if vegetarian_required:
        results = results[
            results["vegetarian"] == 1
        ]

    if vegan_required:
        results = results[
            results["vegan"] == 1
        ]

    # -----------------------------------------------------
    # 11. Cuisine hard filter
    # -----------------------------------------------------

    if preferred_cuisine != "Any":
        results = results[
            results["cuisine"] == preferred_cuisine
        ]

    # -----------------------------------------------------
    # 12. Stop if no restaurant matches
    # -----------------------------------------------------

    if results.empty:
        return (
            results,
            predicted_category,
            matched_keywords
        )

    # -----------------------------------------------------
    # 13. Normalize rating
    # -----------------------------------------------------

    results["rating_score"] = (
        results["rating"] / 5
    )

    # -----------------------------------------------------
    # 14. Distance score
    # -----------------------------------------------------

    results["distance_score"] = (
        1
        - (
            results["distance_km"]
            / max_distance
        )
    ).clip(0, 1)

    # -----------------------------------------------------
    # 15. Final AI-enhanced EatMatch score
    # -----------------------------------------------------

    results["eatmatch_score"] = (
        results["similarity_score"]
        * similarity_weight

        + results["rf_category_score"]
        * rf_weight

        + results["rating_score"]
        * rating_weight

        + results["distance_score"]
        * distance_weight
    )

    # -----------------------------------------------------
    # 16. Top 5 recommendations
    # -----------------------------------------------------

    top5 = results.sort_values(
        by="eatmatch_score",
        ascending=False
    ).head(5)

    return (
        top5,
        predicted_category,
        matched_keywords
    )
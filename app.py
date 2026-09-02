import streamlit as st
import pandas as pd

from math import radians, sin, cos, sqrt, atan2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from locations import locations


# =========================================================
# PAGE SETTINGS
# =========================================================

st.set_page_config(
    page_title="EatMatch",
    page_icon="🍽️",
    layout="wide"
)


# =========================================================
# TITLE
# =========================================================

st.title("🍽️ EatMatch")
st.subheader("AI Eat Preference Navigator")

st.write(
    "Tell EatMatch what you are craving and it will recommend "
    "restaurants based on your food preference, rating and distance."
)

st.caption(
    "Note: taste, dietary and preference attributes in this prototype "
    "use synthetic demonstration data."
)


# =========================================================
# LOAD DATASET
# =========================================================

@st.cache_data
def load_data():
    df = pd.read_csv(
        "AI_Eat_Preference_Navigator_FINAL_SYNTHETIC.csv"
    )

    # Make sure important numerical columns are numeric
    numeric_columns = [
        "latitude",
        "longitude",
        "rating",
        "spicy_level",
        "sweet_level",
        "sour_level",
        "savory_level",
        "bitter_level",
        "crispy",
        "creamy",
        "cheesy",
        "soupy",
        "soft",
        "crunchy",
        "healthy",
        "comfort_food",
        "quick_meal",
        "halal",
        "vegetarian",
        "vegan"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


df = load_data()


# =========================================================
# CREATE RESTAURANT DESCRIPTION
# =========================================================

def create_description(row):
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


df["description"] = df.apply(
    create_description,
    axis=1
)


# =========================================================
# TF-IDF
# =========================================================

@st.cache_resource
def create_tfidf(descriptions):

    tfidf = TfidfVectorizer(
        stop_words="english"
    )

    tfidf_matrix = tfidf.fit_transform(
        descriptions
    )

    return tfidf, tfidf_matrix


tfidf, tfidf_matrix = create_tfidf(
    tuple(df["description"].fillna(""))
)


# =========================================================
# HAVERSINE DISTANCE
# =========================================================

def haversine_distance(
    lat1,
    lon1,
    lat2,
    lon2
):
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
# USER INPUT SECTION
# =========================================================

st.divider()

st.header("🔎 Find My Food")

craving = st.text_input(
    "What are you craving today?",
    placeholder="Example: spicy crispy Japanese food"
)


# -------------------------
# LOCATION
# -------------------------

selected_location = st.selectbox(
    "📍 Select your current area",
    sorted(locations.keys())
)

user_latitude, user_longitude = locations[
    selected_location
]


# -------------------------
# DISTANCE + RATING
# -------------------------

col1, col2 = st.columns(2)

with col1:

    max_distance = st.slider(
        "Maximum search distance (km)",
        min_value=1,
        max_value=50,
        value=10
    )


with col2:

    min_rating = st.slider(
        "Minimum restaurant rating",
        min_value=1.0,
        max_value=5.0,
        value=4.0,
        step=0.1
    )


# =========================================================
# OPTIONAL PREFERENCES
# =========================================================

st.subheader("🥗 Dietary Preferences")

col1, col2, col3 = st.columns(3)

with col1:
    halal_required = st.checkbox(
        "Halal"
    )

with col2:
    vegetarian_required = st.checkbox(
        "Vegetarian"
    )

with col3:
    vegan_required = st.checkbox(
        "Vegan"
    )


# =========================================================
# CUISINE PREFERENCE
# =========================================================

available_cuisines = sorted(
    [
        cuisine
        for cuisine in df["cuisine"].dropna().unique()
        if cuisine != "Other/Unspecified"
    ]
)

cuisine_choice = st.selectbox(
    "🍜 Preferred cuisine",
    ["Any"] + available_cuisines
)


# =========================================================
# RECOMMEND BUTTON
# =========================================================

recommend_button = st.button(
    "✨ Find My EatMatch",
    type="primary",
    use_container_width=True
)


# =========================================================
# RECOMMENDATION ENGINE
# =========================================================

if recommend_button:

    if not craving.strip():

        st.warning(
            "Please enter what you are craving."
        )

    else:

        # ---------------------------------------------
        # Convert craving into TF-IDF vector
        # ---------------------------------------------

        user_vector = tfidf.transform(
            [craving]
        )


        # ---------------------------------------------
        # Cosine similarity
        # ---------------------------------------------

        similarity_scores = cosine_similarity(
            user_vector,
            tfidf_matrix
        ).flatten()

        results = df.copy()

        results["similarity_score"] = (
            similarity_scores
        )


        # ---------------------------------------------
        # Calculate Haversine distance
        # ---------------------------------------------

        results["distance_km"] = results.apply(
            lambda row: haversine_distance(
                user_latitude,
                user_longitude,
                row["latitude"],
                row["longitude"]
            ),
            axis=1
        )


        # ---------------------------------------------
        # Distance + rating filter
        # ---------------------------------------------

        results = results[
            (results["distance_km"] <= max_distance)
            & (results["rating"] >= min_rating)
        ].copy()


        # ---------------------------------------------
        # Hard dietary filters
        # ---------------------------------------------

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


        # ---------------------------------------------
        # Hard cuisine filter
        # ---------------------------------------------

        if cuisine_choice != "Any":

            results = results[
                results["cuisine"]
                == cuisine_choice
            ]


        # ---------------------------------------------
        # No results
        # ---------------------------------------------

        if results.empty:

            st.error(
                "No restaurants matched your current filters."
            )

            st.info(
                "Try increasing the distance, lowering the "
                "minimum rating or removing some filters."
            )

        else:

            # -----------------------------------------
            # Rating score
            # -----------------------------------------

            results["rating_score"] = (
                results["rating"] / 5
            )


            # -----------------------------------------
            # Distance score
            # -----------------------------------------

            results["distance_score"] = (
                1
                - (
                    results["distance_km"]
                    / max(max_distance, 0.001)
                )
            )

            results["distance_score"] = (
                results["distance_score"]
                .clip(0, 1)
            )


            # -----------------------------------------
            # Final EatMatch score
            # -----------------------------------------

            results["eatmatch_score"] = (
                results["similarity_score"] * 0.60
                + results["rating_score"] * 0.25
                + results["distance_score"] * 0.15
            )


            # -----------------------------------------
            # Top 5
            # -----------------------------------------

            recommendations = (
                results
                .sort_values(
                    by="eatmatch_score",
                    ascending=False
                )
                .head(5)
            )


            # =========================================
            # DISPLAY RESULTS
            # =========================================

            st.divider()

            st.header(
                "🏆 Your Top EatMatch Recommendations"
            )

            st.write(
                f"Searching near **{selected_location}** "
                f"within **{max_distance} km**."
            )


            for rank, (_, restaurant) in enumerate(
                recommendations.iterrows(),
                start=1
            ):

                with st.container(border=True):

                    st.subheader(
                        f"#{rank} — {restaurant['name']}"
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "EatMatch Score",
                            f"{restaurant['eatmatch_score'] * 100:.1f}%"
                        )

                    with col2:

                        st.metric(
                            "Craving Match",
                            f"{restaurant['similarity_score'] * 100:.1f}%"
                        )

                    with col3:

                        st.metric(
                            "Rating",
                            f"{restaurant['rating']:.1f} ⭐"
                        )


                    st.write(
                        f"🍜 **Cuisine:** "
                        f"{restaurant['cuisine']}"
                    )

                    st.write(
                        f"📍 **Distance:** "
                        f"{restaurant['distance_km']:.2f} km"
                    )


                    if "locality" in restaurant:

                        st.write(
                            f"🏙️ **Area:** "
                            f"{restaurant['locality']}"
                        )


                    if "address" in restaurant:

                        st.write(
                            f"📌 **Address:** "
                            f"{restaurant['address']}"
                        )


                    st.write(
                        "✨ **Why it matched:** "
                        f"{restaurant['description']}"
                    )


            # =========================================
            # MAP
            # =========================================

            st.divider()

            st.subheader(
                "🗺️ Recommendation Map"
            )

            map_data = recommendations[
                [
                    "latitude",
                    "longitude"
                ]
            ].copy()

            st.map(
                map_data,
                latitude="latitude",
                longitude="longitude"
            )
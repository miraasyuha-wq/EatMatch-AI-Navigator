import pandas as pd
from math import radians, sin, cos, sqrt, atan2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# STEP 1: LOAD DATASET
# =========================================================

df = pd.read_csv(
    "AI_Eat_Preference_Navigator_FINAL_SYNTHETIC.csv"
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# =========================================================
# STEP 2: CREATE RESTAURANT TEXT DESCRIPTION
# =========================================================

def create_description(row):
    words = []

    # Cuisine
    if (
        pd.notna(row["cuisine"])
        and row["cuisine"] != "Other/Unspecified"
    ):
        words.append(str(row["cuisine"]))

    # Taste levels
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
# STEP 3: TF-IDF
# =========================================================

tfidf = TfidfVectorizer(
    stop_words="english"
)

tfidf_matrix = tfidf.fit_transform(
    df["description"]
)

print("\nTF-IDF completed successfully!")
print("TF-IDF matrix shape:", tfidf_matrix.shape)


# =========================================================
# STEP 4: HAVERSINE DISTANCE FUNCTION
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
# STEP 5: GET USER INPUT
# =========================================================

user_craving = input(
    "\nWhat are you craving today? "
)

user_latitude = float(
    input("Enter your latitude: ")
)

user_longitude = float(
    input("Enter your longitude: ")
)

max_distance = float(
    input("Maximum search distance (km): ")
)

min_rating = float(
    input("Minimum restaurant rating: ")
)

print("\nYou entered:", user_craving)


# =========================================================
# STEP 6: CONVERT USER CRAVING INTO TF-IDF VECTOR
# =========================================================

user_vector = tfidf.transform(
    [user_craving]
)


# =========================================================
# STEP 7: CALCULATE COSINE SIMILARITY
# =========================================================

similarity_scores = cosine_similarity(
    user_vector,
    tfidf_matrix
).flatten()

df["similarity_score"] = similarity_scores


# =========================================================
# STEP 8: CALCULATE DISTANCE
# =========================================================

df["distance_km"] = df.apply(
    lambda row: haversine_distance(
        user_latitude,
        user_longitude,
        row["latitude"],
        row["longitude"]
    ),
    axis=1
)


# =========================================================
# STEP 9: FILTER BY DISTANCE AND RATING
# =========================================================

nearby_restaurants = df[
    (df["distance_km"] <= max_distance)
    & (df["rating"] >= min_rating)
].copy()


# =========================================================
# STEP 10: HARD PREFERENCE FILTERS
# =========================================================

craving_lower = user_craving.lower()


# -------------------------
# HALAL FILTER
# -------------------------

if "halal" in craving_lower:
    nearby_restaurants = nearby_restaurants[
        nearby_restaurants["halal"] == 1
    ]


# -------------------------
# VEGETARIAN FILTER
# -------------------------

if "vegetarian" in craving_lower:
    nearby_restaurants = nearby_restaurants[
        nearby_restaurants["vegetarian"] == 1
    ]


# -------------------------
# VEGAN FILTER
# -------------------------

if "vegan" in craving_lower:
    nearby_restaurants = nearby_restaurants[
        nearby_restaurants["vegan"] == 1
    ]


# -------------------------
# CUISINE FILTER
# -------------------------

cuisine_options = [
    "Japanese",
    "Chinese",
    "Thai",
    "Indian",
    "Italian",
    "Western",
    "Korean",
    "Cafe",
    "Dessert",
    "Bakery",
    "Seafood",
    "Malaysian",
    "Indonesian",
    "Vietnamese",
    "Middle Eastern",
    "Pakistani",
    "Mexican"
]

for cuisine in cuisine_options:

    if cuisine.lower() in craving_lower:

        nearby_restaurants = nearby_restaurants[
            nearby_restaurants["cuisine"] == cuisine
        ]

        break


# =========================================================
# STEP 11: NORMALIZE RATING
# =========================================================

nearby_restaurants["rating_score"] = (
    nearby_restaurants["rating"] / 5
)


# =========================================================
# STEP 12: CALCULATE DISTANCE SCORE
# =========================================================

# Close restaurant = score closer to 1
# Far restaurant = score closer to 0

nearby_restaurants["distance_score"] = (
    1
    - (
        nearby_restaurants["distance_km"]
        / max(max_distance, 0.001)
    )
)

nearby_restaurants["distance_score"] = (
    nearby_restaurants["distance_score"]
    .clip(0, 1)
)


# =========================================================
# STEP 13: CALCULATE FINAL EATMATCH SCORE
# =========================================================

# 60% = Craving similarity
# 25% = Restaurant rating
# 15% = Distance

nearby_restaurants["eatmatch_score"] = (
    nearby_restaurants["similarity_score"] * 0.60
    + nearby_restaurants["rating_score"] * 0.25
    + nearby_restaurants["distance_score"] * 0.15
)


# =========================================================
# STEP 14: GET TOP 5 RESTAURANTS
# =========================================================

recommendations = nearby_restaurants.sort_values(
    by="eatmatch_score",
    ascending=False
).head(5)


# =========================================================
# STEP 15: DISPLAY RESULTS
# =========================================================

print("\n======================================")
print("       TOP 5 EATMATCH RESULTS")
print("======================================\n")


if recommendations.empty:

    print(
        "No restaurants found that match "
        "your preferences."
    )

    print(
        "\nTry increasing your search distance "
        "or lowering the minimum rating."
    )


else:

    for rank, (_, restaurant) in enumerate(
        recommendations.iterrows(),
        start=1
    ):

        print(
            f"{rank}. "
            f"{restaurant['name']}"
        )

        print(
            f"   Cuisine: "
            f"{restaurant['cuisine']}"
        )

        print(
            f"   EatMatch Score: "
            f"{restaurant['eatmatch_score'] * 100:.2f}%"
        )

        print(
            f"   Craving Match: "
            f"{restaurant['similarity_score'] * 100:.2f}%"
        )

        print(
            f"   Rating: "
            f"{restaurant['rating']}"
        )

        print(
            f"   Distance: "
            f"{restaurant['distance_km']:.2f} km"
        )

        print(
            f"   Match features: "
            f"{restaurant['description']}"
        )

        print("--------------------------------------")
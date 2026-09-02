
import pandas as pd
import numpy as np
import re
from math import radians, sin, cos, sqrt, atan2

DATASET_PATH = "AI_Eat_Preference_Navigator_FINAL_SYNTHETIC.csv"
KEYWORDS_PATH = "craving_keywords.csv"

def load_data(dataset_path=DATASET_PATH, keywords_path=KEYWORDS_PATH):
    data = pd.read_csv(dataset_path)
    keywords = pd.read_csv(keywords_path)
    return data, keywords

def extract_preferences(user_text, keywords):
    """
    Convert natural-language craving text into structured preferences
    using the rule-based knowledge base in craving_keywords.csv.
    """
    text = str(user_text).lower().strip()
    prefs = {}

    # Match longer phrases first to reduce conflicts.
    temp = keywords.copy()
    temp["keyword_len"] = temp["keyword"].astype(str).str.len()
    temp = temp.sort_values("keyword_len", ascending=False)

    for _, row in temp.iterrows():
        keyword = str(row["keyword"]).lower().strip()
        attribute = str(row["attribute"]).strip()
        target = row["target_value"]

        # Whole-word / phrase-aware matching.
        pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
        if re.search(pattern, text):
            if attribute == "cuisine":
                prefs["cuisine"] = str(target)
            else:
                try:
                    prefs[attribute] = float(target)
                except ValueError:
                    prefs[attribute] = target

    # Simple budget parsing if user writes RM amount.
    # Example: "under RM20" or "budget rm 30"
    rm_match = re.search(r"(?:under|below|less than|max(?:imum)?|budget)?\s*rm\s*(\d+(?:\.\d+)?)", text)
    if rm_match:
        amount = float(rm_match.group(1))
        if amount <= 10:
            prefs["price_level"] = 1
        elif amount <= 20:
            prefs["price_level"] = 2
        elif amount <= 30:
            prefs["price_level"] = 3
        elif amount <= 50:
            prefs["price_level"] = 4
        else:
            prefs["price_level"] = 5
        prefs["budget_rm"] = amount

    return prefs

def haversine_km(lat1, lon1, lat2, lon2):
    """Distance between two latitude/longitude points in kilometres."""
    r = 6371.0
    p1, p2 = radians(lat1), radians(lat2)
    dp = radians(lat2 - lat1)
    dl = radians(lon2 - lon1)
    a = sin(dp/2)**2 + cos(p1) * cos(p2) * sin(dl/2)**2
    return 2 * r * atan2(sqrt(a), sqrt(1-a))

def numeric_similarity(value, target, max_scale=5):
    """
    Similarity from 0 to 1.
    Exact match = 1; farther values get lower scores.
    """
    if pd.isna(value) or target is None:
        return 0.0
    return max(0.0, 1.0 - abs(float(value) - float(target)) / max_scale)

def binary_match(value, target=1):
    if pd.isna(value):
        return 0.0
    return 1.0 if int(value) == int(target) else 0.0

def recommend(
    user_text,
    data,
    keywords,
    top_n=5,
    user_lat=None,
    user_lon=None,
    max_distance_km=None
):
    prefs = extract_preferences(user_text, keywords)
    work = data.copy()

    # Keep likely dining places only where this field exists.
    if "is_dining_place" in work.columns:
        work = work[work["is_dining_place"] == 1].copy()

    # Exclude closed businesses if status indicates closure.
    if "business_status" in work.columns:
        work = work[~work["business_status"].astype(str).str.lower().str.contains("closed")].copy()

    # Optional distance calculation/filtering.
    if user_lat is not None and user_lon is not None:
        work["distance_km"] = work.apply(
            lambda r: haversine_km(
                float(user_lat), float(user_lon),
                float(r["latitude"]), float(r["longitude"])
            ),
            axis=1
        )
        if max_distance_km is not None:
            work = work[work["distance_km"] <= max_distance_km].copy()
    else:
        work["distance_km"] = np.nan

    taste_attrs = ["spicy_level", "sweet_level", "sour_level", "savory_level", "bitter_level"]
    binary_attrs = ["crispy", "creamy", "cheesy", "soupy", "soft", "crunchy",
                    "healthy", "comfort_food", "quick_meal"]
    dietary_attrs = ["halal", "vegetarian", "vegan"]

    results = []

    for _, row in work.iterrows():
        craving_scores = []
        reasons = []

        # Taste preferences
        for attr in taste_attrs:
            if attr in prefs and attr in row:
                s = numeric_similarity(row[attr], prefs[attr], 5)
                craving_scores.append(s)
                if s >= 0.8:
                    reasons.append(attr.replace("_level", "").replace("_", " "))

        # Texture/mood preferences
        for attr in binary_attrs:
            if attr in prefs and attr in row:
                s = binary_match(row[attr], prefs[attr])
                craving_scores.append(s)
                if s == 1:
                    reasons.append(attr.replace("_", " "))

        craving_match = np.mean(craving_scores) if craving_scores else 0.5

        # Dietary requirements: treat explicitly requested dietary needs as hard-ish constraints.
        dietary_scores = []
        dietary_failed = False
        for attr in dietary_attrs:
            if attr in prefs:
                s = binary_match(row.get(attr, np.nan), prefs[attr])
                dietary_scores.append(s)
                if s == 0:
                    dietary_failed = True
        dietary_match = np.mean(dietary_scores) if dietary_scores else 1.0

        # Cuisine match
        if "cuisine" in prefs:
            cuisine_match = 1.0 if str(row.get("cuisine", "")).lower() == str(prefs["cuisine"]).lower() else 0.0
            if cuisine_match:
                reasons.append(str(prefs["cuisine"]) + " cuisine")
        else:
            cuisine_match = 0.5

        # Price match
        if "price_level" in prefs and "price_level" in row:
            price_match = numeric_similarity(row["price_level"], prefs["price_level"], 4)
        else:
            price_match = 0.5

        # Rating score
        rating = pd.to_numeric(row.get("rating", np.nan), errors="coerce")
        rating_score = (float(rating) / 5.0) if pd.notna(rating) else 0.5

        # Popularity score using log-scaled rating count
        rating_count = pd.to_numeric(row.get("rating_count", np.nan), errors="coerce")
        if pd.notna(rating_count) and rating_count >= 0:
            popularity_score = min(1.0, np.log1p(float(rating_count)) / np.log1p(10000))
        else:
            popularity_score = 0.5

        # Optional distance score: 1 nearby, approaches 0 at max distance.
        if pd.notna(row["distance_km"]):
            scale = max_distance_km if max_distance_km else 10.0
            distance_score = max(0.0, 1.0 - float(row["distance_km"]) / max(scale, 0.1))
        else:
            distance_score = 0.5

        final_score = (
            craving_match * 0.40 +
            dietary_match * 0.20 +
            cuisine_match * 0.15 +
            price_match * 0.10 +
            rating_score * 0.08 +
            popularity_score * 0.04 +
            distance_score * 0.03
        )

        # Strong penalty if an explicitly requested dietary requirement is not met.
        if dietary_failed:
            final_score *= 0.35

        results.append({
            "poi_id": row.get("poi_id"),
            "name": row.get("name"),
            "cuisine": row.get("cuisine"),
            "rating": row.get("rating"),
            "rating_count": row.get("rating_count"),
            "price_level": row.get("price_level"),
            "halal": row.get("halal"),
            "vegetarian": row.get("vegetarian"),
            "vegan": row.get("vegan"),
            "locality": row.get("locality", ""),
            "distance_km": row.get("distance_km"),
            "match_score": round(final_score * 100, 1),
            "why": ", ".join(dict.fromkeys(reasons)) if reasons else "overall preference match"
        })

    result_df = pd.DataFrame(results)
    if result_df.empty:
        return prefs, result_df

    result_df = result_df.sort_values(
        ["match_score", "rating"],
        ascending=[False, False]
    ).head(top_n).reset_index(drop=True)

    return prefs, result_df

def main():
    data, keywords = load_data()

    print("=" * 65)
    print("AI EAT PREFERENCE NAVIGATOR")
    print("=" * 65)
    print("Example: I want spicy and soupy halal Korean food under RM20")
    user_text = input("\nWhat are you craving today? ").strip()

    prefs, recommendations = recommend(
        user_text=user_text,
        data=data,
        keywords=keywords,
        top_n=5
    )

    print("\nDetected preferences:")
    print(prefs if prefs else "No specific keywords detected.")

    if recommendations.empty:
        print("\nNo recommendations found.")
        return

    print("\nTop recommendations:")
    for i, row in recommendations.iterrows():
        print(
            f"{i+1}. {row['name']} | {row['cuisine']} | "
            f"{row['match_score']}% match | Rating: {row['rating']} | "
            f"Why: {row['why']}"
        )

if __name__ == "__main__":
    main()

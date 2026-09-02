# =========================
# DATA FILE PATHS
# =========================

TRAINING_DATA_PATH = (
    "AI_Eat_Preference_Navigator_ML_BALANCED_500.csv"
)

RESTAURANT_DATA_PATH = (
    "AI_Eat_Preference_Navigator_FINAL_SYNTHETIC.csv"
)

CRAVING_RULES_PATH = "craving_keywords.csv"

MODEL_PATH = "random_forest_model.pkl"

FEATURES_PATH = "model_features.pkl"


# =========================
# TARGET COLUMN
# =========================

TARGET_COLUMN = "food_category"


# =========================
# MODEL FEATURES
# =========================

FEATURES = [
    "price_level",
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


# =========================
# RANDOM FOREST SETTINGS
# =========================

N_ESTIMATORS = 100

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# =========================
# RECOMMENDATION SETTINGS
# =========================

DEFAULT_MAX_DISTANCE = 10

DEFAULT_MIN_RATING = 4.0


# Final EatMatch score weights

SIMILARITY_WEIGHT = 0.45

RF_WEIGHT = 0.25

RATING_WEIGHT = 0.20

DISTANCE_WEIGHT = 0.10
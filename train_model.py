import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# =========================================================
# STEP 1: LOAD BALANCED DATASET
# =========================================================

df = pd.read_csv(
    "AI_Eat_Preference_Navigator_ML_BALANCED_500.csv"
)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nClass distribution:")
print(df["food_category"].value_counts())


# =========================================================
# STEP 2: DEFINE FEATURES AND TARGET
# =========================================================

features = [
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

X = df[features]

y = df["food_category"]

print("\nX shape:", X.shape)
print("y shape:", y.shape)


# =========================================================
# STEP 3: TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain/Test split completed!")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# =========================================================
# STEP 4: CREATE RANDOM FOREST
# =========================================================

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


# =========================================================
# STEP 5: TRAIN MODEL
# =========================================================

model.fit(
    X_train,
    y_train
)

print("\nRandom Forest training completed!")


# =========================================================
# STEP 6: MAKE PREDICTIONS
# =========================================================

y_pred = model.predict(
    X_test
)


# =========================================================
# STEP 7: ACCURACY
# =========================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print(
    "\nRandom Forest Accuracy:",
    round(accuracy * 100, 2),
    "%"
)


# =========================================================
# STEP 8: CLASSIFICATION REPORT
# =========================================================

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# =========================================================
# STEP 9: CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(
    xticks_rotation=45
)

plt.title(
    "Random Forest - Food Category Classification"
)

plt.tight_layout()

plt.savefig(
    "random_forest_confusion_matrix.png",
    dpi=300
)

plt.show()


# =========================================================
# STEP 10: FEATURE IMPORTANCE
# =========================================================

feature_importance = pd.DataFrame(
    {
        "Feature": features,
        "Importance": model.feature_importances_
    }
)

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)


# =========================================================
# STEP 11: SAVE MODEL
# =========================================================

joblib.dump(
    model,
    "random_forest_model.pkl"
)

joblib.dump(
    features,
    "model_features.pkl"
)

print("\nModel saved successfully!")
print("- random_forest_model.pkl")
print("- model_features.pkl")
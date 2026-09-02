# EatMatch - AI Eat Preference Navigator

EatMatch is an AI-based restaurant recommendation prototype that combines supervised machine learning with content-based recommendation techniques.

The system helps users discover restaurants based on their food cravings, dietary preferences, restaurant ratings, cuisine preferences, and geographical location.

---

## Project Objectives

The main objectives of EatMatch are to:

- Predict a broad food category based on user food preferences.
- Match user cravings with restaurant characteristics.
- Filter restaurants using dietary, cuisine, rating, and distance requirements.
- Rank the Top 5 restaurant recommendations using an AI-enhanced EatMatch score.

---

## Machine Learning Approach

EatMatch uses a **Random Forest Classifier** for multiclass classification.

The model predicts one of five food categories:

- Cafe & Desserts
- East Asian
- South Asian
- Southeast Asian
- Western & European

The model is trained using **18 food-preference features**.

---

## Recommendation Techniques

The recommendation system combines:

- Random Forest category probability
- TF-IDF text vectorization
- Cosine Similarity
- Haversine geographical distance
- Restaurant rating
- Dietary and cuisine filters

The final EatMatch score uses:

- 45% craving similarity
- 25% Random Forest category probability
- 20% restaurant rating
- 10% distance score

---

## Project Structure

```text
EatMatch-AI-Navigator/
│
├── src/
│   ├── config.py
│   ├── data_pipeline.py
│   ├── model.py
│   ├── training.py
│   ├── evaluation.py
│   └── recommender.py
│
├── EatMatch.ipynb
├── AI_Eat_Preference_Navigator_ML_BALANCED_500.csv
├── AI_Eat_Preference_Navigator_FINAL_SYNTHETIC.csv
├── craving_keywords.csv
├── random_forest_model.pkl
├── model_features.pkl
└── README.md

## Team Responsibilities

### Lead Data Scientist

- Project coordination
- Central configuration
- Module integration
- GitHub management
- Final Jupyter Notebook orchestration
- Final reproducibility testing

### Data Scientist 1

- Data loading
- Data sanity checks
- Feature and target preparation
- Data integrity validation
- Dataset splitting

### Data Scientist 2

- Random Forest model architecture
- Training pipeline
- Model persistence
- Evaluation metrics
- Ground truth vs predicted labels
- Prediction confidence
- Confusion matrix
- Feature importance

### Data Scientist 3

- Restaurant description generation
- TF-IDF vectorization
- Cosine Similarity
- Haversine distance
- Craving keyword conversion
- AI-enhanced recommendation ranking
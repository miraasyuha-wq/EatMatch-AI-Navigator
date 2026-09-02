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

A stratified **70/15/15 train-validation-test split** is used to preserve the balanced class distribution.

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

The weighting values are heuristic prototype settings and are not learned from user behaviour.

---

## Project Structure

```text
EatMatch-AI-Navigator/
│
├── notebooks/
│   └── EatMatch_Final_Report.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── model.py
│   ├── training.py
│   ├── evaluation.py
│   └── recommender.py
│
├── AI_Eat_Preference_Navigator_ML_BALANCED_500.csv
├── AI_Eat_Preference_Navigator_FINAL_SYNTHETIC.csv
├── craving_keywords.csv
├── eatmatch_locations.csv
├── random_forest_model.pkl
├── model_features.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

---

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
- Required column validation
- Feature and target preparation
- Data integrity validation
- Stratified train-validation-test splitting

### Data Scientist 2

- Random Forest model architecture
- Training pipeline
- Model persistence
- Evaluation metrics
- Ground truth vs predicted labels
- Prediction confidence
- Classification report
- Confusion matrix
- Feature importance

### Data Scientist 3

- Restaurant description generation
- TF-IDF vectorization
- Cosine Similarity
- Haversine distance
- Craving keyword conversion
- AI-enhanced recommendation ranking

---

## Model Evaluation

The final Random Forest model was evaluated using a stratified **70/15/15 train-validation-test split**.

- Training samples: **350**
- Validation samples: **75**
- Test samples: **75**
- Validation Accuracy: **60.00%**
- Test Accuracy: **62.67%**
- Correct Test Predictions: **47 out of 75**

The strongest classification performance was observed for **Cafe & Desserts**, with 13 out of 15 test samples correctly classified.

**East Asian** was the most challenging category, with 3 out of 15 samples correctly classified.

The results are based on a balanced synthetic prototype dataset and should not be interpreted as real-world restaurant classification performance.

---

## Feature Importance

The most influential Random Forest features in the final model include:

1. `spicy_level`
2. `sour_level`
3. `savory_level`
4. `sweet_level`
5. `price_level`

These importance scores describe how the Random Forest used the available synthetic features and do not imply causal relationships.

---

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Open the final Jupyter Notebook

```text
notebooks/EatMatch_Final_Report.ipynb
```

### 3. Run the notebook

Restart the Jupyter kernel and select **Run All** to execute the complete workflow from:

```text
Data Loading
    ↓
Sanity Checks
    ↓
Train / Validation / Test Split
    ↓
Random Forest Training
    ↓
Model Evaluation
    ↓
Feature Importance
    ↓
TF-IDF Recommendation Setup
    ↓
Location and Distance Processing
    ↓
AI-Enhanced Restaurant Ranking
    ↓
Interactive EatMatch Demo
```

---

## Limitations

- The food-preference attributes are synthetically generated for prototype development.
- Restaurant and dietary attributes should not be interpreted as fully verified real-world information.
- The Random Forest predicts only five broad food categories.
- Some categories contain overlapping feature patterns that can lead to misclassification.
- Haversine distance represents straight-line geographical distance rather than actual road distance.
- Recommendation weights are manually defined rather than learned from user behaviour.

---

## Future Improvements

Future development could include:

- Verified real-world restaurant and menu data
- Real user preference and feedback data
- Larger and more diverse training datasets
- Improved feature engineering
- Learned recommendation weights
- Real routing or travel-time APIs
- User interaction feedback such as likes, dislikes, and clicks
- Evaluation of additional machine-learning approaches on real-world data

---

## Technologies Used

- Python
- Jupyter Notebook
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Joblib
- ipywidgets
- Git
- GitHub

---

## Final Project Status

EatMatch provides an end-to-end modular AI prototype integrating supervised Random Forest classification with content-based restaurant recommendation and an interactive Jupyter demonstration.
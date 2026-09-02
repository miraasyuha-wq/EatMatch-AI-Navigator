import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def predict_labels(model, X_test):
    """
    Generate predicted labels.
    """
    return model.predict(X_test)


def calculate_accuracy(y_test, y_pred):
    """
    Calculate model accuracy.
    """
    return accuracy_score(y_test, y_pred)


def get_classification_report(y_test, y_pred):
    """
    Generate classification report.
    """
    return classification_report(
        y_test,
        y_pred,
        zero_division=0
    )


def create_prediction_table(
    model,
    X_test,
    y_test,
    y_pred
):
    """
    Create a table containing ground truth,
    predicted label, confidence, and correctness.
    """
    probabilities = model.predict_proba(X_test)

    confidence = probabilities.max(axis=1)

    comparison = pd.DataFrame({
        "Ground Truth": y_test.values,
        "Predicted Label": y_pred,
        "Confidence (%)": (
            confidence * 100
        ).round(2)
    })

    comparison["Correct"] = (
        comparison["Ground Truth"]
        == comparison["Predicted Label"]
    )

    return comparison


def plot_confusion_matrix(
    model,
    y_test,
    y_pred
):
    """
    Display the confusion matrix.
    """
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
    plt.show()


def get_feature_importance(
    model,
    features
):
    """
    Return feature importance as a sorted table.
    """
    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    })

    return importance_df.sort_values(
        by="Importance",
        ascending=False
    )
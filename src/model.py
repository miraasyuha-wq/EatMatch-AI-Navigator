from sklearn.ensemble import RandomForestClassifier


def create_random_forest(
    n_estimators=100,
    random_state=42
):
    """
    Create and return a Random Forest classifier.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state
    )

    return model
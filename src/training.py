import joblib


def train_model(model, X_train, y_train):
    """
    Train the machine learning model using training data.
    """
    model.fit(X_train, y_train)

    return model


def save_model(model, file_path):
    """
    Save the trained model to a file.
    """
    joblib.dump(model, file_path)

    print(f"Model saved to: {file_path}")
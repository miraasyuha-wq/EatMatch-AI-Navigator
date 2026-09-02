import pandas as pd
from sklearn.model_selection import train_test_split


def load_dataset(file_path):
    """
    Load a CSV dataset.
    """
    return pd.read_csv(file_path)


def sanity_check(df, target_column):
    """
    Perform basic data sanity checks.
    """
    print("Dataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nClass distribution:")
    print(df[target_column].value_counts())


def prepare_features_and_target(df, features, target_column):
    """
    Separate input features X and target y.
    """
    X = df[features]
    y = df[target_column]

    return X, y


def split_dataset(
    X,
    y,
    test_size=0.20,
    random_state=42
):
    """
    Perform stratified train-test split.
    """
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )


def validate_required_columns(df, required_columns):
    """
    Check that all required columns exist in the dataset.
    """
    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    print("Required column validation passed!")
    return True
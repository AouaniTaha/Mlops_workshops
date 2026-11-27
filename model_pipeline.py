import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 2. Prepare the data


def prepare_data(data_filename):
    """
    Load and preprocess the customer churn dataset.
    """

    df = pd.read_csv(data_filename)

    # Encode Gender
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Remove unnecessary columns
    columns_to_drop = ["Surname", "Geography"]
    df = df.drop(columns_to_drop, axis=1)

    # Separate features and target
    X = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    # Remove unnecessary identifiers
    X = X.drop(columns=["RowNumber", "CustomerId"])
    # Split data into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    return x_train, x_test, y_train, y_test


# 3. Train the model


def train_model(x_train, y_train):
    """
    Train the Random Forest classification model.
    """

    rf = RandomForestClassifier(n_estimators=100, random_state=42)

    rf.fit(x_train, y_train)

    return rf


# 4. Evaluate the model


def evaluate_model(model, x_test, y_test):
    """
    Evaluate the model using accuracy,
    confusion matrix and classification report.
    """

    # Make predictions
    y_pred = model.predict(x_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy score:", accuracy * 100, "%")

    # Confusion matrix
    matrix = confusion_matrix(y_test, y_pred)

    print("\nConfusion Matrix:")
    print(matrix)

    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return accuracy, matrix


# 5. Save the trained model


def save_model(model, filename="classifier.joblib"):
    """
    Save the trained model using joblib.
    """

    joblib.dump(model, filename)

    print("Model saved successfully:", filename)


# 6. Load a saved model


def load_model(filename="classifier.joblib"):
    """
    Load a previously saved model.
    """

    model = joblib.load(filename)

    print("Model loaded successfully:", filename)

    return model

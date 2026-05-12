import os
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = "data/churn.csv"
MODEL_NAME = "churn_model"


def main():
    df = pd.read_csv(DATA_PATH)

    target = "churn"
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = ["tenure", "monthly_charges", "total_charges"]
    categorical_features = ["contract_type", "internet_service"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    mlflow.set_experiment("churn_prediction")

    with mlflow.start_run():
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        prediction_probs = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        roc_auc = roc_auc_score(y_test, prediction_probs)

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("max_depth", 5)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("roc_auc", roc_auc)

        os.makedirs("models", exist_ok=True)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path=MODEL_NAME,
        )

        mlflow.sklearn.save_model(
            sk_model=pipeline,
            path=f"models/{MODEL_NAME}",
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"Model saved to models/{MODEL_NAME}")


if __name__ == "__main__":
    main()
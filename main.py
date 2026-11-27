# ==========================================
# MAIN - CUSTOMER CHURN PREDICTION
# ==========================================

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():

    # Create command-line arguments
    parser = argparse.ArgumentParser(description="Customer Churn Prediction Pipeline")

    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Path to the dataset"
    )

    parser.add_argument(
        "--model", default="classifier.joblib", help="Path to save or load the model"
    )

    args = parser.parse_args()

    # Step 1: Prepare data
    print("\n1. Preparing data...")
    x_train, x_test, y_train, y_test = prepare_data(args.data)

    # Step 2: Train model
    print("\n2. Training model...")
    model = train_model(x_train, y_train)

    # Step 3: Evaluate model
    print("\n3. Evaluating model...")
    evaluate_model(model, x_test, y_test)

    # Step 4: Save model
    print("\n4. Saving model...")
    save_model(model, args.model)

    # Step 5: Load model
    print("\n5. Loading model...")
    load_model(args.model)

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    main()

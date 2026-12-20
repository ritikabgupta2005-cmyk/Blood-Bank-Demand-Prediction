
# Import required libraries
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

#Load testing data
test_data = pd.read_csv("data/test_data.csv")

#Separate input features and actual target
X_test = test_data.drop(columns=["PredictedBloodDemand"])
y_test = test_data["PredictedBloodDemand"]

#Define saved model files
model_files = {
    "Linear Regression": "models/linear_regression.pkl",
    "Decision Tree": "models/decision_tree.pkl",
    "Random Forest": "models/random_forest.pkl",
    "Gradient Boosting": "models/gradient_boosting.pkl"
}

#Create an empty list for results
results = []

#Evaluate each model
for name, file_path in model_files.items():

    # Load trained model
    model = joblib.load(file_path)

    # Predict blood demand
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

#Create comparison table
results_df = pd.DataFrame(results)

# Sort models by MAE (lowest error first)
results_df = results_df.sort_values(
    by="MAE"
).reset_index(drop=True)

#Display results
print("\nMODEL EVALUATION RESULTS")
print(results_df.to_string(index=False))

#Identify the best model by MAE
best_model_name = results_df.iloc[0]["Model"]

print("\nBest model based on MAE:", best_model_name)

#Save evaluation results
results_df.to_csv(
    "reports/model_evaluation_results.csv",
    index=False
)

print("\nEvaluation results saved successfully!")

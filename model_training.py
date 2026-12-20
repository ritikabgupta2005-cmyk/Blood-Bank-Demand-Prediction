
#Import required libraries
import pandas as pd
import joblib
import os

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

#Load feature-engineered dataset
df = pd.read_csv("data/feature_engineered_blood_demand.csv")

print("Dataset loaded successfully!")

#Separate input features and target
X = df.drop(
    columns=["Date", "PredictedBloodDemand"]
)

y = df["PredictedBloodDemand"]

#Split data chronologically (80:20)
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

#Create machine learning models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
}

#Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

#Train and save each model
for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"

    joblib.dump(model, "models/" + filename)

    print(name, "trained and saved successfully!")

#Save testing data for evaluation
test_data = X_test.copy()

test_data["PredictedBloodDemand"] = y_test

test_data.to_csv(
    "data/test_data.csv",
    index=False
)

#Save feature column names
joblib.dump(
    list(X.columns),
    "models/feature_columns.pkl"
)

print("\nTraining completed successfully!")
print("All trained models saved in the models folder.")

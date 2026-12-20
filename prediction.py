
import pandas as pd
import joblib

#Load the best trained model
model = joblib.load("models/linear_regression.pkl")

#Load the original feature column order
feature_columns = joblib.load("models/feature_columns.pkl")


#Create prediction function
def predict_blood_demand(input_data):

    # Convert input dictionary into a DataFrame
    input_df = pd.DataFrame([input_data])

    # Arrange columns in the same order as training
    input_df = input_df[feature_columns]

    # Predict blood demand
    prediction = model.predict(input_df)

    # Return predicted demand
    return round(float(prediction[0]), 2)


#Test with sample input
if __name__ == "__main__":

    sample_input = {
        "DayOfWeek": 2,
        "Month": 6,
        "Population": 170000,
        "Events": 0,
        "HistoricalBloodUsage": 200,
        "HospitalAdmissions": 150,
        "BloodDonorsAvailable": 100,
        "Temperature": 28.5,
        "Year": 2025,
        "Day": 15,
        "DayOfYear": 166,
        "Quarter": 2,
        "IsWeekend": 0
    }

    result = predict_blood_demand(sample_input)

    print("\nBlood Demand Prediction")
    print("Predicted blood demand:", result)

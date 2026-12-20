
import pandas as pd

#Load the cleaned dataset
df = pd.read_csv("data/cleaned_blood_demand.csv")

#Convert Date into datetime format
df["Date"] = pd.to_datetime(df["Date"])

#Sort data by date
df = df.sort_values(by="Date").reset_index(drop=True)

#Extract year from Date
df["Year"] = df["Date"].dt.year

#Extract day of the month
df["Day"] = df["Date"].dt.day

#Extract day number within the year
df["DayOfYear"] = df["Date"].dt.dayofyear

#Extract quarter
df["Quarter"] = df["Date"].dt.quarter

#Create weekend feature
# 5 = Saturday and 6 = Sunday
df["IsWeekend"] = df["DayOfWeek"].isin([5, 6]).astype(int)

#Display the updated dataset
print("Feature engineering completed!")

print("\nFirst five rows:")
print(df.head())

print("\nUpdated dataset shape:")
print(df.shape)

print("\nNew column names:")
print(df.columns.tolist())

#Save feature-engineered dataset
df.to_csv(
    "data/feature_engineered_blood_demand.csv",
    index=False
)

print("\nFeature-engineered dataset saved successfully!")

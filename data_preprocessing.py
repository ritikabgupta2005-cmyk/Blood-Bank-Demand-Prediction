
import pandas as pd

#Load the original dataset
df = pd.read_csv("data/synthetic_blood_demand_data.csv")

print("Original dataset shape:", df.shape)

#Check duplicate records
print("\nDuplicate records:")
print(df.duplicated().sum())

#Remove duplicate records
df = df.drop_duplicates()

#Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

#Remove records where Date could not be converted
df = df.dropna(subset=["Date"])

#Check missing values
print("\nMissing values before handling:")
print(df.isnull().sum())

#Handle missing values in numeric columns
numeric_columns = df.select_dtypes(include=["number"]).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())

#Handle missing values in non-numeric columns
categorical_columns = df.select_dtypes(include=["object"]).columns

for column in categorical_columns:
    if df[column].isnull().sum() > 0:
        df[column] = df[column].fillna(df[column].mode()[0])

#Sort records by date
df = df.sort_values(by="Date").reset_index(drop=True)

#Identify outliers using IQR
print("\nOutlier analysis:")

for column in numeric_columns:
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = df[
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    ]

    print(column, ":", len(outliers), "possible outliers")

#Check final missing values
print("\nMissing values after handling:")
print(df.isnull().sum())

#Save cleaned dataset
df.to_csv("data/cleaned_blood_demand.csv", index=False)

print("\nCleaned dataset shape:", df.shape)
print("\nData preprocessing completed successfully!")

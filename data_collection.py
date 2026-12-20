
#Import pandas
import pandas as pd

#Specifying the dataset path
file_path = "data/synthetic_blood_demand_data.csv"

#Load the dataset
df = pd.read_csv(file_path)

#To Display a success message
print("Dataset loaded successfully!")

#To Display the first five rows
print("\nFirst five rows:")
print(df.head())

#To Display the number of rows and columns
print("\nDataset shape:")
print(df.shape)

#To Display column names
print("\nColumn names:")
print(df.columns)

#To Display dataset information
print("\nDataset information:")
df.info()

#To Check missing values
print("\nMissing values:")
print(df.isnull().sum())

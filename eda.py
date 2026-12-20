
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create reports folder if it does not exist
os.makedirs("reports", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("data/cleaned_blood_demand.csv")

# Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"])

print("Dataset loaded for EDA!")

print("\nDataset summary:")
print(df.describe())


# Check Events column
print("\nEvents column analysis:")
print(df["Events"].describe())

print("\nEvents value counts:")
print(df["Events"].value_counts())


# Blood demand over time

plt.figure(figsize=(12, 5))

plt.plot(
    df["Date"],
    df["PredictedBloodDemand"]
)

plt.title("Blood Demand Over Time")
plt.xlabel("Date")
plt.ylabel("Predicted Blood Demand")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/blood_demand_trend.png")
plt.show()


# Monthly average blood demand

monthly_demand = df.groupby("Month")[
    "PredictedBloodDemand"
].mean()

plt.figure(figsize=(10, 5))

sns.barplot(
    x=monthly_demand.index,
    y=monthly_demand.values
)

plt.title("Average Blood Demand by Month")
plt.xlabel("Month")
plt.ylabel("Average Blood Demand")
plt.tight_layout()

plt.savefig("reports/monthly_blood_demand.png")
plt.show()


# Blood demand distribution

plt.figure(figsize=(10, 5))

sns.histplot(
    df["PredictedBloodDemand"],
    bins=30,
    kde=True
)

plt.title("Distribution of Blood Demand")
plt.xlabel("Predicted Blood Demand")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("reports/blood_demand_distribution.png")
plt.show()


# Historical usage vs blood demand

plt.figure(figsize=(10, 5))

sns.scatterplot(
    data=df,
    x="HistoricalBloodUsage",
    y="PredictedBloodDemand"
)

plt.title("Historical Usage vs Blood Demand")
plt.xlabel("Historical Blood Usage")
plt.ylabel("Predicted Blood Demand")
plt.tight_layout()

plt.savefig("reports/historical_usage_vs_demand.png")
plt.show()


# Correlation heatmap

numeric_df = df.select_dtypes(include=["number"])

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig("reports/correlation_heatmap.png")
plt.show()


# Events column investigation (Corrected)

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=df,
    x="Events",
    order=sorted(df["Events"].dropna().unique())
)

# Display count values above bars
ax.bar_label(ax.containers[0])

plt.title("Events Distribution")
plt.xlabel("Events (0 = No Event, 1 = Event)")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig("reports/events_distribution.png")
plt.show()


print("\nEDA completed successfully!")

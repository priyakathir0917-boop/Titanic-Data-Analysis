import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#1. Load Dataset

data = pd.read_csv("titanic1.csv")

print("TITANIC DATASET ANALYSIS")
print("========================")

#2. Explore Dataset

print("\nFirst 5 Rows:")
print(data.head())

print("\nDataset Information:")
data.info()

print("\nStatistical Summary:")
print(data.describe())

#3. Check Missing Values

print("\nMissing Values:")
print(data.isnull().sum())

#4. Remove Duplicate Records

data = data.drop_duplicates()

#5. Handle Missing Values

data["age"] = data["age"].fillna(data["age"].median())
data["embarked"] = data["embarked"].fillna(
data["embarked"].mode()[0]
)

data["embark_town"] = data["embark_town"].fillna(
data["embark_town"].mode()[0]
)

data["deck"] = data["deck"].fillna("Unknown")

#6. Filter Survived Passengers

survived = data[data["survived"] == 1]

print("\nSurvived Passengers:")
print(survived.head())

#7. Sort Passengers by Age

sorted_data = data.sort_values(by="age")

print("\nPassengers Sorted by Age:")
print(sorted_data[["who", "age"]].head())

#8. Group and Aggregate

print("\nSurvival Rate by Gender:")
print(data.groupby("sex")["survived"].mean())

print("\nAverage Fare by Class:")
print(data.groupby("pclass")["fare"].mean())

#9. Relationship Analysis

print("\nCorrelation Analysis:")
print(data[["survived", "age", "fare", "pclass"]].corr())

#10. Survival Count Graph

plt.figure(figsize=(7, 5))
data["survived"].value_counts().sort_index().plot(kind="bar")
plt.title("Titanic Survival Count")
plt.xlabel("Survival (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("survival_count.png")
plt.show()

#11. Gender Survival Graph

plt.figure(figsize=(7, 5))
data.groupby("sex")["survived"].mean().plot(kind="bar")
plt.title("Survival Rate by Gender")
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.savefig("gender_survival.png")
plt.show()

#12. Age Distribution Graph

plt.figure(figsize=(7, 5))
plt.hist(data["age"], bins=20)
plt.title("Passenger Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("age_distribution.png")
plt.show()

#13. Save Cleaned Dataset

data.to_csv("cleaned_titanic1.csv", index=False)

#14. Final Summary

print("\nDATA ANALYSIS SUMMARY")
print("=====================")
print("Total Passengers:", len(data))
print("Survived Passengers:", data["survived"].sum())
print("Survival Rate:", round(data["survived"].mean() * 100, 2), "%")
print("Average Age:", round(data["age"].mean(), 2))

print("\nAnalysis Completed Successfully!")
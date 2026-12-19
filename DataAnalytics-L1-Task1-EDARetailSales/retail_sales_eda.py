
# ============================================================
# OASIS INFOBYTE - DATA ANALYTICS INTERNSHIP
# LEVEL 1 - TASK 1
# EXPLORATORY DATA ANALYSIS (EDA) ON RETAIL SALES DATA
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

file_name = "Task1\\retail_sales_dataset.csv"

if not os.path.exists(file_name):
    raise FileNotFoundError(
        f"Dataset '{file_name}' not found. "
        "Place the CSV file in the same folder as this Python script."
    )

df = pd.read_csv(file_name)

print("\n========== RETAIL SALES DATASET ==========")
print(df.head())

# ------------------------------------------------------------
# 2. UNDERSTANDING THE DATA
# ------------------------------------------------------------

print("\n========== DATASET INFORMATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# ------------------------------------------------------------
# 3. DATA CLEANING
# ------------------------------------------------------------

print("\n========== DATA CLEANING ==========")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

# Convert numeric columns
numeric_columns = [
    "Transaction ID",
    "Age",
    "Quantity",
    "Price per Unit",
    "Total Amount"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Remove rows with invalid essential values
df = df.dropna(
    subset=[
        "Transaction ID",
        "Date",
        "Customer ID",
        "Age",
        "Product Category",
        "Quantity",
        "Price per Unit"
    ]
)

# Recalculate Total Amount to ensure consistency
df["Total Amount"] = df["Quantity"] * df["Price per Unit"]

print("\nCleaned Dataset:")
print(df.head())

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ------------------------------------------------------------
# 4. EXPLORATORY DATA ANALYSIS
# ------------------------------------------------------------

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# Total transactions
total_transactions = df["Transaction ID"].nunique()

# Total sales
total_sales = df["Total Amount"].sum()

# Average transaction amount
average_sales = df["Total Amount"].mean()

# Total quantity sold
total_quantity = df["Quantity"].sum()

# Total customers
total_customers = df["Customer ID"].nunique()

# Average customer age
average_age = df["Age"].mean()

print("\nTotal Transactions:", total_transactions)
print("Total Sales:", total_sales)
print("Average Transaction Amount:", round(average_sales, 2))
print("Total Quantity Sold:", total_quantity)
print("Total Customers:", total_customers)
print("Average Customer Age:", round(average_age, 2))

# ------------------------------------------------------------
# 5. SALES ANALYSIS BY PRODUCT CATEGORY
# ------------------------------------------------------------

print("\n========== SALES BY PRODUCT CATEGORY ==========")

category_sales = (
    df.groupby("Product Category")["Total Amount"]
    .sum()
    .sort_values(ascending=False)
)

print(category_sales)

# Quantity sold by category
category_quantity = (
    df.groupby("Product Category")["Quantity"]
    .sum()
    .sort_values(ascending=False)
)

print("\nQuantity Sold by Category:")
print(category_quantity)

# ------------------------------------------------------------
# 6. SALES ANALYSIS BY GENDER
# ------------------------------------------------------------

print("\n========== SALES BY GENDER ==========")

gender_sales = df.groupby("Gender")["Total Amount"].sum()

print(gender_sales)

gender_transactions = df.groupby("Gender")[
    "Transaction ID"
].nunique()

print("\nTransactions by Gender:")
print(gender_transactions)

# ------------------------------------------------------------
# 7. AGE GROUP ANALYSIS
# ------------------------------------------------------------

print("\n========== AGE GROUP ANALYSIS ==========")

df["Age Group"] = pd.cut(
    df["Age"],
    bins=[0, 20, 30, 40, 50, 60, 100],
    labels=[
        "Below 20",
        "20-30",
        "31-40",
        "41-50",
        "51-60",
        "Above 60"
    ],
    include_lowest=True
)

age_group_sales = df.groupby(
    "Age Group", observed=False
)["Total Amount"].sum()

print(age_group_sales)

# ------------------------------------------------------------
# 8. MONTHLY SALES ANALYSIS
# ------------------------------------------------------------

print("\n========== MONTHLY SALES ==========")

df["Month"] = df["Date"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("Month")["Total Amount"]
    .sum()
    .sort_index()
)

print(monthly_sales)

# ------------------------------------------------------------
# 9. TOP CUSTOMERS
# ------------------------------------------------------------

print("\n========== TOP 5 CUSTOMERS ==========")

top_customers = (
    df.groupby("Customer ID")["Total Amount"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
)

print(top_customers)

# ------------------------------------------------------------
# 10. CORRELATION ANALYSIS
# ------------------------------------------------------------

print("\n========== CORRELATION ANALYSIS ==========")

correlation = df[
    ["Age", "Quantity", "Price per Unit", "Total Amount"]
].corr()

print(correlation)

# ------------------------------------------------------------
# 11. DATA VISUALIZATION
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")

# Chart 1: Sales by Product Category
plt.figure(figsize=(9, 5))

sns.barplot(
    x=category_sales.index,
    y=category_sales.values
)

plt.title("Total Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Sales")
plt.tight_layout()
plt.show()

# Chart 2: Sales by Gender
plt.figure(figsize=(7, 5))

gender_sales.plot(
    kind="pie",
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sales Distribution by Gender")
plt.ylabel("")
plt.tight_layout()
plt.show()

# Chart 3: Monthly Sales Trend
plt.figure(figsize=(11, 5))

monthly_sales.plot(
    kind="line",
    marker="o"
)

plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Chart 4: Age Distribution
plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="Age",
    bins=10,
    kde=True
)

plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# Chart 5: Quantity Sold by Product Category
plt.figure(figsize=(9, 5))

sns.barplot(
    x=category_quantity.index,
    y=category_quantity.values
)

plt.title("Quantity Sold by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Total Quantity")
plt.tight_layout()
plt.show()

# Chart 6: Sales by Age Group
plt.figure(figsize=(9, 5))

age_group_sales.plot(kind="bar")

plt.title("Total Sales by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# Chart 7: Correlation Heatmap
plt.figure(figsize=(8, 5))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# 12. SAVE CLEANED DATASET
# ------------------------------------------------------------

df.to_csv("cleaned_retail_sales_dataset.csv", index=False)

print("\nCleaned dataset saved successfully!")

# ------------------------------------------------------------
# 13. FINAL SUMMARY
# ------------------------------------------------------------

print("\n========== FINAL ANALYSIS SUMMARY ==========")

print("Total Transactions:", total_transactions)
print("Total Customers:", total_customers)
print("Total Sales:", total_sales)
print("Average Sales:", round(average_sales, 2))
print("Total Quantity Sold:", total_quantity)

print("\nHighest Sales Category:")
print(category_sales.idxmax())

print("\nHighest Sales Gender:")
print(gender_sales.idxmax())

print("\nHighest Sales Month:")
print(monthly_sales.idxmax())

print("\n========== EDA COMPLETED SUCCESSFULLY ==========")


# ==================================================================
# OASIS INFOBYTE - DATA ANALYTICS INTERNSHIP
# LEVEL 1 - TASK 2
# CUSTOMER SEGMENTATION ANALYSIS
#
# RFM ANALYSIS + K-MEANS CLUSTERING
#
# Dataset: customer_orders.csv
# ==================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import warnings
warnings.filterwarnings("ignore")


# ==================================================================
# 1. PROJECT CONFIGURATION
# ==================================================================

BASE_PATH = Path(
    r"C:\Users\Radhika\Downloads\^_____^Study\internship\Task2"
)

OUTPUT_PATH = BASE_PATH / "output"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

DATASET_PATH = BASE_PATH / "customer_orders.csv"

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 120


# ==================================================================
# 2. LOAD DATASET
# ==================================================================

print("\n" + "=" * 65)
print("CUSTOMER SEGMENTATION ANALYSIS")
print("=" * 65)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Please save your CSV as customer_orders.csv."
    )

df = pd.read_csv(DATASET_PATH)

print("\n========== FIRST FIVE RECORDS ==========")
print(df.head())

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()


# ==================================================================
# 3. DATA CLEANING
# ==================================================================

print("\n========== DATA CLEANING ==========")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

df = df.drop_duplicates().copy()

# Convert dates
df["OrderDate"] = pd.to_datetime(
    df["OrderDate"],
    errors="coerce"
)

df["SignupDate"] = pd.to_datetime(
    df["SignupDate"],
    errors="coerce"
)

# Convert numerical columns
numeric_columns = [
    "Quantity",
    "Discount",
    "Age",
    "UnitPrice",
    "Sales",
    "OrderValue"
]

for column in numeric_columns:
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# Standardize customer IDs
df["CustomerID"] = (
    df["CustomerID"]
    .astype("string")
    .str.strip()
)

# Remove records missing essential information
df = df.dropna(
    subset=[
        "OrderID",
        "CustomerID",
        "OrderDate",
        "Sales"
    ]
).copy()

# Remove invalid transactions
df = df[
    (df["Sales"] >= 0) &
    (df["Quantity"] > 0)
].copy()

# Analyze completed orders only
if "Status" in df.columns:

    print("\nOrder Status Distribution:")
    print(df["Status"].value_counts(dropna=False))

    df["Status"] = df["Status"].astype(str).str.strip()

    completed = df[
        df["Status"].str.casefold() == "completed"
    ].copy()

    if completed.empty:
        raise ValueError(
            "No Completed orders found. "
            "Check the Status values in your dataset."
        )

    df = completed

print("\nCleaned Dataset Shape:", df.shape)


# ==================================================================
# 4. DATA QUALITY CHECKS
# ==================================================================

print("\n========== DATA QUALITY ANALYSIS ==========")

# Check signup dates occurring after order dates
invalid_signup_dates = df[
    df["SignupDate"].notna() &
    (df["SignupDate"] > df["OrderDate"])
]

print(
    "\nOrders occurring before customer signup:",
    len(invalid_signup_dates)
)

# Check repeated customer/order combinations
print(
    "Unique Customers:",
    df["CustomerID"].nunique()
)

print(
    "Unique Orders:",
    df["OrderID"].nunique()
)

# Save data quality report
quality_report = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Missing Values",
        "Duplicate Records Before Cleaning",
        "Unique Customers",
        "Unique Orders",
        "Orders Before Signup Date"
    ],
    "Value": [
        len(df),
        int(df.isnull().sum().sum()),
        int(pd.read_csv(DATASET_PATH).duplicated().sum()),
        df["CustomerID"].nunique(),
        df["OrderID"].nunique(),
        len(invalid_signup_dates)
    ]
})

quality_report.to_csv(
    OUTPUT_PATH / "data_quality_report.csv",
    index=False
)


# ==================================================================
# 5. DESCRIPTIVE STATISTICS
# ==================================================================

print("\n========== DESCRIPTIVE STATISTICS ==========")

print(df.describe(include="all"))

total_sales = df["Sales"].sum()

total_orders = df["OrderID"].nunique()

total_customers = df["CustomerID"].nunique()

average_order_value = total_sales / total_orders

average_purchase_frequency = (
    total_orders / total_customers
)

print("\nTotal Sales:", round(total_sales, 2))

print("Total Orders:", total_orders)

print("Total Customers:", total_customers)

print(
    "Average Purchase Value:",
    round(average_order_value, 2)
)

print(
    "Average Orders per Customer:",
    round(average_purchase_frequency, 2)
)


# ==================================================================
# 6. CUSTOMER-LEVEL RFM ANALYSIS
# ==================================================================

print("\n========== RFM ANALYSIS ==========")

# Reference date: one day after last recorded order
reference_date = (
    df["OrderDate"].max() + pd.Timedelta(days=1)
)

# Group all product rows belonging to the same customer
rfm = df.groupby("CustomerID").agg(

    Recency=(
        "OrderDate",
        lambda dates: (
            reference_date - dates.max()
        ).days
    ),

    Frequency=(
        "OrderID",
        "nunique"
    ),

    Monetary=(
        "Sales",
        "sum"
    )

).reset_index()

print("\nRFM Table:")
print(rfm.head())

print("\nRFM Statistics:")
print(rfm[[
    "Recency",
    "Frequency",
    "Monetary"
]].describe())


# ==================================================================
# 7. CUSTOMER BEHAVIOUR ANALYSIS
# ==================================================================

print("\n========== CUSTOMER BEHAVIOUR ==========")

# Customer profile information
customer_info = df.sort_values(
    "OrderDate"
).groupby("CustomerID").agg(

    Age=("Age", "last"),

    City=("City", "last"),

    CustomerSegment=("CustomerSegment", "last"),

    SignupDate=("SignupDate", "first"),

    Gender=(
        "Gender",
        "last"
    ) if "Gender" in df.columns else ("CustomerID", "first")

).reset_index()

# If gender is not present, replace placeholder with missing value
if "Gender" not in df.columns:
    customer_info["Gender"] = np.nan

# Merge customer details into RFM table
rfm = rfm.merge(
    customer_info,
    on="CustomerID",
    how="left",
    validate="one_to_one"
)

# Average purchase value for each customer
rfm["Average_Purchase_Value"] = (
    rfm["Monetary"] / rfm["Frequency"]
)

# Historical customer value
# This is historical revenue, not predicted lifetime value.
rfm["Historical_Customer_Value"] = rfm["Monetary"]

print("\nCustomer Behaviour:")
print(rfm.head())


# ==================================================================
# 8. FEATURE SELECTION
# ==================================================================

print("\n========== FEATURE SELECTION ==========")

features = rfm[
    [
        "Recency",
        "Frequency",
        "Monetary"
    ]
].copy()

# Monetary values can be highly skewed
features["Monetary"] = np.log1p(
    features["Monetary"]
)

print("\nSelected Features:")
print(features.head())


# ==================================================================
# 9. DATA STANDARDIZATION
# ==================================================================

print("\n========== STANDARDIZATION ==========")

scaler = StandardScaler()

scaled_features = scaler.fit_transform(features)

print("StandardScaler applied successfully.")


# ==================================================================
# 10. ELBOW METHOD
# ==================================================================

print("\n========== ELBOW METHOD ==========")

number_of_customers = len(rfm)

if number_of_customers < 3:
    raise ValueError(
        "At least 3 customers are needed for clustering."
    )

max_k = min(10, number_of_customers - 1)

k_values = range(1, max_k + 1)

inertia_values = []

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    model.fit(scaled_features)

    inertia_values.append(model.inertia_)

plt.figure(figsize=(9, 6))

plt.plot(
    list(k_values),
    inertia_values,
    marker="o",
    linewidth=2
)

plt.title("Elbow Method - Optimal Number of Clusters")

plt.xlabel("Number of Clusters (K)")

plt.ylabel("Inertia")

plt.xticks(list(k_values))

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "01_elbow_method.png",
    dpi=300
)

plt.show()


# ==================================================================
# 11. SELECT OPTIMAL NUMBER OF CLUSTERS
# ==================================================================

# Inspect the Elbow chart and adjust this value if needed.
OPTIMAL_K = 4

if OPTIMAL_K > max_k or OPTIMAL_K < 2:
    raise ValueError(
        f"Choose K between 2 and {max_k}."
    )

print("\nSelected K:", OPTIMAL_K)


# ==================================================================
# 12. K-MEANS CLUSTERING
# ==================================================================

print("\n========== K-MEANS CLUSTERING ==========")

kmeans = KMeans(
    n_clusters=OPTIMAL_K,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(
    scaled_features
)

silhouette = silhouette_score(
    scaled_features,
    rfm["Cluster"]
)

print("K-Means completed successfully.")

print(
    "Silhouette Score:",
    round(silhouette, 3)
)


# ==================================================================
# 13. CLUSTER PROFILING
# ==================================================================

print("\n========== CLUSTER PROFILING ==========")

cluster_profile = rfm.groupby("Cluster").agg(

    Recency=("Recency", "mean"),

    Frequency=("Frequency", "mean"),

    Monetary=("Monetary", "mean"),

    Average_Purchase_Value=(
        "Average_Purchase_Value",
        "mean"
    ),

    Average_Age=("Age", "mean"),

    Customer_Count=("CustomerID", "count")

).round(2)

print(cluster_profile)


# ==================================================================
# 14. AUTOMATIC CUSTOMER SEGMENT LABELING
# ==================================================================

# Higher frequency and monetary values are desirable.
# Lower recency is desirable.

cluster_centers = pd.DataFrame(
    scaler.inverse_transform(
        kmeans.cluster_centers_
    ),
    columns=[
        "Recency",
        "Frequency",
        "Log_Monetary"
    ]
)

cluster_centers["Monetary"] = np.expm1(
    cluster_centers["Log_Monetary"]
)

cluster_centers["Score"] = (
    -cluster_centers["Recency"].rank(pct=True)
    + cluster_centers["Frequency"].rank(pct=True)
    + cluster_centers["Monetary"].rank(pct=True)
)

ranked_clusters = cluster_centers[
    "Score"
].sort_values(ascending=False).index.tolist()

segment_names = [
    "Champions / High-Value",
    "Loyal / Regular Customers",
    "Potential Customers",
    "At-Risk / Low-Value Customers"
]

segment_mapping = {
    cluster: segment_names[index]
    for index, cluster in enumerate(ranked_clusters)
}

rfm["Customer_Type"] = rfm["Cluster"].map(
    segment_mapping
)

cluster_profile["Customer_Type"] = (
    cluster_profile.index.map(segment_mapping)
)

print("\nCustomer Segment Distribution:")

print(rfm["Customer_Type"].value_counts())


# ==================================================================
# 15. MARKETING RECOMMENDATIONS
# ==================================================================

print("\n========== MARKETING RECOMMENDATIONS ==========")

recommendations = {

    "Champions / High-Value":
        "Provide VIP rewards, loyalty benefits and exclusive offers.",

    "Loyal / Regular Customers":
        "Offer membership benefits and encourage repeat purchases.",

    "Potential Customers":
        "Provide product recommendations and attractive introductory offers.",

    "At-Risk / Low-Value Customers":
        "Send re-engagement campaigns and targeted discounts."

}

for cluster, row in cluster_profile.iterrows():

    customer_type = row["Customer_Type"]

    print(f"\nCluster {cluster}: {customer_type}")

    print("Average Recency:", round(row["Recency"], 2))

    print("Average Frequency:", round(row["Frequency"], 2))

    print("Average Monetary:", round(row["Monetary"], 2))

    print("Customer Count:", int(row["Customer_Count"]))

    print(
        "Marketing Action:",
        recommendations[customer_type]
    )


# ==================================================================
# 16. VISUALIZATION - FREQUENCY VS MONETARY
# ==================================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="Customer_Type",
    palette="viridis",
    s=65
)

plt.title("Customer Segmentation: Frequency vs Monetary")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "02_frequency_vs_monetary.png",
    dpi=300
)

plt.show()


# ==================================================================
# 17. VISUALIZATION - RECENCY VS MONETARY
# ==================================================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=rfm,
    x="Recency",
    y="Monetary",
    hue="Customer_Type",
    palette="viridis",
    s=65
)

plt.title("Customer Segmentation: Recency vs Monetary")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "03_recency_vs_monetary.png",
    dpi=300
)

plt.show()


# ==================================================================
# 18. VISUALIZATION - CUSTOMERS PER CLUSTER
# ==================================================================

plt.figure(figsize=(10, 6))

sns.countplot(
    data=rfm,
    x="Customer_Type",
    hue="Customer_Type",
    palette="viridis",
    legend=False
)

plt.title("Number of Customers in Each Segment")

plt.xlabel("Customer Segment")

plt.ylabel("Number of Customers")

plt.xticks(rotation=20, ha="right")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "04_customers_per_cluster.png",
    dpi=300
)

plt.show()


# ==================================================================
# 19. VISUALIZATION - CLUSTER PROFILE HEATMAP
# ==================================================================

plt.figure(figsize=(9, 6))

sns.heatmap(
    cluster_profile[
        [
            "Recency",
            "Frequency",
            "Monetary"
        ]
    ],
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Customer Cluster Profile")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "05_cluster_profile_heatmap.png",
    dpi=300
)

plt.show()


# ==================================================================
# 20. VISUALIZATION - CUSTOMER AGE DISTRIBUTION
# ==================================================================

plt.figure(figsize=(9, 6))

sns.histplot(
    data=rfm,
    x="Age",
    bins=15,
    kde=True
)

plt.title("Customer Age Distribution")

plt.xlabel("Customer Age")

plt.ylabel("Number of Customers")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "06_customer_age_distribution.png",
    dpi=300
)

plt.show()


# ==================================================================
# 21. VISUALIZATION - CUSTOMER SEGMENT ANALYSIS
# ==================================================================

if "CustomerSegment" in rfm.columns:

    plt.figure(figsize=(9, 6))

    sns.countplot(
        data=rfm,
        x="CustomerSegment",
        hue="CustomerSegment",
        legend=False
    )

    plt.title("Customer Distribution by Existing Segment")

    plt.xlabel("Existing Customer Segment")

    plt.ylabel("Number of Customers")

    plt.xticks(rotation=20)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PATH / "07_existing_customer_segments.png",
        dpi=300
    )

    plt.show()


# ==================================================================
# 22. SAVE CUSTOMER SEGMENTATION RESULTS
# ==================================================================

print("\n========== SAVING RESULTS ==========")

rfm.to_csv(
    OUTPUT_PATH / "customer_segmentation_results.csv",
    index=False
)

cluster_profile.to_csv(
    OUTPUT_PATH / "customer_cluster_profile.csv"
)

rfm[[
    "CustomerID",
    "Recency",
    "Frequency",
    "Monetary",
    "Cluster",
    "Customer_Type"
]].to_csv(
    OUTPUT_PATH / "rfm_analysis.csv",
    index=False
)


# ==================================================================
# 23. EXPORT EXCEL REPORT
# ==================================================================

with pd.ExcelWriter(
    OUTPUT_PATH / "customer_segmentation_report.xlsx",
    engine="openpyxl"
) as writer:

    rfm.to_excel(
        writer,
        sheet_name="Customer Segments",
        index=False
    )

    cluster_profile.to_excel(
        writer,
        sheet_name="Cluster Profiles"
    )

    quality_report.to_excel(
        writer,
        sheet_name="Data Quality",
        index=False
    )

    rfm[[
        "CustomerID",
        "Recency",
        "Frequency",
        "Monetary"
    ]].to_excel(
        writer,
        sheet_name="RFM Analysis",
        index=False
    )


# ==================================================================
# 24. FINAL PROJECT SUMMARY
# ==================================================================

print("\n" + "=" * 65)

print("CUSTOMER SEGMENTATION COMPLETED SUCCESSFULLY")

print("=" * 65)

print("\nTotal Revenue:", round(total_sales, 2))

print("Total Orders:", total_orders)

print("Total Customers:", total_customers)

print(
    "Average Purchase Value:",
    round(average_order_value, 2)
)

print("Number of Clusters:", OPTIMAL_K)

print(
    "Silhouette Score:",
    round(silhouette, 3)
)

print("\nCustomer Segments:")

print(rfm["Customer_Type"].value_counts())

print("\nAll files saved in:")

print(OUTPUT_PATH)

print("\nPROJECT EXECUTION COMPLETED!")

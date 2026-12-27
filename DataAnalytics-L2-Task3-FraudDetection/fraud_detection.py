
# ============================================================
# OASIS INFOBYTE - DATA ANALYTICS INTERNSHIP
# LEVEL 2 - TASK 3: FRAUD DETECTION
# ============================================================
#
# OBJECTIVE
# ------------------------------------------------------------
# Detect fraudulent credit card transactions using machine
# learning while addressing severe class imbalance with SMOTE.
#
# MODELS
# ------------------------------------------------------------
# 1. Logistic Regression
# 2. Random Forest Classifier
#
# OUTPUTS
# ------------------------------------------------------------
# EDA charts, class distribution, model reports, confusion
# matrices, ROC curves, feature importance and summary.
#
# ============================================================

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "creditcard.csv"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

sns.set_theme(style="whitegrid")

# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================


def save_plot(filename):
    """Save the current Matplotlib figure."""
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print_section("FRAUD DETECTION - LEVEL 2 TASK 3")

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Place creditcard.csv beside fraud_detection.py."
    )

df = pd.read_csv(DATASET_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("-" * 65)

print("Dataset shape:", df.shape)

print("\nFirst five records:")
print(df.head().to_string())

print("\nDataset information:")
df.info()

print("\nColumn names:")
print(df.columns.tolist())

required_columns = {"Time", "Amount", "Class"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Dataset must contain: {required_columns}"
    )

# ============================================================
# 4. DATA CLEANING AND VALIDATION
# ============================================================

print_section("DATA CLEANING AND VALIDATION")

df.columns = df.columns.str.strip()

for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("Missing values before cleaning:", int(df.isnull().sum().sum()))

df = df.dropna(subset=["Class", "Time", "Amount"]).copy()

# Remove rows with invalid target labels.
df = df[df["Class"].isin([0, 1])].copy()
df["Class"] = df["Class"].astype(int)

# Keep only complete feature records.
feature_columns = [
    column for column in df.columns if column != "Class"
]

df = df.dropna(subset=feature_columns).copy()

if not set(df["Class"].unique()).issubset({0, 1}):
    raise ValueError("Class must contain only 0 and 1.")

if df["Class"].nunique() != 2:
    raise ValueError("Both fraud and non-fraud classes are required.")

print("Records after cleaning:", len(df))
print("Missing values after cleaning:", int(df.isnull().sum().sum()))
print("Duplicate rows detected:", int(df.duplicated().sum()))

# The dataset's Time field is elapsed seconds, not a real
# timestamp. This is a relative time-of-day approximation.
df["Relative_Hour"] = (
    (df["Time"] // 3600).astype(int) % 24
)

# ============================================================
# 5. CLASS DISTRIBUTION AND IMBALANCE ANALYSIS
# ============================================================

print_section("CLASS IMBALANCE ANALYSIS")

class_counts = df["Class"].value_counts().sort_index()

class_distribution = pd.DataFrame({
    "Class": class_counts.index,
    "Transaction Type": [
        "Non-Fraud" if value == 0 else "Fraud"
        for value in class_counts.index
    ],
    "Transaction Count": class_counts.values
})

class_distribution["Percentage"] = (
    class_distribution["Transaction Count"] /
    len(df) * 100
)

print(class_distribution.to_string(index=False))

fraud_count = int((df["Class"] == 1).sum())
normal_count = int((df["Class"] == 0).sum())

fraud_percentage = fraud_count / len(df) * 100
normal_percentage = normal_count / len(df) * 100

imbalance_ratio = normal_count / fraud_count

print(f"\nTotal transactions: {len(df):,}")
print(f"Non-fraud transactions: {normal_count:,}")
print(f"Fraudulent transactions: {fraud_count:,}")
print(f"Fraud percentage: {fraud_percentage:.4f}%")
print(f"Non-fraud percentage: {normal_percentage:.4f}%")
print(f"Non-fraud to fraud ratio: {imbalance_ratio:.2f}:1")

class_distribution.to_csv(
    OUTPUT_DIR / "class_distribution.csv",
    index=False
)

# Class distribution chart
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Class",
    hue="Class",
    legend=False
)

plt.xticks([0, 1], ["Non-Fraud (0)", "Fraud (1)"])
plt.title("Credit Card Transaction Class Distribution")
plt.xlabel("Transaction Class")
plt.ylabel("Number of Transactions")

save_plot("class_distribution.png")

# ============================================================
# 6. EXPLAIN WHY ACCURACY IS MISLEADING
# ============================================================

print_section("WHY ACCURACY IS MISLEADING")

print("""
Fraud detection datasets are highly imbalanced.

A model could predict every transaction as non-fraud and still
achieve very high accuracy because fraudulent transactions
represent only a tiny percentage of the dataset.

However, that model would fail to detect actual fraud.

Therefore, accuracy alone is not sufficient.

Important metrics:
- Precision: How many flagged transactions are actually fraud?
- Recall: How many actual fraudulent transactions are detected?
- F1-score: Balance between precision and recall.
- ROC-AUC: Measures the model's ability to distinguish classes
  across different classification thresholds.

Recall is particularly important when missing a fraudulent
transaction is costly. Precision is also important because
too many false alarms can inconvenience customers and increase
manual investigation costs.
""")

# ============================================================
# 7. EXPLORATORY DATA ANALYSIS
# ============================================================

print_section("EXPLORATORY DATA ANALYSIS")

print("\nTransaction amount statistics:")
print(
    df.groupby("Class")["Amount"]
    .describe()
    .round(2)
    .to_string()
)

# Amount distribution can be highly skewed.
# Log1p makes the distribution easier to visualise.
plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="Amount",
    hue="Class",
    bins=60,
    log_scale=(False, True),
    element="step",
    stat="density",
    common_norm=False
)

plt.title("Transaction Amount Distribution: Fraud vs Non-Fraud")
plt.xlabel("Transaction Amount (log-scaled frequency axis)")
plt.ylabel("Density")

save_plot("transaction_amount_distribution.png")

# Box plot of transaction amounts
plt.figure(figsize=(9, 6))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount",
    hue="Class",
    legend=False,
    showfliers=False
)

plt.xticks([0, 1], ["Non-Fraud", "Fraud"])
plt.title("Transaction Amount Comparison")
plt.xlabel("Transaction Type")
plt.ylabel("Transaction Amount")

save_plot("transaction_amount_boxplot.png")

# Time-of-day analysis using relative elapsed time
hour_analysis = (
    df.groupby(["Relative_Hour", "Class"])
    .size()
    .unstack(fill_value=0)
    .reindex(range(24), fill_value=0)
)

hour_analysis.columns = [
    "Non-Fraud" if column == 0 else "Fraud"
    for column in hour_analysis.columns
]

hour_analysis.to_csv(
    OUTPUT_DIR / "time_of_day_analysis.csv"
)

plt.figure(figsize=(12, 6))

if "Fraud" in hour_analysis.columns:
    plt.plot(
        hour_analysis.index,
        hour_analysis["Fraud"],
        marker="o",
        label="Fraud"
    )

if "Non-Fraud" in hour_analysis.columns:
    plt.plot(
        hour_analysis.index,
        hour_analysis["Non-Fraud"],
        marker="o",
        label="Non-Fraud"
    )

plt.title("Transaction Activity by Relative Hour")
plt.xlabel("Relative Hour (derived from elapsed Time)")
plt.ylabel("Number of Transactions")
plt.xticks(range(24))
plt.legend()

save_plot("time_of_day_analysis.png")

# Fraud percentage by relative hour
hour_fraud_percentage = (
    df.groupby("Relative_Hour")["Class"]
    .mean() * 100
)

plt.figure(figsize=(12, 5))

sns.barplot(
    x=hour_fraud_percentage.index,
    y=hour_fraud_percentage.values
)

plt.title("Fraud Percentage by Relative Hour")
plt.xlabel("Relative Hour")
plt.ylabel("Fraud Transactions (%)")
plt.xticks(range(24))

save_plot("fraud_percentage_by_hour.png")

# ============================================================
# 8. PREPARE FEATURES AND TARGET
# ============================================================

print_section("FEATURE PREPARATION")

# Relative_Hour is derived from Time and is not added again
# because Time already represents the same elapsed-time data.
# Id-like columns, if any, are not automatically removed here.

X = df.drop(columns=["Class", "Relative_Hour"])
y = df["Class"]

print("Input feature count:", X.shape[1])
print("Target variable: Class")
print("Features:", X.columns.tolist())

# ============================================================
# 9. STRATIFIED TRAIN-TEST SPLIT
# ============================================================

print_section("TRAIN-TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

if y_train.value_counts().min() < 6:
    raise ValueError("Not enough minority training samples for SMOTE.")

# ============================================================
# 10. FEATURE SCALING
# ============================================================

print_section("FEATURE SCALING")

# Time and Amount are on different scales from the PCA features.
# StandardScaler is fitted only on training data.

scaler = StandardScaler()

X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

scale_columns = ["Time", "Amount"]

X_train_scaled[scale_columns] = scaler.fit_transform(
    X_train[scale_columns]
)

X_test_scaled[scale_columns] = scaler.transform(
    X_test[scale_columns]
)

# ============================================================
# 11. APPLY SMOTE TO TRAINING DATA ONLY
# ============================================================

print_section("SMOTE OVERSAMPLING")

print("Before SMOTE:")
print(y_train.value_counts().sort_index())

smote = SMOTE(
    random_state=RANDOM_STATE,
    k_neighbors=5
)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_scaled,
    y_train
)

print("\nAfter SMOTE:")
print(pd.Series(y_train_resampled).value_counts().sort_index())

print("\nOriginal training size:", len(X_train))
print("SMOTE training size:", len(X_train_resampled))

smote_distribution = (
    pd.Series(y_train_resampled)
    .value_counts()
    .sort_index()
)

smote_distribution.to_csv(
    OUTPUT_DIR / "smote_class_distribution.csv",
    header=["Transaction Count"]
)

# ============================================================
# 12. DEFINE MACHINE LEARNING MODELS
# ============================================================

print_section("MODEL TRAINING AND EVALUATION")

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        min_samples_split=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}

results = []
roc_data = {}
trained_models = {}

# ============================================================
# 13. TRAIN AND EVALUATE MODELS
# ============================================================

for model_name, model in models.items():

    print("\n" + "-" * 65)
    print("TRAINING:", model_name)
    print("-" * 65)

    model.fit(
        X_train_resampled,
        y_train_resampled
    )

    trained_models[model_name] = model

    # Evaluate against the untouched original test data.
    y_pred = model.predict(X_test_scaled)
    y_probability = model.predict_proba(X_test_scaled)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, y_probability)
    average_precision = average_precision_score(
        y_test, y_probability
    )

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1 Score:          {f1:.4f}")
    print(f"ROC-AUC:           {roc_auc:.4f}")
    print(f"Average Precision: {average_precision:.4f}")

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Non-Fraud", "Fraud"],
        zero_division=0
    )

    print(report)

    with open(
        OUTPUT_DIR / (
            model_name.lower().replace(" ", "_") + "_report.txt"
        ),
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Non-Fraud", "Actual Fraud"],
        columns=["Predicted Non-Fraud", "Predicted Fraud"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / (
            model_name.lower().replace(" ", "_") +
            "_confusion_matrix.csv"
        )
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-Fraud", "Fraud"]
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"{model_name} - Confusion Matrix")

    save_plot(
        model_name.lower().replace(" ", "_") +
        "_confusion_matrix.png"
    )

    # ROC curve data
    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    roc_data[model_name] = {
        "fpr": fpr,
        "tpr": tpr,
        "auc": roc_auc
    }

    # Save predictions
    predictions = pd.DataFrame({
        "Actual_Class": y_test.values,
        "Predicted_Class": y_pred,
        "Fraud_Probability": y_probability
    })

    predictions.to_csv(
        OUTPUT_DIR / (
            model_name.lower().replace(" ", "_") +
            "_predictions.csv"
        ),
        index=False
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "Average Precision": average_precision
    })

# ============================================================
# 14. MODEL COMPARISON
# ============================================================

print_section("MODEL PERFORMANCE COMPARISON")

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="ROC-AUC",
    ascending=False
)

print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

# Comparison chart
comparison_melted = comparison.melt(
    id_vars="Model",
    value_vars=[
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ],
    var_name="Metric",
    value_name="Score"
)

plt.figure(figsize=(11, 6))

sns.barplot(
    data=comparison_melted,
    x="Metric",
    y="Score",
    hue="Model"
)

plt.title("Fraud Detection Model Performance Comparison")
plt.ylim(0, 1)
plt.ylabel("Score")

save_plot("model_comparison.png")

# ============================================================
# 15. ROC-AUC CURVE
# ============================================================

print_section("ROC-AUC CURVE")

plt.figure(figsize=(9, 7))

for model_name, values in roc_data.items():

    plt.plot(
        values["fpr"],
        values["tpr"],
        label=f"{model_name} (AUC = {values['auc']:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Fraud Detection Models")
plt.legend()

save_plot("roc_auc_curve.png")

# ============================================================
# 16. FEATURE IMPORTANCE - RANDOM FOREST
# ============================================================

print_section("RANDOM FOREST FEATURE IMPORTANCE")

rf_model = trained_models["Random Forest"]

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance.to_string(index=False))

importance.to_csv(
    OUTPUT_DIR / "random_forest_feature_importance.csv",
    index=False
)

plt.figure(figsize=(11, 8))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")

save_plot("random_forest_feature_importance.png")

# ============================================================
# 17. LOGISTIC REGRESSION COEFFICIENT ANALYSIS
# ============================================================

print_section("LOGISTIC REGRESSION COEFFICIENTS")

lr_model = trained_models["Logistic Regression"]

coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": lr_model.coef_[0]
})

coefficients["Absolute Coefficient"] = (
    coefficients["Coefficient"].abs()
)

coefficients = coefficients.sort_values(
    by="Absolute Coefficient",
    ascending=False
)

print(coefficients.to_string(index=False))

coefficients.to_csv(
    OUTPUT_DIR / "logistic_regression_coefficients.csv",
    index=False
)

# ============================================================
# 18. FINAL MODEL SELECTION
# ============================================================

print_section("FINAL MODEL SELECTION")

best_model = comparison.iloc[0]

print("Best model based on ROC-AUC:", best_model["Model"])
print(f"ROC-AUC: {best_model['ROC-AUC']:.4f}")
print(f"Precision: {best_model['Precision']:.4f}")
print(f"Recall: {best_model['Recall']:.4f}")
print(f"F1 Score: {best_model['F1 Score']:.4f}")

print("""
IMPORTANT:
The best ROC-AUC model is not automatically the best model
for every fraud detection application.

The final decision should consider:
- The cost of missed fraudulent transactions.
- The cost of false alarms.
- Investigation capacity.
- The precision-recall trade-off.
- Prediction speed and deployment requirements.
""")

# ============================================================
# 19. SCALABILITY DISCUSSION
# ============================================================

scalability_text = """
SCALABILITY DISCUSSION
------------------------------------------------------------

For a system processing one million transactions per hour,
the average throughput would be approximately 278 transactions
per second.

A production fraud detection system should consider:

1. Fast feature processing:
   Use efficient data pipelines and precomputed transaction
   features wherever possible.

2. Model serving:
   Deploy the trained model behind a scalable prediction API
   or stream-processing service.

3. Batch and real-time processing:
   Use stream-processing platforms such as Apache Kafka and
   distributed processing systems where appropriate.

4. Monitoring:
   Monitor precision, recall, fraud rate, latency, and data
   drift continuously.

5. Retraining:
   Retrain models periodically using newly verified fraud
   labels.

6. Threshold tuning:
   Choose a prediction threshold based on the cost of false
   negatives and false positives.

7. Infrastructure:
   Use horizontal scaling, load balancing, and model-serving
   instances to handle changing transaction volumes.

The current project is an offline machine learning experiment.
It does not itself demonstrate production throughput of one
million transactions per hour. That would require load testing,
streaming integration, monitoring, and deployment engineering.
"""

print(scalability_text)

# ============================================================
# 20. SAVE PROJECT SUMMARY
# ============================================================

summary = f"""
FRAUD DETECTION - PROJECT SUMMARY
============================================================

Dataset: creditcard.csv

Total Records: {len(df):,}
Total Features Used: {X.shape[1]}

Non-Fraud Transactions: {normal_count:,}
Fraudulent Transactions: {fraud_count:,}

Fraud Percentage: {fraud_percentage:.4f}%
Non-Fraud Percentage: {normal_percentage:.4f}%

Training Records: {len(X_train):,}
Testing Records: {len(X_test):,}

Training Records After SMOTE: {len(X_train_resampled):,}

MODEL COMPARISON
------------------------------------------------------------
{comparison.to_string(index=False)}

BEST MODEL BY ROC-AUC
------------------------------------------------------------
{best_model['Model']}

ROC-AUC: {best_model['ROC-AUC']:.4f}
Precision: {best_model['Precision']:.4f}
Recall: {best_model['Recall']:.4f}
F1 Score: {best_model['F1 Score']:.4f}

IMPORTANT:
The test dataset retained its original class distribution.
SMOTE was applied only to the training data.

{scalability_text}
"""

with open(
    OUTPUT_DIR / "project_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

# ============================================================
# 21. COMPLETION
# ============================================================

print_section("FRAUD DETECTION COMPLETED SUCCESSFULLY")

print("All reports, charts, and model results saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file():
        print(" -", file.name)

print("\nThank you!")

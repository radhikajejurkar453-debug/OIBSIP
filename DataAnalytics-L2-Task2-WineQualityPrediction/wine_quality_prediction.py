
# ============================================================
# LEVEL 2 - TASK 2: WINE QUALITY PREDICTION
# ============================================================
#
# OBJECTIVE
# ------------------------------------------------------------
# Predict wine quality scores using:
# 1. Random Forest Classifier
# 2. SGD Classifier
# 3. Support Vector Classifier (SVC)
#
# DATASET: WineQT.csv
#
# OUTPUTS
# ------------------------------------------------------------
# - Dataset and class distribution reports
# - Descriptive statistics
# - Chemical feature distribution plots
# - Quality distribution plot
# - Correlation heatmap
# - Classification reports
# - Confusion matrices
# - Random Forest feature importance
# - Model comparison table
# - Project summary
#
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "WineQT.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n" + "=" * 65)
print("WINE QUALITY PREDICTION - LEVEL 2 TASK 2")
print("=" * 65)

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}\n"
        "Place WineQT.csv in the same folder as this Python script."
    )

df = pd.read_csv(DATASET_PATH)

print("\nDATASET LOADED SUCCESSFULLY")
print("-" * 65)

print("Dataset shape:", df.shape)

print("\nFirst five rows:")
print(df.head())

print("\nDataset information:")
df.info()

print("\nColumn names:")
print(df.columns.tolist())


# ============================================================
# 3. DATA CLEANING AND VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("DATA CLEANING")
print("=" * 65)

# Remove unnecessary spaces from column names
df.columns = df.columns.str.strip()

# Confirm target column exists
if "quality" not in df.columns:
    raise ValueError("The dataset must contain a 'quality' column.")

# Convert columns to numeric where possible
for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Remove rows where target quality is missing
initial_rows = len(df)
df = df.dropna(subset=["quality"]).copy()

# Remove unnecessary identifier column
if "Id" in df.columns:
    df.drop(columns=["Id"], inplace=True)

# Check for remaining missing values
missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing Values": df.isnull().sum().values,
    "Missing Percentage": (
        df.isnull().mean().values * 100
    ).round(2)
})

missing_report.to_csv(
    os.path.join(OUTPUT_DIR, "missing_values_report.csv"),
    index=False
)

# Duplicate report
duplicate_count = int(df.duplicated().sum())

# Descriptive statistics
df.describe().T.to_csv(
    os.path.join(OUTPUT_DIR, "descriptive_statistics.csv")
)

print("Rows before target cleaning:", initial_rows)
print("Rows after target cleaning:", len(df))
print("Duplicate rows:", duplicate_count)

print("\nMissing values:")
print(missing_report.to_string(index=False))

print("\nDescriptive statistics:")
print(df.describe())


# ============================================================
# 4. TARGET CLASS DISTRIBUTION
# ============================================================

print("\n" + "=" * 65)
print("QUALITY SCORE DISTRIBUTION")
print("=" * 65)

quality_counts = df["quality"].value_counts().sort_index()

quality_distribution = pd.DataFrame({
    "Quality Score": quality_counts.index,
    "Number of Wines": quality_counts.values,
    "Percentage": (
        quality_counts.values / len(df) * 100
    ).round(2)
})

quality_distribution.to_csv(
    os.path.join(OUTPUT_DIR, "quality_class_distribution.csv"),
    index=False
)

print(quality_distribution.to_string(index=False))

# Plot quality distribution
plt.figure(figsize=(9, 5))

sns.countplot(
    data=df,
    x="quality",
    order=quality_counts.index
)

plt.title("Distribution of Wine Quality Scores")
plt.xlabel("Wine Quality")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "quality_distribution.png"),
    dpi=300
)

plt.close()


# ============================================================
# 5. CLASS IMBALANCE ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("CLASS IMBALANCE ANALYSIS")
print("=" * 65)

majority_count = int(quality_counts.max())
minority_count = int(quality_counts.min())

imbalance_ratio = (
    majority_count / minority_count
    if minority_count > 0 else np.nan
)

print("Majority class count:", majority_count)
print("Minority class count:", minority_count)
print("Majority-to-minority ratio:", round(imbalance_ratio, 2))

print(
    "\nObservation: Wine quality datasets commonly contain more "
    "middle-quality wines than very low- or very high-quality wines."
)

print(
    "This imbalance can make a classifier favour common quality "
    "scores and perform poorly on rare scores."
)

# Create three broad groups for analysis.
# These groups are not used as the main prediction target.


def group_quality(score):
    if score <= 5:
        return "Low"
    elif score == 6:
        return "Medium"
    return "High"


df["quality_group"] = df["quality"].apply(group_quality)

group_counts = df["quality_group"].value_counts()

group_distribution = pd.DataFrame({
    "Quality Group": group_counts.index,
    "Number of Wines": group_counts.values,
    "Percentage": (
        group_counts.values / len(df) * 100
    ).round(2)
})

group_distribution.to_csv(
    os.path.join(OUTPUT_DIR, "quality_group_distribution.csv"),
    index=False
)

print("\nOptional three-group distribution:")
print(group_distribution.to_string(index=False))

# Justification:
# The original quality score is retained for the main models.
# Grouping scores would simplify classification but lose detail.


# ============================================================
# 6. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n" + "=" * 65)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 65)

# Exclude the target and optional grouping column
feature_columns = [
    column for column in df.columns
    if column not in ["quality", "quality_group"]
]

# Plot distributions of all chemical features
number_of_features = len(feature_columns)
columns_per_row = 3
rows_needed = int(np.ceil(number_of_features / columns_per_row))

fig, axes = plt.subplots(
    rows_needed,
    columns_per_row,
    figsize=(16, rows_needed * 4)
)

axes = np.array(axes).reshape(-1)

for index, column in enumerate(feature_columns):
    sns.histplot(
        data=df,
        x=column,
        kde=True,
        ax=axes[index]
    )

    axes[index].set_title(f"Distribution of {column}")

for index in range(number_of_features, len(axes)):
    axes[index].set_visible(False)

plt.suptitle(
    "Distribution of Wine Chemical Features",
    fontsize=16,
    y=1.01
)

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "chemical_feature_distributions.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 7. CORRELATION HEATMAP
# ============================================================

correlation_matrix = df.drop(
    columns=["quality_group"]
).corr()

correlation_matrix.to_csv(
    os.path.join(OUTPUT_DIR, "correlation_matrix.csv")
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Heatmap - Wine Quality Dataset")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_heatmap.png"),
    dpi=300
)

plt.close()

# Correlation of each feature with quality
quality_correlation = (
    correlation_matrix["quality"]
    .drop("quality")
    .sort_values(ascending=False)
)

quality_correlation.to_csv(
    os.path.join(OUTPUT_DIR, "feature_quality_correlation.csv"),
    header=["Correlation with Quality"]
)

print("\nCorrelation with wine quality:")
print(quality_correlation)


# ============================================================
# 8. FEATURE SELECTION
# ============================================================

# Id is an identifier, not a chemical property.
# It was removed during cleaning.
#
# quality is the target variable.
# quality_group is an optional analysis column.
#
# All remaining chemical properties are used as predictors.

X = df[feature_columns].copy()
y = df["quality"].astype(int).copy()

print("\nSelected features:")
print(feature_columns)

print("\nTarget variable: quality")


# ============================================================
# 9. TRAIN-TEST SPLIT WITH STRATIFICATION
# ============================================================

print("\n" + "=" * 65)
print("TRAIN-TEST SPLIT")
print("=" * 65)

class_counts = y.value_counts()

if class_counts.min() < 2:
    raise ValueError(
        "At least one quality class has fewer than two records. "
        "A stratified train-test split is not possible. "
        "Use a larger dataset or reconsider the target grouping."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())


# ============================================================
# 10. DEFINE CLASSIFICATION MODELS
# ============================================================

# Median imputation handles missing chemical measurements.
# StandardScaler is used for SGD and SVC because these models
# are sensitive to feature scales.
#
# Random Forest does not require feature scaling.

models = {
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ]),

    "SGD Classifier": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SGDClassifier(
            loss="log_loss",
            max_iter=3000,
            tol=1e-3,
            random_state=42,
            class_weight="balanced"
        ))
    ]),

    "SVC": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            class_weight="balanced"
        ))
    ])
}


# ============================================================
# 11. TRAIN AND EVALUATE MODELS
# ============================================================

print("\n" + "=" * 65)
print("MODEL TRAINING AND EVALUATION")
print("=" * 65)

comparison_results = []
trained_models = {}

labels = sorted(y.unique())

for model_name, model in models.items():

    print("\n" + "-" * 65)
    print("TRAINING:", model_name)
    print("-" * 65)

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    trained_models[model_name] = model

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    comparison_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Macro Precision": precision,
        "Macro Recall": recall,
        "Macro F1 Score": f1,
        "Weighted F1 Score": weighted_f1
    })

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1 Score:    {f1:.4f}")
    print(f"Weighted F1 Score: {weighted_f1:.4f}")

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    with open(
        os.path.join(
            OUTPUT_DIR,
            f"{model_name.lower().replace(' ', '_')}_report.txt"
        ),
        "w",
        encoding="utf-8"
    ) as file:
        file.write(f"MODEL: {model_name}\n\n")
        file.write(report)

    # Save confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual {label}" for label in labels],
        columns=[f"Predicted {label}" for label in labels]
    )

    cm_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{model_name.lower().replace(' ', '_')}_confusion_matrix.csv"
        )
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Quality")
    plt.ylabel("Actual Quality")
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{model_name.lower().replace(' ', '_')}_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

    # Save actual and predicted values
    prediction_df = pd.DataFrame({
        "Actual Quality": y_test.to_numpy(),
        "Predicted Quality": y_pred
    })

    prediction_df.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"{model_name.lower().replace(' ', '_')}_predictions.csv"
        ),
        index=False
    )


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="Macro F1 Score",
    ascending=False
)

comparison_df.to_csv(
    os.path.join(OUTPUT_DIR, "model_comparison.csv"),
    index=False
)

print(comparison_df.to_string(index=False))


# Comparison chart
plt.figure(figsize=(11, 6))

comparison_plot = comparison_df.melt(
    id_vars="Model",
    value_vars=[
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1 Score"
    ],
    var_name="Metric",
    value_name="Score"
)

sns.barplot(
    data=comparison_plot,
    x="Model",
    y="Score",
    hue="Metric"
)

plt.title("Comparison of Wine Quality Classification Models")
plt.ylim(0, 1)
plt.ylabel("Score")
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "model_comparison.png"),
    dpi=300
)

plt.close()


# ============================================================
# 13. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 65)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 65)

random_forest = trained_models["Random Forest"]

rf_classifier = random_forest.named_steps["classifier"]

feature_importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": rf_classifier.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

feature_importance.to_csv(
    os.path.join(OUTPUT_DIR, "random_forest_feature_importance.csv"),
    index=False
)

print(feature_importance.to_string(index=False))

plt.figure(figsize=(10, 7))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Chemical Feature")
plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "random_forest_feature_importance.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 14. FINAL MODEL SELECTION
# ============================================================

best_model_name = comparison_df.iloc[0]["Model"]
best_macro_f1 = comparison_df.iloc[0]["Macro F1 Score"]
best_accuracy = comparison_df.iloc[0]["Accuracy"]

print("\n" + "=" * 65)
print("FINAL MODEL SELECTION")
print("=" * 65)

print("Best model based on Macro F1 Score:", best_model_name)
print(f"Macro F1 Score: {best_macro_f1:.4f}")
print(f"Accuracy: {best_accuracy:.4f}")

print(
    "\nThe model with the highest Macro F1 Score is selected "
    "as the leading candidate because Macro F1 gives equal "
    "importance to each quality class."
)


# ============================================================
# 15. SAVE PROJECT SUMMARY
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "project_summary.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("WINE QUALITY PREDICTION - PROJECT SUMMARY\n")
    file.write("=" * 55 + "\n\n")

    file.write(f"Dataset records used: {len(df)}\n")
    file.write(f"Number of chemical features: {len(feature_columns)}\n")
    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Testing records: {len(X_test)}\n")
    file.write(f"Duplicate records: {duplicate_count}\n\n")

    file.write("Models evaluated:\n")
    file.write("1. Random Forest Classifier\n")
    file.write("2. SGD Classifier\n")
    file.write("3. Support Vector Classifier\n\n")

    file.write("MODEL COMPARISON\n")
    file.write(comparison_df.to_string(index=False))
    file.write("\n\n")

    file.write(f"Leading model: {best_model_name}\n")
    file.write(f"Accuracy: {best_accuracy:.4f}\n")
    file.write(f"Macro F1 Score: {best_macro_f1:.4f}\n\n")

    file.write("CONCLUSION\n")
    file.write(
        "The models were evaluated using accuracy, macro precision, "
        "macro recall, macro F1 score, weighted F1 score, classification "
        "reports, and confusion matrices. The leading model was selected "
        "using macro F1 score to account for class imbalance. Its "
        "performance should be validated on additional data before "
        "deployment.\n"
    )


# ============================================================
# 16. COMPLETION MESSAGE
# ============================================================

print("\n" + "=" * 65)
print("WINE QUALITY PREDICTION COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nAll reports, charts, and model results saved in:")
print(OUTPUT_DIR)

print("\nGenerated files include:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)

print("\nThank you!")


# ============================================================
# OASIS INFOBYTE - DATA ANALYTICS INTERNSHIP
# LEVEL 2 - TASK 1: HOUSE PRICE PREDICTION
# ============================================================
#
# OBJECTIVE:
# Predict house prices using Linear Regression.
#
# MODELS:
# 1. Linear Regression
# 2. Ridge Regression (Bonus)
# 3. Lasso Regression (Bonus)
#
# TECH STACK:
# Python, Pandas, NumPy, Scikit-learn,
# Matplotlib, Seaborn
#
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 2. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "House Price Prediction Dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "output"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42


print("=" * 70)
print("OASIS INFOBYTE - LEVEL 2 TASK 1")
print("HOUSE PRICE PREDICTION USING LINEAR REGRESSION")
print("=" * 70)


# ============================================================
# 3. LOAD DATASET
# ============================================================

print("\n========== LOADING DATASET ==========\n")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

# Standardise column names
df.columns = df.columns.str.strip()

print("Dataset loaded successfully!")

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()


# ============================================================
# 4. DATA CLEANING
# ============================================================

print("\n========== DATA CLEANING ==========\n")

# Remove unnecessary index column

if "Id" in df.columns:
    df.drop(columns=["Id"], inplace=True)

# Convert numerical columns

numeric_columns = [
    "Area",
    "Bedrooms",
    "Bathrooms",
    "Floors",
    "YearBuilt",
    "Price"
]

for column in numeric_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# Clean categorical columns

categorical_columns = [
    "Location",
    "Condition",
    "Garage"
]

for column in categorical_columns:

    if column in df.columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
            .str.title()
        )

# Remove exact duplicate records

duplicates = df.duplicated().sum()

print("Duplicate Records:", duplicates)

df.drop_duplicates(inplace=True)

# Remove records without target value

df.dropna(
    subset=["Price"],
    inplace=True
)

# Validate required columns

required_columns = numeric_columns + categorical_columns

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if len(df) < 5:
    raise ValueError(
        "Insufficient valid records for model training."
    )

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nCleaned Dataset Shape:")
print(df.shape)


# ============================================================
# 5. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================

print("\n========== EXPLORATORY DATA ANALYSIS ==========\n")

print("\nDescriptive Statistics:")
print(df.describe(include="all"))

print("\nPrice Statistics:")
print(df["Price"].describe())

# Save descriptive statistics

df.describe(include="all").to_csv(
    os.path.join(
        OUTPUT_DIR,
        "descriptive_statistics.csv"
    )
)

# Missing value report

missing_report = pd.DataFrame({

    "Column": df.columns,

    "Missing Values": df.isnull().sum().values,

    "Missing Percentage": (
        df.isnull().mean().values * 100
    )

})

missing_report.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "missing_values_report.csv"
    ),
    index=False
)


# ============================================================
# 6. TARGET VARIABLE DISTRIBUTION
# ============================================================

print("\n========== PRICE DISTRIBUTION ==========\n")

plt.figure(figsize=(10, 6))

sns.histplot(
    df["Price"],
    kde=True,
    bins=30
)

plt.title(
    "Distribution of House Prices",
    fontsize=16
)

plt.xlabel("House Price")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "price_distribution.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 7. FEATURE SELECTION
# ============================================================

print("\n========== FEATURE SELECTION ==========\n")

# Features:
# Area       - Larger houses may have higher prices.
# Bedrooms   - Number of bedrooms can influence price.
# Bathrooms  - More bathrooms may increase property value.
# Floors     - Number of floors may influence price.
# YearBuilt  - Property age may affect value.
# Location   - Location is an important property factor.
# Condition  - Property condition influences market value.
# Garage     - Garage availability may affect price.

X = df.drop(columns=["Price"])

y = df["Price"]

print("Selected Input Features:")
print(X.columns.tolist())

print("\nTarget Variable:")
print("Price")


# ============================================================
# 8. CORRELATION ANALYSIS
# ============================================================

print("\n========== CORRELATION ANALYSIS ==========\n")

# Numerical feature correlation

correlation_data = df.select_dtypes(
    include=np.number
)

correlation_matrix = correlation_data.corr()

print(correlation_matrix)

correlation_matrix.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "correlation_matrix.csv"
    )
)

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title(
    "House Price Dataset Correlation Heatmap"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "correlation_heatmap.png"
    ),
    dpi=300
)

plt.show()

# Correlation with Price

price_correlation = (
    correlation_matrix["Price"]
    .drop("Price")
    .sort_values(
        ascending=False,
        key=lambda values: values.abs()
    )
)

print("\nCorrelation with House Price:")
print(price_correlation)


# ============================================================
# 9. TRAIN TEST SPLIT
# ============================================================

print("\n========== TRAIN TEST SPLIT ==========\n")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print(
    "Training Percentage:",
    round(len(X_train) / len(X) * 100, 2),
    "%"
)

print(
    "Testing Percentage:",
    round(len(X_test) / len(X) * 100, 2),
    "%"
)


# ============================================================
# 10. DATA PREPROCESSING
# ============================================================

print("\n========== DATA PREPROCESSING ==========\n")

numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

# Numerical pipeline:
# 1. Fill missing values using median.
# 2. Standardise numerical features.

numeric_transformer = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(strategy="median")
        ),

        (
            "scaler",
            StandardScaler()
        )

    ]
)

# Categorical pipeline:
# 1. Fill missing categories using most frequent value.
# 2. Apply One-Hot Encoding.

categorical_transformer = Pipeline(
    steps=[

        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),

        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )

    ]
)

# Combine both pipelines

preprocessor = ColumnTransformer(
    transformers=[

        (
            "numeric",
            numeric_transformer,
            numeric_features
        ),

        (
            "categorical",
            categorical_transformer,
            categorical_features
        )

    ]
)


# ============================================================
# 11. BUILD MACHINE LEARNING MODELS
# ============================================================

print("\n========== MODEL TRAINING ==========\n")

models = {

    "Linear Regression": LinearRegression(),

    "Ridge Regression": Ridge(
        alpha=1.0
    ),

    "Lasso Regression": Lasso(
        alpha=0.1,
        max_iter=10000
    )

}

results = []

trained_models = {}

predictions = {}

for model_name, model in models.items():

    print("\nTraining:", model_name)

    # Create complete pipeline

    pipeline = Pipeline(
        steps=[

            (
                "preprocessor",
                preprocessor
            ),

            (
                "model",
                model
            )

        ]
    )

    # Train the model

    pipeline.fit(
        X_train,
        y_train
    )

    # Predict house prices

    y_pred = pipeline.predict(
        X_test
    )

    trained_models[model_name] = pipeline

    predictions[model_name] = y_pred

    # Evaluation metrics

    mse = mean_squared_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    r2 = r2_score(
        y_test,
        y_pred
    )

    results.append({

        "Model": model_name,

        "MSE": mse,

        "RMSE": rmse,

        "MAE": mae,

        "R2 Score": r2

    })

    print("\nEvaluation Results:")

    print("MSE:", round(mse, 2))

    print("RMSE:", round(rmse, 2))

    print("MAE:", round(mae, 2))

    print("R2 Score:", round(r2, 4))


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

print("\n========== MODEL COMPARISON ==========\n")

results_df = pd.DataFrame(results)

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_comparison.csv"
    ),
    index=False
)


# ============================================================
# 13. ACTUAL VS PREDICTED PRICE
# ============================================================

print("\n========== ACTUAL VS PREDICTED ==========\n")

best_index = results_df["RMSE"].idxmin()

best_model_name = results_df.loc[
    best_index,
    "Model"
]

best_model = trained_models[
    best_model_name
]

best_predictions = predictions[
    best_model_name
]

plt.figure(figsize=(9, 7))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.7
)

minimum = min(
    y_test.min(),
    best_predictions.min()
)

maximum = max(
    y_test.max(),
    best_predictions.max()
)

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--"
)

plt.title(
    f"Actual vs Predicted House Prices\n{best_model_name}"
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "actual_vs_predicted.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 14. RESIDUAL ANALYSIS
# ============================================================

print("\n========== RESIDUAL ANALYSIS ==========\n")

residuals = y_test.values - best_predictions

plt.figure(figsize=(9, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.7
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title(
    f"Residual Plot - {best_model_name}"
)

plt.xlabel("Predicted Prices")
plt.ylabel("Residuals")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "residual_plot.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 15. COEFFICIENT ANALYSIS
# ============================================================

print("\n========== COEFFICIENT ANALYSIS ==========\n")

# Transform training features using fitted preprocessor

fitted_preprocessor = best_model.named_steps[
    "preprocessor"
]

feature_names = fitted_preprocessor.get_feature_names_out()

coefficients = best_model.named_steps[
    "model"
].coef_

coefficient_df = pd.DataFrame({

    "Feature": feature_names,

    "Coefficient": coefficients

})

coefficient_df["Absolute Impact"] = (
    coefficient_df["Coefficient"].abs()
)

coefficient_df.sort_values(
    by="Absolute Impact",
    ascending=False,
    inplace=True
)

print("\nFeature Coefficients:")
print(
    coefficient_df.to_string(index=False)
)

coefficient_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_coefficients.csv"
    ),
    index=False
)

# Top positive and negative coefficients

top_positive = coefficient_df.sort_values(
    by="Coefficient",
    ascending=False
).head(10)

top_negative = coefficient_df.sort_values(
    by="Coefficient",
    ascending=True
).head(10)

print("\nTop Positive Features:")
print(
    top_positive[
        ["Feature", "Coefficient"]
    ].to_string(index=False)
)

print("\nTop Negative Features:")
print(
    top_negative[
        ["Feature", "Coefficient"]
    ].to_string(index=False)
)

# Coefficient visualisation

top_features = coefficient_df.head(15).sort_values(
    by="Coefficient"
)

plt.figure(figsize=(11, 7))

sns.barplot(
    data=top_features,
    x="Coefficient",
    y="Feature",
    hue="Feature",
    palette="coolwarm",
    legend=False
)

plt.title(
    "Top Features Affecting House Prices"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "feature_coefficients.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 16. SAVE PREDICTION RESULTS
# ============================================================

print("\n========== SAVING PREDICTIONS ==========\n")

prediction_df = pd.DataFrame({

    "Actual Price": y_test.values,

    "Predicted Price": best_predictions,

    "Residual": residuals

})

prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "house_price_predictions.csv"
    ),
    index=False
)


# ============================================================
# 17. FINAL REPORT
# ============================================================

print("\n========== FINAL PROJECT SUMMARY ==========\n")

print("Total Dataset Records:", len(df))

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("\nModel Comparison:")

print(
    results_df.to_string(index=False)
)

print("\nBest Model Based on Lowest RMSE:")

print(best_model_name)

best_metrics = results_df.loc[
    results_df["Model"] == best_model_name
].iloc[0]

print("\nBest Model Metrics:")

print("MSE:", round(best_metrics["MSE"], 2))

print("RMSE:", round(best_metrics["RMSE"], 2))

print("MAE:", round(best_metrics["MAE"], 2))

print("R2 Score:", round(best_metrics["R2 Score"], 4))


# Save final report

with open(
    os.path.join(
        OUTPUT_DIR,
        "project_summary.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "OASIS INFOBYTE - LEVEL 2 TASK 1\n"
    )

    file.write(
        "HOUSE PRICE PREDICTION\n"
    )

    file.write("=" * 55 + "\n\n")

    file.write(
        f"Dataset Records: {len(df)}\n"
    )

    file.write(
        f"Training Records: {len(X_train)}\n"
    )

    file.write(
        f"Testing Records: {len(X_test)}\n\n"
    )

    file.write(
        "MODEL PERFORMANCE:\n"
    )

    file.write(
        results_df.to_string(index=False)
    )

    file.write(
        f"\n\nBest Model: {best_model_name}\n"
    )

    file.write(
        f"RMSE: {best_metrics['RMSE']:.2f}\n"
    )

    file.write(
        f"R2 Score: {best_metrics['R2 Score']:.4f}\n"
    )


# ============================================================
# 18. COMPLETION
# ============================================================

print("\n" + "=" * 70)

print("HOUSE PRICE PREDICTION COMPLETED SUCCESSFULLY!")

print("=" * 70)

print("\nAll output files saved in:")

print(OUTPUT_DIR)

print("\nPROJECT EXECUTION COMPLETED!")

print("=" * 70)


# ================================================================
# OASIS INFOBYTE - DATA ANALYTICS INTERNSHIP
# LEVEL 1 - TASK 3: CLEANING DATA
# PROJECT: CONCERT TOURING DATA CLEANING
# ================================================================

import pandas as pd
import numpy as np
import re
from pathlib import Path

# ================================================================
# 1. FILE PATH CONFIGURATION
# ================================================================

BASE_PATH = Path(__file__).resolve().parent

DATASET_PATH = BASE_PATH / "touring_data.csv"

OUTPUT_PATH = BASE_PATH / "output"

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

CLEANED_FILE = OUTPUT_PATH / "cleaned_touring_data.csv"
QUALITY_FILE = OUTPUT_PATH / "data_quality_report.csv"
SUMMARY_FILE = OUTPUT_PATH / "before_after_summary.csv"
OUTLIER_FILE = OUTPUT_PATH / "outlier_report.csv"
DECISION_FILE = OUTPUT_PATH / "cleaning_decisions.txt"


# ================================================================
# 2. HELPER FUNCTIONS
# ================================================================

def clean_column_name(column):

    column = str(column)

    column = column.replace("\u00a0", " ")

    column = re.sub(r"\s+", " ", column)

    return column.strip()


def clean_text(value):

    if pd.isna(value):
        return np.nan

    value = str(value)

    value = value.replace("\u00a0", " ")

    value = re.sub(r"\s+", " ", value)

    return value.strip()


def extract_number(value):

    if pd.isna(value):
        return np.nan

    value = str(value)

    match = re.search(r"-?\d[\d,]*(?:\.\d+)?", value)

    if match:
        return float(match.group().replace(",", ""))

    return np.nan


def clean_tour_title(value):

    if pd.isna(value):
        return np.nan

    value = clean_text(value)

    # Remove footnote symbols
    value = re.sub(r"[†‡*]", "", value)

    # Remove footnote references such as [a], [4], [b]
    value = re.sub(r"\[[^\]]*\]", "", value)

    return re.sub(r"\s+", " ", value).strip()


# ================================================================
# 3. LOAD DATASET
# ================================================================

print("\n" + "=" * 65)
print("CONCERT TOURING DATA - DATA CLEANING")
print("=" * 65)

df = pd.read_csv(
    DATASET_PATH,
    encoding="utf-8-sig"
)

# Preserve the original data for comparison
original_df = df.copy()

# Clean column names
df.columns = [clean_column_name(c) for c in df.columns]

print("\n========== ORIGINAL DATASET ==========")

print(df.head())

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()


# ================================================================
# 4. INITIAL DATA QUALITY REPORT
# ================================================================

print("\n========== INITIAL DATA QUALITY ==========")

initial_missing = df.isnull().sum()

initial_duplicates = df.duplicated().sum()

print("\nMissing Values:")
print(initial_missing)

print("\nDuplicate Rows:", initial_duplicates)


# ================================================================
# 5. STANDARDISE TEXT COLUMNS
# ================================================================

print("\n========== TEXT STANDARDISATION ==========")

text_columns = [
    "Artist",
    "Tour title",
    "Year(s)",
    "Ref."
]

for column in text_columns:

    if column in df.columns:

        df[column] = df[column].apply(clean_text)


# Clean tour title footnote annotations
if "Tour title" in df.columns:

    df["Tour title"] = df["Tour title"].apply(
        clean_tour_title
    )

# Standardise artist names and remove accidental spaces
if "Artist" in df.columns:

    df["Artist"] = df["Artist"].str.strip().str.title()


# ================================================================
# 6. NUMERIC DATA CLEANING
# ================================================================

print("\n========== NUMERIC DATA CLEANING ==========")

numeric_columns = [
    "Rank",
    "Peak",
    "All Time Peak",
    "Actual gross",
    "Adjusted gross (in 2022 dollars)",
    "Shows",
    "Average gross"
]

for column in numeric_columns:

    if column in df.columns:

        df[column] = df[column].apply(extract_number)

        # Convert integer-like columns
        if column in [
            "Rank",
            "Peak",
            "All Time Peak",
            "Shows"
        ]:

            df[column] = df[column].astype("Int64")

        else:

            df[column] = df[column].astype("float64")


# ================================================================
# 7. YEAR STANDARDISATION
# ================================================================

print("\n========== YEAR STANDARDISATION ==========")

if "Year(s)" in df.columns:

    df["Year(s)"] = (
        df["Year(s)"]
        .str.replace("–", "-", regex=False)
        .str.replace("—", "-", regex=False)
        .str.strip()
    )


# ================================================================
# 8. DUPLICATE REMOVAL
# ================================================================

print("\n========== DUPLICATE REMOVAL ==========")

duplicates_removed = df.duplicated().sum()

df = df.drop_duplicates().copy()

print("Duplicate Records Removed:", duplicates_removed)


# ================================================================
# 9. MISSING VALUE HANDLING
# ================================================================

print("\n========== MISSING VALUE ANALYSIS ==========")

missing_before = df.isnull().sum()

print(missing_before)

# Do not fill missing ranking information.
# Blank Peak / All Time Peak values mean that the ranking
# was not supplied in the source dataset.

# Do not invent missing reference information.
# Missing reference values remain missing.

# For essential descriptive fields, retain missing values
# and report them rather than inventing data.

print("\nMissing values retained where information is unavailable.")


# ================================================================
# 10. DATA TYPE VALIDATION
# ================================================================

print("\n========== DATA TYPE VALIDATION ==========")

expected_dtypes = {
    "Rank": "Int64",
    "Peak": "Int64",
    "All Time Peak": "Int64",
    "Actual gross": "float64",
    "Adjusted gross (in 2022 dollars)": "float64",
    "Shows": "Int64",
    "Average gross": "float64",
    "Artist": "object",
    "Tour title": "object",
    "Year(s)": "object",
    "Ref.": "object"
}

dtype_accuracy = {}

for column, expected_type in expected_dtypes.items():

    if column in df.columns:

        actual_type = str(df[column].dtype)

        dtype_accuracy[column] = (
            actual_type == expected_type
        )

        print(
            column,
            "Expected:", expected_type,
            "Actual:", actual_type
        )


# ================================================================
# 11. OUTLIER DETECTION USING IQR
# ================================================================

print("\n========== OUTLIER DETECTION ==========")

outlier_results = []

outlier_columns = [
    "Actual gross",
    "Adjusted gross (in 2022 dollars)",
    "Shows",
    "Average gross"
]

for column in outlier_columns:

    if column not in df.columns:
        continue

    values = df[column].dropna()

    if len(values) < 4:
        continue

    Q1 = values.quantile(0.25)

    Q3 = values.quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR

    upper_limit = Q3 + 1.5 * IQR

    outliers = (
        (df[column] < lower_limit) |
        (df[column] > upper_limit)
    )

    count = int(outliers.sum())

    outlier_results.append({

        "Column": column,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower Limit": lower_limit,
        "Upper Limit": upper_limit,
        "Outlier Count": count

    })

    # Preserve legitimate extreme concert tour values.
    # Do not remove or cap them automatically.

    df[column + "_Outlier"] = outliers.fillna(False)

    print("\nColumn:", column)

    print("Lower Limit:", lower_limit)

    print("Upper Limit:", upper_limit)

    print("Outliers:", count)


outlier_report = pd.DataFrame(outlier_results)

outlier_report.to_csv(
    OUTLIER_FILE,
    index=False
)


# ================================================================
# 12. VALUE RANGE ANOMALIES
# ================================================================

print("\n========== VALUE RANGE VALIDATION ==========")

range_checks = {
    "Rank": (1, None),
    "Peak": (1, None),
    "All Time Peak": (1, None),
    "Shows": (1, None),
    "Actual gross": (0, None),
    "Adjusted gross (in 2022 dollars)": (0, None),
    "Average gross": (0, None)
}

range_results = []

for column, limits in range_checks.items():

    if column not in df.columns:
        continue

    minimum, maximum = limits

    invalid = df[column].notna() & (df[column] < minimum)

    if maximum is not None:
        invalid |= df[column].notna() & (df[column] > maximum)

    range_results.append({
        "Column": column,
        "Invalid Value Count": int(invalid.sum())
    })

    print(
        column,
        "Invalid Values:",
        int(invalid.sum())
    )


# ================================================================
# 13. BEFORE VS AFTER SUMMARY
# ================================================================

print("\n========== BEFORE VS AFTER SUMMARY ==========")

before_rows = len(original_df)

after_rows = len(df)

before_missing = int(original_df.isnull().sum().sum())

after_missing = int(df.isnull().sum().sum())

before_duplicates = int(original_df.duplicated().sum())

after_duplicates = int(df.duplicated().sum())

before_dtypes = sum(
    original_df.dtypes.astype(str).values !=
    original_df.dtypes.astype(str).values
)

# Count columns matching expected final data types
valid_dtype_count = sum(dtype_accuracy.values())

total_expected_columns = len(dtype_accuracy)

summary = pd.DataFrame({

    "Metric": [
        "Total Rows",
        "Total Columns",
        "Missing Values",
        "Duplicate Rows",
        "Columns Matching Expected Data Types"
    ],

    "Before Cleaning": [
        before_rows,
        original_df.shape[1],
        before_missing,
        before_duplicates,
        "Not validated"
    ],

    "After Cleaning": [
        after_rows,
        df.shape[1],
        after_missing,
        after_duplicates,
        f"{valid_dtype_count}/{total_expected_columns}"
    ]

})

print(summary.to_string(index=False))

summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# ================================================================
# 14. DATA QUALITY REPORT
# ================================================================

print("\n========== FINAL DATA QUALITY REPORT ==========")

quality_report = pd.DataFrame({

    "Column": df.columns,

    "Data Type": [
        str(df[column].dtype)
        for column in df.columns
    ],

    "Missing Values": [
        int(df[column].isnull().sum())
        for column in df.columns
    ],

    "Unique Values": [
        int(df[column].nunique())
        for column in df.columns
    ]

})

print(quality_report.to_string(index=False))

quality_report.to_csv(
    QUALITY_FILE,
    index=False
)


# ================================================================
# 15. SAVE CLEANED DATASET
# ================================================================

print("\n========== SAVING CLEANED DATASET ==========")

df.to_csv(
    CLEANED_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("Cleaned Dataset Saved:", CLEANED_FILE)


# ================================================================
# 16. DOCUMENT CLEANING DECISIONS
# ================================================================

decisions = """
DATA CLEANING DECISIONS
=======================

1. COLUMN STANDARDISATION
   Removed extra spaces and non-breaking spaces from column names.

2. TEXT STANDARDISATION
   Removed unnecessary spaces from text columns.
   Standardised artist names.
   Removed footnote markers and citation annotations from tour titles.

3. NUMERIC CLEANING
   Removed currency symbols and commas from monetary columns.
   Removed ranking footnote annotations.
   Converted numerical columns into appropriate numeric data types.

4. YEAR STANDARDISATION
   Standardised year ranges by converting en dashes and em dashes
   into regular hyphens.
   Year ranges were retained as strings because they represent
   periods rather than individual dates.

5. DUPLICATE REMOVAL
   Exact duplicate records were identified and removed.

6. MISSING VALUE HANDLING
   Missing Peak, All Time Peak and Ref. values were retained.
   These values represent unavailable source information.
   No artificial ranking or reference values were invented.

7. OUTLIER DETECTION
   Used the Interquartile Range (IQR) method.
   Potential outliers were flagged for investigation.
   Extreme concert tour revenues were retained because they may
   represent legitimate high-performing tours.

8. DATA TYPE CORRECTION
   Ranking and show columns were converted to nullable integers.
   Monetary columns were converted to floating-point values.
   Text and year-range columns were retained as strings.

9. DATA VALIDATION
   Checked numerical value ranges and recorded invalid values.

10. OUTPUT
    Saved the cleaned dataset and quality reports separately.
"""

with open(DECISION_FILE, "w", encoding="utf-8") as file:

    file.write(decisions)


# ================================================================
# 17. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 65)

print("DATA CLEANING COMPLETED SUCCESSFULLY")

print("=" * 65)

print("Original Rows:", before_rows)

print("Final Rows:", after_rows)

print("Duplicates Removed:", duplicates_removed)

print("Missing Values Before:", before_missing)

print("Missing Values After:", after_missing)

print("Outlier Columns Analysed:", len(outlier_results))

print("\nAll output files saved in:")

print(OUTPUT_PATH)

print("\nPROJECT EXECUTION COMPLETED!")

print("=" * 65)

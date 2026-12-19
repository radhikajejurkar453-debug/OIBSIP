# Data Cleaning and Preprocessing – Concert Touring Dataset

## Project Overview

This project was completed as part of the **Oasis Infobyte Data Analytics Internship – Level 1, Task 3: Cleaning Data**.

The objective of this project is to perform data cleaning and preprocessing on a concert touring dataset using Python.

The dataset contains information about major concert tours, including artist names, tour titles, rankings, actual gross revenue, inflation-adjusted gross revenue, number of shows, and average gross revenue.

The project focuses on identifying data quality issues, handling missing values, removing duplicate records, standardising text and numerical values, correcting data types, detecting outliers, and preparing a clean dataset for further analysis.

## Project Objectives

- Inspect the dataset and generate an initial data quality report.
- Identify missing values and duplicate records.
- Standardise inconsistent text and formatting.
- Clean currency-formatted numerical values.
- Correct column data types.
- Detect potential outliers using the Interquartile Range (IQR) method.
- Validate numerical values against basic range conditions.
- Compare the dataset before and after cleaning.
- Export the cleaned dataset into a CSV file.
- Document data cleaning decisions.

## Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical operations |
| Regular Expressions (`re`) | Text and numerical value extraction |
| pathlib | File and directory management |

## Dataset Information

**Dataset Name:** Concert Touring Data

The dataset contains information about concert tours by popular artists such as Taylor Swift, Beyoncé, Madonna, Pink, and others.

### Original Dataset Overview

| Metric | Value |
|---|---:|
| Total Records | 20 |
| Total Columns | 11 |
| Missing Values | 25 |
| Duplicate Records | 0 |

### Dataset Columns

| Column | Description |
|---|---|
| Rank | Overall tour ranking |
| Peak | Highest chart position |
| All Time Peak | Highest all-time ranking |
| Actual gross | Actual revenue generated |
| Adjusted gross (in 2022 dollars) | Inflation-adjusted revenue |
| Artist | Artist or performer name |
| Tour title | Name of the concert tour |
| Year(s) | Tour duration |
| Shows | Number of concerts performed |
| Average gross | Average revenue per show |
| Ref. | Source reference information |

## Data Cleaning and Preprocessing Workflow

### 1. Data Loading and Initial Inspection

The dataset was loaded using Pandas.

Initial inspection was performed using:

- `head()` – Displays the first five records.
- `shape` – Checks the number of rows and columns.
- `info()` – Inspects column data types.
- `isnull().sum()` – Identifies missing values.
- `duplicated().sum()` – Identifies duplicate records.

**Initial Dataset Shape:** 20 rows × 11 columns.

### 2. Initial Data Quality Analysis

The initial missing-value analysis produced the following results:

| Column | Missing Values |
|---|---:|
| Rank | 0 |
| Peak | 11 |
| All Time Peak | 14 |
| Actual gross | 0 |
| Adjusted gross (in 2022 dollars) | 0 |
| Artist | 0 |
| Tour title | 0 |
| Year(s) | 0 |
| Shows | 0 |
| Average gross | 0 |
| Ref. | 0 |
| **Total** | **25** |

The dataset contained 25 missing values, all in the ranking-related columns.

No duplicate records were found.

### 3. Text Standardisation

Text columns were standardised to improve consistency and readability.

The following operations were performed:

- Removed unnecessary leading and trailing spaces.
- Removed non-breaking spaces.
- Standardised artist names.
- Removed footnote symbols such as `†` and `‡` from tour titles.
- Removed reference annotations such as `[1]`, `[2]`, and `[a]` from tour titles.

### 4. Numerical Data Cleaning

The original dataset contained monetary values represented as strings with currency symbols and commas.

Examples:

- `$780,000,000`
- `$579,800,000`
- `$13,928,571`

The following operations were performed:

- Removed currency symbols.
- Removed thousands separators.
- Extracted numerical values from annotated ranking fields.
- Converted monetary columns into floating-point data types.
- Converted ranking and show-count columns into nullable integer data types.

This made the numerical columns suitable for calculations and analysis.

### 5. Year Standardisation

The dataset contained different dash characters in year ranges.

Examples:

- `2023–2024`
- `2008–2009`

These were standardised into a consistent hyphen format:

- `2023-2024`
- `2008-2009`

Year ranges were retained as strings because they represent periods rather than individual dates.

### 6. Duplicate Removal

Duplicate records were identified using Pandas' `duplicated()` method.

| Metric | Result |
|---|---:|
| Duplicate Records Before Cleaning | 0 |
| Duplicate Records Removed | 0 |
| Records Remaining | 20 |

No records needed to be removed because the dataset contained no duplicate rows.

### 7. Missing Value Handling

Missing ranking information was retained rather than replaced with artificial values.

The following decisions were made:

- Missing `Peak` values were retained as null.
- Missing `All Time Peak` values were retained as null.
- No mean or median imputation was applied.
- No artificial ranking or reference values were created.

**Reason:** Missing ranking information was unavailable in the original source. Replacing it with estimated values could introduce misleading information.

### 8. Data Type Correction

The data types were corrected to ensure that each column had an appropriate format.

| Column | Final Data Type |
|---|---|
| Rank | Int64 |
| Peak | Int64 |
| All Time Peak | Int64 |
| Actual gross | float64 |
| Adjusted gross (in 2022 dollars) | float64 |
| Shows | Int64 |
| Average gross | float64 |
| Artist | object |
| Tour title | object |
| Year(s) | object |
| Ref. | object |

**Result:** All 11 original columns matched their expected data types.

### 9. Outlier Detection Using IQR

The Interquartile Range (IQR) method was used to identify potential outliers in four numerical columns.

**IQR Formula:**

\[
IQR = Q3 - Q1
\]

\[
Lower\ Bound = Q1 - 1.5 \times IQR
\]

\[
Upper\ Bound = Q3 + 1.5 \times IQR
\]

#### Outlier Detection Results

| Column | Q1 | Q3 | IQR | Outliers |
|---|---:|---:|---:|---:|
| Actual gross | 191,500,000 | 315,287,558.75 | 123,787,558.75 | 2 |
| Adjusted gross (in 2022 dollars) | 245,755,688.25 | 392,445,084.25 | 146,689,396 | 1 |
| Shows | 59 | 134.5 | 75.5 | 1 |
| Average gross | 1,647,508 | 4,933,024.25 | 3,285,516.25 | 2 |

#### Interpretation

- Actual gross: 2 potential outliers were identified.
- Adjusted gross: 1 potential outlier was identified.
- Shows: 1 potential outlier was identified.
- Average gross: 2 potential outliers were identified.

**Total: 6 outlier flags across four numerical columns.**

These are column-level outlier flags and may overlap across records. They do not necessarily represent six different concert tours.

#### Outlier Handling Decision

Potential outliers were retained instead of being deleted or modified.

Unusually high concert revenue or a large number of shows may represent genuine characteristics of successful concert tours.

Four additional Boolean indicator columns were created:

- `Actual gross_Outlier`
- `Adjusted gross (in 2022 dollars)_Outlier`
- `Shows_Outlier`
- `Average gross_Outlier`

These columns identify potential outliers while preserving the original numerical values.

### 10. Value Range Validation

Numerical values were checked against basic validity conditions configured in the Python script.

| Column | Invalid Values |
|---|---:|
| Rank | 0 |
| Peak | 0 |
| All Time Peak | 0 |
| Shows | 0 |
| Actual gross | 0 |
| Adjusted gross (in 2022 dollars) | 0 |
| Average gross | 0 |

No invalid values were detected using the configured range checks.

## Before and After Cleaning Summary

The following table shows the results obtained after executing the cleaning script.

| Metric | Before Cleaning | After Cleaning |
|---|---:|---:|
| Total Rows | 20 | 20 |
| Original Columns | 11 | 11 |
| Missing Values | 25 | 25 |
| Duplicate Rows | 0 | 0 |
| Original Columns with Correct Data Types | Not validated | 11/11 |

**Final Exported Dataset Dimensions: 20 rows × 15 columns.**

The final dataset contains the original 11 columns and four additional Boolean outlier indicator columns.

The missing values remained unchanged because unavailable ranking information was intentionally preserved.

## Final Data Quality Report

| Metric | Result |
|---|---:|
| Original Records | 20 |
| Final Records | 20 |
| Original Columns | 11 |
| Additional Outlier Columns | 4 |
| Final Columns | 15 |
| Missing Values | 25 |
| Duplicate Records | 0 |
| Original Columns with Correct Data Types | 11/11 |

## Key Findings

- The original dataset contained 20 records and 11 columns.
- A total of 25 missing values were identified in `Peak` and `All Time Peak`.
- No duplicate records were found.
- Currency symbols, commas and ranking annotations were cleaned.
- Tour titles and year ranges were standardised.
- All 11 original columns were converted to their expected data types.
- Six outlier flags were detected across four numerical columns.
- No invalid numerical values were detected using the configured range checks.
- Potential outliers and unavailable ranking information were retained to preserve source-data accuracy.
- The final cleaned dataset was exported with 20 records and 15 columns.

## Data Cleaning Decisions

| Data Issue | Action Taken | Reason |
|---|---|---|
| Currency symbols | Removed | Enable numerical calculations |
| Commas in monetary values | Removed | Convert text into numeric values |
| Ranking annotations | Numeric values extracted | Standardise ranking information |
| Tour title footnotes | Removed | Improve text consistency |
| Inconsistent year separators | Standardised | Maintain consistent formatting |
| Missing rankings | Retained | Avoid inventing information |
| Duplicate records | Checked; none removed | No duplicates existed |
| Potential outliers | Flagged and retained | Preserve potentially genuine extreme values |
| Incorrect data types | Converted | Improve analysis readiness |

## Project Outputs

The program automatically generates the following files inside the `output` directory:

| File Name | Description |
|---|---|
| `cleaned_touring_data.csv` | Final cleaned dataset |
| `data_quality_report.csv` | Column-wise data quality report |
| `before_after_summary.csv` | Before and after cleaning comparison |
| `outlier_report.csv` | IQR-based outlier detection results |
| `cleaning_decisions.txt` | Documentation of data cleaning decisions |

## Project Folder Structure

```text
DataAnalytics-L1-Task3-DataCleaning/
│
├── README.md
├── clean_touring_data.py
├── touring_data.csv
│
└── output/
    ├── cleaned_touring_data.csv
    ├── data_quality_report.csv
    ├── before_after_summary.csv
    ├── outlier_report.csv
    └── cleaning_decisions.txt
```

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd DataAnalytics-L1-Task3-DataCleaning
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy
```

### Step 4: Place the Dataset

Place `touring_data.csv` in the main project directory, alongside the Python script.

### Step 5: Execute the Python Script

```bash
python clean_touring_data.py
```

The cleaned dataset and all generated reports will automatically be saved inside the `output` directory.

## Conclusion

This project demonstrates practical data cleaning and preprocessing techniques using Python, Pandas and NumPy.

The original concert touring dataset contained missing ranking information, currency-formatted numerical values, inconsistent text formatting and potential outliers.

These data quality issues were systematically analysed and addressed through text standardisation, numerical conversion, duplicate checking, missing-value assessment, data type correction, IQR-based outlier detection and value range validation.

The final dataset was successfully exported with corrected data types and additional outlier indicator columns.

Through this project, practical knowledge was gained in data quality assessment, data preprocessing, missing-value handling, outlier detection, Pandas, NumPy and regular expressions.

## Internship Details

| Detail | Information |
|---|---|
| Organization | Oasis Infobyte |
| Internship Track | Data Analytics |
| Level | Level 1 |
| Task Number | Task 3 |
| Task Name | Cleaning Data |
| Programming Language | Python |
| Libraries | Pandas, NumPy |

## Author

**Radhika Jejurkar**

---

**Project Status:** Completed Successfully

*Oasis Infobyte – Data Analytics Internship*
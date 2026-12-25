# Wine Quality Prediction – Classification Models

## Project Overview

This project was completed as part of the **Oasis Infobyte Data Analytics Internship – Level 2, Task 2: Wine Quality Prediction**.

The objective of this project is to train and compare multiple machine learning classification models to predict wine quality scores based on their physicochemical properties using Python.

The dataset contains chemical measurements of wine, including fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, sulfur dioxide, density, pH, sulphates, and alcohol.

Three classification algorithms were implemented and evaluated:

- Random Forest Classifier
- Stochastic Gradient Descent (SGD) Classifier
- Support Vector Classifier (SVC)

The project focuses on data inspection, exploratory data analysis, class imbalance analysis, feature selection, model training, performance evaluation, confusion matrices, and Random Forest feature importance.

## Project Objectives

- Load and inspect the Wine Quality dataset.
- Examine the dataset structure, dimensions, and data types.
- Identify missing values and duplicate records.
- Analyse the distribution of wine quality scores.
- Perform exploratory data analysis on chemical features.
- Generate a correlation heatmap.
- Examine class imbalance and its effect on classification.
- Perform feature selection and prepare the target variable.
- Split the dataset into training and testing sets using stratification.
- Train three classification models.
- Evaluate models using accuracy, precision, recall, and F1-score.
- Generate classification reports and confusion matrices.
- Identify important features using Random Forest.
- Compare the performance of all three models.
- Select the best-performing model based on Macro F1-score.

## Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and model evaluation |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation and heatmaps |
| Visual Studio Code | Code development and execution |

## Dataset Information

**Dataset Name:** Wine Quality Dataset

**Dataset File:** `WineQT.csv`

The dataset contains physicochemical measurements of wine samples along with their quality scores.

### Original Dataset Overview

| Metric | Value |
|---|---:|
| Total Records | 1,143 |
| Total Original Columns | 13 |
| Chemical Features | 11 |
| Target Variable | quality |
| Identifier Column | Id |
| Missing Values | 0 |
| Duplicate Feature-and-Target Rows | 125 |

The `Id` column was excluded from model training because it is an identifier and does not represent a chemical property.

### Dataset Columns

| Column | Description |
|---|---|
| fixed acidity | Measures non-volatile acids in wine |
| volatile acidity | Measures volatile acids in wine |
| citric acid | Measures citric acid content |
| residual sugar | Amount of sugar remaining after fermentation |
| chlorides | Measures chloride concentration |
| free sulfur dioxide | Amount of free sulfur dioxide |
| total sulfur dioxide | Total sulfur dioxide concentration |
| density | Density of the wine |
| pH | Measures acidity or alkalinity |
| sulphates | Measures sulphate content |
| alcohol | Alcohol percentage |
| quality | Wine quality score and target variable |
| Id | Record identifier |

## Data Analysis and Machine Learning Workflow

### 1. Data Loading and Initial Inspection

The dataset was loaded using Pandas.

Initial inspection was performed using:

- `head()` – Displays the first five records.
- `shape` – Checks the number of rows and columns.
- `info()` – Inspects column names and data types.
- `describe()` – Generates descriptive statistics.
- `isnull().sum()` – Identifies missing values.
- `duplicated().sum()` – Identifies duplicate feature-and-target records.

**Initial Dataset Shape:** 1,143 rows × 13 columns.

The dataset contained 11 numerical chemical features, one target column (`quality`), and one identifier column (`Id`).

### 2. Data Cleaning and Quality Analysis

The following preprocessing operations were performed:

- Removed unnecessary spaces from column names.
- Converted dataset columns into numeric values.
- Removed records with missing target values, if present.
- Excluded the `Id` column from the modelling dataset.
- Generated a missing-value report.
- Checked for duplicate feature-and-target records.
- Generated descriptive statistics.

#### Missing Value Analysis

| Metric | Result |
|---|---:|
| Total Records | 1,143 |
| Missing Values | 0 |
| Missing Percentage | 0% |

No missing values were detected in the dataset.

#### Duplicate Record Analysis

| Metric | Result |
|---|---:|
| Duplicate Records Detected | 125 |
| Duplicate Records Removed | 0 |
| Records Used for Modelling | 1,143 |

A total of 125 duplicate feature-and-target rows were detected after excluding the `Id` column.

The current Python script reports these duplicate rows but does not remove them. They were retained during model training.

**Note:** These are repeated feature-and-target combinations, not necessarily proof of erroneous records. Their effect on model evaluation should be considered when interpreting the results.

### 3. Descriptive Statistical Analysis

Descriptive statistics were generated to understand the distribution and range of the chemical features.

Selected statistical results:

| Feature | Mean | Minimum | Maximum |
|---|---:|---:|---:|
| Fixed acidity | 8.3111 | 4.60 | 15.90 |
| Volatile acidity | 0.5313 | 0.12 | 1.58 |
| Citric acid | 0.2684 | 0.00 | 1.00 |
| Residual sugar | 2.5322 | 0.90 | 15.50 |
| Chlorides | 0.0869 | 0.01 | 0.61 |
| Density | 0.9967 | 0.9901 | 1.0037 |
| pH | 3.3110 | 2.74 | 4.01 |
| Sulphates | 0.6577 | 0.33 | 2.00 |
| Alcohol | 10.4421 | 8.40 | 14.90 |
| Quality | 5.6570 | 3 | 8 |

The average wine quality score was approximately **5.66**.

### 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the characteristics and distributions of the chemical properties.

A histogram with a KDE curve was generated for each chemical feature.

The visualisations help identify:

- Distribution patterns.
- Skewness in chemical measurements.
- Concentration of observations.
- Potentially unusual values.
- Differences in the measurement ranges.

The feature distribution charts were saved as:

`chemical_feature_distributions.png`

### 5. Wine Quality Score Distribution

The target variable `quality` was analysed to understand the number of wine samples in each quality category.

#### Quality Distribution Results

| Quality Score | Number of Wines | Percentage |
|---|---:|---:|
| 3 | 6 | 0.52% |
| 4 | 33 | 2.89% |
| 5 | 483 | 42.26% |
| 6 | 462 | 40.42% |
| 7 | 143 | 12.51% |
| 8 | 16 | 1.40% |
| **Total** | **1,143** | **100%** |

The distribution shows that most wine samples belong to quality scores 5 and 6.

Quality scores 3 and 8 have very few observations.

The quality distribution was visualised using a count plot and saved as:

`quality_distribution.png`

### 6. Class Imbalance Analysis

The dataset contains an unequal number of observations across wine quality categories.

| Metric | Value |
|---|---:|
| Majority Class | Quality 5 |
| Majority Class Count | 483 |
| Minority Class | Quality 3 |
| Minority Class Count | 6 |
| Majority-to-Minority Ratio | 80.5 : 1 |

This indicates significant class imbalance.

#### Effect of Class Imbalance

- Models may favour frequently occurring quality scores.
- Rare quality scores may be difficult to predict accurately.
- Accuracy alone may not provide a complete picture of model performance.
- Macro F1-score and per-class recall are useful for evaluating performance across different classes.

To help address class imbalance, `class_weight="balanced"` was used in all three classifiers.

#### Optional Quality Grouping

For additional analysis, the original quality scores were grouped into three categories:

- Low: Quality score 3–5.
- Medium: Quality score 6.
- High: Quality score 7–8.

| Quality Group | Number of Wines | Percentage |
|---|---:|---:|
| Low | 522 | 45.67% |
| Medium | 462 | 40.42% |
| High | 159 | 13.91% |
| **Total** | **1,143** | **100%** |

The grouped categories were created for analysis only. The main classification models retained the original quality scores from 3 to 8 to preserve the detailed quality information.

### 7. Correlation Analysis

A correlation matrix was generated to examine the relationships between chemical properties and wine quality.

A heatmap was created using Seaborn.

#### Correlation with Wine Quality

| Feature | Correlation with Quality |
|---|---:|
| Alcohol | 0.4849 |
| Sulphates | 0.2577 |
| Citric acid | 0.2408 |
| Fixed acidity | 0.1220 |
| Residual sugar | 0.0220 |
| pH | -0.0525 |
| Free sulfur dioxide | -0.0633 |
| Chlorides | -0.1241 |
| Density | -0.1752 |
| Total sulfur dioxide | -0.1833 |
| Volatile acidity | -0.4074 |

#### Interpretation

- Alcohol has the strongest positive correlation with wine quality among the chemical features.
- Sulphates and citric acid also show positive correlations.
- Volatile acidity has the strongest negative correlation with wine quality.
- Density and total sulfur dioxide show negative correlations.
- Residual sugar has a very weak positive correlation.

Correlation indicates statistical association and does not establish causation.

The heatmap was saved as:

`correlation_heatmap.png`

### 8. Feature Selection

The following 11 chemical features were selected as input variables:

1. Fixed acidity
2. Volatile acidity
3. Citric acid
4. Residual sugar
5. Chlorides
6. Free sulfur dioxide
7. Total sulfur dioxide
8. Density
9. pH
10. Sulphates
11. Alcohol

**Target Variable:** `quality`

The `Id` column was excluded because it is an identifier rather than a meaningful chemical measurement.

### 9. Train-Test Split

The dataset was divided into training and testing sets using Scikit-learn's `train_test_split()` function.

The following settings were used:

| Parameter | Value |
|---|---|
| Test Size | 20% |
| Training Size | 80% |
| Random State | 42 |
| Stratification | Enabled |

#### Dataset Split Results

| Dataset | Records |
|---|---:|
| Training Set | 914 |
| Testing Set | 229 |
| **Total** | **1,143** |

Stratification was used to preserve approximately the same quality-score proportions in both datasets.

### 10. Machine Learning Models

Three classification algorithms were trained and evaluated.

#### A. Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to make predictions.

The model was configured with:

- Number of estimators: 300
- Random state: 42
- Class weight: Balanced
- Number of jobs: -1

It was used to classify wine samples into their respective quality categories.

#### B. Stochastic Gradient Descent (SGD) Classifier

SGD is an optimisation-based classification algorithm that updates model parameters using gradient-based learning.

The model was configured with:

- Loss function: `log_loss`
- Maximum iterations: 3,000
- Tolerance: 0.001
- Random state: 42
- Class weight: Balanced

StandardScaler was applied before training to standardise the chemical features.

#### C. Support Vector Classifier (SVC)

SVC is a supervised machine learning algorithm that identifies decision boundaries between different classes.

The model was configured with:

- Kernel: RBF
- C: 1.0
- Gamma: Scale
- Class weight: Balanced

StandardScaler was applied before training because SVC is sensitive to differences in feature scales.

### 11. Model Evaluation

All three models were evaluated using the testing dataset.

The following performance metrics were calculated:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual class observations correctly identified |
| Macro F1-score | Average F1-score across all classes with equal class weight |
| Weighted F1-score | F1-score averaged according to class support |

Classification reports and confusion matrices were generated for each model.

### 12. Model Performance Comparison

The following results were obtained after executing the Python script.

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-score | Weighted F1-score |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.6856 | 0.3567 | 0.3363 | 0.3411 | 0.6667 |
| SVC | 0.5459 | 0.3211 | 0.3727 | 0.3211 | 0.5665 |
| SGD Classifier | 0.5197 | 0.2750 | 0.3520 | 0.2768 | 0.5276 |

#### Interpretation

**Random Forest Classifier**

- Achieved the highest accuracy of 68.56%.
- Achieved the highest Macro F1-score of 0.3411.
- Achieved the highest Weighted F1-score of 0.6667.
- Performed better overall than the other two models in this comparison.

**Support Vector Classifier**

- Achieved an accuracy of 54.59%.
- Achieved the highest Macro Recall of 0.3727.
- Performed better than SGD in Macro F1-score.
- Showed some ability to identify less frequent quality categories, although performance remained limited.

**SGD Classifier**

- Achieved an accuracy of 51.97%.
- Achieved a Macro F1-score of 0.2768.
- Had the lowest overall Macro F1-score among the three models.

The comparison chart was saved as:

`model_comparison.png`

### 13. Classification Reports and Confusion Matrices

A classification report and confusion matrix were generated for each model.

The confusion matrices compare actual wine quality scores with predicted quality scores.

#### Random Forest Classification Results

| Quality Score | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 3 | 0.00 | 0.00 | 0.00 | 1 |
| 4 | 0.00 | 0.00 | 0.00 | 7 |
| 5 | 0.72 | 0.79 | 0.75 | 97 |
| 6 | 0.63 | 0.71 | 0.67 | 92 |
| 7 | 0.79 | 0.52 | 0.62 | 29 |
| 8 | 0.00 | 0.00 | 0.00 | 3 |

The Random Forest model performed better for the common quality categories 5, 6, and 7.

However, it did not correctly predict the rare quality categories 3, 4, and 8 in the test set.

This demonstrates the effect of class imbalance on model performance.

#### Generated Confusion Matrix Files

- `random_forest_confusion_matrix.png`
- `sgd_classifier_confusion_matrix.png`
- `svc_confusion_matrix.png`

The corresponding CSV files were also exported.

### 14. Random Forest Feature Importance

Feature importance was extracted from the trained Random Forest model to identify which chemical properties contributed most to its predictions.

#### Feature Importance Results

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | Alcohol | 0.1389 |
| 2 | Volatile acidity | 0.1202 |
| 3 | Sulphates | 0.1195 |
| 4 | Total sulfur dioxide | 0.0989 |
| 5 | Chlorides | 0.0869 |
| 6 | pH | 0.0823 |
| 7 | Density | 0.0795 |
| 8 | Citric acid | 0.0788 |
| 9 | Free sulfur dioxide | 0.0689 |
| 10 | Fixed acidity | 0.0675 |
| 11 | Residual sugar | 0.0587 |

#### Interpretation

- Alcohol was the most important feature in the Random Forest model.
- Volatile acidity and sulphates were the second and third most important features.
- Total sulfur dioxide and chlorides also contributed to the model's predictions.
- Residual sugar had the lowest feature importance among the selected features.

Feature importance represents the contribution of features to the trained Random Forest model. It does not establish a causal relationship with wine quality.

The feature importance chart was saved as:

`random_forest_feature_importance.png`

### 15. Final Model Selection

Based on the comparison of all three classification models, the **Random Forest Classifier** was selected as the best-performing model.

| Evaluation Metric | Random Forest Result |
|---|---:|
| Accuracy | 68.56% |
| Macro Precision | 0.3567 |
| Macro Recall | 0.3363 |
| Macro F1-score | 0.3411 |
| Weighted F1-score | 0.6667 |

#### Reason for Selection

- It achieved the highest accuracy.
- It achieved the highest Macro F1-score.
- It achieved the highest Weighted F1-score.
- It performed better overall than SGD and SVC in the evaluated test set.

However, its performance on rare quality categories was poor.

Therefore, Random Forest is the leading candidate among the three tested models, but it should not be considered production-ready without further improvement and validation.

### 16. Before and After Processing Summary

| Metric | Result |
|---|---:|
| Original Records | 1,143 |
| Records Used for Modelling | 1,143 |
| Original Columns | 13 |
| Selected Chemical Features | 11 |
| Target Variable | 1 |
| Identifier Column Excluded | 1 |
| Missing Values | 0 |
| Duplicate Feature-and-Target Rows Detected | 125 |
| Duplicate Rows Removed | 0 |
| Training Records | 914 |
| Testing Records | 229 |

The dataset was successfully prepared for classification without removing the detected duplicate feature-and-target rows.

## Key Findings

- The dataset contained 1,143 wine records and 13 original columns.
- Eleven physicochemical properties were selected as input features.
- No missing values were found.
- A total of 125 duplicate feature-and-target rows were detected after excluding the identifier column.
- Quality scores 5 and 6 represented the majority of the dataset.
- Quality score 3 was the least represented class.
- The majority-to-minority class ratio was approximately 80.5:1.
- Alcohol had the strongest positive correlation with wine quality.
- Volatile acidity had the strongest negative correlation with wine quality.
- Random Forest achieved the highest accuracy of 68.56%.
- Random Forest achieved the highest Macro F1-score of 0.3411.
- Alcohol was the most important feature in the Random Forest model.
- Rare quality categories remained difficult for the models to predict accurately.

## Project Outputs

The program automatically generates the following files inside the `output` directory.

| File Name | Description |
|---|---|
| `descriptive_statistics.csv` | Statistical summary of dataset features |
| `missing_values_report.csv` | Column-wise missing-value report |
| `quality_class_distribution.csv` | Distribution of individual quality scores |
| `quality_group_distribution.csv` | Distribution of Low, Medium, and High groups |
| `quality_distribution.png` | Wine quality score distribution chart |
| `chemical_feature_distributions.png` | Distribution plots of chemical features |
| `correlation_matrix.csv` | Correlation values between numerical features |
| `correlation_heatmap.png` | Visual correlation heatmap |
| `feature_quality_correlation.csv` | Correlation of each feature with quality |
| `random_forest_report.txt` | Random Forest classification report |
| `sgd_classifier_report.txt` | SGD classification report |
| `svc_report.txt` | SVC classification report |
| `random_forest_confusion_matrix.csv` | Random Forest confusion matrix data |
| `random_forest_confusion_matrix.png` | Random Forest confusion matrix chart |
| `sgd_classifier_confusion_matrix.csv` | SGD confusion matrix data |
| `sgd_classifier_confusion_matrix.png` | SGD confusion matrix chart |
| `svc_confusion_matrix.csv` | SVC confusion matrix data |
| `svc_confusion_matrix.png` | SVC confusion matrix chart |
| `random_forest_predictions.csv` | Actual and predicted Random Forest values |
| `sgd_classifier_predictions.csv` | Actual and predicted SGD values |
| `svc_predictions.csv` | Actual and predicted SVC values |
| `model_comparison.csv` | Performance comparison of all three models |
| `model_comparison.png` | Model performance comparison chart |
| `random_forest_feature_importance.csv` | Random Forest feature importance values |
| `random_forest_feature_importance.png` | Random Forest feature importance chart |
| `project_summary.txt` | Final project summary and selected model |

## Project Folder Structure

```text
DataAnalytics-L2-WineQualityPrediction/
│
├── README.md
├── wine_quality_prediction.py
├── WineQT.csv
│
└── output/
    ├── descriptive_statistics.csv
    ├── missing_values_report.csv
    ├── quality_class_distribution.csv
    ├── quality_group_distribution.csv
    ├── quality_distribution.png
    ├── chemical_feature_distributions.png
    ├── correlation_matrix.csv
    ├── correlation_heatmap.png
    ├── feature_quality_correlation.csv
    ├── random_forest_report.txt
    ├── sgd_classifier_report.txt
    ├── svc_report.txt
    ├── random_forest_confusion_matrix.csv
    ├── random_forest_confusion_matrix.png
    ├── sgd_classifier_confusion_matrix.csv
    ├── sgd_classifier_confusion_matrix.png
    ├── svc_confusion_matrix.csv
    ├── svc_confusion_matrix.png
    ├── random_forest_predictions.csv
    ├── sgd_classifier_predictions.csv
    ├── svc_predictions.csv
    ├── model_comparison.csv
    ├── model_comparison.png
    ├── random_forest_feature_importance.csv
    ├── random_forest_feature_importance.png
    └── project_summary.txt
```

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd DataAnalytics-L2-WineQualityPrediction
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Step 4: Place the Dataset

Place `WineQT.csv` in the main project directory, alongside the Python script.

### Step 5: Execute the Python Script

```bash
python wine_quality_prediction.py
```

The script will automatically perform data analysis, train the three classification models, evaluate their performance, and save the generated reports and visualisations inside the `output` directory.

## Conclusion

This project demonstrates the application of data analysis and machine learning classification techniques to predict wine quality using physicochemical properties.

The Wine Quality dataset was analysed to understand its structure, feature distributions, correlations, and class imbalance.

Three classification models—Random Forest, SGD, and SVC—were trained and evaluated using an 80:20 stratified train-test split.

Among the three models, Random Forest achieved the best overall performance, with an accuracy of 68.56% and a Macro F1-score of 0.3411.

The analysis also identified alcohol as the most important feature in the Random Forest model. However, the models showed limited performance for underrepresented quality categories, highlighting the challenges caused by class imbalance.

Through this project, practical knowledge was gained in exploratory data analysis, data preprocessing, feature selection, class imbalance analysis, classification algorithms, model evaluation, confusion matrices, feature importance, Pandas, NumPy, and Scikit-learn.

## Internship Details

| Detail | Information |
|---|---|
| Organization | Oasis Infobyte |
| Internship Track | Data Analytics |
| Level | Level 2 |
| Task Number | Task 2 |
| Task Name | Wine Quality Prediction |
| Programming Language | Python |
| Libraries | Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn |

## Author

**Radhika Jejurkar**

---

**Project Status:** Completed Successfully

*Oasis Infobyte – Data Analytics Internship*
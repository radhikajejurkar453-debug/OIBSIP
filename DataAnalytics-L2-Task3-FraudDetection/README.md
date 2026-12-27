# Fraud Detection Using Machine Learning

## Oasis Infobyte – Data Analytics Internship

**Level:** 2  
**Task:** Task 3 – Fraud Detection  
**Project Type:** Machine Learning / Classification  
**Language:** Python

---

## 1. Project Overview

The objective of this project is to develop a machine learning system that identifies fraudulent financial transactions.

Fraud detection is a challenging classification problem because fraudulent transactions represent only a very small percentage of total transactions. This creates a highly imbalanced dataset, where a model can achieve high accuracy simply by predicting most transactions as non-fraud.

To address this problem, this project uses **SMOTE (Synthetic Minority Over-sampling Technique)** to balance the training dataset and compares two machine learning algorithms:

- Logistic Regression
- Random Forest Classifier

The models are evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and Average Precision.

---

## 2. Project Objectives

- Load and analyse financial transaction data.
- Identify missing values and duplicate records.
- Understand the imbalance between fraudulent and non-fraudulent transactions.
- Perform exploratory data analysis (EDA).
- Analyse transaction amounts and relative transaction hours.
- Apply SMOTE to handle class imbalance.
- Train and compare multiple machine learning models.
- Evaluate models using appropriate classification metrics.
- Identify important features contributing to fraud detection.
- Discuss the scalability requirements of a real-time fraud detection system.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine learning and evaluation |
| Imbalanced-learn | SMOTE oversampling |
| Jupyter Notebook | Data analysis environment |

---

## 4. Dataset Information

**Dataset Name:** `creditcard.csv`

**Original Dataset Shape:** 284,807 rows × 31 columns

The dataset contains transaction information, including:

- `Time`: Time elapsed in seconds.
- `V1` to `V28`: Numerical transaction features.
- `Amount`: Transaction amount.
- `Class`: Target variable indicating whether a transaction is fraudulent.

### Target variable

| Class | Transaction Type |
|---|---|
| 0 | Non-Fraud |
| 1 | Fraud |

### Dataset Summary

| Description | Value |
|---|---:|
| Total transactions | 284,807 |
| Total columns | 31 |
| Input features | 30 |
| Non-fraud transactions | 284,315 |
| Fraudulent transactions | 492 |
| Missing values | 0 |
| Duplicate rows detected | 1,081 |

### Class Distribution

| Transaction Type | Count | Percentage |
|---|---:|---:|
| Non-Fraud | 284,315 | 99.8273% |
| Fraud | 492 | 0.1727% |

The non-fraud to fraud ratio is approximately **577.88:1**.

This demonstrates that the dataset is highly imbalanced.

---

## 5. Project Structure

```text
DataAnalytics-L2-FraudDetection/
│
├── creditcard.csv
│
├── fraud_detection.py
│
├── README.md
│
└── output/
    │
    ├── class_distribution.csv
    ├── class_distribution.png
    │
    ├── transaction_amount_distribution.png
    ├── transaction_amount_boxplot.png
    │
    ├── time_of_day_analysis.csv
    ├── time_of_day_analysis.png
    ├── fraud_percentage_by_hour.png
    │
    ├── smote_class_distribution.csv
    │
    ├── logistic_regression_report.txt
    ├── logistic_regression_confusion_matrix.csv
    ├── logistic_regression_confusion_matrix.png
    ├── logistic_regression_predictions.csv
    ├── logistic_regression_coefficients.csv
    │
    ├── random_forest_report.txt
    ├── random_forest_confusion_matrix.csv
    ├── random_forest_confusion_matrix.png
    ├── random_forest_predictions.csv
    ├── random_forest_feature_importance.csv
    ├── random_forest_feature_importance.png
    │
    ├── model_comparison.csv
    ├── model_comparison.png
    ├── roc_auc_curve.png
    │
    └── project_summary.txt
```

---

## 6. Data Cleaning and Validation

The dataset was loaded using Pandas and checked for missing values and duplicate records.

### Cleaning results

| Description | Result |
|---|---:|
| Original records | 284,807 |
| Records after cleaning | 284,807 |
| Missing values before cleaning | 0 |
| Missing values after cleaning | 0 |
| Duplicate rows detected | 1,081 |

No missing values were found in the dataset.

The duplicate count was identified during data validation. The execution output does not indicate that these duplicate records were removed.

---

## 7. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand transaction patterns and differences between fraudulent and non-fraudulent transactions.

### 7.1 Class Distribution

A bar chart was created to compare the number of fraudulent and non-fraudulent transactions.

**Observation:**

Non-fraudulent transactions account for 99.8273% of the dataset, while fraudulent transactions account for only 0.1727%.

This imbalance makes fraud detection challenging.

### 7.2 Transaction Amount Analysis

Transaction amounts were analysed separately for both classes.

| Statistic | Non-Fraud | Fraud |
|---|---:|---:|
| Count | 284,315 | 492 |
| Mean | 88.29 | 122.21 |
| Standard Deviation | 250.11 | 256.68 |
| Minimum | 0.00 | 0.00 |
| Median | 22.00 | 9.25 |
| Maximum | 25,691.16 | 2,125.87 |

**Observation:**

The average transaction amount for fraudulent transactions is higher than that of non-fraudulent transactions. However, the median fraud transaction amount is lower.

Therefore, transaction amount alone cannot reliably identify fraudulent transactions.

### 7.3 Relative Time Analysis

The `Time` column was converted into relative hours for analysing transaction activity.

A line chart and bar chart were created to examine transaction activity and fraud percentages across relative hours.

**Observation:**

The analysis shows differences in transaction activity and fraud percentages across relative hours.

Since the dataset records elapsed time rather than actual clock timestamps, these values should not be interpreted as real-world times of day.

---

## 8. Handling Class Imbalance Using SMOTE

Since fraudulent transactions represent only 0.1727% of the dataset, SMOTE was applied to balance the training data.

### Why SMOTE?

SMOTE generates synthetic examples of the minority class to reduce class imbalance during model training.

### Train-Test Split

The dataset was divided using an 80:20 stratified split.

| Dataset | Records |
|---|---:|
| Training data | 227,845 |
| Testing data | 56,962 |

### Before SMOTE

| Class | Records |
|---|---:|
| Non-Fraud | 227,451 |
| Fraud | 394 |

### After SMOTE

| Class | Records |
|---|---:|
| Non-Fraud | 227,451 |
| Fraud | 227,451 |

**Total training records after SMOTE: 454,902**

SMOTE was applied only to the training data. The test dataset retained its original class distribution to provide a more realistic evaluation.

---

## 9. Machine Learning Models

Two classification algorithms were implemented.

### 9.1 Logistic Regression

Logistic Regression is a supervised classification algorithm used to predict the probability of a transaction belonging to a particular class.

It was used as the first model for fraud detection.

### 9.2 Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance.

It was used to identify complex patterns and classify transactions as fraudulent or non-fraudulent.

---

## 10. Model Evaluation

The models were evaluated using the following performance metrics.

| Metric | Description |
|---|---|
| Accuracy | Percentage of correctly classified transactions |
| Precision | Percentage of predicted fraud transactions that were actually fraudulent |
| Recall | Percentage of actual fraudulent transactions correctly detected |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |
| Average Precision | Summarises the precision-recall performance |

### Why Accuracy Is Misleading

In an imbalanced dataset, a model can achieve approximately 99.83% accuracy by predicting every transaction as non-fraud.

However, it would fail to detect fraudulent transactions.

Therefore, precision, recall, F1-score, ROC-AUC, and Average Precision are important evaluation metrics for fraud detection.

### 10.1 Model Performance Comparison

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.9742 | 0.9995 |
| Precision | 0.0580 | 0.8617 |
| Recall | 0.9184 | 0.8265 |
| F1-Score | 0.1092 | 0.8438 |
| ROC-AUC | 0.9699 | 0.9761 |
| Average Precision | 0.7249 | 0.8765 |

### 10.2 Confusion Matrix Results

**Logistic Regression**

| Actual / Predicted | Non-Fraud | Fraud |
|---|---:|---:|
| Non-Fraud | 55,403 | 1,461 |
| Fraud | 8 | 90 |

**Random Forest**

| Actual / Predicted | Non-Fraud | Fraud |
|---|---:|---:|
| Non-Fraud | 56,851 | 13 |
| Fraud | 17 | 81 |

### 10.3 Model Comparison Observations

**Logistic Regression:**

- Achieved 91.84% recall.
- Detected 90 out of 98 fraudulent transactions.
- Had low precision of 5.80%.
- Generated 1,461 false-positive predictions.

**Random Forest:**

- Achieved 99.95% accuracy.
- Achieved 86.17% precision.
- Achieved 82.65% recall.
- Detected 81 out of 98 fraudulent transactions.
- Generated only 13 false-positive predictions.

### Final Model Selection

**Selected Model: Random Forest Classifier**

Random Forest was selected based on its highest ROC-AUC score of **0.9761**.

It also achieved a much better balance between precision and recall, with an F1-score of 0.8438.

Logistic Regression achieved higher recall, but its low precision resulted in many false alarms.

The final model selection may differ in a real-world application depending on the cost of missed fraud, false alarms, and available investigation resources.

---

## 11. Feature Importance Analysis

Random Forest feature importance was used to identify the features that contributed most to the model's predictions.

### Top 10 Important Features

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | V14 | 0.196819 |
| 2 | V10 | 0.128511 |
| 3 | V4 | 0.105297 |
| 4 | V12 | 0.104322 |
| 5 | V17 | 0.074007 |
| 6 | V3 | 0.055634 |
| 7 | V11 | 0.054468 |
| 8 | V16 | 0.043153 |
| 9 | V2 | 0.030359 |
| 10 | V7 | 0.024540 |

**Observation:**

V14, V10, V4, and V12 were the most important features according to the Random Forest model.

A feature importance score indicates how much a feature contributes to the model's predictions. It does not establish a causal relationship with fraudulent activity.

Logistic Regression coefficients were also extracted to examine the direction and magnitude of its learned feature weights.

---

## 12. Precision and Recall Trade-off

Precision and recall are particularly important in fraud detection.

- **High recall:** Helps identify more actual fraudulent transactions and reduces missed fraud.
- **High precision:** Reduces false alarms and unnecessary transaction investigations.

Logistic Regression achieved higher recall, while Random Forest achieved higher precision.

The appropriate balance depends on the financial cost of missed fraud, customer inconvenience, and the organisation's investigation capacity.

---

## 13. Scalability Discussion

A system processing one million transactions per hour would need to handle approximately **278 transactions per second**.

A production fraud detection system should consider:

1. **Fast feature processing:** Use efficient data pipelines and precomputed features.
2. **Model serving:** Deploy the trained model behind a scalable prediction API.
3. **Batch and real-time processing:** Use streaming platforms such as Apache Kafka where appropriate.
4. **Monitoring:** Monitor precision, recall, fraud rate, prediction latency, and data drift.
5. **Retraining:** Retrain models using newly verified fraud records.
6. **Threshold tuning:** Select prediction thresholds based on the cost of false positives and false negatives.
7. **Infrastructure:** Use horizontal scaling, load balancing, and multiple model-serving instances.

**Limitation:** This project is an offline machine learning experiment. It does not demonstrate actual production throughput of one million transactions per hour. Deployment, streaming integration, load testing, and monitoring would be required to validate that capability.

---

## 14. Installation and Execution

### Step 1: Install Python Libraries

Open the terminal and run:

```bash
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
```

### Step 2: Navigate to the Project Folder

```powershell
cd "C:\Users\Radhika\Downloads\^_____^Study\OIBSIP\DataAnalytics-L2-FraudDetection"
```

### Step 3: Check the Project Files

Make sure the folder contains:

- `creditcard.csv`
- `fraud_detection.py`

### Step 4: Execute the Python Script

```bash
python fraud_detection.py
```

The script will perform data cleaning, exploratory analysis, SMOTE oversampling, model training, evaluation, and report generation.

### Step 5: Check the Output Folder

All generated reports, charts, and prediction files are saved in the `output/` directory.

---

## 15. Generated Output Files

| File | Description |
|---|---|
| `class_distribution.csv` | Class count and percentage |
| `class_distribution.png` | Fraud and non-fraud distribution |
| `transaction_amount_distribution.png` | Transaction amount distribution |
| `transaction_amount_boxplot.png` | Amount comparison between classes |
| `time_of_day_analysis.csv` | Transaction counts by relative hour |
| `time_of_day_analysis.png` | Relative-hour transaction activity |
| `fraud_percentage_by_hour.png` | Fraud percentage by relative hour |
| `smote_class_distribution.csv` | Training class distribution after SMOTE |
| `logistic_regression_report.txt` | Logistic Regression evaluation |
| `logistic_regression_confusion_matrix.csv` | Logistic Regression confusion matrix |
| `logistic_regression_confusion_matrix.png` | Logistic Regression confusion matrix chart |
| `logistic_regression_predictions.csv` | Logistic Regression predictions |
| `logistic_regression_coefficients.csv` | Logistic Regression coefficients |
| `random_forest_report.txt` | Random Forest evaluation |
| `random_forest_confusion_matrix.csv` | Random Forest confusion matrix |
| `random_forest_confusion_matrix.png` | Random Forest confusion matrix chart |
| `random_forest_predictions.csv` | Random Forest predictions |
| `random_forest_feature_importance.csv` | Random Forest feature importance |
| `random_forest_feature_importance.png` | Feature importance chart |
| `model_comparison.csv` | Model performance comparison |
| `model_comparison.png` | Model performance chart |
| `roc_auc_curve.png` | ROC curve comparison |
| `project_summary.txt` | Final project summary |

---

## 16. Conclusion

This project successfully implemented a machine learning approach for detecting fraudulent financial transactions using Logistic Regression and Random Forest.

The dataset contained 284,807 transactions, of which only 492 were fraudulent. This demonstrated the importance of handling class imbalance in fraud detection problems.

SMOTE was applied exclusively to the training data to balance the minority and majority classes.

Among the two models, Random Forest achieved the best overall performance based on ROC-AUC, with a score of 0.9761, precision of 0.8617, recall of 0.8265, and F1-score of 0.8438.

Logistic Regression achieved higher recall but generated substantially more false-positive predictions.

Overall, the project demonstrated data preprocessing, exploratory data analysis, class imbalance handling, machine learning classification, model evaluation, feature importance analysis, and scalability considerations.

---

## 17. Internship Information

**Organization:** Oasis Infobyte  
**Internship Domain:** Data Analytics  
**Project Level:** Level 2  
**Task Number:** Task 3  
**Project Title:** Fraud Detection Using Machine Learning

---

**Project Status:** Completed Successfully
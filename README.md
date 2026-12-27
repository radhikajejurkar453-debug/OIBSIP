# Oasis Infobyte – Data Analytics Internship

## AICTE OIB-SIP | December 2026 Batch

Welcome to my **Data Analytics Internship Project Repository** at **Oasis Infobyte**.

This repository contains the projects, Python scripts, datasets, data analysis reports, visualizations, and machine learning implementations developed as part of my Data Analytics internship under the AICTE OIB-SIP December 2026 Batch.

The main objective of this internship is to gain practical experience in data analytics, understand real-world datasets, extract meaningful insights, and apply Python and machine learning techniques to solve analytical problems.

---

## 1. Internship Information

| Details | Information |
|---|---|
| Organization | Oasis Infobyte |
| Internship Program | AICTE OIB-SIP |
| Batch | December 2026 – P1 |
| Domain | Data Analytics |
| Intern | Radhika Sunil Jejurkar |
| Internship Duration | 1 Month (as stated in offer letter) |
| Programming Language | Python |
| Repository | OIBSIP |

---

## 2. Internship Objectives

The primary objectives of this internship are:

- Develop practical data analytics skills using Python.
- Understand and analyse real-world datasets.
- Perform data cleaning and preprocessing.
- Conduct Exploratory Data Analysis (EDA).
- Create meaningful charts and visualizations.
- Identify patterns, trends, and relationships in data.
- Apply statistical and machine learning techniques.
- Build and evaluate predictive models.
- Interpret analytical results and communicate insights.
- Maintain project documentation and code using GitHub.

---

## 3. Projects Completed and Undertaken

The internship task list includes projects from Level 1 and Level 2.

### Level 1 – Data Analytics Projects

#### Task 1: Exploratory Data Analysis on Retail Sales Data

**Objective:** Analyse retail sales data to identify sales trends, customer behaviour, and product category performance.

**Key Activities:**
- Loaded and explored the retail sales dataset using Pandas.
- Checked missing values, duplicate records, and data types.
- Calculated descriptive statistics.
- Analysed monthly and quarterly sales trends.
- Examined sales by gender and age group.
- Compared product category performance.
- Created visualizations and a correlation heatmap.
- Developed actionable business recommendations.

**Technologies:** Python, Pandas, NumPy, Matplotlib, Seaborn.

#### Task 2: Customer Segmentation Analysis

**Objective:** Group customers based on their purchasing behaviour using machine learning techniques.

**Key Activities:**
- Analysed customer and order datasets.
- Calculated Recency, Frequency, and Monetary (RFM) values.
- Performed data preprocessing and feature scaling.
- Applied the Elbow Method to select the number of clusters.
- Implemented K-Means clustering.
- Analysed customer segments.
- Created cluster visualizations and marketing insights.

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn.

#### Task 3: Data Cleaning

**Objective:** Clean a messy concert touring dataset and improve its data quality.

**Key Activities:**
- Identified missing values and checked duplicate records.
- Standardised text values and formatting.
- Converted numeric and currency columns into appropriate data types.
- Handled missing ranking information without introducing fabricated values.
- Detected outliers using the Interquartile Range (IQR) method.
- Generated data quality and outlier reports.
- Exported the cleaned dataset.

**Technologies:** Python, Pandas, NumPy.

#### Task 4: Sentiment Analysis

**Objective:** Analyse text data and classify opinions into Positive, Negative, and Neutral sentiments.

**Key Activities:**
- Loaded and explored the sentiment dataset.
- Cleaned and preprocessed text.
- Removed unnecessary punctuation and stopwords.
- Applied text stemming.
- Converted text into numerical features using TF-IDF.
- Implemented machine learning classification models.
- Evaluated model performance.
- Generated sentiment visualizations and WordClouds.

**Technologies:** Python, Pandas, NLTK, Scikit-learn, Matplotlib, Seaborn.

---

### Level 2 – Data Analytics and Machine Learning Projects

#### Task 1: House Price Prediction

**Objective:** Predict house prices using property-related features and regression algorithms.

**Key Activities:**
- Explored the house price dataset.
- Performed data preprocessing.
- Analysed numerical and categorical features.
- Applied feature scaling and encoding.
- Implemented Linear Regression, Ridge Regression, and Lasso Regression.
- Evaluated models using regression metrics.
- Compared actual and predicted house prices.
- Analysed model coefficients.

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn.

#### Task 2: Wine Quality Prediction

**Objective:** Predict wine quality based on physicochemical properties.

**Key Activities:**
- Explored the Wine Quality dataset.
- Analysed quality score distribution.
- Examined relationships between chemical properties and wine quality.
- Performed data preprocessing.
- Implemented multiple classification algorithms.
- Evaluated models using accuracy, precision, recall, and F1-score.
- Generated confusion matrices.
- Analysed feature importance.

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn.

#### Task 3: Fraud Detection Using Machine Learning

**Objective:** Develop a machine learning pipeline to identify potentially fraudulent financial transactions in a highly imbalanced dataset.

**Key Activities:**
- Analysed credit card transaction data.
- Examined class imbalance between fraudulent and non-fraudulent transactions.
- Performed exploratory data analysis.
- Analysed transaction amounts and relative transaction hours.
- Applied SMOTE to balance the training dataset.
- Implemented Logistic Regression and Random Forest.
- Evaluated models using precision, recall, F1-score, ROC-AUC, and Average Precision.
- Generated confusion matrices and ROC curves.
- Analysed important model features.
- Discussed scalability considerations for high-volume transaction processing.

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Imbalanced-learn, Matplotlib, Seaborn.

---

## 4. Technologies and Tools Used

| Technology / Tool | Application |
|---|---|
| Python | Programming and analysis |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Scikit-learn | Machine learning |
| NLTK | Natural language processing |
| Imbalanced-learn | Handling imbalanced datasets |
| Jupyter Notebook | Interactive data analysis |
| VS Code | Python development |
| Git and GitHub | Version control and project hosting |

---

## 5. Repository Structure

```text
OIBSIP/
│
├── README.md
│
├── Level 1/
│   │
│   ├── Task1/
│   │   ├── README.md
│   │   ├── retail_sales_eda.py
│   │   ├── retail_sales_dataset.csv
│   │   └── output/
│   │
│   ├── Task2/
│   │   ├── README.md
│   │   ├── customer_segmentation.py
│   │   ├── datasets/
│   │   └── output/
│   │
│   ├── Task3/
│   │   ├── README.md
│   │   ├── clean_touring_data.py
│   │   ├── touring_data.csv
│   │   └── output/
│   │
│   └── Task4/
│       ├── README.md
│       ├── sentiment_analysis.py
│       ├── sentimentdataset.csv
│       └── output/
│
└── Level 2/
    │
    ├── Task1/
    │   ├── README.md
    │   ├── house_price_prediction.py
    │   ├── House Price Prediction Dataset.csv
    │   └── output/
    │
    ├── Task2/
    │   ├── README.md
    │   ├── wine_quality_prediction.py
    │   ├── WineQT.csv
    │   └── output/
    │
    └── Task3/
        ├── README.md
        ├── fraud_detection.py
        ├── creditcard.csv
        └── output/
```

*Note: The folder and file names in this structure are illustrative. Keep the actual names used in your GitHub repository.*

---

## 6. How to Run the Projects

### Step 1: Clone the Repository

```bash
git clone https://github.com/radhikajejurkar453-debug/OIBSIP.git
```

### Step 2: Open the Project Folder

```bash
cd OIBSIP
```

### Step 3: Install Required Libraries

The libraries required depend on the project.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk imbalanced-learn
```

### Step 4: Navigate to the Required Task Folder

For example:

```bash
cd "Level 2/Task 3"
```

### Step 5: Run the Python Script

```bash
python fraud_detection.py
```

Use the corresponding Python script name for other tasks.

### Step 6: View the Results

Generated reports, charts, datasets, and evaluation results are saved in the respective task's `output` folder, where applicable.

---

## 7. Key Learning Outcomes

Throughout this internship, I have been developing and strengthening my skills in:

- Data collection and dataset exploration.
- Data cleaning and preprocessing.
- Handling missing values and duplicate records.
- Statistical analysis and descriptive statistics.
- Exploratory Data Analysis.
- Data visualization and interpretation.
- Customer segmentation using K-Means clustering.
- Natural Language Processing and sentiment classification.
- Regression and classification algorithms.
- Handling imbalanced datasets using SMOTE.
- Model evaluation and performance comparison.
- Feature importance and analytical reporting.
- Python programming and GitHub project documentation.

---

## 8. Project Documentation

Each project folder contains its own documentation explaining:

- Project objective.
- Dataset information.
- Technologies and libraries used.
- Data preprocessing steps.
- Implementation methodology.
- Analysis and visualizations.
- Model evaluation, where applicable.
- Results and observations.
- Conclusion.

The repository also includes relevant Python scripts, generated reports, and visual outputs to demonstrate the implementation process.

---

## 9. Conclusion

The Oasis Infobyte Data Analytics Internship provides an opportunity to apply theoretical knowledge to practical data analysis and machine learning problems.

Through these projects, I have been exploring different stages of the data analytics workflow, from understanding and cleaning raw datasets to performing exploratory analysis, building machine learning models, evaluating results, and communicating insights.

This experience is helping me improve my Python programming, analytical thinking, problem-solving, and technical documentation skills.

I look forward to continuing to learn, experiment with data, and develop more practical projects in the field of Data Analytics.

---

## 10. Acknowledgement

I would like to express my gratitude to **Oasis Infobyte** for providing this internship opportunity through the **AICTE OIB-SIP December 2026 Batch**.

This internship has provided a platform to explore practical data analytics concepts and strengthen my technical skills through project-based learning.

---

**Intern:** Radhika Sunil Jejurkar  
**Organization:** Oasis Infobyte  
**Domain:** Data Analytics  
**Program:** AICTE OIB-SIP – December 2026 Batch

#DataAnalytics #OasisInfobyte #OIBSIP #Python #MachineLearning #DataScience #Internship

# Sentiment Analysis Using Machine Learning

## Project Overview

This project was developed as part of the **Oasis Infobyte Data Analytics Internship – Level 1, Task 4: Sentiment Analysis**.

The project focuses on building a Machine Learning-based Sentiment Analysis system that classifies textual data into three sentiment categories:

- Positive
- Negative
- Neutral

The objective is to analyse text data, understand public opinions and compare different machine learning classification algorithms.

Two classification algorithms, **Multinomial Naive Bayes** and **Logistic Regression**, are implemented and evaluated using TF-IDF features.

## Project Objectives

- Load and inspect a sentiment dataset.
- Clean and preprocess textual data.
- Analyse the distribution of positive, negative and neutral sentiments.
- Convert text into numerical features using TF-IDF.
- Train two machine learning classification models.
- Evaluate model performance using classification metrics.
- Visualise sentiment distribution and frequently occurring words.
- Perform error analysis on incorrectly classified records.

## Technologies and Tools Used

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| NLTK | Text preprocessing and stemming |
| Scikit-learn | Machine learning and model evaluation |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| WordCloud | Word cloud generation |

## Dataset Information

The project uses the `sentimentdataset.csv` dataset, containing social media text and related information.

### Original Dataset Overview

- **Total Records:** 732
- **Total Columns:** 15
- **Main Features:** Text and Sentiment
- **Additional Information:** Timestamp, User, Platform, Hashtags, Likes, Retweets and Country.

After the initial cleaning and filtering process, **67 records remained**.

The dataset requires further investigation because several sentiment labels were excluded during the initial filtering process.

## Project Workflow

### 1. Data Loading and Inspection

- Loaded the dataset using Pandas.
- Examined the first five records.
- Checked dataset dimensions and column names.
- Inspected data types and missing values.

### 2. Data Cleaning

- Removed unnecessary unnamed index columns.
- Checked missing text and sentiment values.
- Standardised sentiment labels.
- Removed duplicate records.
- Retained Positive, Negative and Neutral categories.

### 3. Exploratory Data Analysis (EDA)

Analysed the distribution of sentiment categories and visualised the number of records belonging to each class using a bar chart.

### 4. Text Preprocessing

Applied the following text preprocessing techniques:

- **Lowercase Conversion:** Converted text into lowercase.
- **URL and Special-Character Removal:** Removed unnecessary URLs and special characters.
- **Tokenisation:** Split text into individual words or tokens.
- **Stopword Removal:** Removed common words that contribute less to the analysis.
- **Stemming:** Applied PorterStemmer to reduce words to their root forms.

### 5. WordCloud Visualisation

Generated separate WordCloud visualisations for:

- Positive sentiment.
- Negative sentiment.
- Neutral sentiment.

These visualisations help identify frequently occurring words in each sentiment category.

### 6. TF-IDF Feature Extraction

Used **Term Frequency–Inverse Document Frequency (TF-IDF)** to convert textual data into numerical features.

TF-IDF assigns importance to words based on their frequency in a document and their occurrence across the dataset.

### 7. Train-Test Split

Divided the cleaned dataset into training and testing sets using an 80:20 stratified split.

| Dataset | Number of Records |
|---|---:|
| Training Set | 53 |
| Testing Set | 14 |
| Total | 67 |

### 8. Machine Learning Models

Implemented two classification algorithms:

1. **Multinomial Naive Bayes**
2. **Logistic Regression**

Both models were trained using TF-IDF features.

### 9. Model Evaluation

Evaluated both classifiers using the following metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix

### 10. Error Analysis

Examined five misclassified examples to understand the reasons behind incorrect sentiment predictions.

## Model Performance

The following results were obtained during the initial experiment:

| Evaluation Metric | Naive Bayes | Logistic Regression |
|---|---:|---:|
| Accuracy | 64.29% | 64.29% |
| Precision | 41.33% | 41.33% |
| Recall | 64.29% | 64.29% |
| Weighted F1-Score | 50.31% | 50.31% |

**Model Comparison:** Both models produced identical evaluation results in this experiment. Naive Bayes was initially considered the selected model, although there was no performance advantage over Logistic Regression based on the reported metrics.

## Key Observations and Findings

1. **Positive sentiment is the largest category:** It represents 45 records in the cleaned dataset.

2. **Neutral sentiment:** Contains 18 records.

3. **Negative sentiment:** Contains only 4 records, indicating a significant class imbalance.

4. **Model accuracy:** Both machine learning models achieved an accuracy of 64.29%.

5. **Prediction behaviour:** Both models predicted Positive for all 14 test records, indicating difficulty in distinguishing between sentiment categories.

6. **Effect of class imbalance:** The small cleaned dataset and unequal distribution of sentiment categories affected classification performance.

## Limitations and Future Improvements

- Investigate the original sentiment labels to avoid unnecessary record loss.
- Increase the number of training examples, particularly for negative sentiment.
- Address class imbalance using suitable techniques.
- Preserve sentiment-related words such as "not" and "never" during preprocessing.
- Experiment with additional classification algorithms.
- Improve model performance through parameter tuning and better feature engineering.
- Evaluate the models using additional class-specific performance metrics.

## Output Files

The `output` folder contains the generated project results:

| File Name | Description |
|---|---|
| `sentiment_distribution.csv` | Sentiment category distribution |
| `sentiment_distribution.png` | Sentiment distribution visualisation |
| `preprocessed_sentiment_data.csv` | Cleaned and preprocessed text data |
| `positive_wordcloud.png` | Positive sentiment WordCloud |
| `negative_wordcloud.png` | Negative sentiment WordCloud |
| `neutral_wordcloud.png` | Neutral sentiment WordCloud |
| `naive_bayes_confusion_matrix.png` | Naive Bayes confusion matrix |
| `logistic_regression_confusion_matrix.png` | Logistic Regression confusion matrix |
| `model_comparison.csv` | Model evaluation comparison |
| `model_comparison.png` | Model performance visualisation |
| `misclassified_examples.csv` | Incorrectly classified examples |
| `model_evaluation_report.txt` | Model evaluation report |

## How to Run the Project

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd DataAnalytics-L1-SentimentAnalysis
```

### Step 3: Install the Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk wordcloud
```

### Step 4: Add the Dataset

Place the original dataset in the project directory.

**Dataset filename:**

```text
sentimentdataset.csv
```

### Step 5: Run the Python File

```bash
python sentiment_analysis.py
```

The generated visualisations, CSV files and evaluation report will be saved automatically inside the `output` folder.

## Conclusion

This project demonstrates the application of Natural Language Processing (NLP) and Machine Learning techniques for sentiment classification.

Multinomial Naive Bayes and Logistic Regression were implemented using TF-IDF feature extraction.

The initial experiment achieved 64.29% accuracy and a weighted F1-score of 50.31% for both models. However, the confusion matrices revealed that both models predicted every test record as Positive.

This highlights the importance of dataset quality, class balance and adequate training examples when developing reliable sentiment classification systems.

The project provided practical experience in text preprocessing, feature extraction, machine learning, model evaluation, error analysis and data visualisation.

## Internship Details

- **Organization:** Oasis Infobyte
- **Internship Track:** Data Analytics
- **Level:** Level 1
- **Task:** Task 4 – Sentiment Analysis
- **Duration:** One Month

## Author

**Radhika Jejurkar**

---

*This project was completed as part of the Oasis Infobyte Data Analytics Internship.*

# ============================================================
# OASIS INFOBYTE - DATA ANALYTICS INTERNSHIP
# LEVEL 1 - TASK 4: SENTIMENT ANALYSIS
# ============================================================
#
# OBJECTIVE:
# Build machine learning models to classify text into:
# Positive, Negative, and Neutral sentiments.
#
# MODELS:
# 1. Multinomial Naive Bayes
# 2. Logistic Regression
#
# TECH STACK:
# Python, Pandas, NumPy, NLTK, Scikit-learn,
# Matplotlib, Seaborn, WordCloud
#
# ============================================================


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from wordcloud import WordCloud

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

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
# 2. PROJECT PATHS AND SETTINGS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "sentimentdataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "output"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42

print("=" * 65)
print("OASIS INFOBYTE - TASK 4: SENTIMENT ANALYSIS")
print("=" * 65)


# ============================================================
# 3. DOWNLOAD NLTK STOPWORDS
# ============================================================

print("\nDownloading NLTK stopwords...")

nltk.download("stopwords", quiet=True)

STOP_WORDS = set(stopwords.words("english"))

stemmer = PorterStemmer()


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("\n========== LOADING DATASET ==========\n")

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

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
# 5. DATA CLEANING
# ============================================================

print("\n========== DATA CLEANING ==========\n")

# Remove unnecessary unnamed index columns

unnamed_columns = [
    col for col in df.columns
    if str(col).strip().lower().startswith("unnamed")
    or str(col).strip() == ""
]

df.drop(columns=unnamed_columns, inplace=True)

# Check required columns

required_columns = ["Text", "Sentiment"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column '{column}' is missing."
        )

# Remove rows with missing text or sentiment

print("Missing values before cleaning:")
print(df[required_columns].isnull().sum())

df.dropna(
    subset=["Text", "Sentiment"],
    inplace=True
)

# Standardise sentiment labels

df["Sentiment"] = (
    df["Sentiment"]
    .astype(str)
    .str.strip()
    .str.capitalize()
)

# Keep only the three required sentiment classes

valid_sentiments = [
    "Positive",
    "Negative",
    "Neutral"
]

df = df[
    df["Sentiment"].isin(valid_sentiments)
].copy()

# Remove exact duplicate records

duplicates = df.duplicated().sum()

print("\nDuplicate Records:", duplicates)

df.drop_duplicates(inplace=True)

# Remove rows with empty text

df["Text"] = df["Text"].astype(str).str.strip()

df = df[df["Text"] != ""].copy()

df.reset_index(drop=True, inplace=True)

if df.empty:
    raise ValueError("No valid records available after cleaning.")

if df["Sentiment"].nunique() < 2:
    raise ValueError(
        "At least two sentiment classes are required for training."
    )

print("\nCleaned Dataset Shape:")
print(df.shape)

print("\nCleaned Sentiment Labels:")
print(df["Sentiment"].value_counts())


# ============================================================
# 6. SENTIMENT DISTRIBUTION
# ============================================================

print("\n========== SENTIMENT DISTRIBUTION ==========\n")

sentiment_counts = df["Sentiment"].value_counts()

print(sentiment_counts)

sentiment_counts.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "sentiment_distribution.csv"
    )
)

plt.figure(figsize=(9, 6))

sns.countplot(
    data=df,
    x="Sentiment",
    order=["Positive", "Negative", "Neutral"],
    hue="Sentiment",
    palette="Set2",
    legend=False
)

plt.title(
    "Sentiment Distribution",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Sentiment")
plt.ylabel("Number of Posts")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "sentiment_distribution.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 7. TEXT PREPROCESSING
# ============================================================

print("\n========== TEXT PREPROCESSING ==========\n")


def preprocess_text(text):

    # Convert text to lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+",
        "",
        text
    )

    # Remove mentions and hashtags symbols
    text = re.sub(
        r"@\w+|#",
        "",
        text
    )

    # Remove punctuation, numbers and special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    # Tokenisation
    tokens = text.split()

    # Stopword removal and stemming
    processed_tokens = []

    for word in tokens:

        if word not in STOP_WORDS and len(word) > 1:

            stemmed_word = stemmer.stem(word)

            processed_tokens.append(stemmed_word)

    return " ".join(processed_tokens)


df["Cleaned_Text"] = df["Text"].apply(
    preprocess_text
)

# Remove records with no usable words after preprocessing
df = df[
    df["Cleaned_Text"].str.strip() != ""
].copy()

df.reset_index(drop=True, inplace=True)

print("Original Text:")
print(df["Text"].head())

print("\nPreprocessed Text:")
print(df["Cleaned_Text"].head())

print("\nText preprocessing completed!")


# Save preprocessed dataset

df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "preprocessed_sentiment_data.csv"
    ),
    index=False
)


# ============================================================
# 8. WORD CLOUD FOR EACH SENTIMENT
# ============================================================

print("\n========== GENERATING WORD CLOUDS ==========\n")

sentiments = [
    "Positive",
    "Negative",
    "Neutral"
]

for sentiment in sentiments:

    sentiment_text = " ".join(
        df.loc[
            df["Sentiment"] == sentiment,
            "Cleaned_Text"
        ]
    )

    if not sentiment_text.strip():
        print(
            f"No text available for {sentiment} WordCloud."
        )
        continue

    wordcloud = WordCloud(
        width=1000,
        height=500,
        background_color="white",
        colormap="viridis",
        max_words=100
    ).generate(sentiment_text)

    plt.figure(figsize=(12, 6))

    plt.imshow(
        wordcloud,
        interpolation="bilinear"
    )

    plt.axis("off")

    plt.title(
        f"{sentiment} Sentiment WordCloud",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    filename = (
        sentiment.lower() + "_wordcloud.png"
    )

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )

    plt.show()


# ============================================================
# 9. FEATURE AND TARGET SELECTION
# ============================================================

print("\n========== FEATURE SELECTION ==========\n")

X = df["Cleaned_Text"]

y = df["Sentiment"]

print("Input Feature: Cleaned_Text")

print("Target Variable: Sentiment")

print("\nTarget Class Distribution:")
print(y.value_counts())


# ============================================================
# 10. TRAIN TEST SPLIT
# ============================================================

print("\n========== TRAIN TEST SPLIT ==========\n")

class_counts = y.value_counts()

# Stratification requires at least two samples per class
# and enough records in both training and testing sets.

if class_counts.min() < 2:
    raise ValueError(
        "Each sentiment class must contain at least "
        "two records for a stratified train/test split."
    )

test_size = 0.20

number_of_classes = y.nunique()

test_count = int(np.ceil(len(y) * test_size))
train_count = len(y) - test_count

if (
    test_count < number_of_classes
    or train_count < number_of_classes
):
    raise ValueError(
        "Dataset is too small for an 80/20 stratified split. "
        "Please use a larger dataset."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=RANDOM_STATE,
    stratify=y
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
# 11. TF-IDF FEATURE EXTRACTION
# ============================================================

print("\n========== TF-IDF FEATURE EXTRACTION ==========\n")

# TF-IDF converts text into numerical features.
# It gives higher importance to words that are useful
# for distinguishing documents and lower importance
# to words that appear frequently across documents.

tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=1
)

# Fit only on training data to prevent data leakage.

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF Training Shape:")
print(X_train_tfidf.shape)

print("\nTF-IDF Testing Shape:")
print(X_test_tfidf.shape)

print("\nTF-IDF feature extraction completed!")


# ============================================================
# 12. TRAIN MACHINE LEARNING MODELS
# ============================================================

print("\n========== MODEL TRAINING ==========\n")

models = {

    "Naive Bayes": MultinomialNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_STATE
    )

}

results = []

predictions = {}

confusion_matrices = {}

for model_name, model in models.items():

    print("\nTraining:", model_name)

    # Train model
    model.fit(
        X_train_tfidf,
        y_train
    )

    # Predict test data
    y_pred = model.predict(
        X_test_tfidf
    )

    predictions[model_name] = y_pred

    # Evaluation metrics
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    results.append({

        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1

    })

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    # Confusion matrix
    labels = sorted(y.unique())

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    confusion_matrices[model_name] = cm

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.title(
        f"{model_name} - Confusion Matrix"
    )

    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")

    plt.tight_layout()

    filename = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename),
        dpi=300
    )

    plt.show()


# ============================================================
# 13. MODEL PERFORMANCE COMPARISON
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

# Visualise model performance

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-Score"
]

comparison = results_df.set_index("Model")[metrics]

comparison.plot(
    kind="bar",
    figsize=(11, 6),
    ylim=(0, 1),
    width=0.75
)

plt.title(
    "Model Performance Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.ylabel("Score")
plt.xlabel("Machine Learning Model")

plt.xticks(rotation=0)

plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "model_comparison.png"
    ),
    dpi=300
)

plt.show()


# ============================================================
# 14. SELECT BEST MODEL
# ============================================================

print("\n========== BEST MODEL ==========\n")

best_index = results_df["F1-Score"].idxmax()

best_model_name = results_df.loc[
    best_index,
    "Model"
]

best_f1 = results_df.loc[
    best_index,
    "F1-Score"
]

print("Best Model:", best_model_name)

print("Best Weighted F1-Score:", round(best_f1, 4))


# ============================================================
# 15. ERROR ANALYSIS
# ============================================================

print("\n========== ERROR ANALYSIS ==========\n")

best_predictions = predictions[best_model_name]

error_analysis = pd.DataFrame({

    "Original Text": df.loc[
        X_test.index,
        "Text"
    ].values,

    "Actual Sentiment": y_test.values,

    "Predicted Sentiment": best_predictions

})

misclassified = error_analysis[
    error_analysis["Actual Sentiment"]
    != error_analysis["Predicted Sentiment"]
].copy()

print("Total Misclassified Records:", len(misclassified))

print("\nFive Misclassified Examples:")

if not misclassified.empty:

    five_errors = misclassified.head(5)

    print(
        five_errors.to_string(index=False)
    )

    five_errors.to_csv(
        os.path.join(
            OUTPUT_DIR,
            "misclassified_examples.csv"
        ),
        index=False
    )

else:

    print(
        "No misclassified examples were found "
        "for the selected model."
    )

    pd.DataFrame(
        columns=[
            "Original Text",
            "Actual Sentiment",
            "Predicted Sentiment"
        ]
    ).to_csv(
        os.path.join(
            OUTPUT_DIR,
            "misclassified_examples.csv"
        ),
        index=False
    )


# ============================================================
# 16. SAVE MODEL EVALUATION REPORT
# ============================================================

print("\n========== SAVING REPORTS ==========\n")

with open(
    os.path.join(
        OUTPUT_DIR,
        "model_evaluation_report.txt"
    ),
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "OASIS INFOBYTE - TASK 4: SENTIMENT ANALYSIS\n"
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
        "Sentiment Distribution:\n"
    )

    file.write(
        sentiment_counts.to_string()
        + "\n\n"
    )

    file.write(
        "Model Performance:\n"
    )

    file.write(
        results_df.to_string(index=False)
        + "\n\n"
    )

    file.write(
        f"Best Model: {best_model_name}\n"
    )

    file.write(
        f"Best Weighted F1-Score: {best_f1:.4f}\n\n"
    )

    file.write(
        "Misclassified Examples:\n"
    )

    file.write(
        misclassified.head(5).to_string(index=False)
    )


# ============================================================
# 17. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)

print("SENTIMENT ANALYSIS COMPLETED SUCCESSFULLY!")

print("=" * 65)

print("\nFinal Dataset Records:", len(df))

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("\nSentiment Distribution:")

print(sentiment_counts)

print("\nModel Performance:")

print(
    results_df.to_string(index=False)
)

print("\nBest Model:", best_model_name)

print(
    "Best Weighted F1-Score:",
    round(best_f1, 4)
)

print("\nAll output files saved in:")

print(OUTPUT_DIR)

print("\nPROJECT EXECUTION COMPLETED!")

print("=" * 65)

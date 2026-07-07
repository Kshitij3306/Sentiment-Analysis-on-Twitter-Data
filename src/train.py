import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report
)


# --------------------------------------------------
# IMPORT PREPROCESSING FUNCTION
# Works both from terminal and Flask/project imports
# --------------------------------------------------

try:
    from src.preprocess import clean_text
except ModuleNotFoundError:
    from preprocess import clean_text


# --------------------------------------------------
# GET PROJECT ROOT DIRECTORY
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# --------------------------------------------------
# DEFINE FILE PATHS
# --------------------------------------------------

DATA_PATH = os.path.join(
    BASE_DIR,
    "Data",
    "labeled_tweets.csv"
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODELS_DIR,
    "sentiment_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    MODELS_DIR,
    "vectorizer.pkl"
)


# --------------------------------------------------
# CREATE MODELS FOLDER
# --------------------------------------------------

os.makedirs(
    MODELS_DIR,
    exist_ok=True
)


# --------------------------------------------------
# CHECK DATASET EXISTS
# --------------------------------------------------

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at:\n{DATA_PATH}\n\n"
        "Please run label_data.py first."
    )


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

print("\n" + "=" * 50)
print("      TWITTER SENTIMENT MODEL TRAINING")
print("=" * 50)

print("\nLoading labeled dataset...")

df = pd.read_csv(
    DATA_PATH
)

print(
    "Dataset loaded successfully!"
)


# --------------------------------------------------
# DISPLAY DATASET INFORMATION
# --------------------------------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Columns:")
print(df.columns.tolist())


# --------------------------------------------------
# CHECK REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "text",
    "sentiment"
]

for column in required_columns:

    if column not in df.columns:

        raise ValueError(
            f"Required column '{column}' "
            "not found in dataset."
        )


# --------------------------------------------------
# REMOVE MISSING VALUES
# --------------------------------------------------

print("\nRemoving missing values...")

df = df.dropna(
    subset=[
        "text",
        "sentiment"
    ]
).copy()


# --------------------------------------------------
# NORMALIZE SENTIMENT LABELS
# --------------------------------------------------

df["sentiment"] = (
    df["sentiment"]
    .astype(str)
    .str.strip()
    .str.lower()
)


# Keep only required classes
valid_sentiments = [
    "positive",
    "negative",
    "neutral"
]

df = df[
    df["sentiment"].isin(
        valid_sentiments
    )
].copy()


# --------------------------------------------------
# PREPROCESS TWEETS
# --------------------------------------------------

print("\nPreprocessing tweets...")

df["clean_text"] = df["text"].apply(
    clean_text
)


# --------------------------------------------------
# REMOVE EMPTY CLEANED TEXT
# --------------------------------------------------

df = df[
    df["clean_text"]
    .astype(str)
    .str.strip()
    != ""
].copy()


# --------------------------------------------------
# SHOW SAMPLE PREPROCESSING
# --------------------------------------------------

print("\nSample Preprocessed Tweets:")

sample_size = min(
    5,
    len(df)
)

for i in range(sample_size):

    print("\nOriginal:")
    print(
        df.iloc[i]["text"]
    )

    print("Cleaned:")
    print(
        df.iloc[i]["clean_text"]
    )


# --------------------------------------------------
# DEFINE FEATURES AND TARGET
# --------------------------------------------------

X = df["clean_text"]

y = df["sentiment"]


# --------------------------------------------------
# SHOW SENTIMENT DISTRIBUTION
# --------------------------------------------------

print("\nSentiment Distribution:")

print(
    y.value_counts()
)


# --------------------------------------------------
# CHECK NUMBER OF CLASSES
# --------------------------------------------------

if y.nunique() < 2:

    raise ValueError(
        "Dataset must contain at least "
        "two sentiment classes."
    )


# --------------------------------------------------
# SPLIT DATASET
# --------------------------------------------------

print(
    "\nSplitting dataset into "
    "training and testing sets..."
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print(
    f"Training samples: {len(X_train)}"
)

print(
    f"Testing samples : {len(X_test)}"
)


# --------------------------------------------------
# CREATE TF-IDF VECTORIZER
# --------------------------------------------------

print("\nCreating TF-IDF features...")

vectorizer = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),
    lowercase=True,
    min_df=1
)


# Learn vocabulary from training data
X_train_tfidf = vectorizer.fit_transform(
    X_train
)


# Transform testing data
X_test_tfidf = vectorizer.transform(
    X_test
)


print(
    "TF-IDF features created successfully!"
)

print(
    f"Number of features: "
    f"{X_train_tfidf.shape[1]}"
)


# --------------------------------------------------
# CREATE LOGISTIC REGRESSION MODEL
# --------------------------------------------------

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=42
)


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

model.fit(
    X_train_tfidf,
    y_train
)

print(
    "Model training completed!"
)


# --------------------------------------------------
# MAKE TEST PREDICTIONS
# --------------------------------------------------

print("\nEvaluating model...")

predictions = model.predict(
    X_test_tfidf
)


# --------------------------------------------------
# CALCULATE ACCURACY
# --------------------------------------------------

accuracy = accuracy_score(
    y_test,
    predictions
)


print("\n" + "=" * 50)
print("              MODEL RESULTS")
print("=" * 50)

print(
    f"\nModel Accuracy: "
    f"{accuracy * 100:.2f}%"
)


# --------------------------------------------------
# CLASSIFICATION REPORT
# --------------------------------------------------

print(
    "\nClassification Report:"
)

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# --------------------------------------------------
# SAVE TRAINED MODEL
# --------------------------------------------------

print("\nSaving trained model...")

joblib.dump(
    model,
    MODEL_PATH
)


# --------------------------------------------------
# SAVE TF-IDF VECTORIZER
# --------------------------------------------------

joblib.dump(
    vectorizer,
    VECTORIZER_PATH
)


# --------------------------------------------------
# FINAL SUCCESS MESSAGE
# --------------------------------------------------

print("\n" + "=" * 50)

print(
    "TRAINING COMPLETED SUCCESSFULLY!"
)

print("=" * 50)

print("\nSaved Model:")
print(MODEL_PATH)

print("\nSaved Vectorizer:")
print(VECTORIZER_PATH)

print(
    "\nYou can now run:"
)

print(
    "python src/predict.py"
)
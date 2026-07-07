import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Download VADER lexicon if needed
nltk.download("vader_lexicon", quiet=True)

# Load dataset
df = pd.read_csv("Data/tweets.csv")

# Remove rows with missing tweet text
df = df.dropna(subset=["text"])

# Create VADER analyzer
sia = SentimentIntensityAnalyzer()


def get_sentiment(text):
    scores = sia.polarity_scores(str(text))
    compound = scores["compound"]

    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"
    else:
        return "neutral"


# Create sentiment column
df["sentiment"] = df["text"].apply(get_sentiment)

# Save labeled dataset
df.to_csv(
    "Data/labeled_tweets.csv",
    index=False
)

print("Sentiment labeling completed!")
print("\nFirst 5 rows:")
print(df[["text", "sentiment"]].head())

print("\nSentiment counts:")
print(df["sentiment"].value_counts())

print("\nSaved as:")
print("Data/labeled_tweets.csv")
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# Download required NLTK resources
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# Initialize NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """
    Clean and preprocess tweet text.
    """

    # Convert to string and lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    # Remove Twitter mentions
    text = re.sub(
        r"@\w+",
        "",
        text
    )

    # Remove RT marker
    text = re.sub(
        r"\brt\b",
        "",
        text
    )

    # Keep hashtag word but remove #
    text = re.sub(
        r"#",
        "",
        text
    )

    # Remove numbers
    text = re.sub(
        r"\d+",
        "",
        text
    )

    # Remove punctuation and special characters
    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    # Remove extra spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Split into words
    words = text.split()

    # Remove stopwords and lemmatize
    cleaned_words = []

    for word in words:

        if word not in stop_words:

            lemmatized_word = lemmatizer.lemmatize(
                word
            )

            cleaned_words.append(
                lemmatized_word
            )

    # Join words back together
    return " ".join(cleaned_words)


# Test preprocessing
if __name__ == "__main__":

    sample_tweet = (
        "@CIBC I absolutely LOVE this service!!! "
        "https://example.com #Amazing"
    )

    cleaned = clean_text(
        sample_tweet
    )

    print("Original Tweet:")
    print(sample_tweet)

    print("\nCleaned Tweet:")
    print(cleaned)
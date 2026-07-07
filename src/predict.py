import os
import joblib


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
# DEFINE MODEL PATHS
# --------------------------------------------------

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "sentiment_model.pkl"
)

VECTORIZER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "vectorizer.pkl"
)


# --------------------------------------------------
# CHECK MODEL FILE EXISTS
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"\nModel file not found:\n"
        f"{MODEL_PATH}\n\n"
        "Please run:\n"
        "python src/train.py"
    )


# --------------------------------------------------
# CHECK VECTORIZER FILE EXISTS
# --------------------------------------------------

if not os.path.exists(VECTORIZER_PATH):

    raise FileNotFoundError(
        f"\nVectorizer file not found:\n"
        f"{VECTORIZER_PATH}\n\n"
        "Please run:\n"
        "python src/train.py"
    )


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

model = joblib.load(
    MODEL_PATH
)


# --------------------------------------------------
# LOAD TF-IDF VECTORIZER
# --------------------------------------------------

vectorizer = joblib.load(
    VECTORIZER_PATH
)


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_sentiment(text):

    # Convert input to string
    text = str(text)

    # Clean input using preprocess.py
    cleaned_text = clean_text(
        text
    )


    # ----------------------------------------------
    # HANDLE EMPTY CLEANED TEXT
    # ----------------------------------------------

    if not cleaned_text.strip():

        return (
            "neutral",
            0.0
        )


    # ----------------------------------------------
    # CONVERT TEXT TO TF-IDF FEATURES
    # ----------------------------------------------

    text_vector = vectorizer.transform(
        [cleaned_text]
    )


    # ----------------------------------------------
    # PREDICT SENTIMENT
    # ----------------------------------------------

    prediction = model.predict(
        text_vector
    )[0]


    # ----------------------------------------------
    # GET CLASS PROBABILITIES
    # ----------------------------------------------

    probabilities = model.predict_proba(
        text_vector
    )[0]


    # ----------------------------------------------
    # GET CONFIDENCE OF PREDICTED CLASS
    # ----------------------------------------------

    predicted_class_index = list(
        model.classes_
    ).index(
        prediction
    )

    confidence = (
        probabilities[
            predicted_class_index
        ]
        * 100
    )


    # ----------------------------------------------
    # RETURN RESULT
    # ----------------------------------------------

    return (
        prediction,
        confidence
    )


# --------------------------------------------------
# TERMINAL APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 55)

    print(
        "        TWITTER SENTIMENT ANALYSIS TOOL"
    )

    print("=" * 55)

    print(
        "\nModel loaded successfully!"
    )

    print(
        "\nAvailable classifications:"
    )

    print(
        "POSITIVE | NEGATIVE | NEUTRAL"
    )


    # ----------------------------------------------
    # CONTINUOUS INPUT LOOP
    # ----------------------------------------------

    while True:

        tweet = input(
            "\nEnter a tweet "
            "(or type 'exit' to quit): "
        )


        # ------------------------------------------
        # EXIT PROGRAM
        # ------------------------------------------

        if tweet.lower().strip() == "exit":

            print(
                "\nProgram closed successfully."
            )

            break


        # ------------------------------------------
        # HANDLE EMPTY INPUT
        # ------------------------------------------

        if not tweet.strip():

            print(
                "\nPlease enter some text."
            )

            continue


        # ------------------------------------------
        # CLEAN TEXT
        # ------------------------------------------

        cleaned = clean_text(
            tweet
        )


        # ------------------------------------------
        # DISPLAY ORIGINAL TEXT
        # ------------------------------------------

        print(
            "\nOriginal Tweet:"
        )

        print(
            tweet
        )


        # ------------------------------------------
        # DISPLAY CLEANED TEXT
        # ------------------------------------------

        print(
            "\nCleaned Tweet:"
        )

        print(
            cleaned
        )


        # ------------------------------------------
        # MAKE PREDICTION
        # ------------------------------------------

        sentiment, confidence = predict_sentiment(
            tweet
        )


        # ------------------------------------------
        # DISPLAY RESULT
        # ------------------------------------------

        print(
            "\n" + "-" * 40
        )

        print(
            "PREDICTION RESULT"
        )

        print(
            "-" * 40
        )

        print(
            f"Sentiment  : "
            f"{sentiment.upper()}"
        )

        print(
            f"Confidence : "
            f"{confidence:.2f}%"
        )


        # ------------------------------------------
        # DISPLAY EMOTION
        # ------------------------------------------

        if sentiment.lower() == "positive":

            print(
                "Emotion    : 😊 Positive"
            )

        elif sentiment.lower() == "negative":

            print(
                "Emotion    : 😞 Negative"
            )

        else:

            print(
                "Emotion    : 😐 Neutral"
            )


        print(
            "-" * 40
        )
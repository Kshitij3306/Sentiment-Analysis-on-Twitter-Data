from flask import Flask, render_template, request
from src.predict import predict_sentiment

import threading
import webbrowser


app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():

    sentiment = None
    confidence = None
    tweet = ""

    if request.method == "POST":

        tweet = request.form.get(
            "tweet",
            ""
        )

        if tweet.strip():

            sentiment, confidence = predict_sentiment(
                tweet
            )

            confidence = round(
                confidence,
                2
            )

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=confidence,
        tweet=tweet
    )


def open_browser():
    webbrowser.open_new(
        "http://127.0.0.1:5000"
    )


if __name__ == "__main__":

    threading.Timer(
        1.5,
        open_browser
    ).start()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )

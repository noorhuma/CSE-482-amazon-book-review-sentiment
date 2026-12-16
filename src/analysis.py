"""Sentiment classification of Amazon book reviews.

Sample -> label -> clean -> split -> train/evaluate (VADER, Logistic Regression,
Naive Bayes, Linear SVM). Run:  python src/analysis.py --data data/Books_rating.csv
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

SEED = 42
CHUNK_SIZE = 200_000
SAMPLE_FRACTION = 0.05
COLUMNS = ["Id", "Title", "User_id", "review/score", "review/summary", "review/text"]


def load_sample(path):
    """Read the large CSV in chunks and keep a random fraction of each."""
    parts = []
    for chunk in pd.read_csv(path, usecols=COLUMNS, chunksize=CHUNK_SIZE):
        chunk = chunk.dropna(subset=["review/text", "review/score"])
        parts.append(chunk.sample(frac=SAMPLE_FRACTION, random_state=SEED))
    return pd.concat(parts, ignore_index=True)


def clean(text):
    """Remove HTML tags and lowercase. Stopwords are kept."""
    return re.sub(r"<[^>]+>", " ", str(text)).lower()


def evaluate(name, y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {"model": name, "accuracy": accuracy_score(y_true, y_pred),
            "neg_precision": p[0], "neg_recall": r[0], "neg_f1": f[0],
            "pos_precision": p[1], "pos_recall": r[1], "pos_f1": f[1],
            "macro_f1": f.mean()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Books_rating.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_sample(args.data)
    print(f"Sampled reviews: {len(df):,}")

    counts = df["review/score"].astype(int).value_counts().sort_index()
    ax = counts.plot.bar(rot=0, xlabel="Star rating", ylabel="Number of reviews")
    ax.figure.tight_layout()
    ax.figure.savefig(out / "rating_distribution.png", dpi=200)
    plt.close(ax.figure)

    df = df[df["review/score"] != 3].copy()
    df["label"] = (df["review/score"] >= 4).astype(int)
    df["text"] = df["review/text"].map(clean)
    words = df["text"].str.split().str.len()
    words.groupby(df["label"]).describe().to_csv(out / "length_by_class.csv")
    print(f"Labeled reviews: {len(df):,} ({df['label'].mean():.1%} positive)")

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, stratify=df["label"], random_state=SEED)

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000)
    train_tfidf = vectorizer.fit_transform(X_train)  # fit on training data only
    test_tfidf = vectorizer.transform(X_test)

    nltk.download("vader_lexicon", quiet=True)
    vader = SentimentIntensityAnalyzer()
    vader_pred = [int(vader.polarity_scores(t[:2000])["compound"] > 0) for t in X_test]

    rows = [evaluate("Always positive", y_test, [1] * len(y_test)),
            evaluate("VADER", y_test, vader_pred)]

    models = {
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=1000),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(class_weight="balanced"),
    }
    for name, model in models.items():
        pred = model.fit(train_tfidf, y_train).predict(test_tfidf)
        rows.append(evaluate(name, y_test, pred))
        display = ConfusionMatrixDisplay.from_predictions(
            y_test, pred, labels=[0, 1], display_labels=["Negative", "Positive"], cmap="Blues",
            values_format=",d")
        display.ax_.set_title(name)
        slug = name.lower().replace(" ", "_")
        display.figure_.savefig(out / f"confusion_{slug}.png", dpi=200, bbox_inches="tight")
        plt.close(display.figure_)

    results = pd.DataFrame(rows)
    results.to_csv(out / "metrics.csv", index=False)
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

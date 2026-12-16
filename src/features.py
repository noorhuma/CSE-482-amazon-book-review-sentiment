"""Compare feature extraction methods: bag-of-words, TF-IDF and Word2Vec.

Uses the same sample, labels and split as analysis.py.
Run:  python src/features.py --data data/Books_rating.csv
"""
import argparse
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from analysis import SEED, clean, evaluate, load_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Books_rating.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading and sampling the data...")
    df = load_sample(args.data)
    df = df[df["review/score"] != 3]
    y = (df["review/score"] >= 4).astype(int)
    text = df["review/text"].map(clean)
    train_x, test_x, train_y, test_y = train_test_split(
        text, y, test_size=0.2, stratify=y, random_state=SEED)
    rows = []

    def run(features, train_matrix, test_matrix):
        models = {
            "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=2000),
            "Linear SVM": LinearSVC(class_weight="balanced"),
        }
        for name, model in models.items():
            pred = model.fit(train_matrix, train_y).predict(test_matrix)
            row = evaluate(name, test_y, pred)
            rows.append({"features": features, **row})
            print(f"{features:10s} {name:20s} accuracy {row['accuracy']:.3f}  macro-F1 {row['macro_f1']:.3f}")

    for label, cls in [("BoW", CountVectorizer), ("TF-IDF", TfidfVectorizer)]:
        vec = cls(ngram_range=(1, 2), min_df=5, max_features=200_000)
        run(label, vec.fit_transform(train_x), vec.transform(test_x))

    print("Training Word2Vec (this takes a few minutes)...")
    w2v = Word2Vec([t.split() for t in train_x], vector_size=100, window=5,
                   min_count=5, workers=4, seed=SEED)

    def embed(texts):
        """A review is the average of its word vectors."""
        matrix = np.zeros((len(texts), w2v.vector_size), dtype=np.float32)
        for i, t in enumerate(texts):
            words = [w for w in t.split() if w in w2v.wv]
            if words:
                matrix[i] = w2v.wv[words].mean(axis=0)
        return matrix

    run("Word2Vec", embed(train_x), embed(test_x))

    nltk.download("vader_lexicon", quiet=True)
    vader = SentimentIntensityAnalyzer()
    pred = [int(vader.polarity_scores(t[:2000])["compound"] > 0) for t in test_x]
    rows.append({"features": "Lexicon", **evaluate("VADER", test_y, pred)})

    results = pd.DataFrame(rows)
    results.to_csv(out / "feature_comparison.csv", index=False)
    print()
    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

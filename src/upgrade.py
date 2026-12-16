"""Final-report experiments that extend the intermediate report.

    python src/upgrade.py --data data/Books_rating.csv

1. Hyperparameter tuning with 3-fold cross-validation (Logistic Regression, SVM)
2. Split by book, so no title is in both training and test sets
3. Preprocessing: stopword removal and lemmatization
4. Naive Bayes with class weighting, and Complement Naive Bayes
5. Word2Vec embedding features
6. Error analysis of the tuned SVM, which is saved for the web prototype
"""
import argparse
from functools import lru_cache
from pathlib import Path

import joblib
import nltk
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from analysis import SEED, clean, evaluate, load_sample

NEGATIONS = {"no", "not", "nor", "never", "cannot"}
STOPWORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS  # keep negations: they carry sentiment


def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000)


def svm(C=1.0):
    return LinearSVC(C=C, class_weight="balanced")


def fit_score(name, model, train_x, train_y, test_x, test_y, **fit_args):
    pred = model.fit(train_x, train_y, **fit_args).predict(test_x)
    row = evaluate(name, test_y, pred)
    print(f"{name:40s} macro-F1 {row['macro_f1']:.3f}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/Books_rating.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    nltk.download("wordnet", quiet=True)

    df = load_sample(args.data)
    df = df[df["review/score"] != 3].reset_index(drop=True)
    y = (df["review/score"] >= 4).astype(int)
    text = df["review/text"].map(clean)
    train_x, test_x, train_y, test_y = train_test_split(
        text, y, test_size=0.2, stratify=y, random_state=SEED)
    rows = []

    # 1. Tuning. The vectorizer is refit inside each fold to avoid leakage.
    best = {}
    for name, clf in [("Logistic Regression", LogisticRegression(class_weight="balanced", max_iter=1000)),
                      ("Linear SVM", svm())]:
        search = GridSearchCV(Pipeline([("tfidf", tfidf()), ("clf", clf)]),
                              {"clf__C": [0.1, 0.3, 1, 3, 10]}, scoring="f1_macro", cv=3, verbose=1)
        search.fit(train_x, train_y)
        best[name] = search.best_params_["clf__C"]
        cv = pd.DataFrame(search.cv_results_)[["param_clf__C", "mean_test_score", "std_test_score"]]
        cv.to_csv(out / f"cv_{name.lower().replace(' ', '_')}.csv", index=False)
        row = evaluate(f"{name}, tuned (C={best[name]})", test_y, search.predict(test_x))
        print(f"{row['model']:40s} macro-F1 {row['macro_f1']:.3f}")
        rows.append(row)
        if name == "Linear SVM":
            model = search.best_estimator_
    C = best["Linear SVM"]

    # 2. Split by book
    groups = df["Title"].fillna(df["Id"])
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(text, y, groups))
    vec = tfidf()
    rows.append(fit_score("Linear SVM, split by book", svm(C), vec.fit_transform(text.iloc[tr]), y.iloc[tr],
                          vec.transform(text.iloc[te]), y.iloc[te]))

    # 3. Preprocessing variants (same split and C)
    lemmatize = lru_cache(maxsize=None)(WordNetLemmatizer().lemmatize)
    variants = {
        "stopwords removed": lambda t: " ".join(w for w in t.split() if w not in STOPWORDS),
        "lemmatized": lambda t: " ".join(lemmatize(w) for w in t.split()),
    }
    for label, transform in variants.items():
        vec = tfidf()
        rows.append(fit_score(f"Linear SVM, {label}", svm(C), vec.fit_transform(train_x.map(transform)), train_y,
                              vec.transform(test_x.map(transform)), test_y))

    # 4. Naive Bayes variants
    vec = tfidf()
    X_train, X_test = vec.fit_transform(train_x), vec.transform(test_x)
    rows.append(fit_score("Naive Bayes, class weighted", MultinomialNB(), X_train, train_y, X_test, test_y,
                          sample_weight=compute_sample_weight("balanced", train_y)))
    rows.append(fit_score("Complement Naive Bayes", ComplementNB(), X_train, train_y, X_test, test_y))

    # 5. Word2Vec, trained on the training set only; a review is the mean of its word vectors
    tokens = [t.split() for t in train_x]
    w2v = Word2Vec(tokens, vector_size=100, window=5, min_count=5, workers=4, seed=SEED)

    def embed(texts):
        matrix = np.zeros((len(texts), w2v.vector_size), dtype=np.float32)
        for i, t in enumerate(texts):
            words = [w for w in t.split() if w in w2v.wv]
            if words:
                matrix[i] = w2v.wv[words].mean(axis=0)
        return matrix

    rows.append(fit_score("Logistic Regression, Word2Vec", LogisticRegression(class_weight="balanced", max_iter=1000),
                          embed(train_x), train_y, embed(test_x), test_y))

    pd.DataFrame(rows).to_csv(out / "upgrade_results.csv", index=False)

    # 6. Error analysis of the tuned SVM
    pred = model.predict(test_x)
    check = pd.DataFrame({"text": test_x, "label": test_y, "predicted": pred})
    check["wrong"] = check["label"] != check["predicted"]
    check["words"] = pd.cut(check["text"].str.split().str.len(), [-1, 50, 100, 200, 400, np.inf],
                            labels=["0-50", "51-100", "101-200", "201-400", "400+"])
    by_length = check.groupby(["label", "words"], observed=True)["wrong"].agg(["size", "mean"])
    by_length.to_csv(out / "error_by_length.csv")
    wrong = check[check["wrong"]]
    wrong.sample(min(50, len(wrong)), random_state=SEED)[["label", "predicted", "text"]].to_csv(
        out / "errors_sample.csv", index=False)
    joblib.dump(model, out / "model.joblib")
    print(f"Done. Results are in {out}/")


if __name__ == "__main__":
    main()

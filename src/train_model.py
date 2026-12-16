"""Train the report's Linear SVM and save it for the web prototype.

    python src/train_model.py --data data/Books_rating.csv
"""
import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from analysis import SEED, clean, evaluate, load_sample

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", default="data/Books_rating.csv")
parser.add_argument("--out", default="results")
args = parser.parse_args()

df = load_sample(args.data)
df = df[df["review/score"] != 3]
y = (df["review/score"] >= 4).astype(int)
train_x, test_x, train_y, test_y = train_test_split(
    df["review/text"].map(clean), y, test_size=0.2, stratify=y, random_state=SEED)

model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000)),
                  ("clf", LinearSVC(class_weight="balanced"))])
model.fit(train_x, train_y)
row = evaluate("Linear SVM", test_y, model.predict(test_x))
print(f"Test accuracy {row['accuracy']:.3f}, macro-F1 {row['macro_f1']:.3f} (report: .944 and .878)")

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
joblib.dump(model, out / "model.joblib")
print(f"Saved {out / 'model.joblib'}. Now run: streamlit run app.py")

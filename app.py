"""Web prototype: streamlit run app.py  (run src/train_model.py first)."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from analysis import clean  # noqa: E402

NAVY = "#1F3A5F"
st.set_page_config(page_title="From Stars to Sentiment")
st.title("From Stars to Sentiment")
st.write("Enter a book review to predict whether it is positive or negative.")

path = ROOT / "results" / "model.joblib"
if not path.exists():
    st.error("No model found. Run: python src/train_model.py --data data/Books_rating.csv")
    st.stop()
model = st.cache_resource(joblib.load)(path)

review = st.text_area("Book review", height=160)
if st.button("Predict", type="primary"):
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    x = vec.transform([clean(review)])
    if x.nnz == 0:
        st.warning("Enter a review containing words the model has seen.")
    else:
        label = "Positive" if clf.decision_function(x)[0] > 0 else "Negative"
        st.markdown(f"<div style='background:{NAVY};color:white;padding:12px 16px;"
                    f"border-radius:6px;font-size:22px'>{label} review</div>",
                    unsafe_allow_html=True)
        contrib = x.toarray()[0] * clf.coef_[0]
        top = [i for i in np.argsort(-np.abs(contrib))[:5] if contrib[i] != 0]
        st.subheader("Key words")
        st.table(pd.DataFrame(
            {"Word or phrase": vec.get_feature_names_out()[top],
             "Points to": ["Positive" if contrib[i] > 0 else "Negative" for i in top]}))

with st.expander("Model performance"):
    st.table(pd.DataFrame(
        {"Model": ["VADER", "Naive Bayes", "Logistic Regression", "Linear SVM (used here)"],
         "Accuracy": [".816", ".873", ".922", ".944"],
         "Macro-F1": [".641", ".482", ".848", ".878"]}).set_index("Model"))

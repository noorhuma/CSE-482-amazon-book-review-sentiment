# From Stars to Sentiment

**Predicting reader opinion in Amazon book reviews**

Class project for CSE 482: Big Data Analysis, Michigan State University (Fall 2026),
by Humaira Noor and Sarah Wood. Instructor: Prof. Jiliang Tang.

**Live app:** <https://cse-482-amazon-book-review-sentiment.streamlit.app/>

Enter a book review to get a positive or negative prediction and up to five words or
phrases that contributed most to it.

## Question

Can the sentiment of an Amazon book review be predicted from its text alone,
and which approach does it best?

## Data

A 5% chunk-wise random sample (150,000 reviews) of the Amazon Books Reviews dataset.
4-5 stars are labeled positive and 1-2 stars negative; 3-star reviews are excluded.
This leaves 137,277 reviews, 87.1% of them positive. See [data/README.md](data/README.md).

## Results

Test set of 27,456 reviews, as given in the final report:

| Model | Accuracy | Negative F1 | Macro-F1 |
| --- | --- | --- | --- |
| Always positive | 0.871 | 0.000 | 0.465 |
| VADER (baseline) | 0.816 | not computed | 0.641 |
| Naive Bayes | 0.873 | 0.031 | 0.482 |
| Logistic Regression | 0.922 | 0.741 | 0.848 |
| **Linear SVM** | **0.944** | **0.787** | **0.878** |

## Feature comparison

Same test set, produced by `src/features.py`:

| Features | Model | Accuracy | Negative F1 | Macro-F1 |
| --- | --- | --- | --- | --- |
| Bag-of-words | Logistic Regression | 0.940 | 0.772 | 0.869 |
| Bag-of-words | Linear SVM (did not fully converge) | 0.935 | 0.745 | 0.854 |
| TF-IDF | Logistic Regression | 0.922 | 0.741 | 0.848 |
| **TF-IDF** | **Linear SVM** | **0.944** | **0.787** | **0.877** |
| Word2Vec | Logistic Regression | 0.799 | 0.513 | 0.693 |
| Word2Vec | Linear SVM | 0.796 | 0.511 | 0.691 |

TF-IDF with the linear SVM performed best. Averaged Word2Vec vectors performed much worse.

![Rating distribution](figures/figure1_rating_distribution.png)

![Confusion matrices](figures/figure2_confusion_matrices.png)

## Run it

```bash
pip install -r requirements.txt
pip install jupyter
jupyter notebook
```

Run the notebooks in order:

| Notebook | Step |
| --- | --- |
| `01_data_sampling` | Read the large CSV in chunks and sample 5% |
| `02_eda` | Ratings, class balance, review length |
| `03_preprocessing` | Clean text and split into train and test |
| `04_modeling` | TF-IDF features, VADER baseline, three classifiers |
| `05_results` | Metrics, confusion matrices, confidence intervals |

Or run the whole pipeline as one script: `python src/analysis.py --data data/Books_rating.csv`

Metrics and plots are written to `results/`. The first run downloads the VADER lexicon.

The script follows the methods described in the report. Its numbers may differ slightly from the table above.

## Extended experiments and web prototype

```bash
python src/train_model.py --data data/Books_rating.csv   # model for the app
streamlit run app.py                                      # web prototype
python src/upgrade.py --data data/Books_rating.csv        # extended experiments
```

`upgrade.py` covers tuning, a split by book, preprocessing variants, Naive Bayes
variants, Word2Vec features and error analysis. It also needs `pip install gensim`.
Its results are not part of the table above.

The app loads `results/model.joblib`, built with `train_model.py` (running `upgrade.py`
overwrites that file). On the test
set the deployed model reached 0.944 accuracy and 0.877 macro-F1.

## Structure

```
app.py            web prototype
src/train_model.py  trains the model for the app
src/upgrade.py    extended experiments
notebooks/        step-by-step analysis, 01 to 05
src/analysis.py   shared functions and one-command pipeline
data/             put the dataset here
results/          generated output
figures/          report figures
```

## Limitations

One train/test split, no cross-validation or hyperparameter tuning, and a review-level
split, so reviews of the same book can appear in both training and test sets.

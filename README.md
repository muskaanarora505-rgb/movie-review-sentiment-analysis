# Movie Review Analytics & Sentiment Prediction

Classify IMDB movie reviews as positive or negative with a **calibrated confidence score**, explain
each prediction, and analyse audience sentiment with SQL and Tableau.

**Stack:** Python, Pandas, NLTK, Scikit-learn, SQL (SQLite), Tableau, Streamlit

**Live demo:** https://muskaan-movie-sentiment.streamlit.app/

## Key results

| | |
|---|---|
| Data | 50,000 reviews → 49,582 after removing 418 duplicates (removed *before* the split to avoid leakage) |
| Bug found & fixed | Original cleaning turned `didn't` → `didn t` → `didn` (a stopword), silently deleting negations |
| Fix | Expand contractions first, keep negations, mark negation scope (`not good` → `not_good`) |
| Best model | TF-IDF (100K uni+bigrams, sublinear tf) + Linear SVM (C=0.3), calibrated |
| Performance | CV F1 **0.893 → 0.911**; test accuracy **91.1%**, F1 0.912, **ROC-AUC 0.971**, Brier 0.065 |
| Also compared | Logistic Regression (tied, 0.911), Complement Naive Bayes (0.891), original 5K-feature models |
| Confidence | 71% of reviews score ≥ 90% confidence and are 97.9% accurate; the 50-60% band is only 58% accurate |
| SQL insight | "not bad" is positive only 35.8% of the time; "not funny" 7.7%; "highly recommend" 92.4% |
| Error analysis | The most confident "errors" are mostly mislabelled or mixed reviews (label-noise ceiling) |

## What's inside

```
movie_sentiment.ipynb    full analysis (EDA, SQL, preprocessing, models, calibration, errors, exports)
text_pipeline.py         preprocessing + TextPreprocessor + explain() — shared by notebook and app
app.py                   Streamlit app: prediction, confidence, "why" chart, batch CSV scoring
models/                  movie_sentiment_pipeline.joblib (raw text in → probability out, 5 MB)
tableau/                 CSVs for the Tableau dashboard
figures/                 charts
TABLEAU_GUIDE.md         step-by-step dashboard build
```

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put the Kaggle "IMDB Dataset of 50K Movie Reviews" CSV at data/new_movie_dataset.csv
jupyter notebook movie_sentiment.ipynb
streamlit run app.py
```

Full notebook run takes a while on a laptop (calibrated SVM + grid search with 5-fold CV);
Google Colab is faster. Upload `text_pipeline.py` next to the notebook.

**Deploy:** push to GitHub (the model file is 5 MB, fine for git; data is in `.gitignore`) →
[share.streamlit.io](https://share.streamlit.io) → New app → `app.py`. NLTK corpora are downloaded
automatically on first start. Keep `scikit-learn` pinned to the training version.

**Why `text_pipeline.py` matters:** a class defined inside a notebook is pickled as
`__main__.TextPreprocessor`, and loading it in `app.py` fails with
`AttributeError: Can't get attribute 'TextPreprocessor' on <module '__main__'>`.

## Further work
- Fine-tune **DistilBERT** (typically ~93-95% on IMDB) and compare accuracy against latency and cost
- **LLM fallback:** send only low-confidence reviews (5% of traffic) to an LLM for a label and a reason
- Aspect-based sentiment (acting, story, music, direction)
- Relabel a sample of high-confidence errors to estimate true accuracy under label noise
- Serve via FastAPI + Docker, log predictions, monitor vocabulary drift, retrain on new reviews

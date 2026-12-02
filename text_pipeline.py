"""Text preprocessing + explanation helpers shared by the notebook and the Streamlit app.

Lives in its own module so the pickled sklearn pipeline can be loaded from app.py.
(A class defined inside a notebook is pickled as __main__.TextPreprocessor and fails with
"AttributeError: Can't get attribute 'TextPreprocessor' on <module '__main__'>".)
"""
import html
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import nltk

for _pkg in ("stopwords", "wordnet", "omw-1.4"):
    try:
        nltk.data.find(f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402

NEGATIONS = {"not", "no", "never", "nor", "cannot", "without"}
SCOPE_BREAKERS = {".", "!", "?", ",", ";", ":", "but", "however", "although"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS - {"but"}
_V1_STOP = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
_LEMMATIZER = WordNetLemmatizer()

# Expand contractions BEFORE punctuation is removed (otherwise "didn't" -> "didn t" -> "didn"
# which is itself a stopword, and the negation silently disappears).
CONTRACTIONS = [
    (r"\bwon't\b", "will not"), (r"\bcan't\b", "can not"), (r"\bain't\b", "is not"),
    (r"\bshan't\b", "shall not"), (r"n't\b", " not"), (r"'re\b", " are"), (r"'ll\b", " will"),
    (r"'ve\b", " have"), (r"'m\b", " am"), (r"'d\b", " would"), (r"'s\b", ""),
]
_TOKEN_RE = re.compile(r"[a-z]+|[.!?,;:]")


@lru_cache(maxsize=200_000)
def _lemma(word: str) -> str:
    return _LEMMATIZER.lemmatize(word)


def clean_v1(text: str) -> str:
    """Original notebook cleaning (kept for comparison). Loses negations like didn't."""
    text = re.sub(r"<.*?>", " ", text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return " ".join(_lemma(t) for t in text.split() if t not in _V1_STOP)


def preprocess(text: str, mark_negation: bool = True, scope: int = 3) -> str:
    """Clean a review.

    * strip HTML, unescape entities, lowercase, normalise curly apostrophes
    * expand contractions (didn't -> did not)
    * remove stopwords but KEEP negations
    * lemmatize
    * negation scope marking: the next `scope` content words after a negation get a
      `not_` prefix, until punctuation or 'but' ->  "not good" -> "not not_good"
    """
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text).lower().replace("’", "'").replace("`", "'")
    for pattern, repl in CONTRACTIONS:
        text = re.sub(pattern, repl, text)

    out, remaining = [], 0
    for tok in _TOKEN_RE.findall(text):
        if tok in SCOPE_BREAKERS:
            remaining = 0
            continue
        if tok in NEGATIONS:
            out.append("not")
            remaining = scope if mark_negation else 0
            continue
        if tok in STOP_WORDS or len(tok) < 2:
            continue
        lemma = _lemma(tok)
        if remaining > 0:
            out.append("not_" + lemma)
            remaining -= 1
        else:
            out.append(lemma)
    return " ".join(out)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """sklearn wrapper so raw text can go straight into the saved pipeline."""

    def __init__(self, mark_negation: bool = True, scope: int = 3):
        self.mark_negation = mark_negation
        self.scope = scope

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [preprocess(t, self.mark_negation, self.scope) for t in pd.Series(X).astype(str)]


def linear_coef(clf) -> np.ndarray:
    """Coefficients of a linear classifier, also when wrapped in CalibratedClassifierCV."""
    if hasattr(clf, "coef_"):
        return clf.coef_.ravel()
    return np.mean([c.estimator.coef_.ravel() for c in clf.calibrated_classifiers_], axis=0)


def explain(pipeline, review: str, top_n: int = 8) -> pd.DataFrame:
    """Per-review explanation: contribution = tf-idf value x model weight for each term present."""
    pre, tfidf, clf = (pipeline.named_steps[k] for k in ("preprocessor", "tfidf", "classifier"))
    vec = tfidf.transform(pre.transform([review]))
    coef = linear_coef(clf)
    idx = vec.nonzero()[1]
    contrib = vec.toarray()[0, idx] * coef[idx]
    terms = np.array(tfidf.get_feature_names_out())[idx]
    df = pd.DataFrame({"term": terms, "contribution": contrib})
    df["direction"] = np.where(df.contribution > 0, "positive", "negative")
    return df.reindex(df.contribution.abs().sort_values(ascending=False).index).head(top_n).reset_index(drop=True)

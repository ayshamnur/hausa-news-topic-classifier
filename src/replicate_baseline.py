"""Step 1: replicate the MasakhaNEWS (Adelani et al., 2023) classical baselines for Hausa.

Follows the authors' code (code/classical_models/sklearn-models.py in masakhane-io/masakhane-news):
CountVectorizer(analyzer='char_wb', ngram_range=(1,3)) fitted on train+dev, then MultinomialNB,
MLPClassifier(random_state=1, max_iter=300) and XGBClassifier with default settings.
Metric: weighted F1 on the test set (as reported in the paper's Tables 3 and 7).
"""
import json
import time

import numpy as np
from sklearn import metrics
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from preprocessing import ROOT, load_masakhanews

PAPER = {  # Hausa, weighted F1 (%), Table 7 of the paper
    "headline": {"MLP": 80.4, "NaiveBayes": 76.6, "XGBoost": 77.4},
    "headline_text": {"MLP": 86.7, "NaiveBayes": 85.3, "XGBoost": 84.7},
}


def run(field):
    tr, dv, te = (load_masakhanews(s, field) for s in ["train", "dev", "test"])
    enc = LabelEncoder().fit(tr.label)
    vec = CountVectorizer(analyzer="char_wb", ngram_range=(1, 3))
    vec.fit(list(tr.raw) + list(dv.raw))
    Xtr, Xte = vec.transform(tr.raw), vec.transform(te.raw)
    ytr, yte = enc.transform(tr.label), enc.transform(te.label)
    models = {
        "MLP": MLPClassifier(random_state=1, max_iter=300),
        "NaiveBayes": MultinomialNB(),
        "XGBoost": XGBClassifier(n_jobs=2),
    }
    out = {}
    for name, clf in models.items():
        t = time.time()
        clf.fit(Xtr, ytr)
        p = clf.predict(Xte)
        out[name] = {
            "ours_weighted_f1": round(100 * metrics.f1_score(yte, p, average="weighted"), 1),
            "paper_weighted_f1": PAPER[field][name],
            "accuracy": round(100 * metrics.accuracy_score(yte, p), 1),
            "macro_f1": round(100 * metrics.f1_score(yte, p, average="macro"), 1),
            "train_seconds": round(time.time() - t, 1),
        }
        print(field, name, out[name], flush=True)
    return out


if __name__ == "__main__":
    np.random.seed(42)
    res = {f: run(f) for f in ["headline", "headline_text"]}
    (ROOT / "results").mkdir(exist_ok=True)
    json.dump(res, open(ROOT / "results" / "replication.json", "w"), indent=2)

"""Step 2: improved models = 3 feature techniques x 2 classifiers (SVM, FastKAN), on 2 Hausa datasets.

Protocol
- Features are fitted on the training split only.
- SVM: kernel and C chosen on the dev split (weighted F1), then trained on train.
- FastKAN: settings chosen on dev from KAN_GRID, early stopping on dev; 3 random seeds, mean +/- std reported; best-dev seed kept.
- Test-set metrics: accuracy, weighted F1 (the paper's metric), macro F1, weighted precision / recall.
Ablation: `python run_experiments.py --local` uses local encoders only -> results/experiments_local_encoders.*
Outputs: results/experiments.json, results/experiments.csv, models/masakhanews__<feature>__<clf>.joblib (the app models)
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

from fastkan import FastKANClassifier
from features import FEATURES, hf_available
from pipeline import HausaTopicPipeline, save
from preprocessing import ROOT, load_dataset

SEEDS = [42, 7, 2025]
KAN_GRID = [  # candidate FastKAN settings, chosen on the dev split
    dict(hidden=64, dropout=0.1, weight_decay=1e-4, num_grids=8),
    dict(hidden=64, dropout=0.3, weight_decay=1e-2, num_grids=8),
    dict(hidden=32, dropout=0.3, weight_decay=1e-2, num_grids=4),
    dict(hidden=128, dropout=0.5, weight_decay=1e-1, num_grids=4),
]


def scores(y, p):
    return {
        "accuracy": 100 * metrics.accuracy_score(y, p),
        "weighted_f1": 100 * metrics.f1_score(y, p, average="weighted"),
        "macro_f1": 100 * metrics.f1_score(y, p, average="macro"),
        "precision": 100 * metrics.precision_score(y, p, average="weighted", zero_division=0),
        "recall": 100 * metrics.recall_score(y, p, average="weighted"),
    }


bertopic_choice = {}


def svm_dev_f1(X, y):
    best = 0
    for kernel in ["linear", "rbf"]:
        for C in [0.1, 1, 10]:
            m = SVC(kernel=kernel, C=C, gamma="scale").fit(X["train"], y["train"])
            best = max(best, metrics.f1_score(y["dev"], m.predict(X["dev"]), average="weighted"))
    return best


def run_dataset(name, use_pretrained, save_models=True):
    data = load_dataset(name)
    enc = LabelEncoder().fit(data["train"].label)
    y = {s: enc.transform(data[s].label) for s in data}
    results = []
    for fname, Feat in FEATURES.items():
        t0 = time.time()
        if fname == "BERTopic" and use_pretrained:
            # choose BERTopic's embedding model on the dev split (SVM grid, weighted F1)
            cands = []
            for emb in ["minilm", "potion"]:
                f = Feat(use_pretrained=True, embedder=emb)
                f.fit(list(data["train"][f.input_field]), list(data["train"].label))
                Xc = {s: f.transform(list(data[s][f.input_field])) for s in data}
                d = svm_dev_f1(Xc, y)
                print(f"   BERTopic embedding {emb}: dev wF1={100 * d:.1f}", flush=True)
                cands.append((d, f, Xc))
            _, feat, X = max(cands, key=lambda c: c[0])
            bertopic_choice[name] = {c[1].embedder: round(100 * c[0], 1) for c in cands}
        else:
            feat = Feat() if fname == "c-TF-IDF" else Feat(use_pretrained=use_pretrained)
            feat.fit(list(data["train"][feat.input_field]), list(data["train"].label))
            X = {s: feat.transform(list(data[s][feat.input_field])) for s in data}
        feat_secs = time.time() - t0
        print(f"[{name}] {fname}: {feat.backend} dims={X['train'].shape[1]} ({feat_secs:.0f}s)", flush=True)

        # ---- SVM with dev-set model selection
        t = time.time()
        best = None
        for kernel in ["linear", "rbf"]:
            for C in [0.1, 1, 10]:
                m = SVC(kernel=kernel, C=C, gamma="scale").fit(X["train"], y["train"])
                f = metrics.f1_score(y["dev"], m.predict(X["dev"]), average="weighted")
                if best is None or f > best[0]:
                    best = (f, kernel, C)
        svm = SVC(kernel=best[1], C=best[2], gamma="scale", probability=True, random_state=42)
        svm.fit(X["train"], y["train"])
        train_secs = time.time() - t
        t = time.time(); p = svm.predict(X["test"]); infer_ms = 1000 * (time.time() - t) / len(p)
        r = {"dataset": name, "feature": fname, "classifier": "SVM", "backend": feat.backend,
             "params": f"kernel={best[1]}, C={best[2]}", "dims": int(X["train"].shape[1]),
             **scores(y["test"], p), "std_weighted_f1": 0.0,
             "train_seconds": train_secs + feat_secs, "infer_ms_per_doc": infer_ms,
             "confusion": metrics.confusion_matrix(y["test"], p).tolist(),
             "per_class_f1": dict(zip(enc.classes_, (100 * metrics.f1_score(y["test"], p, average=None)).round(1).tolist()))}
        results.append(r)
        print(f"   SVM     wF1={r['weighted_f1']:.1f} acc={r['accuracy']:.1f} ({r['params']})", flush=True)
        if name == "masakhanews" and save_models:
            save(HausaTopicPipeline(feat, svm, enc), ROOT / "models" / f"{name}__{fname.split(' ')[0]}__SVM.joblib")

        # ---- FastKAN (sparse c-TF-IDF reduced to 100 dims with SVD)
        svd = None
        Xk = X
        if X["train"].shape[1] > 1000:
            svd = TruncatedSVD(100, random_state=42).fit(X["train"])
            Xk = {s: svd.transform(X[s]) for s in X}
        t = time.time()
        # model selection on dev (seed 42): hidden units, dropout, weight decay, RBF grids
        best_cfg = None
        for cfg in KAN_GRID:
            m = FastKANClassifier(seed=42, **cfg).fit(Xk["train"], y["train"], Xk["dev"], y["dev"])
            f = max(h["val_weighted_f1"] for h in m.history_)
            if best_cfg is None or f > best_cfg[0]:
                best_cfg = (f, cfg)
        cfg = best_cfg[1]
        runs = []
        for seed in SEEDS:
            kan = FastKANClassifier(seed=seed, **cfg).fit(Xk["train"], y["train"], Xk["dev"], y["dev"])
            dev_f1 = max(h["val_weighted_f1"] for h in kan.history_)
            runs.append((dev_f1, kan, scores(y["test"], kan.predict(Xk["test"]))))
        train_secs = (time.time() - t) / len(SEEDS)
        best_run = max(runs, key=lambda r: r[0])
        kan = best_run[1]
        t = time.time(); p = kan.predict(Xk["test"]); infer_ms = 1000 * (time.time() - t) / len(p)
        mean = {k: float(np.mean([r[2][k] for r in runs])) for k in runs[0][2]}
        r = {"dataset": name, "feature": fname, "classifier": "FastKAN", "backend": feat.backend,
             "params": f"[{Xk['train'].shape[1]}-{cfg['hidden']}-{len(enc.classes_)}], {cfg['num_grids']} RBF grids, dropout {cfg['dropout']}, wd {cfg['weight_decay']}, {len(SEEDS)} seeds",
             "dims": int(Xk["train"].shape[1]), **mean,
             "std_weighted_f1": float(np.std([r[2]["weighted_f1"] for r in runs])),
             "train_seconds": train_secs + feat_secs, "infer_ms_per_doc": infer_ms,
             "confusion": metrics.confusion_matrix(y["test"], p).tolist(),
             "per_class_f1": dict(zip(enc.classes_, (100 * metrics.f1_score(y["test"], p, average=None)).round(1).tolist())),
             "history": kan.history_}
        results.append(r)
        print(f"   FastKAN wF1={r['weighted_f1']:.1f} +/- {r['std_weighted_f1']:.1f}", flush=True)
        if name == "masakhanews" and save_models:
            save(HausaTopicPipeline(feat, kan, enc, svd), ROOT / "models" / f"{name}__{fname.split(' ')[0]}__FastKAN.joblib")
    return results, list(enc.classes_)


if __name__ == "__main__":
    args = sys.argv[1:]
    local = "--local" in args  # ablation: local encoders (no pretrained models), models not saved
    datasets = [a for a in args if not a.startswith("--")] or ["masakhanews", "voa"]
    use_pretrained = False if local else hf_available()
    print("Pretrained models used:", use_pretrained, flush=True)
    out = {"pretrained_models_used": use_pretrained, "labels": {}, "runs": []}
    for d in datasets:
        res, labels = run_dataset(d, use_pretrained, save_models=not local)
        out["runs"] += res
        out["labels"][d] = labels
    out["bertopic_embedding_dev_f1"] = bertopic_choice
    stem = "experiments_local_encoders" if local else "experiments"
    json.dump(out, open(ROOT / "results" / f"{stem}.json", "w"), indent=1)
    cols = ["dataset", "feature", "classifier", "backend", "params", "accuracy", "weighted_f1",
            "std_weighted_f1", "macro_f1", "precision", "recall", "train_seconds", "infer_ms_per_doc"]
    pd.DataFrame(out["runs"])[cols].round(2).to_csv(ROOT / "results" / f"{stem}.csv", index=False)
    print(pd.DataFrame(out["runs"])[["dataset", "feature", "classifier", "weighted_f1", "accuracy"]].round(1).to_string())
